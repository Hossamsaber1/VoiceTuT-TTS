#!/usr/bin/env python3
"""Find where generated speech drifts away from the reference voice.

Run from the repository root (needs the real model, a GPU is recommended):

    python diag_voice.py                       # uses the saved speaker local_hossam_saber
    python diag_voice.py --speaker Mohammed    # compare with a built-in voice

For every configuration it generates the same DevOps paragraph chunk by chunk, saves each
chunk under out/diag/, and scores speaker similarity against the reference clip:
  * per chunk, and
  * per 1.5 s window inside each chunk, which shows a voice change in the middle of a chunk.
Similarity uses the SpeechBrain ECAPA speaker model (pip install speechbrain).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TEXT = (
    "أهلاً بيكم في الحلقة التانية من كورس Jenkins. النهارده هنبني أول Pipeline كاملة من الصفر.\n\n"
    "أول حاجة محتاجين نسحب آخر نسخة من الكود على GitHub، وبعد كده نعمل Build للكود، "
    "ونشغل الـ Tests علشان نتأكد إن التعديلات الجديدة ما سبّبِتش مشاكل.\n\n"
    "لو الـ Tests نجحت، بنعمل Docker image ونرفعها على الـ registry، وبعدين نعمل deploy على "
    "الـ Kubernetes cluster. خلي بالك إن كل خطوة من دول لازم تكون أوتوماتيك، "
    "علشان كده بنسميها CI CD.\n\n"
    "في الحلقة الجاية هنشوف إزاي نضيف notifications على Slack لما الـ build يفشل."
)

CONFIGS = [
    # name, first_chars, max_chars
    ("current_260", 260, 260),
    ("chunks_220", 110, 220),
    ("chunks_160", 110, 160),
    ("chunks_110", 110, 110),
]


def load_embedder(device: str):
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        from speechbrain.pretrained import EncoderClassifier          # older speechbrain
    clf = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                         savedir=os.path.join("out", "diag", "ecapa"),
                                         run_opts={"device": device})
    import torch

    def embed(wav: np.ndarray, sr: int) -> np.ndarray:
        if sr != 16000:
            import torchaudio
            wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, 16000).numpy()
        with torch.no_grad():
            e = clf.encode_batch(torch.from_numpy(wav).float().unsqueeze(0).to(device))
        e = e.squeeze().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)
    return embed


def windows(wav: np.ndarray, sr: int, size: float = 1.5, hop: float = 0.75):
    n, h = int(size * sr), int(hop * sr)
    for start in range(0, max(1, len(wav) - n + 1), h):
        seg = wav[start:start + n]
        if np.sqrt(np.mean(seg ** 2)) > 0.01:       # skip silence
            yield start / sr, seg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--speaker", default="local_hossam_saber")
    p.add_argument("--ref-audio", default=None, help="test another reference clip instead of the speaker")
    p.add_argument("--ref-text", default=None)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--configs", default=",".join(c[0] for c in CONFIGS))
    args = p.parse_args()

    import torch
    from voicetut_tts.engine import GenerationParams
    from voicetut_tts.server import load_tts

    out_dir = os.path.join("out", "diag")
    os.makedirs(out_dir, exist_ok=True)
    tts = load_tts(mock=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed = load_embedder(device)

    if args.ref_audio:
        voice = dict(ref_audio=args.ref_audio, ref_text=args.ref_text)
        ref_path = args.ref_audio
    else:
        spk = tts.registry.get(args.speaker)
        voice = dict(speaker=args.speaker)
        ref_path = spk.audio_path
        print(f"speaker {spk.speaker_name}: {ref_path}\n  transcript: {spk.reference_text}")
    ref, ref_sr = sf.read(ref_path, dtype="float32", always_2d=True)
    ref_emb = embed(ref.mean(axis=1), ref_sr)

    report = {"reference": ref_path, "configs": {}}
    wanted = set(args.configs.split(","))
    for name, first, maxc in CONFIGS:
        if name not in wanted:
            continue
        params = GenerationParams(seed=args.seed)
        rows = []
        t0 = time.time()
        for i, (sr, wav) in enumerate(tts.stream(TEXT, first_chars=first, max_chars=maxc,
                                                  params=params, **voice)):
            wav = np.asarray(wav, dtype=np.float32)
            path = os.path.join(out_dir, f"{name}_chunk{i:02d}.wav")
            sf.write(path, wav, sr)
            chunk_sim = float(embed(wav, sr) @ ref_emb)
            win = [(round(t, 2), round(float(embed(seg, sr) @ ref_emb), 3)) for t, seg in windows(wav, sr)]
            worst = min(win, key=lambda x: x[1]) if win else (None, None)
            rows.append({"chunk": i, "seconds": round(len(wav) / sr, 2), "similarity": round(chunk_sim, 3),
                         "worst_window": {"at": worst[0], "similarity": worst[1]}, "windows": win,
                         "file": path})
            print(f"{name} chunk {i}: {len(wav)/sr:5.1f}s  sim {chunk_sim:.3f}  worst window {worst[1]} at {worst[0]}s")
        sims = [r["similarity"] for r in rows]
        lows = [w[1] for r in rows for w in r["windows"]]
        report["configs"][name] = {"chunks": rows, "mean_similarity": round(float(np.mean(sims)), 3),
                                   "min_chunk_similarity": round(float(np.min(sims)), 3),
                                   "min_window_similarity": round(float(np.min(lows)), 3) if lows else None,
                                   "seconds": round(time.time() - t0, 1)}

    # the reference against itself in windows: the noise level of this measurement
    self_win = [float(embed(seg, ref_sr) @ ref_emb) for _, seg in windows(ref.mean(axis=1), ref_sr)]
    report["reference_self_window_min"] = round(min(self_win), 3) if self_win else None
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("\nsummary (higher = closer to the reference; windows of the reference itself go down to",
          report["reference_self_window_min"], ")")
    for name, c in report["configs"].items():
        print(f"  {name:12} mean {c['mean_similarity']}  worst chunk {c['min_chunk_similarity']}  "
              f"worst 1.5s window {c['min_window_similarity']}")


if __name__ == "__main__":
    main()
