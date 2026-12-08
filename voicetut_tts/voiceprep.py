#!/usr/bin/env python3
"""Check and clean up a reference recording before cloning a voice with it.

The cloned voice copies everything in the reference: room echo, hum, loudness, and the
way you speak in it. A clean, evenly loud 6-12 second clip, read in the tone you want
for the course, is the single biggest quality lever you control without training.

    voicetut-voice analyze my_voice.wav
    voicetut-voice prepare my_voice.wav my_voice_clean.wav

`prepare` is conservative: it removes DC offset and low rumble, trims silence at the ends,
shortens long pauses inside, and sets an even loudness. It never cuts words, so the
reference transcript stays valid.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from typing import List, Tuple

import numpy as np

TARGET_SR = 24000
FRAME = 0.03                     # analysis frame, seconds
TARGET_RMS_DBFS = -20.0          # loudness of the speech itself
PEAK_CEILING_DBFS = -1.0
MAX_INNER_PAUSE = 0.45           # seconds of silence kept between phrases


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-9)))


def to_mono(wav: np.ndarray) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    return wav.mean(axis=1) if wav.ndim == 2 else wav


def resample(wav: np.ndarray, sr: int, target: int = TARGET_SR) -> np.ndarray:
    if sr == target:
        return wav
    try:
        from scipy.signal import resample_poly
        g = np.gcd(sr, target)
        return resample_poly(wav, target // g, sr // g).astype(np.float32)
    except ImportError:          # good enough for speech when scipy is missing
        n = int(round(len(wav) * target / sr))
        return np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype(np.float32)


def high_pass(wav: np.ndarray, sr: int, cutoff: float = 70.0) -> np.ndarray:
    """Remove rumble / desk thumps below `cutoff` Hz (2nd-order Butterworth)."""
    try:
        from scipy.signal import butter, sosfiltfilt
        sos = butter(2, cutoff, btype="highpass", fs=sr, output="sos")
        return sosfiltfilt(sos, wav).astype(np.float32)
    except ImportError:          # one-pole fallback
        rc = 1.0 / (2 * np.pi * cutoff)
        a = rc / (rc + 1.0 / sr)
        out = np.empty_like(wav)
        prev_x = prev_y = 0.0
        for i, x in enumerate(wav):
            prev_y = a * (prev_y + x - prev_x)
            prev_x = x
            out[i] = prev_y
        return out


def frame_levels(wav: np.ndarray, sr: int) -> np.ndarray:
    n = max(1, int(FRAME * sr))
    usable = len(wav) // n * n
    if usable == 0:
        return np.array([float(np.sqrt(np.mean(wav ** 2))) if len(wav) else 0.0])
    frames = wav[:usable].reshape(-1, n)
    return np.sqrt(np.mean(frames ** 2, axis=1))


def speech_mask(levels: np.ndarray) -> Tuple[np.ndarray, float]:
    """Frames louder than the noise floor by a margin count as speech."""
    floor = float(np.percentile(levels, 5))
    loud = float(np.percentile(levels, 95))
    threshold = max(floor * 3.2, loud * 0.06, 1e-4)
    mask = levels > threshold
    # close tiny gaps (< 90 ms) so syllable dips are not called pauses
    gap = 3
    idx = np.flatnonzero(mask)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= gap + 1:
            mask[a:b] = True
    return mask, floor


@dataclass
class Report:
    duration: float
    speech_seconds: float
    sample_rate: int
    channels: int
    peak_dbfs: float
    speech_rms_dbfs: float
    noise_floor_dbfs: float
    snr_db: float
    clipped_percent: float
    longest_pause: float
    lead_silence: float
    trail_silence: float
    advice: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(a.startswith("✗") for a in self.advice)


def analyze(wav: np.ndarray, sr: int, channels: int = 1) -> Report:
    mono = to_mono(wav)
    levels = frame_levels(mono, sr)
    mask, floor = speech_mask(levels)
    speech = levels[mask]
    speech_rms = float(np.sqrt(np.mean(speech ** 2))) if speech.size else 0.0
    peak = float(np.abs(mono).max()) if mono.size else 0.0
    clipped = float(np.mean(np.abs(mono) >= 0.999) * 100) if mono.size else 0.0

    idx = np.flatnonzero(mask)
    lead = idx[0] * FRAME if idx.size else len(mono) / sr
    trail = (len(levels) - 1 - idx[-1]) * FRAME if idx.size else 0.0
    longest = 0.0
    if idx.size > 1:
        gaps = np.diff(idx) - 1
        longest = float(gaps.max() * FRAME)

    r = Report(
        duration=round(len(mono) / sr, 2), speech_seconds=round(float(mask.sum() * FRAME), 2),
        sample_rate=sr, channels=channels, peak_dbfs=round(_db(peak), 1),
        speech_rms_dbfs=round(_db(speech_rms), 1), noise_floor_dbfs=round(_db(floor), 1),
        snr_db=round(_db(speech_rms) - _db(floor), 1), clipped_percent=round(clipped, 3),
        longest_pause=round(longest, 2), lead_silence=round(lead, 2), trail_silence=round(trail, 2),
    )
    a = r.advice
    if r.speech_seconds < 4:
        a.append("✗ Too little speech (< 4 s). Record 6-12 s of continuous, natural speech.")
    elif r.duration > 20:
        a.append("✗ Longer than 20 s: cloning gets slower and less stable. Use one 6-12 s passage.")
    elif r.duration > 13:
        a.append("! Over 13 s. 6-12 s of your best, calmest delivery usually clones best.")
    if r.clipped_percent > 0.01:
        a.append("✗ Clipping: the recording distorts. Lower the mic gain and record again.")
    if r.snr_db < 25:
        a.append("✗ Noisy: background noise is close to your voice. Record in a quieter, softer room.")
    elif r.snr_db < 35:
        a.append("! Some background noise. A closer mic or a quieter room will sound more like a studio voice.")
    if r.speech_rms_dbfs < -32:
        a.append("! Quiet recording. `prepare` will raise it, but a louder take keeps more detail.")
    if r.longest_pause > 1.0:
        a.append("! Long pause inside. `prepare` shortens it; the clone copies your pacing.")
    if sr < 16000:
        a.append("✗ Sample rate below 16 kHz: record at 24 kHz or higher.")
    if not a:
        a.append("✓ Clean reference: good level, low noise, no clipping.")
    return r


def _cap_pauses(wav: np.ndarray, sr: int, mask: np.ndarray, keep: float) -> np.ndarray:
    n = int(FRAME * sr)
    keep_frames = max(1, int(keep / FRAME))
    out, i = [], 0
    while i < len(mask):
        j = i
        while j < len(mask) and mask[j] == mask[i]:
            j += 1
        seg = wav[i * n:j * n]
        if not mask[i] and j - i > keep_frames:
            half = keep_frames * n // 2
            fade = min(half, int(0.01 * sr))
            head, tail = seg[:half].copy(), seg[-half:].copy()
            if fade > 1:
                head[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
                tail[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
            seg = np.concatenate([head, tail])
        out.append(seg)
        i = j
    out.append(wav[len(mask) * n:])
    return np.concatenate(out) if out else wav


def prepare(wav: np.ndarray, sr: int, *, max_pause: float = MAX_INNER_PAUSE,
            target_dbfs: float = TARGET_RMS_DBFS) -> Tuple[np.ndarray, int]:
    """Return a cleaned, 24 kHz mono copy of a reference recording."""
    x = resample(to_mono(wav), sr)
    sr = TARGET_SR
    x = x - float(np.mean(x))
    x = high_pass(x, sr)
    levels = frame_levels(x, sr)
    mask, _ = speech_mask(levels)
    idx = np.flatnonzero(mask)
    if idx.size:
        pad = int(0.12 / FRAME)
        start, end = max(0, idx[0] - pad), min(len(mask), idx[-1] + 1 + pad)
        n = int(FRAME * sr)
        x, mask = x[start * n:end * n], mask[start:end]
        x = _cap_pauses(x, sr, mask, max_pause)
    levels = frame_levels(x, sr)
    mask, _ = speech_mask(levels)
    speech = levels[mask]
    if speech.size:
        gain = 10 ** (target_dbfs / 20) / float(np.sqrt(np.mean(speech ** 2)))
        peak = float(np.abs(x).max()) * gain
        ceiling = 10 ** (PEAK_CEILING_DBFS / 20)
        if peak > ceiling:
            gain *= ceiling / peak
        x = x * gain
    fade = int(0.02 * sr)
    if len(x) > 2 * fade:
        x[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        x[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return x.astype(np.float32), sr


def _read(path: str):
    import soundfile as sf
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    return wav, sr, wav.shape[1]


def _print_report(path: str, r: Report, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"file": path, **asdict(r), "ok": r.ok}, ensure_ascii=False))
        return
    print(f"{path}")
    print(f"  length {r.duration:.2f} s (speech {r.speech_seconds:.2f} s), {r.sample_rate} Hz, {r.channels} ch")
    print(f"  speech level {r.speech_rms_dbfs} dBFS, peak {r.peak_dbfs} dBFS, noise floor {r.noise_floor_dbfs} dBFS")
    print(f"  signal-to-noise {r.snr_db} dB, clipped {r.clipped_percent}%")
    print(f"  silence: start {r.lead_silence} s, end {r.trail_silence} s, longest pause {r.longest_pause} s")
    for line in r.advice:
        print(f"  {line}")


def _check_terms(args) -> int:
    from .normalization import ArabicNormalizer, NormalizerConfig
    from .terms import check_terms
    cfg = NormalizerConfig(lexicon_path=args.lexicon, speak_terms=True)
    if args.unknown:
        cfg.unknown_terms = args.unknown
    with open(args.script, encoding="utf-8-sig") as f:
        rows = check_terms(f.read(), ArabicNormalizer(cfg))
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    width = max((len(t) for t, _, _ in rows), default=4)
    for term, reading, how in rows:
        flag = "  <- check" if how in ("unknown", "transliterated") else ""
        print(f"{term:<{width}}  {reading}  [{how}]{flag}")
    unknown = sum(how in ("unknown", "transliterated") for _, _, how in rows)
    print(f"\n{len(rows)} terms, {unknown} not in any lexicon"
          + (": add them to your lexicon as 'term => reading' if they sound wrong." if unknown else "."))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="voicetut-voice", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="Report level, noise, clipping and pauses.")
    a.add_argument("files", nargs="+")
    a.add_argument("--json", action="store_true")
    b = sub.add_parser("prepare", help="Write a cleaned 24 kHz mono copy.")
    b.add_argument("input")
    b.add_argument("output")
    b.add_argument("--max-pause", type=float, default=MAX_INNER_PAUSE)
    b.add_argument("--target-dbfs", type=float, default=TARGET_RMS_DBFS)
    t = sub.add_parser("check-terms", help="List the English terms of a script and how they will be read.")
    t.add_argument("script", help="UTF-8 text file")
    t.add_argument("--lexicon", help="your own 'term => reading' rules (applied first)")
    t.add_argument("--unknown", choices=("latin", "arabic"), default=None,
                   help="how to read terms that are in no lexicon (default: the engine's)")
    args = p.parse_args(argv)

    if args.cmd == "check-terms":
        return _check_terms(args)

    if args.cmd == "analyze":
        ok = True
        for path in args.files:
            wav, sr, ch = _read(path)
            r = analyze(wav, sr, ch)
            _print_report(path, r, args.json)
            ok &= r.ok
        return 0 if ok else 1

    import soundfile as sf
    wav, sr, _ = _read(args.input)
    out, out_sr = prepare(wav, sr, max_pause=args.max_pause, target_dbfs=args.target_dbfs)
    sf.write(args.output, out, out_sr, subtype="PCM_16")
    print("before:")
    _print_report(args.input, analyze(wav, sr), False)
    print("after:")
    _print_report(args.output, analyze(out, out_sr), False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
