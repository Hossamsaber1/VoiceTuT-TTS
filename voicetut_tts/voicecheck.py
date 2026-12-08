"""Speaker-similarity check: keep the take that sounds most like the reference voice.

A cloned voice is sampled, so one take of a sentence can come out closer to the reference
than another, and now and then a take drifts toward a different voice. With
``GenerationParams(takes=3)`` the engine generates each chunk several times and keeps the
take this checker scores highest, scoring both the whole chunk and its weakest 1.5 s
stretch so a voice change in the middle of a chunk is caught.

Needs SpeechBrain (``pip install speechbrain``); the ECAPA speaker model is downloaded once
from Hugging Face. Without it, ``available()`` is False and the engine makes one take.
"""

from __future__ import annotations

import logging
import os
from typing import Callable, Dict, Optional

import numpy as np

log = logging.getLogger("voicetut.voicecheck")

MODEL = "speechbrain/spkrec-ecapa-voxceleb"
_embedder: Optional[Callable[[np.ndarray, int], np.ndarray]] = None
_failed = False
_ref_cache: Dict[str, np.ndarray] = {}


def voicecheck_device(cuda_available: bool, setting: Optional[str] = None) -> str:
    """VOICETUT_VOICECHECK_DEVICE: "auto" (GPU when there is one), "cuda" or "cpu".
    The ECAPA model is small (~80 MB on the GPU); "cpu" frees that for a tight VRAM cap
    at the cost of ~0.1 s per take."""
    setting = (setting if setting is not None else os.environ.get("VOICETUT_VOICECHECK_DEVICE", "auto"))
    setting = (setting or "auto").strip().lower()
    if setting not in ("auto", "cuda", "gpu", "cpu"):
        raise ValueError(f"VOICETUT_VOICECHECK_DEVICE must be auto, cuda or cpu, got {setting!r}")
    if setting == "cpu" or not cuda_available:
        return "cpu"
    return "cuda"


def available() -> bool:
    return _load() is not None


def _load():
    global _embedder, _failed
    if _embedder is not None or _failed:
        return _embedder
    try:
        import torch
        import torchaudio
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier
        device = voicecheck_device(torch.cuda.is_available())
        hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        savedir = os.path.join(hf_home, "voicetut-ecapa")   # inside the HF cache volume in Docker
        clf = EncoderClassifier.from_hparams(source=MODEL, savedir=savedir, run_opts={"device": device})

        def embed(wav: np.ndarray, sr: int) -> np.ndarray:
            x = torch.from_numpy(np.asarray(wav, dtype=np.float32))
            if sr != 16000:
                x = torchaudio.functional.resample(x, sr, 16000)
            with torch.no_grad():
                e = clf.encode_batch(x.unsqueeze(0).to(device)).squeeze().float().cpu().numpy()
            return e / (np.linalg.norm(e) + 1e-9)

        _embedder = embed
        log.info(f"Voice check ready ({MODEL} on {device})")
    except Exception as e:                       # missing package, no network, ...
        _failed = True
        log.warning(f"Voice check unavailable ({e}); generating one take per chunk.")
    return _embedder


def reference_embedding(path: str) -> Optional[np.ndarray]:
    embed = _load()
    if embed is None:
        return None
    if path not in _ref_cache:
        import soundfile as sf
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        _ref_cache[path] = embed(wav.mean(axis=1), sr)
    return _ref_cache[path]


def _speech_windows(wav: np.ndarray, sr: int, size: float = 1.5, hop: float = 0.5):
    n, h, f = int(size * sr), int(hop * sr), int(0.03 * sr)
    for start in range(0, max(1, len(wav) - n + 1), h):
        seg = wav[start:start + n]
        frames = seg[: len(seg) // f * f].reshape(-1, f)
        voiced = np.sqrt(np.mean(frames ** 2, axis=1)) > 0.01
        if voiced.mean() >= 0.6:
            yield seg


def score(wav: np.ndarray, sr: int, ref: np.ndarray) -> float:
    """Similarity to the reference: the mean of the whole-chunk score and the weakest
    speech window, so one drifting phrase pulls the take down."""
    embed = _load()
    whole = float(embed(wav, sr) @ ref)
    windows = [float(embed(seg, sr) @ ref) for seg in _speech_windows(np.asarray(wav, dtype=np.float32), sr)]
    return (whole + min(windows)) / 2 if windows else whole
