#!/usr/bin/env python3
"""
VoiceTut-TTS inference engine.

A thin, well-documented layer over the fine-tuned Egyptian-Arabic OmniVoice
checkpoint, adding:
  * built-in speakers + custom zero-shot voice cloning
  * Egyptian-Arabic + English only (language is fixed/validated)
  * Arabic text normalization (numbers, dates, currency, ...) that keeps user diacritics,
    so any mispronounced word can be fixed by adding harakat to it
  * TRUE streaming for long text: splits into sentences and yields audio chunks
    as soon as each is generated (low time-to-first-audio).

Quick start
-----------
    from voicetut_tts import VoiceTutTTS

    tts = VoiceTutTTS.from_pretrained("mohammedaly22/VoiceTut-TTS")

    # built-in speaker
    tts.synthesize("ازيك عامل ايه؟", speaker="Mohammed", output="out.wav")

    # custom zero-shot clone
    tts.synthesize("النهارده الجو حلو", ref_audio="me.wav", ref_text="...", output="o.wav")

    # fix a word's pronunciation by diacritizing it
    tts.synthesize("انا مْخطط للموضوع ده", speaker="Mohammed", output="fixed.wav")

    # streaming (yields (sample_rate, np.ndarray) chunks)
    for sr, chunk in tts.stream("نص طويل... جملة تانية... جملة تالتة", speaker="Ahmed"):
        play(chunk)            # play / send over the wire as it arrives
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

from .normalization import ArabicNormalizer, NormalizerConfig
from .speakers import Speaker, SpeakerRegistry

log = logging.getLogger("voicetut")

# Egyptian Arabic is the fine-tuned language; English is supported for code-switching.
LANG_ALIASES = {
    "ar": "arz", "arz": "arz", "egyptian": "arz", "arabic": "arz", "ar-eg": "arz",
    "en": "en", "english": "en", "eng": "en",
}
DEFAULT_LANGUAGE = "arz"

# Default HF repo (checkpoint + reference_speakers/ + references.json live here).
DEFAULT_REPO = "mohammedaly22/VoiceTut-TTS"

# sentence boundaries: Arabic + Latin punctuation
_SENT_SPLIT = re.compile(r"(?<=[\.\!\?\؟\…\n])\s+|(?<=[\.\!\?\؟])(?=\S)")


@dataclass
class GenerationParams:
    """Generation knobs exposed to users (sane Egyptian-TTS defaults)."""
    num_step: int = 32              # diffusion steps: quality <-> speed
    guidance_scale: float = 2.0     # classifier-free guidance strength
    speed: float = 1.0              # >1 faster, <1 slower
    duration: Optional[float] = None
    t_shift: float = 0.1
    denoise: bool = True
    postprocess_output: bool = True
    layer_penalty_factor: float = 5.0
    position_temperature: float = 5.0
    class_temperature: float = 0.0
    # --- applied by VoiceTut itself, not passed to the model
    seed: Optional[int] = None      # same seed + same text -> the same take (re-render one part)
    pause_scale: float = 1.0        # stretch/shrink every pause between chunks (1.3 = calmer pace)
    level_match: bool = True        # even out loudness between chunks of one take
    takes: int = 1                  # >1: generate each chunk N times, keep the one closest to
                                    # the reference voice (needs speechbrain, see voicecheck.py)

    def as_kwargs(self) -> dict:
        return {
            "num_step": int(self.num_step),
            "guidance_scale": float(self.guidance_scale),
            "speed": float(self.speed),
            "duration": self.duration,
            "t_shift": float(self.t_shift),
            "denoise": bool(self.denoise),
            "postprocess_output": bool(self.postprocess_output),
            "layer_penalty_factor": float(self.layer_penalty_factor),
            "position_temperature": float(self.position_temperature),
            "class_temperature": float(self.class_temperature),
        }


def split_sentences(text: str, max_chars: int = 220) -> List[str]:
    """Split text into speakable sentences for streaming.

    Splits on sentence punctuation, then hard-wraps any over-long sentence on the
    nearest comma/space so each chunk stays short enough for low-latency synthesis.
    """
    raw = [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
    chunks: List[str] = []
    for sent in raw:
        if len(sent) <= max_chars:
            chunks.append(sent)
            continue
        # wrap long sentence on commas, then spaces
        buf = ""
        for piece in re.split(r"(?<=[،,])\s+", sent):
            if len(buf) + len(piece) + 1 <= max_chars:
                buf = (buf + " " + piece).strip()
            else:
                if buf:
                    chunks.append(buf)
                buf = piece
        if buf:
            chunks.append(buf)
    return chunks or ([text.strip()] if text.strip() else [])


# --------------------------------------------------------------------------- chunk planning
# Silence (seconds) inserted where the writer asked for a pause, or where a chunk is cut.
PAUSES = {"paragraph": 0.75, "line": 0.45, "ellipsis": 0.5, "sentence": 0.2, "clause": 0.1, "word": 0.0}
_HARD_BREAK = re.compile(r"(\n[ \t]*\n\s*)|([ \t]*\n\s*)|(\s*(?:\.{2,}|…)\s*)")
_SENT_END = re.compile(r"(?<=[.!?؟])\s+")
_CLAUSE_END = re.compile(r"(?<=[،,;؛:])\s+")


def _split_long(seg: str, budget: int) -> List[Tuple[str, float]]:
    """Break one paragraph-piece into units no longer than `budget` characters:
    sentences first, then clauses, then words. Each unit carries the pause after it."""
    units: List[Tuple[str, float]] = []
    for sent in (s for s in _SENT_END.split(seg) if s.strip()):
        if len(sent) <= budget:
            units.append((sent, PAUSES["sentence"]))
            continue
        for clause in (c for c in _CLAUSE_END.split(sent) if c.strip()):
            if len(clause) <= budget:
                units.append((clause, PAUSES["clause"]))
                continue
            buf = ""
            for word in clause.split():
                if buf and len(buf) + 1 + len(word) > budget:
                    units.append((buf, PAUSES["word"]))
                    buf = word
                else:
                    buf = f"{buf} {word}".strip()
            if buf:
                units.append((buf, PAUSES["clause"]))
    return units


def _is_fragment(seg: str, min_chars: int) -> bool:
    """Too short to synthesize alone: unfinished bits ("فاا", "كل ده") and very short lines."""
    if len(seg) < 8:
        return True
    return len(seg) < min_chars and not seg.rstrip().endswith((".", "!", "?", "؟"))


def _end_sentence(text: str) -> str:
    text = text.rstrip(" ،,;؛:")
    return text if text.endswith((".", "!", "?", "؟", "…")) else text + "."


def _join(a: str, b: str) -> str:
    a = a.rstrip("،, ")
    return f"{a} {b}" if a.endswith((".", "!", "?", "؟")) else f"{a.rstrip('.')}، {b}"


def plan_chunks(text: str, first_max: int = 110, max_chars: int = 220,
                min_chars: int = 25, pack_lines: bool = False) -> List[Tuple[str, float]]:
    """Plan synthesis chunks by character budget, honouring the writer's pauses.

    * Blank lines, line breaks and ellipses ("...", "…") are pauses: they end a chunk and
      become real silence instead of being read as text.
    * Inside a paragraph, sentences are packed together up to the budget (`first_max` for
      the first chunk, so streaming starts fast, then `max_chars`), cutting at sentence,
      then clause, then word boundaries only when needed.
    * Fragments shorter than `min_chars` (e.g. "فاا...") are merged into the next chunk
      with a comma, because tiny generations sound unnatural.
    * ``pack_lines=True`` (used for cloned voices) also packs consecutive lines and paragraphs
      into one chunk, each ended with a full stop, up to the budget. A cloned voice drifts
      most in short generations (one 2-second line on its own can come out in a different
      voice), so fewer, longer chunks keep every sentence in the reference voice. The
      model's own sentence pause then replaces the planned silence inside a chunk.

    Returns ``[(chunk_text, pause_seconds_after), ...]``; the last pause is 0.
    """
    text = (text or "").replace("\r\n", "\n").strip()
    if not text:
        return []
    # 1) cut at hard breaks
    pieces: List[List] = []
    pos = 0
    for m in _HARD_BREAK.finditer(text):
        seg = text[pos:m.start()].strip()
        kind = "paragraph" if m.group(1) else "line" if m.group(2) else "ellipsis"
        if seg:
            pieces.append([seg, PAUSES[kind]])
        elif pieces:
            pieces[-1][1] = max(pieces[-1][1], PAUSES[kind])
        pos = m.end()
    if text[pos:].strip():
        pieces.append([text[pos:].strip(), 0.0])
    # 2) merge tiny fragments forward (or backward for a trailing one)
    merged: List[List] = []
    for seg, pause in pieces:
        if merged and _is_fragment(merged[-1][0], min_chars):
            seg = _join(merged.pop()[0], seg)
        merged.append([seg, pause])
    if len(merged) > 1 and _is_fragment(merged[-1][0], min_chars):
        last = merged.pop()
        merged[-1] = [_join(merged[-1][0], last[0]), last[1]]
    # 3) pack each piece into budget-sized chunks
    chunks: List[Tuple[str, float]] = []
    for seg, pause in merged:
        budget = first_max if not chunks else max_chars
        if pack_lines and chunks:
            prev, _prev_pause = chunks[-1]
            prev_budget = first_max if len(chunks) == 1 else max_chars
            joined = f"{_end_sentence(prev)} {seg}"
            if len(joined) <= prev_budget:
                chunks[-1] = (joined, pause)
                continue
        if len(seg) <= budget:
            chunks.append((seg, pause))
            continue
        buf, buf_pause = "", 0.0
        for unit, unit_pause in _split_long(seg, budget):
            budget = first_max if not chunks else max_chars
            if buf and len(buf) + 1 + len(unit) > budget:
                chunks.append((buf, buf_pause))
                buf = unit
            else:
                buf = f"{buf} {unit}".strip()
            buf_pause = unit_pause
        if buf:
            chunks.append((buf, pause))
    if chunks:
        chunks[-1] = (chunks[-1][0], 0.0)
    return chunks


_UNSET = object()


def _no_progress(event: dict) -> None:
    pass


def with_pause(wav: np.ndarray, sr: int, pause: float) -> np.ndarray:
    if pause <= 0:
        return wav
    return np.concatenate([np.asarray(wav, dtype=np.float32), np.zeros(int(sr * pause), dtype=np.float32)])


def _prepare_join(wav: np.ndarray, sr: int, *, previous: bool, following: bool) -> np.ndarray:
    samples = np.asarray(wav, dtype=np.float32).copy()
    active = np.flatnonzero(np.abs(samples) > 0.001)
    if active.size:
        margin = round(0.03 * sr)
        start = max(0, int(active[0]) - margin) if previous else 0
        end = min(samples.size, int(active[-1]) + 1 + margin) if following else samples.size
        samples = samples[start:end].copy()
    fade = min(round(0.004 * sr), samples.size // 2)
    if fade > 1:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        if previous:
            samples[:fade] *= ramp
        if following:
            samples[-fade:] *= ramp[::-1]
    return samples


def _active_rms(wav: np.ndarray, threshold: float = 0.01) -> float:
    """RMS of the voiced part only, so pauses don't pull the level down."""
    samples = np.asarray(wav, dtype=np.float32)
    voiced = samples[np.abs(samples) > threshold]
    return float(np.sqrt(np.mean(voiced ** 2))) if voiced.size else 0.0


def match_levels(pieces: List[np.ndarray], target: Optional[float] = None,
                 max_gain: float = 2.0) -> Tuple[List[np.ndarray], Optional[float]]:
    """Scale each chunk so its speech has the same loudness (`target` RMS, or the median of
    the chunks). Gain is limited to 1/max_gain..max_gain and peaks are kept below 0.99, so a
    whisper is never blown up into noise. Returns the pieces and the target used."""
    levels = [_active_rms(p) for p in pieces]
    voiced = [lv for lv in levels if lv > 0]
    if target is None:
        if not voiced:
            return pieces, None
        target = float(np.median(voiced))
    out = []
    for piece, level in zip(pieces, levels):
        piece = np.asarray(piece, dtype=np.float32)
        if level > 0:
            gain = float(np.clip(target / level, 1 / max_gain, max_gain))
            peak = float(np.abs(piece).max()) * gain
            if peak > 0.99:
                gain *= 0.99 / peak
            piece = piece * gain
        out.append(piece)
    return out, target


def resolve_language(language: Optional[str]) -> str:
    """Map any English/Egyptian alias to a supported code; reject everything else."""
    if language is None:
        return DEFAULT_LANGUAGE
    key = str(language).strip().lower()
    if key not in LANG_ALIASES:
        raise ValueError(
            f"Unsupported language '{language}'. VoiceTut-TTS supports only Egyptian "
            f"Arabic ('arz'/'ar') and English ('en')."
        )
    return LANG_ALIASES[key]


class VoiceTutTTS:
    """High-level Egyptian-Arabic TTS engine."""

    def __init__(
        self,
        model,                                  # a loaded OmniVoice model
        registry: Optional[SpeakerRegistry] = None,
        normalizer: Optional[ArabicNormalizer] = None,
        language: str = DEFAULT_LANGUAGE,
    ):
        self.model = model
        self.sampling_rate = model.sampling_rate
        self.registry = registry
        self.normalizer = normalizer or ArabicNormalizer(NormalizerConfig(speak_terms=True))
        self.language = resolve_language(language)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(
        cls,
        model_path: str = DEFAULT_REPO,
        *,
        references: Optional[str] = None,
        device: Optional[str] = None,
        dtype: str = "float16",
        normalizer_config: Optional[NormalizerConfig] = None,
        language: str = DEFAULT_LANGUAGE,
        **hf_kwargs,
    ) -> "VoiceTutTTS":
        """
        Load the fine-tuned checkpoint and the built-in speakers.

        Args:
          model_path: HF repo id or local checkpoint dir.
          references: path to references.json. If None, looks for
                      <model_path>/reference_speakers/references.json (works for both
                      a local dir and a downloaded HF snapshot).
          device:     "cuda" / "cuda:0" / "cpu" (auto if None).
          dtype:      "float16" (default), "bfloat16", or "float32".
        """
        import torch
        from omnivoice.models.omnivoice import OmniVoice
        from omnivoice.utils.common import get_best_device

        dev = device or get_best_device()
        torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
                       "float32": torch.float32}.get(dtype, torch.float16)
        log.info(f"Loading VoiceTut-TTS from '{model_path}' on {dev} ({dtype}) ...")
        model = OmniVoice.from_pretrained(model_path, device_map=dev, dtype=torch_dtype,
                                          **hf_kwargs)

        # locate references.json
        registry = None
        ref_path = references or cls._find_references(model_path)
        if ref_path and os.path.exists(ref_path):
            registry = SpeakerRegistry(ref_path)
            log.info(f"Loaded {len(registry)} built-in speakers from {ref_path}")
        else:
            log.warning("No references.json found — built-in speakers disabled "
                        "(custom voice cloning still works).")

        norm = ArabicNormalizer(normalizer_config or NormalizerConfig(speak_terms=True))
        return cls(model, registry=registry, normalizer=norm, language=language)

    @staticmethod
    def _find_references(model_path: str) -> Optional[str]:
        # 1) next to a local checkpoint dir
        local = os.path.join(model_path, "reference_speakers", "references.json")
        if os.path.exists(local):
            return local
        # 2) in an HF snapshot of the model repo
        if not os.path.exists(model_path):          # looks like an HF repo id
            try:
                from huggingface_hub import snapshot_download
                snap = snapshot_download(model_path, allow_patterns=["reference_speakers/*"])
                cand = os.path.join(snap, "reference_speakers", "references.json")
                if os.path.exists(cand):
                    return cand
            except Exception:
                pass
        # 3) fall back to the speakers bundled with this repo (one level up from the package)
        bundled = os.path.join(os.path.dirname(__file__), os.pardir,
                               "reference_speakers", "references.json")
        bundled = os.path.normpath(bundled)
        return bundled if os.path.exists(bundled) else None

    # ------------------------------------------------------------------ speakers / names
    def list_speakers(self) -> List[Speaker]:
        return self.registry.all() if self.registry else []

    def add_names(self, mapping: Dict[str, str]) -> None:
        """Add English-name -> Arabic-form overrides (e.g. {'Ziad': 'زياد'})."""
        self.normalizer.add_names(mapping)

    def _resolve_voice(self, speaker, ref_audio, ref_text, instruct):
        modes = sum(x is not None for x in (speaker, ref_audio, instruct))
        if modes > 1:
            raise ValueError("Choose ONE of: speaker, ref_audio(+ref_text), or instruct.")
        if speaker is not None:
            if not self.registry:
                raise RuntimeError("Built-in speakers unavailable (no references.json).")
            spk = self.registry.get(speaker)
            return spk.audio_path, spk.reference_text, None
        if ref_audio is not None and not os.path.exists(ref_audio):
            raise FileNotFoundError(f"ref_audio not found: {ref_audio}")
        return ref_audio, ref_text, instruct

    def _clone_reference(self, ref_audio, ref_text, chunk_count):
        prepare = getattr(self.model, "create_voice_clone_prompt", None)
        if ref_audio is None or chunk_count < 2 or not callable(prepare):
            return None
        # OmniVoice encodes the reference with autograd on: the float32 codec keeps every
        # activation for a backward pass that never comes (~2.5 GB for a 10 s clip), which
        # was the peak of a whole episode. Inference needs no gradients.
        try:
            import torch
        except ImportError:                     # fake backbones in tests
            return prepare(ref_audio=ref_audio, ref_text=ref_text)
        with torch.no_grad():
            return prepare(ref_audio=ref_audio, ref_text=ref_text)

    @staticmethod
    def _seed(seed: int) -> None:
        try:
            import torch
        except ImportError:                     # fake backbones in tests
            return
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    def _voice_reference(self, params, ref_audio, emit) -> Tuple[Optional[np.ndarray], int]:
        """The reference embedding for best-of-N takes, and the takes that will really run
        (1 without a reference voice or without the speaker checker)."""
        takes = max(1, int(params.takes))
        if takes < 2 or ref_audio is None:
            return None, 1
        from . import voicecheck
        if getattr(voicecheck, "_embedder", None) is None and not getattr(voicecheck, "_failed", False):
            emit({"stage": "loading"})
        ref = voicecheck.reference_embedding(ref_audio)
        return (ref, takes) if ref is not None else (None, 1)

    def _generate_best(self, text, language, ref_audio, ref_text, instruct, params,
                       normalize, *, clone_prompt=None, voice_ref=_UNSET, emit=None,
                       chunk: int = 1, chunks_total: int = 1) -> np.ndarray:
        """One chunk; with ``params.takes > 1`` and a reference voice, the take that the
        speaker check scores closest to the reference. `emit` gets a progress event before
        and after every take."""
        emit = emit or _no_progress
        if voice_ref is _UNSET:
            voice_ref, _ = self._voice_reference(params, ref_audio, emit)
        takes = max(1, int(params.takes)) if voice_ref is not None else 1
        where = {"chunk": chunk, "chunks_total": chunks_total, "takes": takes}
        if voice_ref is None:
            emit({"stage": "take", "take": 1, **where})
            wav = self._generate_one(text, language, ref_audio, ref_text, instruct, params,
                                     normalize, clone_prompt=clone_prompt)
            emit({"stage": "take_done", "take": 1, "score": None, **where})
            return wav
        from . import voicecheck
        best, best_score, scores = None, -2.0, []
        base = params.seed if params.seed is not None else int(np.random.randint(0, 1_000_000))
        for k in range(takes):
            emit({"stage": "take", "take": k + 1, **where})
            wav = self._generate_one(text, language, ref_audio, ref_text, instruct, params,
                                     normalize, clone_prompt=clone_prompt, seed=base + k)
            emit({"stage": "checking", "take": k + 1, **where})
            sc = voicecheck.score(np.asarray(wav, dtype=np.float32), self.sampling_rate, voice_ref)
            scores.append(round(sc, 3))
            emit({"stage": "take_done", "take": k + 1, "score": round(sc, 3), **where})
            if sc > best_score:
                best, best_score = wav, sc
        log.info(f"voice check {scores} -> kept {best_score:.3f} for: {text[:40]}")
        return best

    # ------------------------------------------------------------------ core generate
    def _generate_one(self, text, language, ref_audio, ref_text, instruct, params,
                      normalize, *, clone_prompt=None, seed=None) -> np.ndarray:
        if normalize:
            text = self.normalizer.normalize(text, language=language)
        seed = params.seed if seed is None else seed
        if seed is not None:
            self._seed(seed)
        voice = (dict(ref_audio=ref_audio, ref_text=ref_text, instruct=instruct)
                 if clone_prompt is None else dict(voice_clone_prompt=clone_prompt))
        audios = self.model.generate(text=text, language=language, **voice, **params.as_kwargs())
        return audios[0]

    def synthesize(
        self,
        text: str,
        *,
        speaker: Optional[str] = None,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        instruct: Optional[str] = None,
        language: Optional[str] = None,
        normalize: bool = True,
        output: Optional[str] = None,
        params: Optional[GenerationParams] = None,
        on_progress: Optional[Callable[[dict], None]] = None,
        **param_overrides,
    ) -> np.ndarray:
        """
        Synthesize `text` in one shot. Returns the waveform (np.float32, 1-D).
        If `output` is given, also writes a WAV there.

        Voice mode (pick one): speaker=... | ref_audio=...(+ref_text) | instruct=...
        Generation knobs: pass a GenerationParams, or override fields via kwargs
        (e.g. num_step=48, speed=1.1).

        `on_progress(event)` (optional) is called with small dicts as the work moves on:
        ``preparing`` -> (``loading``) -> ``planned`` {chunks_total, takes} -> per take
        ``take`` / ``checking`` / ``take_done`` {chunk, chunks_total, take, takes, score} ->
        ``chunk_done`` {chunk, audio_seconds} -> ``finishing`` -> ``done`` {audio_seconds}.
        """
        if not text or not text.strip():
            raise ValueError("text is empty.")
        emit = on_progress or _no_progress
        emit({"stage": "preparing"})
        lang = resolve_language(language or self.language)
        params = self._merge_params(params, param_overrides)
        ra, rt, ins = self._resolve_voice(speaker, ref_audio, ref_text, instruct)
        # Any reference voice (an uploaded clip or a saved speaker such as your own voice)
        # gets long chunks, one shared voice prompt and tight joins, so the voice and pace
        # stay the same from the first sentence to the last.
        cloned = ra is not None

        chunks = (plan_chunks(text, first_max=260, max_chars=260, pack_lines=True) if cloned
                  else plan_chunks(text))
        voice_ref, takes = self._voice_reference(params, ra, emit)
        emit({"stage": "planned", "chunks_total": len(chunks), "takes": takes})
        n = len(chunks)
        if n == 1:
            wav = self._generate_best(chunks[0][0], lang, ra, rt, ins, params, normalize,
                                      voice_ref=voice_ref, emit=emit)
            emit({"stage": "chunk_done", "chunk": 1, "audio_seconds": len(wav) / self.sampling_rate})
        else:
            prompt = self._clone_reference(ra, rt, n) if cloned else None
            pieces = []
            for index, (chunk, pause) in enumerate(chunks):
                piece = self._generate_best(chunk, lang, ra, rt, ins, params, normalize, clone_prompt=prompt,
                                            voice_ref=voice_ref, emit=emit, chunk=index + 1, chunks_total=n)
                if cloned:
                    piece = _prepare_join(piece, self.sampling_rate, previous=index > 0,
                                          following=index + 1 < n)
                pieces.append(piece)
                emit({"stage": "chunk_done", "chunk": index + 1,
                      "audio_seconds": len(piece) / self.sampling_rate + pause * params.pause_scale})
            emit({"stage": "finishing"})
            if params.level_match:
                pieces, _ = match_levels(pieces)
            wav = np.concatenate([with_pause(piece, self.sampling_rate, pause * params.pause_scale)
                                  for piece, (_c, pause) in zip(pieces, chunks)])
        if output:
            self.save(wav, output)
        emit({"stage": "done", "audio_seconds": len(wav) / self.sampling_rate})
        return wav

    # ------------------------------------------------------------------ streaming
    def stream(
        self,
        text: str,
        *,
        speaker: Optional[str] = None,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        instruct: Optional[str] = None,
        language: Optional[str] = None,
        normalize: bool = True,
        first_chars: int = 110,
        max_chars: int = 220,
        params: Optional[GenerationParams] = None,
        on_progress: Optional[Callable[[dict], None]] = None,
        **param_overrides,
    ) -> Iterator[Tuple[int, np.ndarray]]:
        """
        TRUE streaming: yield ``(sampling_rate, waveform_chunk)`` as each chunk finishes.

        Chunks are planned by character budget (see :func:`plan_chunks`): a short first
        chunk for low time-to-first-audio, then ~`max_chars` per chunk. Line breaks and
        ellipses become real silence appended to the chunk, so playback stays smooth.
        """
        if not text or not text.strip():
            return
        emit = on_progress or _no_progress
        emit({"stage": "preparing"})
        lang = resolve_language(language or self.language)
        params = self._merge_params(params, param_overrides)
        ra, rt, ins = self._resolve_voice(speaker, ref_audio, ref_text, instruct)

        cloned = ra is not None
        chunks = plan_chunks(text, first_max=first_chars, max_chars=max_chars, pack_lines=cloned)
        n = len(chunks)
        voice_ref, takes = self._voice_reference(params, ra, emit)
        emit({"stage": "planned", "chunks_total": n, "takes": takes})
        prompt = self._clone_reference(ra, rt, n) if cloned else None
        level = None                                # loudness of the first chunk sets the take
        total = 0.0
        for index, (chunk, pause) in enumerate(chunks):
            wav = self._generate_best(chunk, lang, ra, rt, ins, params, normalize, clone_prompt=prompt,
                                      voice_ref=voice_ref, emit=emit, chunk=index + 1, chunks_total=n)
            if cloned:
                wav = _prepare_join(wav, self.sampling_rate, previous=index > 0,
                                    following=index + 1 < n)
            if params.level_match:
                (wav,), level = match_levels([wav], target=level)
            out = with_pause(wav, self.sampling_rate, pause * params.pause_scale)
            total += len(out) / self.sampling_rate
            emit({"stage": "chunk_done", "chunk": index + 1, "audio_seconds": len(out) / self.sampling_rate})
            if index + 1 == n:
                emit({"stage": "finishing"})
            yield self.sampling_rate, out
        emit({"stage": "done", "audio_seconds": total})

    def synthesize_long(self, text: str, output: str, **kwargs) -> np.ndarray:
        """Stream-generate long text and concatenate the chunks (pauses included) into one WAV."""
        pieces = [chunk.astype(np.float32) for _, chunk in self.stream(text, **kwargs)]
        wav = np.concatenate(pieces) if pieces else np.zeros(1, dtype=np.float32)
        self.save(wav, output)
        return wav

    # ------------------------------------------------------------------ utils
    def _merge_params(self, params, overrides) -> GenerationParams:
        base = params or GenerationParams()
        if overrides:
            base = GenerationParams(**{**base.__dict__, **overrides})
        return base

    def save(self, wav: np.ndarray, output: str) -> str:
        import soundfile as sf
        output = os.path.abspath(output)
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        sf.write(output, wav, self.sampling_rate)
        log.info(f"Saved -> {output}")
        return output


# --------------------------------------------------------------------------- demo / self-test
if __name__ == "__main__":
    # No model needed: exercise the text-side logic (split + language resolution).
    print("# language resolution")
    for l in ["ar", "arz", "Egyptian", "en", "English", None]:
        print(f"  {str(l):>10} -> {resolve_language(l)}")
    try:
        resolve_language("fr")
    except ValueError as e:
        print("  rejected 'fr':", str(e)[:50], "...")

    print("\n# sentence splitting for streaming")
    txt = ("ازيك عامل ايه النهاردة؟ انا تمام الحمد لله. تعالى نتكلم في موضوع مهم، "
           "وهو ان احنا محتاجين نخلص الشغل بسرعة! يلا بينا.")
    for i, s in enumerate(split_sentences(txt), 1):
        print(f"  [{i}] {s}")
