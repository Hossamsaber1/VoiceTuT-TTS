#!/usr/bin/env python3
"""
VoiceTut-TTS web server — a React web UI on top of a small Gradio API.

    /            the web UI (static build in ``voicetut_tts/webui``, sources in ``web/``)
    /voices/<id> reference clip of a built-in speaker
    everything else: the Gradio app (queueing + HuggingFace ZeroGPU support)

Gradio endpoints (callable with ``@gradio/client`` or ``gradio_client`` on the site URL):

    info        -> {version, device, speakers, examples, ...}
    normalize   (text) -> the text exactly as the model will read it
    synthesize  (text, language, voice_mode, speaker, ref_audio, ref_text,
                 num_step, guidance, speed, normalize, seed, pause_scale) -> (wav file, metrics)
    stream      same inputs, yields one (wav chunk, metrics) per sentence

Run:
    python app.py                       # default HF checkpoint on port 7860
    VOICETUT_CKPT=path/to/ckpt python app.py
    VOICETUT_MOCK=1 python app.py       # no model / GPU: synthetic audio, for UI work

Environment:
    VOICETUT_AUTH        "user:password" -> HTTP Basic auth on every page and API call
    VOICETUT_LEXICON     pronunciation rules file ('term => reading' per line)
    VOICETUT_OUTPUT_TTL  seconds to keep generated wav files (default 3600)
    VOICETUT_TAKES       default takes per chunk for reference voices (best kept; needs speechbrain)
"""

from __future__ import annotations

import base64
import hmac
import logging
import os
import tempfile
import time
import uuid
from typing import Optional

# HuggingFace ZeroGPU allocates a GPU per call inside @spaces.GPU functions. `spaces`
# must be imported before torch, and the decorated functions must exist at startup.
try:
    import spaces

    gpu = spaces.GPU
except ImportError:                       # local / dedicated GPU: no-op decorator
    def gpu(*dargs, **dkwargs):
        if len(dargs) == 1 and callable(dargs[0]) and not dkwargs:
            return dargs[0]
        return lambda fn: fn

import numpy as np

from . import __version__
from .engine import DEFAULT_REPO, GenerationParams, plan_chunks, resolve_language, with_pause
from .normalization import ArabicNormalizer
from .speakers import SpeakerRegistry

log = logging.getLogger("voicetut.server")

WEBUI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui")
MAX_CHARS = 3000

EXAMPLES = [
    # everyday Egyptian
    "النهارده الجو حلو اوي، يلا نطلع نتمشى شوية ونشرب حاجة على الكورنيش.",
    "انا لسه صاحي حالاً، استنى عليا عشر دقايق وهنزلك على طول.",
    "ماما عاملة محشي النهارده، فمتتأخرش عشان هنتغدى بدري.",
    "الزحمة في الشارع كانت فظيعة، قعدت ساعة في الطريق عشان أوصل.",
    "بقولك ايه، ما تيجي نروح السينما بالليل ونتعشى برة؟",
    "الحمد لله الامتحان كان سهل، وإن شاء الله النتيجة تطلع كويسة.",
    "خلي بالك من نفسك، والجو برد بالليل فخد معاك جاكت.",
    "احنا مسافرين اسكندرية الخميس الجاي، تحب تيجي معانا؟",
    "الواد ده جدع اوي، وقف جنبي في كل حاجة من غير ما أطلب.",
    "ان انت تبقى مش stressed، ومركز في حياتك وفي بيتك وعايش عيشة كويسة، ده اهم حاجة.",
    # code-switching
    "بصراحة ال feedback اللي جالي من ال manager كان كويس اوي، بس في شوية comments محتاجين نخلصها.",
    "اتفقنا نعمل ال meeting بكرة الصبح، فياريت كل واحد يجهز ال presentation بتاعته.",
    "النهارده الجو حلو اوي، يلا نطلع نتمشى وناخد بريك من ال laptop.",
    "ال deadline بتاع ال project اتأجل لأسبوع كمان، فعندنا وقت نعمل review كويس.",
    "لو عندك أي question بخصوص ال offer، ابعتلي email وأنا هرد عليك النهارده.",
    "ال app بيعمل crash كل ما أفتح ال settings، محتاجين نعمل update بسرعة.",
    "انا بشتغل remote من البيت، بس بروح ال office يومين في الأسبوع.",
    "ال team كله عمل overtime امبارح عشان نلحق ال release قبل ال weekend.",
    # numbers, dates, contacts
    "عندي ميعاد مع الدكتور الساعة 3:30 وبعدها هكلمك على 01147450629.",
    "الطلب هيوصلك يوم 15/11/2026، والحساب كله 1250 جنيه شامل الشحن.",
    "في خصم 30% على كل المنتجات لحد آخر الشهر، الحق قبل ما يخلص.",
    "القطر بيقوم الساعة 7:45 الصبح، فلازم نكون في المحطة 7 ونص.",
    "ابعتلي الملف على ahmed.ali@gmail.com وأنا هراجعه وأرد عليك.",
    # diacritics: fix a word in place
    "الموضوع محتاج دراسة وتفكير وتخطيط، وكل حاجة ماشية احسن مما انت مْخَطَّط ومُتَخَيِّل.",
    "دي عِشْرة عمر يا صاحبي، مش يوم ولا اتنين.",
    "العصافير بتاكل الحَبّ من الأرض، والقطة نايمة في الشمس.",
    "هو كان مُدَرِّس في المَدْرَسة دي من عشرين سنة.",
    "انا عايز آكُل حاجة خفيفة قبل ما أنام.",
    "الوَرَق ده مهم جداً، حطه في الدُرْج وماتنساهوش.",
    "المسلسل ده مِتْخَيِّل وكله تأليف، مفيش حاجة منه حقيقية.",
]

EXAMPLES_EN = [
    "Good morning! I hope you had a great weekend and you're ready for a productive week.",
    "The meeting has been moved to Thursday at 3:30, so please update your calendars.",
    "Thank you for calling our support line. How can I help you today?",
    "Your order of 3 items will arrive on 15/11/2026, and the total is $125.",
    "I've been learning to cook lately, and honestly, my pasta is getting pretty good.",
    "Don't forget to drink water and take short breaks while you're working.",
    "The new update makes the app faster, smoother, and much easier to use.",
    "We're launching the second version of our project next week. Stay tuned!",
    "If you have any questions, send me an email at support@example.com.",
    "Traffic was terrible this morning, it took me over an hour to get to the office.",
    "This podcast is all about technology, startups, and the people behind them.",
    "Please read the instructions carefully before you start the exam.",
    "The weather is perfect today, let's go for a walk by the river.",
    "Our team grew from 5 people to 40 in just two years.",
    "Call me at +20 101 234 5678 when you get a chance.",
]

# one dir for every generated wav (also whitelisted for Gradio file serving)
_OUT_DIR = os.path.join(tempfile.gettempdir(), "voicetut_out")
os.makedirs(_OUT_DIR, exist_ok=True)
_OUTPUT_TTL = float(os.environ.get("VOICETUT_OUTPUT_TTL") or 3600)
_PRUNE_EVERY = 300.0
_last_prune = 0.0

_STATE: dict = {"tts": None, "device": "—"}


# --------------------------------------------------------------------------- mock engine
class MockTTS:
    """Model-free stand-in (``VOICETUT_MOCK=1``) so the web UI can be built and previewed
    without torch / OmniVoice / a GPU. Produces speech-like synthetic audio whose length
    follows the text, so waveforms, streaming and metrics all behave realistically."""

    sampling_rate = 24000

    def __init__(self, registry: Optional[SpeakerRegistry] = None):
        self.registry = registry
        self.normalizer = ArabicNormalizer()

    def list_speakers(self):
        return self.registry.all() if self.registry else []

    def _voice_pitch(self, speaker, ref_audio) -> float:
        if speaker and self.registry:
            spk = self.registry.get(speaker)
            base = 205.0 if spk.gender == "female" else 118.0
            return base + (sum(map(ord, spk.speaker_name)) % 9) * 4.0
        return 160.0 if ref_audio else 140.0

    def _babble(self, text: str, f0: float, speed: float) -> np.ndarray:
        sr = self.sampling_rate
        dur = float(np.clip(0.062 * len(text) / max(speed, 0.3), 0.8, 40.0))
        n = int(sr * dur)
        t = np.arange(n) / sr
        rng = np.random.default_rng(len(text) * 7919 + int(f0))
        # syllable envelope (~4.5 Hz) with word gaps
        syl = 0.5 * (1 + np.sin(2 * np.pi * 4.6 * t + rng.uniform(0, 6) + 1.7 * np.sin(2 * np.pi * 0.9 * t)))
        words = (np.sin(2 * np.pi * 1.3 * t + rng.uniform(0, 6)) > -0.75).astype(np.float32)
        env = (syl ** 1.6) * words
        env = np.convolve(env, np.ones(240) / 240, mode="same")
        # intonation: slow drift + vibrato
        pitch = f0 * (1 + 0.12 * np.sin(2 * np.pi * 0.35 * t) + 0.015 * np.sin(2 * np.pi * 5.5 * t))
        phase = 2 * np.pi * np.cumsum(pitch) / sr
        voiced = sum((0.6 / k) * np.sin(k * phase) for k in range(1, 7))
        breath = 0.04 * rng.standard_normal(n)
        wav = (voiced + breath) * env
        fade = int(0.03 * sr)
        wav[:fade] *= np.linspace(0, 1, fade)
        wav[-fade:] *= np.linspace(1, 0, fade)
        return (0.45 * wav / (np.abs(wav).max() + 1e-6)).astype(np.float32)

    def synthesize(self, text, *, speaker=None, ref_audio=None, ref_text=None,
                   language=None, normalize=True, params=None, on_progress=None, **_):
        return np.concatenate([piece for _sr, piece in self.stream(
            text, speaker=speaker, ref_audio=ref_audio, params=params, on_progress=on_progress)])

    def stream(self, text, *, speaker=None, ref_audio=None, ref_text=None,
               language=None, normalize=True, params=None, on_progress=None, **_):
        """Same progress events as the real engine, so the UI can be built against the preview."""
        params = params or GenerationParams()
        emit = on_progress or (lambda event: None)
        emit({"stage": "preparing"})
        f0 = self._voice_pitch(speaker, ref_audio)
        chunks = plan_chunks(text)
        emit({"stage": "planned", "chunks_total": len(chunks), "takes": 1})
        total = 0.0
        for i, (sent, pause) in enumerate(chunks, 1):
            emit({"stage": "take", "chunk": i, "chunks_total": len(chunks), "take": 1, "takes": 1})
            time.sleep(0.25 + 0.003 * len(sent))
            piece = with_pause(self._babble(sent, f0, params.speed), self.sampling_rate, pause * params.pause_scale)
            emit({"stage": "take_done", "chunk": i, "chunks_total": len(chunks), "take": 1, "takes": 1,
                  "score": None})
            emit({"stage": "chunk_done", "chunk": i, "audio_seconds": len(piece) / self.sampling_rate})
            total += len(piece) / self.sampling_rate
            if i == len(chunks):
                emit({"stage": "finishing"})
            yield self.sampling_rate, piece
        emit({"stage": "done", "audio_seconds": total})


# --------------------------------------------------------------------------- GPU work
# Module-level so ZeroGPU sees them at startup. Arguments/results are plain picklable data.
def _peak_vram_gb() -> Optional[float]:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
    except Exception:
        pass
    return None


def _reset_vram():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


SERVER_STARTED_AT = time.time()
# The generation running now (speech has a queue of one, so there is at most one), or the
# last one once it ends. Served by GET /status so the UI can show live progress.
CURRENT_JOB: Optional[dict] = None
_LAST_JOB: Optional[dict] = None


def _new_job(kind: str, text: str) -> dict:
    global CURRENT_JOB
    CURRENT_JOB = {"id": uuid.uuid4().hex[:12], "kind": kind, "started_at": round(time.time(), 3),
                   "text_chars": len(text or ""), "chunks_total": None, "chunk": None, "take": None,
                   "takes": None, "last_score": None, "audio_seconds_done": 0.0, "eta_seconds": None,
                   "stage": "preparing", "_first_take_at": None, "_takes_done": 0, "_eta_at": None}
    return CURRENT_JOB


def _end_job(job: dict, stage: str) -> None:
    global CURRENT_JOB, _LAST_JOB
    job.update(stage=stage, eta_seconds=0.0 if stage == "done" else None, finished_at=round(time.time(), 3))
    _LAST_JOB = job
    if CURRENT_JOB is job:
        CURRENT_JOB = None


def progress_desc(job: dict) -> str:
    """The Egyptian-Arabic line the UI shows under the progress bar."""
    stage = job.get("stage")
    if stage == "loading":
        return "بيحمّل الموديل"
    if stage == "checking":
        return "بيقارن بالصوت المرجعي"
    if stage in ("finishing", "done"):
        return "بيجمّع الصوت"
    if job.get("chunk") and job.get("chunks_total"):
        desc = f"جملة {job['chunk']} من {job['chunks_total']}"
        if (job.get("takes") or 1) > 1:
            desc += f" · محاولة {job['take']} من {job['takes']}"
        return desc
    return "بيجهّز النص"


def _track(job: dict, progress=None, now=None):
    """An engine `on_progress` callback that keeps `job` current (ETA included) and forwards
    each step to Gradio's progress bar as (takes done, takes in total)."""
    def on_progress(event: dict) -> None:
        t = time.time() if now is None else now()
        stage = event.get("stage")
        if stage == "planned":
            job.update(chunks_total=event["chunks_total"], takes=event["takes"], stage="generating")
        elif stage == "loading":
            job["stage"] = "loading"
        elif stage in ("take", "checking"):
            job.update(chunk=event["chunk"], take=event["take"], takes=event["takes"],
                       stage="generating" if stage == "take" else "checking")
            if job["_first_take_at"] is None:
                job["_first_take_at"] = t
        elif stage == "take_done":
            job["_takes_done"] += 1
            if event.get("score") is not None:
                job["last_score"] = event["score"]
            job["stage"] = "generating"
            total = (job["chunks_total"] or 1) * (job["takes"] or 1)
            per_take = (t - job["_first_take_at"]) / job["_takes_done"]
            job.update(eta_seconds=round(per_take * max(0, total - job["_takes_done"]), 1), _eta_at=t)
        elif stage == "chunk_done":
            job["audio_seconds_done"] = round(job["audio_seconds_done"] + event["audio_seconds"], 2)
        elif stage == "finishing":
            job.update(stage="finishing", eta_seconds=0.0, _eta_at=t)
        if progress is not None:
            total = (job["chunks_total"] or 1) * (job["takes"] or 1)
            try:
                progress((min(job["_takes_done"], total), total), desc=progress_desc(job))
            except Exception:                     # a progress bar must never stop the work
                pass
    return on_progress


def public_job(job: Optional[dict], now: Optional[float] = None) -> Optional[dict]:
    if job is None:
        return None
    now = time.time() if now is None else now
    out = {k: v for k, v in job.items() if not k.startswith("_")}
    if job.get("eta_seconds") is not None and job.get("_eta_at") is not None and job["stage"] != "done":
        out["eta_seconds"] = round(max(0.0, job["eta_seconds"] - (now - job["_eta_at"])), 1)
    out["running_for_s"] = round((job.get("finished_at") or now) - job["started_at"], 1)
    return out


def server_status(demo=None, now: Optional[float] = None) -> dict:
    """What the server is doing right now, cheap enough to poll every second."""
    queue = None
    if demo is not None:
        try:
            q = demo._queue.event_queue_per_concurrency_id.get("tts")
            queue = len(q.queue) if q is not None else 0
        except Exception:                        # Gradio internals moved: report unknown
            queue = None
    job = CURRENT_JOB
    return {"ok": True, "device": _STATE["device"], "busy": job is not None, "queue_size": queue,
            "job": public_job(job or _LAST_JOB, now), "server_started_at": round(SERVER_STARTED_AT, 3)}


def _release_vram():
    """Hand cached-but-unused blocks back after a request, so an idle server holds only the
    model weights and other apps on the same GPU get the rest."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def parse_vram_cap(value: Optional[str], total_gb: float) -> Optional[float]:
    """VOICETUT_MAX_VRAM_GB -> the fraction of the GPU this process may use, or None for no cap.
    Empty/"0"/"none"/"off" means no cap; a cap at or above the card's size is no cap either."""
    if value is None or str(value).strip().lower() in ("", "0", "none", "off", "false"):
        return None
    try:
        gb = float(str(value).strip().lower().removesuffix("gb").strip())
    except ValueError:
        raise ValueError(f"VOICETUT_MAX_VRAM_GB must be a number of gigabytes, got {value!r}")
    if gb <= 0:
        raise ValueError(f"VOICETUT_MAX_VRAM_GB must be positive, got {value!r}")
    if total_gb <= 0 or gb >= total_gb:
        return None
    return round(gb / total_gb, 4)


def apply_vram_cap() -> Optional[float]:
    """Limit this process to VOICETUT_MAX_VRAM_GB of GPU memory (PyTorch's caching allocator
    raises an out-of-memory error instead of growing past it). Returns the cap in GB."""
    raw = os.environ.get("VOICETUT_MAX_VRAM_GB")
    if not raw:
        return None
    # fewer fragmented blocks, so the capped pool is used fully (read at the first CUDA call)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        fraction = parse_vram_cap(raw, total)
        if fraction is None:
            log.info(f"VOICETUT_MAX_VRAM_GB={raw}: the GPU has {total:.1f} GB, no cap needed")
            return None
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
        log.info(f"GPU memory capped at {fraction * total:.2f} GB of {total:.1f} GB "
                 f"(VOICETUT_MAX_VRAM_GB={raw}, alloc conf "
                 f"{os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'default')})")
        return fraction * total
    except ValueError:
        raise
    except Exception as e:
        log.warning(f"Could not apply VOICETUT_MAX_VRAM_GB ({e})")
        return None


def _gpu_seconds(text: str, language: str, voice: dict, params: GenerationParams, normalize: bool,
                 floor: int = 15, cap: int = 120) -> int:
    """GPU time to reserve on ZeroGPU, sized to the request (quota is charged per reservation).
    ~0.065 s of speech per character, generated at about real time for 32 steps, plus overhead;
    cloning without a transcript also runs ASR on the reference."""
    work = 0.09 * len(text) * max(params.num_step, 8) / 32 * max(1, params.takes)
    extra = 25 if voice.get("ref_audio") and not voice.get("ref_text") else 0
    return int(min(cap, max(floor, 10 + work + extra)))


def _gpu_seconds_stream(*args) -> int:
    return _gpu_seconds(*args, floor=20, cap=180)


@gpu(duration=_gpu_seconds)
def _gpu_synthesize(text: str, language: str, voice: dict, params: GenerationParams,
                    normalize: bool, progress=None):
    _reset_vram()
    job = _new_job("synthesize", text)
    t0 = time.perf_counter()
    stage = "error"
    try:
        wav = _STATE["tts"].synthesize(text, language=language, normalize=normalize,
                                       params=params, on_progress=_track(job, progress), **voice)
        stage = "done"
        return np.asarray(wav, dtype=np.float32), time.perf_counter() - t0, _peak_vram_gb()
    finally:
        _end_job(job, stage)
        _release_vram()


@gpu(duration=_gpu_seconds_stream)
def _gpu_stream(text: str, language: str, voice: dict, params: GenerationParams,
                normalize: bool, progress=None):
    _reset_vram()
    job = _new_job("stream", text)
    stage = "error"
    try:
        for _sr, chunk in _STATE["tts"].stream(text, language=language, normalize=normalize,
                                               params=params, on_progress=_track(job, progress),
                                               **voice):
            yield np.asarray(chunk, dtype=np.float32), _peak_vram_gb()
        stage = "done"
    finally:
        _end_job(job, stage)
        _release_vram()


# --------------------------------------------------------------------------- helpers
def _gr():
    import gradio as gr
    return gr


def prune_outputs(max_age: Optional[float] = None, now: Optional[float] = None) -> int:
    """Delete generated wav files older than `max_age` seconds. Returns how many were removed."""
    max_age = _OUTPUT_TTL if max_age is None else max_age
    now = time.time() if now is None else now
    removed = 0
    try:
        entries = list(os.scandir(_OUT_DIR))
    except FileNotFoundError:
        return 0
    for entry in entries:
        if not (entry.is_file() and entry.name.startswith("voicetut-") and entry.name.endswith(".wav")):
            continue
        try:
            if now - entry.stat().st_mtime > max_age:
                os.remove(entry.path)
                removed += 1
        except OSError:                    # still open on Windows, or already gone
            pass
    return removed


def _maybe_prune() -> None:
    global _last_prune
    now = time.time()
    if now - _last_prune >= _PRUNE_EVERY:
        _last_prune = now
        n = prune_outputs(now=now)
        if n:
            log.info(f"Removed {n} old output files from {_OUT_DIR}")


def _write_wav(wav: np.ndarray, sr: int) -> str:
    import soundfile as sf
    _maybe_prune()
    path = os.path.join(_OUT_DIR, f"voicetut-{uuid.uuid4().hex[:12]}.wav")
    sf.write(path, wav, sr, subtype="PCM_16")
    return path


OOM_MESSAGE = ("ذاكرة كارت الشاشة مش كفاية للجزء ده. قلّل «مطابقة الصوت المرجعي» "
               "أو قسّم النص لأجزاء أقصر وجرّب تاني.")


def _user_error(e: Exception):
    """Turn a failure inside generation into a short Arabic message the UI can show as is
    (Gradio hides the text of any exception that isn't a gr.Error)."""
    gr = _gr()
    if isinstance(e, gr.Error):
        return e
    log.error("Generation failed", exc_info=e)
    if "OutOfMemory" in type(e).__name__ or "out of memory" in str(e).lower():
        return gr.Error(OOM_MESSAGE)
    return gr.Error(f"التوليد وقف بسبب خطأ في السيرفر ({type(e).__name__}). "
                    "جرّب تاني، ولو اتكرر ابعت وقت المحاولة ده.")


def _check_text(text: Optional[str]) -> str:
    from .normalization import fold_presentation_forms
    text = fold_presentation_forms(text or "").strip()
    if not text:
        raise _gr().Error("اكتب النص الأول")
    if len(text) > MAX_CHARS:
        raise _gr().Error(f"النص أطول من {MAX_CHARS} حرف")
    return text


def _voice(voice_mode, speaker, ref_audio, ref_text) -> dict:
    if voice_mode == "clone":
        if not ref_audio:
            raise _gr().Error("ارفع أو سجّل صوت مرجعي الأول")
        return {"ref_audio": ref_audio, "ref_text": (ref_text or "").strip() or None}
    if not speaker:
        raise _gr().Error("اختار صوت")
    reg = getattr(_STATE["tts"], "registry", None)
    try:
        reg.get(speaker)
    except (KeyError, AttributeError):
        raise _gr().Error(f"الصوت '{speaker}' مش موجود")
    return {"speaker": speaker}


def _params(num_step, guidance, speed, seed=None, pause_scale=None, takes=None) -> GenerationParams:
    return GenerationParams(
        num_step=int(np.clip(num_step or 32, 4, 64)),
        guidance_scale=float(np.clip(guidance or 2.0, 0.0, 6.0)),
        speed=float(np.clip(speed or 1.0, 0.5, 2.0)),
        seed=None if seed is None or seed == "" or float(seed) < 0 else int(seed),
        pause_scale=float(np.clip(pause_scale or 1.0, 0.3, 3.0)),
        takes=int(np.clip(takes or int(os.environ.get("VOICETUT_TAKES") or 1), 1, 4)),
    )


def _language(language) -> str:
    try:
        return resolve_language(language or "arz")
    except ValueError as e:
        raise _gr().Error(str(e))


# --------------------------------------------------------------------------- endpoints
def api_info() -> dict:
    tts = _STATE["tts"]
    speakers = []
    for s in tts.list_speakers():
        d = s.to_public()
        d["audio_url"] = f"voices/{s.speaker_id}"
        speakers.append(d)
    return {
        "name": "VoiceTut-TTS",
        "version": __version__,
        "model_version": "v1",
        "device": _STATE["device"],
        "mock": isinstance(tts, MockTTS),
        "sampling_rate": tts.sampling_rate,
        "max_chars": MAX_CHARS,
        "speakers": speakers,
        "examples": EXAMPLES,
        "examples_en": EXAMPLES_EN,
    }


def api_normalize(text: str, language: str = "arz") -> str:
    return _STATE["tts"].normalizer.normalize(text or "", language=_language(language))


def api_synthesize(text, language, voice_mode, speaker, ref_audio, ref_text,
                   num_step, guidance, speed, normalize, seed=None, pause_scale=None, takes=None,
                   progress=None):
    text = _check_text(text)
    voice = _voice(voice_mode, speaker, ref_audio, ref_text)
    t0 = time.perf_counter()
    try:
        wav, gen_secs, vram = _gpu_synthesize(text, _language(language), voice,
                                              _params(num_step, guidance, speed, seed, pause_scale, takes),
                                              bool(normalize), progress)
    except Exception as e:
        raise _user_error(e) from e
    sr = _STATE["tts"].sampling_rate
    total = time.perf_counter() - t0
    audio = len(wav) / sr
    metrics = {"total": round(total, 3), "generation": round(gen_secs, 3),
               "audio": round(audio, 3), "rtf": round(total / audio, 3) if audio else None,
               "ttfa": round(total, 3), "chunks": 1, "vram_gb": vram}
    return _write_wav(wav, sr), metrics


def api_stream(text, language, voice_mode, speaker, ref_audio, ref_text,
               num_step, guidance, speed, normalize, seed=None, pause_scale=None, takes=None,
               progress=None):
    text = _check_text(text)
    voice = _voice(voice_mode, speaker, ref_audio, ref_text)
    sr = _STATE["tts"].sampling_rate
    t0 = time.perf_counter()
    ttfa, audio, files = None, 0.0, []
    chunks = _gpu_stream(text, _language(language), voice,
                         _params(num_step, guidance, speed, seed, pause_scale, takes), bool(normalize),
                         progress)
    while True:
        try:
            chunk, vram = next(chunks)
        except StopIteration:
            break
        except Exception as e:
            raise _user_error(e) from e
        now = time.perf_counter() - t0
        ttfa = now if ttfa is None else ttfa
        audio += len(chunk) / sr
        path = _write_wav(chunk, sr)
        files.append(path)
        # `files` lists every chunk so far: Gradio streams generator outputs as diffs that the
        # JS client applies to one shared object, so a slow consumer can see a later message's
        # file in place of an earlier one. The cumulative list lets the UI never miss a chunk.
        yield path, {
            "total": round(now, 3), "audio": round(audio, 3),
            "rtf": round(now / audio, 3) if audio else None,
            "ttfa": round(ttfa, 3), "chunks": len(files), "vram_gb": vram,
            "files": list(files),
        }


def api_word_timestamps(audio_path, language):
    model = getattr(_STATE["tts"], "model", None)
    if model is None or not callable(getattr(model, "load_asr_model", None)):
        raise _gr().Error("توقيت الكلمات محتاج موديل الصوت الحقيقي.")
    if not audio_path:
        raise _gr().Error("افتح ملف صوت الأول.")

    import soundfile as sf
    info = sf.info(audio_path)
    if not 0 < info.duration <= 1800:
        raise _gr().Error("مدة التسجيل لازم تكون أقل من أو تساوي ٣٠ دقيقة.")
    wave, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    pipe = getattr(model, "_asr_pipe", None)
    if pipe is None:
        model.load_asr_model(device="cpu")
        pipe = model._asr_pipe
    result = pipe(
        {"array": wave.mean(axis=1), "sampling_rate": sample_rate},
        return_timestamps="word",
        chunk_length_s=25,
        stride_length_s=3,
        generate_kwargs={"language": "en" if _language(language) == "en" else "ar",
                         "task": "transcribe"},
    )
    words = []
    for item in result.get("chunks", []):
        start, end = item["timestamp"]
        text = item["text"].strip()
        if start is None or not text:
            continue
        start = max(0.0, float(start))
        end = min(info.duration, float(end)) if end is not None else start
        if end > start:
            words.append({"text": text, "start": start, "end": end})
    return words


def build_api():
    """Gradio Blocks exposing the endpoints (no visible UI; the React app is the UI)."""
    gr = _gr()
    with gr.Blocks(title="VoiceTut-TTS API", analytics_enabled=False) as demo:
        gr.Markdown("### VoiceTut-TTS API\nThe web UI is served at the site root.")
        with gr.Row(visible=False):
            text = gr.Textbox()
            language = gr.Textbox()
            voice_mode = gr.Textbox()
            speaker = gr.Textbox()
            ref_audio = gr.File(type="filepath")
            ref_text = gr.Textbox()
            num_step = gr.Number()
            guidance = gr.Number()
            speed = gr.Number()
            normalize = gr.Checkbox()
            seed = gr.Number()             # < 0 or empty: random take
            pause_scale = gr.Number()
            takes = gr.Number()            # takes per chunk, best one kept by the voice check
            out_file = gr.File()
            out_json = gr.JSON()
            out_text = gr.Textbox()
            btn = gr.Button()
        inputs = [text, language, voice_mode, speaker, ref_audio, ref_text,
                  num_step, guidance, speed, normalize, seed, pause_scale, takes]
        btn.click(api_info, None, out_json, api_name="info", concurrency_limit=None)
        btn.click(api_normalize, [text, language], out_text, api_name="normalize", concurrency_limit=None)
        # gr.Progress is injected by Gradio and is not one of the 13 API inputs: clients get
        # progress_data in their status events ("جملة 3 من 8 · محاولة 2 من 3").
        def synthesize_with_progress(text, language, voice_mode, speaker, ref_audio, ref_text,
                                     num_step, guidance, speed, normalize, seed=None,
                                     pause_scale=None, takes=None, progress=gr.Progress()):
            return api_synthesize(text, language, voice_mode, speaker, ref_audio, ref_text, num_step,
                                  guidance, speed, normalize, seed, pause_scale, takes, progress)

        def stream_with_progress(text, language, voice_mode, speaker, ref_audio, ref_text,
                                 num_step, guidance, speed, normalize, seed=None,
                                 pause_scale=None, takes=None, progress=gr.Progress()):
            yield from api_stream(text, language, voice_mode, speaker, ref_audio, ref_text, num_step,
                                  guidance, speed, normalize, seed, pause_scale, takes, progress)

        btn.click(synthesize_with_progress, inputs, [out_file, out_json], api_name="synthesize",
                  concurrency_id="tts", concurrency_limit=1)
        btn.click(stream_with_progress, inputs, [out_file, out_json], api_name="stream",
                  concurrency_id="tts", concurrency_limit=1)
        # runs Whisper on the CPU: its own queue, so it never holds up speech generation
        btn.click(api_word_timestamps, [ref_audio, language], out_json, api_name="word_timestamps",
                  concurrency_id="asr", concurrency_limit=1)
    return demo


# --------------------------------------------------------------------------- app
def load_tts(model: Optional[str] = None, mock: Optional[bool] = None):
    """Load the engine (or the mock) into the server state."""
    mock = (os.environ.get("VOICETUT_MOCK", "0") == "1") if mock is None else mock
    if mock:
        ref = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            os.pardir, "reference_speakers", "references.json"))
        tts = MockTTS(SpeakerRegistry(ref) if os.path.exists(ref) else None)
        device = "mock"
    else:
        from .engine import VoiceTutTTS
        ckpt = model or os.environ.get("VOICETUT_CKPT") or os.environ.get("OMNICLEO_CKPT") or DEFAULT_REPO
        log.info(f"Loading VoiceTut-TTS from {ckpt} ...")
        if not os.environ.get("SPACES_ZERO_GPU"):
            apply_vram_cap()
        # Keep the optional reference transcription model off the local TTS GPU.
        options = {} if os.environ.get("SPACES_ZERO_GPU") else {"asr_device": "cpu"}
        tts = VoiceTutTTS.from_pretrained(ckpt, **options)
        device = "ZeroGPU" if os.environ.get("SPACES_ZERO_GPU") else str(tts.model.device)
        loaded = _peak_vram_gb()
        if loaded is not None:
            log.info(f"Model loaded; GPU memory in use by this process: {loaded:.2f} GB")
    local_voices = os.path.join(os.path.dirname(__file__), "local_voices", "references.json")
    if os.path.isfile(local_voices):
        if tts.registry is None:
            tts.registry = SpeakerRegistry(local_voices)
        else:
            tts.registry.load_file(local_voices)
    lexicon = os.environ.get("VOICETUT_LEXICON")
    if lexicon:
        from .pronunciation import load_rules
        rules = load_rules(lexicon)
        tts.normalizer.add_pronunciations(rules)
        log.info(f"Loaded {len(rules)} pronunciation rules from {lexicon}")
    _STATE.update(tts=tts, device=device)
    return tts


# --------------------------------------------------------------------------- auth
class BasicAuth:
    """ASGI middleware: HTTP Basic auth on every request except the health check and
    Gradio's own startup self-check (which runs once and returns nothing sensitive).

    Browsers ask for the password once and resend it on every same-origin request, so the
    web UI, its API calls and streaming all keep working behind it."""

    def __init__(self, app, credentials: str, realm: str = "VoiceTut-TTS",
                 exempt: tuple = ("/healthz", "/gradio_api/startup-events")):
        user, sep, password = credentials.partition(":")
        if not sep or not user or not password:
            raise ValueError("VOICETUT_AUTH must look like 'user:password'")
        self.app = app
        self.expected = b"Basic " + base64.b64encode(f"{user}:{password}".encode())
        self.realm = realm
        self.exempt = exempt

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket") or scope.get("path") in self.exempt:
            return await self.app(scope, receive, send)
        given = dict(scope.get("headers") or []).get(b"authorization", b"")
        if hmac.compare_digest(given, self.expected):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"www-authenticate", f'Basic realm="{self.realm}"'.encode()),
                                (b"content-type", b"text/plain; charset=utf-8")]})
        await send({"type": "http.response.body", "body": b"Authentication required"})


def _app_kwargs() -> dict:
    credentials = os.environ.get("VOICETUT_AUTH")
    if not credentials:
        return {}
    from starlette.middleware import Middleware
    return {"middleware": [Middleware(BasicAuth, credentials=credentials)]}


def install_ui_routes(app) -> None:
    """Put the web UI routes in front of Gradio's own routes on its server app."""
    from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
    from starlette.routing import Mount, Route
    from starlette.staticfiles import StaticFiles

    index_html = os.path.join(WEBUI_DIR, "index.html")

    def index(request):
        if not os.path.isfile(index_html):
            return HTMLResponse("<h3>VoiceTut-TTS</h3><p>Web UI not built. Run <code>cd web && "
                                "npm install && npm run build</code>.</p>")
        return FileResponse(index_html, headers={"Cache-Control": "no-cache"})

    def voice_clip(request):
        reg = getattr(_STATE["tts"], "registry", None)
        try:
            spk = reg.get(request.path_params["speaker_id"]) if reg else None
        except KeyError:
            spk = None
        if spk is None or not os.path.exists(spk.audio_path):
            return Response("unknown speaker", status_code=404)
        return FileResponse(spk.audio_path, headers={"Cache-Control": "public, max-age=86400"})

    def healthz(request):
        return JSONResponse({"ok": True, "device": _STATE["device"]})

    def status(request):
        return JSONResponse(server_status(_STATE.get("demo")), headers={"Cache-Control": "no-store"})

    routes = [Route("/", index), Route("/voices/{speaker_id}", voice_clip), Route("/healthz", healthz),
              Route("/status", status)]
    ui_assets = os.path.join(WEBUI_DIR, "ui")
    if os.path.isdir(ui_assets):
        routes.append(Mount("/ui", StaticFiles(directory=ui_assets), name="voicetut-ui"))
    app.router.routes[0:0] = routes            # first match wins -> these override Gradio's "/"


def launch(host: str = "0.0.0.0", port: Optional[int] = None, model: Optional[str] = None,
           mock: Optional[bool] = None, block: bool = True):
    """Serve the UI + API with ``demo.launch()``.

    Launching through Gradio (rather than mounting it in another server) is required on
    ZeroGPU Spaces: the `spaces` package runs its GPU startup hook inside ``Blocks.launch``.
    """
    if _STATE["tts"] is None:
        load_tts(model, mock)
    demo = build_api()
    _STATE["demo"] = demo
    kwargs = dict(prevent_thread_lock=True, allowed_paths=[_OUT_DIR], ssr_mode=False,
                  share=False, inbrowser=False, quiet=True, show_error=True,
                  app_kwargs=_app_kwargs())
    prune_outputs()
    if not os.environ.get("SPACE_ID"):           # on Spaces, host/port come from the environment
        kwargs.update(server_name=host,
                      server_port=port or int(os.environ.get("VOICETUT_PORT") or os.environ.get("OMNICLEO_PORT") or 7860))
    app, local_url, _ = demo.launch(**kwargs)
    install_ui_routes(app)
    if os.environ.get("VOICETUT_AUTH"):
        log.info("HTTP Basic auth is on (VOICETUT_AUTH)")
    elif not os.environ.get("SPACE_ID") and host not in ("127.0.0.1", "localhost"):
        log.warning(f"Serving on {host} without a password; set VOICETUT_AUTH=user:password "
                    "before exposing it to a network.")
    print(f"VoiceTut-TTS UI  ->  {local_url}")
    if block:
        demo.block_thread()
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    launch()
