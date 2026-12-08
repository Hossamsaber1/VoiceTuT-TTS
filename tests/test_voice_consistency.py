import json

import numpy as np
import pytest

from voicetut_tts.engine import GenerationParams, VoiceTutTTS, match_levels
from voicetut_tts.speakers import SpeakerRegistry

LONG = ("A sentence explaining the next step in detail. " * 8) + "\nAnother paragraph for the lesson."


class Backbone:
    sampling_rate = 24000

    def __init__(self, levels=None):
        self.calls, self.references, self.prompt = [], [], object()
        self.levels = list(levels or [])

    def create_voice_clone_prompt(self, **kwargs):
        self.references.append(kwargs)
        return self.prompt

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        level = self.levels.pop(0) if self.levels else 0.2
        return [np.pad(np.full(4000, level, dtype=np.float32), 2400)]


@pytest.fixture
def saved_voice(tmp_path):
    (tmp_path / "me.wav").write_bytes(b"")
    (tmp_path / "references.json").write_text(json.dumps([{
        "speaker_id": "local_me", "speaker_name": "Me", "audio_path": "me.wav",
        "reference_text": "my transcript", "gender": "male"}]), encoding="utf-8")
    return SpeakerRegistry(str(tmp_path / "references.json"))


@pytest.mark.parametrize("streaming", [False, True])
def test_saved_voice_is_cloned_once_for_all_chunks(saved_voice, streaming):
    model = Backbone()
    tts = VoiceTutTTS(model, registry=saved_voice)
    run = tts.stream if streaming else tts.synthesize
    out = run(LONG, speaker="Me", normalize=False)
    if streaming:
        list(out)
    assert len(model.calls) > 1
    assert len(model.references) == 1
    assert model.references[0]["ref_text"] == "my transcript"
    assert all(c["voice_clone_prompt"] is model.prompt for c in model.calls)


def test_vc_kwargs_never_reach_the_model():
    model = Backbone()
    VoiceTutTTS(model).synthesize("short text here please", normalize=False,
                                  seed=7, pause_scale=1.5, level_match=False)
    for key in ("seed", "pause_scale", "level_match"):
        assert key not in model.calls[0]


def test_pause_scale_stretches_silence_between_chunks():
    text = "First paragraph of the lesson goes here.\n\nSecond paragraph of the lesson goes here."
    normal = VoiceTutTTS(Backbone()).synthesize(text, normalize=False)
    calm = VoiceTutTTS(Backbone()).synthesize(text, normalize=False, pause_scale=2.0)
    paragraph = int(0.75 * 24000)
    assert len(calm) - len(normal) == paragraph


def test_levels_are_evened_out_across_chunks():
    text = "First paragraph of the lesson goes here.\n\nSecond paragraph of the lesson goes here."
    wav = VoiceTutTTS(Backbone(levels=[0.15, 0.3])).synthesize(text, normalize=False)
    peaks = [p for p in np.unique(np.round(np.abs(wav), 4)) if p > 0]
    assert len(peaks) == 1


def test_match_levels_limits_gain_and_peaks():
    quiet = np.full(100, 0.02, dtype=np.float32)
    loud = np.full(100, 0.9, dtype=np.float32)
    (q, l), target = match_levels([quiet, loud], target=0.9)
    assert np.allclose(q, 0.04)                 # at most 2x louder
    assert np.abs(l).max() <= 0.99
    silent, _ = match_levels([np.zeros(10, dtype=np.float32)])
    assert not silent[0].any()


def test_seed_is_applied_before_each_chunk(monkeypatch):
    seeds = []
    monkeypatch.setattr(VoiceTutTTS, "_seed", staticmethod(seeds.append))
    VoiceTutTTS(Backbone()).synthesize(LONG, normalize=False, params=GenerationParams(seed=42))
    assert seeds and set(seeds) == {42}


def test_takes_keep_the_closest_voice(monkeypatch, saved_voice):
    from voicetut_tts import voicecheck
    model = Backbone(levels=[0.1, 0.3, 0.2])
    monkeypatch.setattr(voicecheck, "reference_embedding", lambda path: np.ones(1))
    monkeypatch.setattr(voicecheck, "score", lambda wav, sr, ref: -abs(float(np.abs(wav).max()) - 0.3))
    seeds = []
    monkeypatch.setattr(VoiceTutTTS, "_seed", staticmethod(seeds.append))
    tts = VoiceTutTTS(model, registry=saved_voice)
    wav = tts.synthesize("one short line for the check", speaker="Me", normalize=False,
                         params=GenerationParams(takes=3, seed=10, level_match=False))
    assert len(model.calls) == 3
    assert seeds == [10, 11, 12]
    assert np.isclose(np.abs(wav).max(), 0.3)


def test_takes_fall_back_to_one_without_the_checker(monkeypatch, saved_voice):
    from voicetut_tts import voicecheck
    monkeypatch.setattr(voicecheck, "reference_embedding", lambda path: None)
    model = Backbone()
    VoiceTutTTS(model, registry=saved_voice).synthesize("one short line for the check", speaker="Me",
                                                        normalize=False, takes=3)
    assert len(model.calls) == 1


def test_cloned_voice_packs_short_lines_into_long_chunks(saved_voice):
    model = Backbone()
    lines = "\n\n".join(["بص معايا على المثال اللي قدامك"] * 6)
    VoiceTutTTS(model, registry=saved_voice).synthesize(lines, speaker="Me", normalize=False)
    assert len(model.calls) == 1
    assert model.calls[0]["text"].count(".") >= 5


def test_reference_is_encoded_without_autograd(saved_voice):
    """Encoding the reference with gradients on kept ~2.5 GB of codec activations alive and
    pushed a whole episode past a 4 GB VRAM cap."""
    torch = pytest.importorskip("torch")
    model = Backbone()
    seen = []
    original = model.create_voice_clone_prompt
    model.create_voice_clone_prompt = lambda **kw: (seen.append(torch.is_grad_enabled()), original(**kw))[1]
    VoiceTutTTS(model, registry=saved_voice).synthesize(LONG, speaker="local_me")
    assert seen == [False]
    assert torch.is_grad_enabled()


@pytest.mark.parametrize("streaming", [False, True])
def test_progress_events_follow_the_work(monkeypatch, saved_voice, streaming):
    from voicetut_tts import voicecheck
    monkeypatch.setattr(voicecheck, "reference_embedding", lambda path: np.ones(1))
    monkeypatch.setattr(voicecheck, "_embedder", object())          # already loaded
    monkeypatch.setattr(voicecheck, "score", lambda wav, sr, ref: 0.5)
    events = []
    tts = VoiceTutTTS(Backbone(), registry=saved_voice)
    run = tts.stream if streaming else tts.synthesize
    out = run(LONG, speaker="Me", normalize=False, on_progress=events.append,
              params=GenerationParams(takes=2, seed=1))
    if streaming:
        list(out)
    stages = [e["stage"] for e in events]
    planned = events[stages.index("planned")]
    n = planned["chunks_total"]
    assert stages[0] == "preparing" and planned["takes"] == 2 and n > 1
    takes = [(e["chunk"], e["take"]) for e in events if e["stage"] == "take"]
    assert takes == [(c, t) for c in range(1, n + 1) for t in (1, 2)]
    assert stages.count("checking") == 2 * n and stages.count("chunk_done") == n
    assert all(e["score"] == 0.5 for e in events if e["stage"] == "take_done")
    assert stages[-2:] == ["finishing", "done"] or stages[-1] == "done"
    assert stages.index("finishing") > max(i for i, s in enumerate(stages) if s == "take_done")
    assert events[-1]["audio_seconds"] > 0


def test_no_progress_callback_changes_nothing(saved_voice):
    model = Backbone()
    wav = VoiceTutTTS(model, registry=saved_voice).synthesize(LONG, speaker="Me", normalize=False)
    assert wav.size > 0 and len(model.calls) > 1
