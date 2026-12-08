import numpy as np

from voicetut_tts import voiceprep

SR = 24000


def speechlike(seconds, level=0.1, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    env = (np.sin(2 * np.pi * 3 * t) > -0.3).astype(np.float32)
    return (level * env * np.sin(2 * np.pi * 180 * t) + 0.0005 * rng.standard_normal(t.size)).astype(np.float32)


def with_silence(x, lead, inner, trail):
    z = lambda s: np.zeros(int(s * SR), dtype=np.float32)
    half = len(x) // 2
    return np.concatenate([z(lead), x[:half], z(inner), x[half:], z(trail)])


def test_clean_clip_passes():
    r = voiceprep.analyze(speechlike(8), SR)
    assert r.ok and r.clipped_percent == 0
    assert r.snr_db > 35


def test_flags_clipping_short_and_long():
    loud = np.clip(speechlike(8, level=2.0), -1, 1)
    assert any("Clipping" in a for a in voiceprep.analyze(loud, SR).advice)
    assert any("Too little" in a for a in voiceprep.analyze(speechlike(2), SR).advice)
    assert any("Longer than 20" in a for a in voiceprep.analyze(speechlike(25), SR).advice)


def test_prepare_trims_caps_pauses_and_sets_level():
    raw = with_silence(speechlike(8, level=0.02), lead=1.5, inner=2.0, trail=1.5)
    out, sr = voiceprep.prepare(raw, SR)
    assert sr == SR
    r = voiceprep.analyze(out, sr)
    assert r.lead_silence < 0.3 and r.trail_silence < 0.3
    assert r.longest_pause < 0.7
    assert abs(r.speech_rms_dbfs - voiceprep.TARGET_RMS_DBFS) < 2
    assert r.peak_dbfs <= -0.9


def test_prepare_resamples_to_24k_mono():
    stereo = np.stack([speechlike(6)] * 2, axis=1)
    out, sr = voiceprep.prepare(stereo, 48000)
    assert sr == 24000 and out.ndim == 1
