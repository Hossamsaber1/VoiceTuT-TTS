import pytest

from voicetut_tts.server import apply_vram_cap, parse_vram_cap
from voicetut_tts.voicecheck import voicecheck_device


@pytest.mark.parametrize("value", [None, "", "0", "none", "OFF"])
def test_no_cap_when_unset_or_off(value):
    assert parse_vram_cap(value, 8.0) is None


@pytest.mark.parametrize("value, fraction", [("4", 0.5), ("4GB", 0.5), (" 2 ", 0.25), ("3.5", 0.4375)])
def test_cap_is_a_fraction_of_the_card(value, fraction):
    assert parse_vram_cap(value, 8.0) == fraction


def test_cap_at_or_above_the_card_size_is_no_cap():
    assert parse_vram_cap("8", 8.0) is None and parse_vram_cap("12", 8.0) is None


@pytest.mark.parametrize("value", ["four", "-1"])
def test_bad_values_are_refused(value):
    with pytest.raises(ValueError):
        parse_vram_cap(value, 8.0)


def test_apply_without_the_env_does_nothing(monkeypatch):
    monkeypatch.delenv("VOICETUT_MAX_VRAM_GB", raising=False)
    assert apply_vram_cap() is None


@pytest.mark.parametrize("setting, cuda, device", [
    ("auto", True, "cuda"), ("auto", False, "cpu"), ("cpu", True, "cpu"),
    ("cuda", True, "cuda"), ("CUDA", False, "cpu"), ("", True, "cuda")])
def test_voicecheck_device_setting(setting, cuda, device):
    assert voicecheck_device(cuda, setting) == device


def test_voicecheck_device_rejects_typos():
    with pytest.raises(ValueError):
        voicecheck_device(True, "gpu0")
