import numpy as np
import pytest
from voicetut_tts.engine import VoiceTutTTS, _prepare_join


class FakeBackbone:
    sampling_rate = 24000

    def __init__(self):
        self.calls = []
        self.references = []
        self.prompt = object()

    def create_voice_clone_prompt(self, **kwargs):
        self.references.append(kwargs)
        return self.prompt

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return [np.pad(np.full(4000, 0.2, dtype=np.float32), 2400)]


@pytest.mark.parametrize('streaming', [False, True])
def test_reuses_reference_across_chunks(streaming):
    model = FakeBackbone()
    tts = VoiceTutTTS(model)
    text = ('A sentence explaining the next step in detail. ' * 8) + '\nAnother paragraph for the lesson.'
    args = dict(ref_audio=__file__, ref_text='exact transcript', normalize=False)
    if streaming:
        list(tts.stream(text, **args))
    else:
        tts.synthesize(text, **args)
    assert len(model.calls) > 1
    assert model.references == [dict(ref_audio=__file__, ref_text='exact transcript')]
    assert all(call['voice_clone_prompt'] is model.prompt for call in model.calls)


def test_join_trims_only_internal_boundaries():
    audio = np.pad(np.ones(1000, dtype=np.float32), 2400)
    joined = _prepare_join(audio, 24000, previous=True, following=True)
    assert len(joined) < len(audio)
    assert joined[0] == joined[-1] == 0
    assert np.max(joined) == 1
