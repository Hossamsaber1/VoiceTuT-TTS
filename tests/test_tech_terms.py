import pytest

from voicetut_tts import ArabicNormalizer, NormalizerConfig

N = ArabicNormalizer()


@pytest.mark.parametrize("text, spoken", [
    ("نزلنا v1.2.3", "نزلنا version one point two point three"),
    ("version v1.2.3", "version one point two point three"),
    ("نسخة 1.27.4", "نسخة one point twenty-seven point four"),
    ("ال API v2", "ال API version two"),
    ("افتح localhost:8080", "افتح localhost port eight zero eight zero"),
    ("بورت 5432", "بورت five four three two"),
    ("port 443", "port four four three"),
    ("السيرفر 10.0.0.12", "السيرفر ten dot zero dot zero dot twelve"),
    ("الملف /etc/nginx/nginx.conf", "الملف slash etc slash nginx slash nginx dot conf"),
    ("شغل ./deploy.sh", "شغل dot slash deploy dot sh"),
])
def test_engineers_reading(text, spoken):
    assert N(text) == spoken


@pytest.mark.parametrize("text", ["نشغل k8s cluster", "kubectl get pods", "نسطب nginx"])
def test_english_words_go_to_the_model_as_written(text):
    assert N(text) == text


@pytest.mark.parametrize("text", [
    "ميعادنا 3:30 يوم 14/3/2024",
    "السعر 2.5 جنيه",
    "عندي 250 جنيه",
])
def test_everyday_text_is_unchanged_by_tech_rules(text):
    off = ArabicNormalizer(NormalizerConfig(expand_tech=False))
    assert N(text) == off(text)
