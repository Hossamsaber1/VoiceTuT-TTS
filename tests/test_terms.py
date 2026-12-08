import pytest

from voicetut_tts import ArabicNormalizer, NormalizerConfig
from voicetut_tts.pronunciation import Pronunciations, load_rules
from voicetut_tts.terms import BUILTIN_LEXICON, TermReader, check_terms, spell, transliterate

SPEAK = ArabicNormalizer(NormalizerConfig(speak_terms=True))


def test_builtin_lexicon_loads_and_is_large():
    rules = load_rules(BUILTIN_LEXICON)
    assert len(rules) >= 400
    assert rules["kubernetes"] == "كوبرنيتيس" and rules["json"] == "جيسون"


@pytest.mark.parametrize("text, spoken", [
    ("بعمل push", "بعمل بوش"),
    ("بعمل build لل code", "بعمل بيلد للكود"),
    ("بعمل build للimage", "بعمل بيلد للإيميدج"),
    ("هنشرح ال architecture", "هنشرح الأركيتكتشر"),
    ("الـ Pipeline بـ ArgoCD", "البايب لاين بآرجو سي دي"),
    ("بيتحول لـ Tokens", "بيتحول لتوكنز"),
    ("دا digram بيوضح", "دا دياجرام بيوضح"),           # common typo
    ("نستخدم apt", "نستخدم آبت"),
])
def test_course_sentences_in_egyptian_style(text, spoken):
    assert SPEAK(text) == spoken


def test_lexicon_is_case_insensitive_and_whole_word():
    assert SPEAK("DOCKER و Docker و docker") == "دوكر و دوكر و دوكر"
    assert "دوكر" not in SPEAK("Dockers2go")


def test_plurals_follow_the_singular():
    assert SPEAK("الـ Pods و Clusters و Policies") == "البودز و كلاسترز و بوليسيز"


def test_unknown_acronyms_are_spelled_with_arabic_letter_names():
    assert spell("IAM") == "آي إيه إم"
    assert SPEAK("نستخدم XYZ") == "نستخدم إكس واي زد"


@pytest.mark.parametrize("token, spoken", [
    ("EC2", "إي سي تو"), ("S3", "إس ثري"), ("K8s", "كوبرنيتيس"), ("IPv4", "آي بي في فور"),
    ("HTTP/2", "إتش تي تي بي تو"), ("L7", "إل سيفن"), ("GPT-4", "جي بي تي فور"),
])
def test_mixed_letter_digit_tokens(token, spoken):
    assert SPEAK(f"عندنا {token} هنا") == f"عندنا {spoken} هنا"


def test_versions_and_ports_read_in_english_digits():
    assert SPEAK("نزلنا v1.2.3") == "نزلنا فيرجن وان بوينت تو بوينت ثري"
    assert SPEAK("على Port 443") == "على بورت فور فور ثري"


def test_numbers_before_a_term_are_read_in_arabic():
    assert SPEAK("عندي 3 Pods") == "عندي تلاتة بودز"


def test_user_rules_override_the_builtin_lexicon(tmp_path):
    mine = tmp_path / "mine.txt"
    mine.write_text("jenkins => جينكنز\n", encoding="utf-8")
    norm = ArabicNormalizer(NormalizerConfig(speak_terms=True, lexicon_path=str(mine)))
    assert norm("نشغل Jenkins") == "نشغل جينكنز"
    assert SPEAK("نشغل Jenkins") == "نشغل جينكينز"


def test_user_rules_are_case_insensitive_but_exact_case_wins():
    p = Pronunciations({"Go": "جو لانج", "go": "جو"})
    assert p.apply("GO و Go و go") == "جو و جو لانج و جو"


def test_unknown_words_policy():
    latin = TermReader(unknown="latin")
    arabic = TermReader(unknown="arabic")
    assert latin.read("نستخدم Zorblax") == "نستخدم Zorblax"
    assert arabic.read("نستخدم Zorblax") == "نستخدم " + transliterate("Zorblax")
    with pytest.raises(ValueError):
        TermReader(unknown="klingon")


def test_article_stays_separate_before_a_latin_unknown_word():
    assert TermReader(unknown="latin").read("الـ Zorblax") == "ال Zorblax"


def test_known_names_still_use_the_name_table():
    assert "أحمد" in SPEAK("مع Ahmed")


def test_english_language_text_is_left_in_english():
    assert SPEAK("deploy the app with Docker", language="en") == "deploy the app with Docker"


def test_default_normalizer_keeps_english_as_before():
    assert ArabicNormalizer()("عندي meeting بكرة") == "عندي meeting بكرة"


def test_check_terms_lists_each_term_once_with_its_source():
    rows = check_terms("نعمل build و build تاني على EC2 و Zorblax")
    assert [r[0] for r in rows] == ["build", "EC2", "Zorblax"]
    assert rows[0][2] == "lexicon" and rows[1][2] == "lexicon" and rows[2][2] in ("unknown", "transliterated")


def test_transliteration_basics():
    assert transliterate("Grafana") == "جرافانا"
    assert transliterate("Face") == "فيس"


def test_terms_kept_in_latin_stay_latin_in_the_plural():
    assert SPEAK("نستخدم Helm Charts و Lambda") == "نستخدم Helm Charts و Lambda"
    assert SPEAK("كل الـ Charts") == "كل ال Charts"


@pytest.mark.parametrize("text, spoken", [
    # a conjunction or preposition glued to an English term used to hide the term from the
    # reader, so "وnpm" reached the model in Latin letters (Jenkins EP01: وnpm، وdocker، وkubectl)
    ("بينادي على maven، وnpm، وdocker.", "بينادي على مايفن، وإن بي إم، ودوكر."),
    ("فdocker بيشتغل", "فدوكر بيشتغل"),
    ("وبpython كمان", "وببايثون كمان"),
    ("بالـ shell وpython وlinux", "بالشيل وبايثون ولينكس"),
    ("وال code وبال docker وللـ image", "والكود وبالدوكر وللإيميدج"),
    ("jenkins و docker", "جينكينز و دوكر"),
])
def test_glued_conjunction_before_a_term(text, spoken):
    assert SPEAK(text) == spoken


def test_glued_conjunction_before_an_unknown_term_stays_a_separate_word():
    assert TermReader(unknown="latin").read("وZorblax") == "و Zorblax"


def test_arabic_words_that_start_with_waw_are_untouched():
    assert SPEAK("وعندنا code ووقت") == "وعندنا كود ووقت"


@pytest.mark.parametrize("text, spoken", [
    ("الـ controller والـ executor", "الكونترولر والإجزيكيوتور"),
    ("الـ workspace بتاع الـ runner", "الورك سبيس بتاع الرانر"),
    ("الـ credentials والـ checklist", "الكريدينشيالز والتشيك ليست"),
    ("pipeline as code", "بايب لاين آز كود"),
])
def test_ci_server_terms(text, spoken):
    assert SPEAK(text) == spoken
