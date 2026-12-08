import pytest

from voicetut_tts import ArabicNormalizer, NormalizerConfig
from voicetut_tts.pronunciation import PronunciationError, Pronunciations, parse_rules


def test_parse_rules_skips_comments_and_blank_lines():
    rules = parse_rules("# course terms\n\nKubernetes => كوبرنيتيس\n  مسببتش =>  ما سبّبِتش \n")
    assert rules == {"Kubernetes": "كوبرنيتيس", "مسببتش": "ما سبّبِتش"}


@pytest.mark.parametrize("bad", ["no arrow here", "=> reading only", "term =>"])
def test_parse_rules_rejects_malformed_lines(bad):
    with pytest.raises(PronunciationError, match="line 1"):
        parse_rules(bad)


def test_whole_words_only_and_longest_first():
    p = Pronunciations({"Test": "تست", "Tests": "تستس", "ونشغل الـ Tests": "ونعمل Testing"})
    assert p.apply("ونشغل الـ Tests دلوقتي") == "ونعمل Testing دلوقتي"
    assert p.apply("Tests و Test") == "تستس و تست"
    assert p.apply("Testing") == "Testing"


def test_arabic_term_does_not_match_inside_a_longer_word():
    p = Pronunciations({"كود": "كوود"})
    assert p.apply("الكود ده كود") == "الكود ده كوود"


def test_empty_rules_leave_text_alone():
    assert Pronunciations().apply("ازيك") == "ازيك"


def test_normalizer_applies_rules_before_other_steps(tmp_path):
    lexicon = tmp_path / "terms.txt"
    lexicon.write_text("Jenkins => جينكنز\n", encoding="utf-8")
    norm = ArabicNormalizer(NormalizerConfig(lexicon_path=str(lexicon)))
    assert norm("نشغل Jenkins") == "نشغل جينكنز"
    norm.add_pronunciations({"Pipeline": "بايبلاين"})
    assert norm("ال Pipeline") == "ال بايبلاين"
