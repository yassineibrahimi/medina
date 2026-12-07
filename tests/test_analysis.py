from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from hypothesis import given
from hypothesis import strategies as st

from medina.analysis import Analyzer, normalize


def test_english_stemming_and_stopwords() -> None:
    assert Analyzer("en").analyze("The runners are running quickly") == ["runner", "run", "quick"]


def test_options_can_be_disabled() -> None:
    assert Analyzer("en", remove_stopwords=False, stem=False).analyze("The Running") == [
        "the",
        "running",
    ]


def test_unsupported_language_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported language"):
        Analyzer("xx")


def test_accents_fold_before_stemming() -> None:
    fr = Analyzer("fr")
    assert fr.analyze("Université") == fr.analyze("universite")
    assert fr.analyze("École") == fr.analyze("ecole")


def test_french_elision_and_stopwords() -> None:
    fr = Analyzer("fr")
    assert fr.analyze("l'école") == fr.analyze("école")
    assert fr.analyze("le chat et la souris") == fr.analyze("chat souris")


def test_arabic_diacritics_and_letter_variants_are_unified() -> None:
    ar = Analyzer("ar")
    assert ar.analyze("كَتَبَ") == ar.analyze("كتب")  # tashkeel removed
    assert normalize("أحمد") == normalize("احمد") == normalize("إحمد")  # hamza forms
    assert normalize("مدرسة") == normalize("مدرسه")  # teh marbuta
    assert normalize("مستشفى") == normalize("مستشفي")  # alef maksura
    assert normalize("كـــتـــب") == "كتب"  # tatweel


def test_arabic_definite_article_is_stemmed() -> None:
    assert Analyzer("en").analyze("المدينة") == Analyzer("en").analyze("مدينة")


def test_cjk_runs_become_bigrams() -> None:
    analyzer = Analyzer()
    assert analyzer.analyze("北京大学") == ["北京", "京大", "大学"]
    assert analyzer.analyze("猫") == ["猫"]
    assert analyzer.analyze("GPT4模型") == ["gpt4", "模型"]


def test_cjk_bigrams_can_be_disabled() -> None:
    assert Analyzer(cjk_bigrams=False).analyze("北京大学") == ["北京大学"]


def test_normalization_keeps_meaningful_marks() -> None:
    assert normalize("が") != normalize("か")  # Japanese voicing mark
    assert normalize("한국어") == "한국어"  # Hangul survives NFD/NFC
    assert normalize("ＡＢＣ") == "abc"  # full-width
    assert normalize("ﬁnance") == "finance"  # ligature


def test_token_offsets_point_into_the_text() -> None:
    text = "Fès el-Bali — الرباط, 温州大学!"
    tokens = Analyzer("fr").tokens(text)
    assert [text[t.start : t.end] for t in tokens] == [
        "Fès",
        "el",
        "Bali",
        "الرباط",
        "温州",
        "州大",
        "大学",
    ]


@given(st.text(max_size=200))
def test_analysis_never_fails_and_offsets_are_valid(text: str) -> None:
    analyzer = Analyzer()
    tokens = analyzer.tokens(text)
    assert [t.term for t in tokens] == analyzer.analyze(text)
    for token in tokens:
        assert token.term
        assert 0 <= token.start < token.end <= len(text)


def test_highlight_spans_are_merged_and_sorted() -> None:
    analyzer = Analyzer()
    text = "Search engines rank documents; ranking documents is hard."
    spans = analyzer.highlight_spans(text, "rank document")
    assert [text[s:e] for s, e in spans] == ["rank", "documents", "ranking", "documents"]
    assert analyzer.highlight_spans(text, "the") == []
    chinese = "北京大学"
    assert [chinese[s:e] for s, e in Analyzer().highlight_spans(chinese, "大学")] == ["大学"]


def test_config_round_trip() -> None:
    analyzer = Analyzer("fr", stem=False, cjk_bigrams=False)
    clone = Analyzer.from_config(analyzer.config())
    assert clone.config() == analyzer.config()
    assert "fr" in repr(clone)


def test_concurrent_analysis_matches_sequential() -> None:
    words = [f"connection{i} running{i} universities{i}" for i in range(400)]
    sequential = [Analyzer().analyze(w) for w in words]
    shared = Analyzer()
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(shared.analyze, words)) == sequential
