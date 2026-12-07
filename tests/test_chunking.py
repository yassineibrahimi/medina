from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from medina.chunking import chunk_text, split_sentences


def test_split_sentences_across_scripts() -> None:
    assert split_sentences("One. Two! Three? Four") == ["One.", "Two!", "Three?", "Four"]
    assert split_sentences("ما هذا؟ هذا كتاب.") == ["ما هذا؟", "هذا كتاب."]
    assert split_sentences("温州很美。杭州也很美！") == ["温州很美。", "杭州也很美！"]
    assert split_sentences("Title line\nBody sentence. More.") == [
        "Title line",
        "Body sentence.",
        "More.",
    ]
    assert split_sentences("  ") == []


def test_chunks_overlap_by_one_sentence() -> None:
    text = "Alpha one. Beta two. Gamma three. Delta four."
    assert chunk_text(text, max_chars=22, overlap_sentences=1) == [
        "Alpha one. Beta two.",
        "Beta two. Gamma three.",
        "Delta four.",  # the overlap is dropped when it would not fit
    ]


def test_without_overlap_text_is_preserved() -> None:
    text = "First sentence here. Second sentence here. Third one."
    chunks = chunk_text(text, max_chars=45, overlap_sentences=0)
    assert " ".join(chunks) == text


def test_long_sentences_are_split() -> None:
    long_sentence = "word " * 50
    assert all(len(c) <= 30 for c in chunk_text(long_sentence, max_chars=30))
    chinese = "温" * 95
    assert [len(c) for c in chunk_text(chinese, max_chars=40)] == [40, 40, 15]


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        chunk_text("x", max_chars=0)
    with pytest.raises(ValueError):
        chunk_text("x", overlap_sentences=-1)


@given(
    st.lists(st.text(alphabet="abcdefgh .!?\n", min_size=1, max_size=60), max_size=30),
    st.integers(10, 120),
    st.integers(0, 3),
)
def test_chunks_never_exceed_the_limit(parts: list[str], max_chars: int, overlap: int) -> None:
    for chunk in chunk_text(" ".join(parts), max_chars=max_chars, overlap_sentences=overlap):
        assert 0 < len(chunk) <= max_chars
