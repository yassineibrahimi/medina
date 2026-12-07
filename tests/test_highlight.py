from __future__ import annotations

from medina.analysis import Analyzer
from medina.highlight import snippet_html


def test_marks_matches_and_escapes_html() -> None:
    text = "Use <b>BM25</b> & HNSW together"
    spans = Analyzer().highlight_spans(text, "hnsw")
    expected = "Use &lt;b&gt;BM25&lt;/b&gt; &amp; <mark>HNSW</mark> together"
    assert snippet_html(text, spans) == expected


def test_window_is_centred_on_the_first_match() -> None:
    head = " ".join(f"word{i}" for i in range(200))
    tail = " ".join(f"tail{i}" for i in range(200))
    text = f"{head} needle {tail}"
    start = text.index("needle")
    snippet = snippet_html(text, [(start, start + 6)], width=120)
    assert "<mark>needle</mark>" in snippet
    assert snippet.startswith("… ") and snippet.endswith(" …")
    assert len(snippet) < 160


def test_no_matches_and_empty_text() -> None:
    assert snippet_html("", []) == ""
    long_text = "lorem ipsum " * 100
    snippet = snippet_html(long_text, [], width=50)
    assert snippet.endswith(" …") and not snippet.startswith("…")


def test_window_follows_the_first_match_only() -> None:
    text = "alpha " * 60 + "omega"
    start = text.index("omega")
    at_end = snippet_html(text, [(start, start + 5)], width=60)
    assert at_end.startswith("… ") and at_end.endswith("<mark>omega</mark>")
    at_start = snippet_html(text, [(0, 5), (start, start + 5)], width=60)
    assert at_start.startswith("<mark>alpha</mark>") and at_start.count("<mark>") == 1
