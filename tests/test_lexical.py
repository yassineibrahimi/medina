from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from medina.analysis import Analyzer
from medina.lexical import BM25Params, LexicalIndex, bm25_idf

WORDS = ["alpha", "beta", "gamma", "delta", "omega", "sigma"]
PLAIN = Analyzer(stem=False, remove_stopwords=False)


def reference_bm25(docs: list[list[str]], query: list[str], k1: float, b: float) -> list[float]:
    """Textbook BM25 written as plainly as possible, for comparison."""
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / n
    df = Counter(t for d in docs for t in set(d))
    scores = []
    for doc in docs:
        tf = Counter(doc)
        score = 0.0
        for term in query:
            if tf[term]:
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                score += (
                    idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(doc) / avgdl))
                )
        scores.append(score)
    return scores


docs_strategy = st.lists(
    st.lists(st.sampled_from(WORDS), min_size=1, max_size=12), min_size=1, max_size=25
)


@settings(max_examples=60, deadline=None)
@given(
    docs=docs_strategy,
    query=st.lists(st.sampled_from(WORDS), min_size=1, max_size=4),
    k1=st.floats(0.0, 3.0),
    b=st.floats(0.0, 1.0),
)
def test_scores_match_reference_implementation(docs, query, k1, b) -> None:
    index = LexicalIndex(PLAIN, BM25Params(k1, b))
    for doc in docs:
        index.add(" ".join(doc))
    expected = reference_bm25(docs, query, k1, b)
    got = index.score_all(" ".join(query))
    assert got.tolist() == pytest.approx(expected, rel=1e-4, abs=1e-5)


@settings(max_examples=40, deadline=None)
@given(docs=docs_strategy, query=st.lists(st.sampled_from(WORDS), min_size=1, max_size=3))
def test_search_returns_the_best_documents_in_order(docs, query) -> None:
    index = LexicalIndex(PLAIN)
    for doc in docs:
        index.add(" ".join(doc))
    _, scores = index.search(" ".join(query), k=5)
    expected = reference_bm25(docs, query, 1.2, 0.75)
    assert np.all(np.diff(scores) <= 1e-6)
    positive = sorted((s for s in expected if s > 0), reverse=True)[:5]
    assert scores.tolist() == pytest.approx(positive, rel=1e-4)


def test_deletes_keep_statistics_exact() -> None:
    texts = ["alpha beta", "alpha alpha gamma", "beta delta delta"]
    with_delete = LexicalIndex(PLAIN)
    for text in texts:
        with_delete.add(text)
    assert with_delete.delete(1)
    assert not with_delete.delete(1)
    assert not with_delete.delete(99)
    fresh = LexicalIndex(PLAIN)
    fresh.add(texts[0])
    fresh.add(texts[2])
    scores = with_delete.score_all("alpha beta delta")
    assert [scores[0], scores[2]] == pytest.approx(fresh.score_all("alpha beta delta").tolist())
    assert 1 not in with_delete.search("alpha", k=10)[0].tolist()
    assert len(with_delete) == 2 and with_delete.size == 3


def test_allowed_mask_restricts_results() -> None:
    index = LexicalIndex(PLAIN)
    for text in ["alpha", "alpha beta", "alpha gamma"]:
        index.add(text)
    allowed = np.array([False, True, False])
    assert index.search("alpha", k=10, allowed=allowed)[0].tolist() == [1]


def test_explain_adds_up_to_the_score() -> None:
    index = LexicalIndex(Analyzer())
    index.add("Graph indexes make vector search fast")
    index.add("Inverted indexes make keyword search fast")
    ids, scores = index.search("keyword search indexes", k=1)
    terms = index.explain(int(ids[0]), "keyword search indexes")
    assert set(terms) == {"keyword", "search", "index"}
    assert sum(terms.values()) == pytest.approx(float(scores[0]), rel=1e-5)
    assert index.explain(99, "keyword") == {}


def test_empty_and_unknown_queries() -> None:
    index = LexicalIndex()
    assert index.search("anything", k=3)[0].size == 0
    index.add("hello world")
    assert index.search("the", k=3)[0].size == 0  # only stopwords
    assert index.search("unknown", k=3)[0].size == 0
    assert index.score_all("unknown").tolist() == [0.0]
    with pytest.raises(ValueError):
        index.search("hello", k=0)


def test_query_term_frequency_counts() -> None:
    index = LexicalIndex(PLAIN)
    index.add("alpha beta")
    index.add("beta gamma")
    once = index.score_all("alpha")
    twice = index.score_all("alpha alpha")
    assert twice[0] == pytest.approx(2 * once[0])


def test_idf_and_stats() -> None:
    index = LexicalIndex(PLAIN)
    for text in ["alpha beta", "alpha", "gamma"]:
        index.add(text)
    assert index.idf("alpha") == pytest.approx(bm25_idf(3, 2))
    assert index.idf("missing") == 0.0
    stats = index.stats()
    assert stats["documents"] == 3 and stats["terms"] == 3 and stats["postings"] == 4
    assert index.vocabulary_size == 3 and index.avg_doc_length == pytest.approx(4 / 3)


def test_params_are_validated() -> None:
    with pytest.raises(ValueError):
        BM25Params(k1=-1)
    with pytest.raises(ValueError):
        BM25Params(b=1.5)


def test_state_round_trip_preserves_results() -> None:
    index = LexicalIndex(Analyzer("fr"), BM25Params(0.9, 0.4))
    for text in ["La médina de Fès", "Chefchaouen, la perle bleue", "Rabat, capitale du Maroc"]:
        index.add(text)
    index.delete(1)
    arrays, meta = index.to_state()
    clone = LexicalIndex.from_state(arrays, json.loads(json.dumps(meta)))
    for query in ["medina fes", "perle bleue", "capitale maroc"]:
        a, b = index.search(query, k=5), clone.search(query, k=5)
        assert a[0].tolist() == b[0].tolist()
        assert a[1].tolist() == pytest.approx(b[1].tolist())
    assert clone.stats() == index.stats()
    clone.add("Nouvelle entrée")
    assert len(clone) == 3
