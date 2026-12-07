"""Combining ranked lists: reciprocal rank fusion, score fusion and MMR."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from medina._types import FloatArray


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> dict[int, float]:
    """Reciprocal rank fusion (Cormack, Clarke & Büttcher, SIGIR 2009).

    ``score(d) = Σ_i w_i / (k + rank_i(d))`` with 1-based ranks. RRF only looks
    at ranks, so it needs no score calibration between retrievers. That makes
    it a robust default for combining BM25 (unbounded scores) with cosine
    similarity (bounded scores).
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("one weight per ranking is required")
    fused: dict[int, float] = {}
    for i, ranking in enumerate(rankings):
        w = 1.0 if weights is None else float(weights[i])
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + w / (k + rank)
    return fused


def min_max(scores: NDArray[np.floating]) -> FloatArray:
    """Rescale to [0, 1]. If every score is equal, all become 1."""
    s = np.asarray(scores, dtype=np.float32)
    if s.size == 0:
        return s
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-12:
        return np.ones_like(s)
    return ((s - lo) / (hi - lo)).astype(np.float32)


def convex_combination(
    lexical: tuple[Sequence[int], NDArray[np.floating]],
    vector: tuple[Sequence[int], NDArray[np.floating]],
    alpha: float = 0.5,
) -> dict[int, float]:
    """``(1 − α)·minmax(bm25) + α·minmax(similarity)``.

    A document missing from one list gets 0 for that component, the same as
    the lowest-scored document in the list. Unlike RRF this keeps score gaps
    ("this hit is far better than the rest"), but it depends on how the scores
    are distributed in each query.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    fused: dict[int, float] = {}
    for (ids, scores), weight in ((lexical, 1.0 - alpha), (vector, alpha)):
        if len(ids) == 0:
            continue
        for doc, s in zip(ids, min_max(scores).tolist(), strict=True):
            fused[int(doc)] = fused.get(int(doc), 0.0) + weight * s
    return fused


def maximal_marginal_relevance(
    relevance: NDArray[np.floating],
    similarity: NDArray[np.floating],
    k: int,
    *,
    lambda_: float = 0.5,
) -> list[int]:
    """Greedy MMR (Carbonell & Goldstein, SIGIR 1998). Returns positions.

    Each step picks the candidate maximizing
    ``λ·relevance − (1 − λ)·max_similarity_to_already_picked``. ``λ = 1`` is
    plain relevance order; lower values trade relevance for diversity, which
    helps when filling an LLM context window with non-redundant passages.
    """
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError("lambda_ must be between 0 and 1")
    rel = np.asarray(relevance, dtype=np.float64)
    sim = np.asarray(similarity, dtype=np.float64)
    n = rel.shape[0]
    if sim.shape != (n, n):
        raise ValueError("similarity must be an (n, n) matrix")
    picked: list[int] = []
    taken = np.zeros(n, dtype=bool)
    max_sim = np.zeros(n)
    for step in range(min(k, n)):
        score = lambda_ * rel - (1.0 - lambda_) * max_sim
        score[taken] = -np.inf
        best = int(np.argmax(score))
        picked.append(best)
        taken[best] = True
        max_sim = sim[best].copy() if step == 0 else np.maximum(max_sim, sim[best])
    return picked
