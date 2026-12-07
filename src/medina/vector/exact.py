"""Exact (brute-force) nearest-neighbour search."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from medina._types import BoolArray, FloatArray, Int64Array
from medina._utils import top_k_indices
from medina.vector.storage import VectorStorage


def exact_search(
    storage: VectorStorage,
    query: ArrayLike,
    k: int,
    *,
    allowed: BoolArray | None = None,
    prepared: bool = False,
) -> tuple[Int64Array, FloatArray]:
    """The ``k`` stored vectors closest to ``query`` as ``(ids, distances)``.

    One matrix-vector product plus an O(n) partial sort. It always returns the
    true nearest neighbours, and for small or heavily filtered candidate sets
    it is faster than walking a graph.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    n = len(storage)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    q = np.asarray(query, dtype=np.float32) if prepared else storage.prepare(query)[0]
    if allowed is None:
        dists = storage.distances(q)
        order = top_k_indices(-dists, k)
        return order, dists[order]
    candidates = np.flatnonzero(allowed[:n])
    if candidates.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    dists = storage.distances(q, candidates)
    order = top_k_indices(-dists, k)
    return candidates[order].astype(np.int64), dists[order]
