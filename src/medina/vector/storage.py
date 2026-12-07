"""Contiguous vector storage and the distance kernel."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from medina._types import FloatArray, Int64Array
from medina._utils import grow
from medina.errors import DimensionMismatchError

Metric = Literal["cosine", "ip", "l2"]
METRICS: tuple[Metric, ...] = ("cosine", "ip", "l2")


class VectorStorage:
    """A growable ``(n, dim)`` float32 matrix plus its distance function.

    Every metric is exposed as a *distance* (lower is better), so the search
    code never branches on the metric:

    ========  ==========================  =================================
    metric    distance                    notes
    ========  ==========================  =================================
    cosine    ``1 − cos(a, b)``           vectors are L2-normalized on insert
    ip        ``−⟨a, b⟩``                 maximum inner product search
    l2        ``‖a − b‖²``                squared norms are cached
    ========  ==========================  =================================
    """

    def __init__(self, dim: int, metric: Metric = "cosine", capacity: int = 1024) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}")
        self.dim = dim
        self.metric: Metric = metric
        self._data: FloatArray = np.zeros((max(capacity, 1), dim), dtype=np.float32)
        self._sqnorms: FloatArray = np.zeros(max(capacity, 1), dtype=np.float32)
        self._count = 0

    def __len__(self) -> int:
        return self._count

    @property
    def vectors(self) -> FloatArray:
        """View of the stored (prepared) vectors."""
        return self._data[: self._count]

    def vector(self, idx: int) -> FloatArray:
        """View of one stored vector."""
        row: FloatArray = self._data[idx]
        return row

    def get(self, ids: ArrayLike) -> FloatArray:
        """Copy of the stored vectors at ``ids``."""
        return self._data[np.asarray(ids, dtype=np.int64)]

    def prepare(self, vectors: ArrayLike) -> FloatArray:
        """Validate and convert vectors to the stored form (normalized for cosine)."""
        v = np.asarray(vectors, dtype=np.float32)
        if v.ndim == 1:
            v = v[None, :]
        if v.ndim != 2 or v.shape[1] != self.dim:
            raise DimensionMismatchError(
                f"expected vectors of dimension {self.dim}, got shape {tuple(v.shape)}"
            )
        if not np.isfinite(v).all():
            raise ValueError("vectors must not contain NaN or infinity")
        if self.metric == "cosine":
            norms = np.linalg.norm(v, axis=1, keepdims=True)
            v = v / np.maximum(norms, np.float32(1e-12))
        return np.ascontiguousarray(v, dtype=np.float32)

    def append(self, vectors: ArrayLike) -> Int64Array:
        """Store vectors and return their row numbers."""
        v = self.prepare(vectors)
        n, start = v.shape[0], self._count
        self._data = grow(self._data, start + n)
        self._sqnorms = grow(self._sqnorms, start + n)
        self._data[start : start + n] = v
        self._sqnorms[start : start + n] = np.einsum("ij,ij->i", v, v)
        self._count += n
        return np.arange(start, start + n, dtype=np.int64)

    def distances(
        self, query: FloatArray, ids: NDArray[np.integer[Any]] | None = None
    ) -> FloatArray:
        """Distances from a *prepared* query to the vectors at ``ids`` (default: all)."""
        data = self._data[: self._count] if ids is None else self._data[ids]
        dots = data @ query
        if self.metric == "cosine":
            return np.asarray(1.0 - dots, dtype=np.float32)
        if self.metric == "ip":
            return np.asarray(-dots, dtype=np.float32)
        sq = self._sqnorms[: self._count] if ids is None else self._sqnorms[ids]
        squared: FloatArray = np.maximum(sq - 2.0 * dots + np.float32(query @ query), 0.0)
        return squared.astype(np.float32, copy=False)

    def pairwise(self, ids: NDArray[np.integer[Any]]) -> FloatArray:
        """Distance matrix between the stored vectors at ``ids``."""
        x = self._data[ids]
        gram = x @ x.T
        if self.metric == "cosine":
            return np.asarray(1.0 - gram, dtype=np.float32)
        if self.metric == "ip":
            return np.asarray(-gram, dtype=np.float32)
        sq = self._sqnorms[ids]
        squared: FloatArray = np.maximum(sq[:, None] + sq[None, :] - 2.0 * gram, 0.0)
        return squared.astype(np.float32, copy=False)

    def to_similarity(self, distances: FloatArray) -> FloatArray:
        """Map distances to "higher is better" scores (cosine similarity, dot product, −L2²)."""
        if self.metric == "cosine":
            return np.asarray(1.0 - distances, dtype=np.float32)
        return np.asarray(-distances, dtype=np.float32)

    # -- persistence ----------------------------------------------------------

    def to_state(self) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
        return {"vectors": self.vectors.copy()}, {"dim": self.dim, "metric": self.metric}

    @classmethod
    def from_state(cls, arrays: dict[str, NDArray[Any]], meta: dict[str, Any]) -> VectorStorage:
        data = np.asarray(arrays["vectors"], dtype=np.float32)
        storage = cls(int(meta["dim"]), meta["metric"], capacity=max(len(data), 1))
        n = len(data)
        storage._data[:n] = data  # already prepared: do not normalize again
        storage._sqnorms[:n] = np.einsum("ij,ij->i", data, data)
        storage._count = n
        return storage
