from __future__ import annotations

import numpy as np
import pytest

from medina.errors import DimensionMismatchError
from medina.vector import VectorStorage, exact_search

METRICS = ["cosine", "ip", "l2"]


def brute_force(data: np.ndarray, q: np.ndarray, metric: str) -> np.ndarray:
    if metric == "cosine":
        data = data / np.linalg.norm(data, axis=1, keepdims=True)
        q = q / np.linalg.norm(q)
        return 1 - data @ q
    if metric == "ip":
        return -(data @ q)
    return ((data - q) ** 2).sum(axis=1)


@pytest.mark.parametrize("metric", METRICS)
def test_distances_match_formulas(metric: str) -> None:
    rng = np.random.default_rng(0)
    data = rng.standard_normal((50, 8)).astype(np.float32)
    q = rng.standard_normal(8).astype(np.float32)
    storage = VectorStorage(8, metric)
    storage.append(data)
    got = storage.distances(storage.prepare(q)[0])
    assert got == pytest.approx(brute_force(data, q, metric), abs=1e-4)
    ids = np.array([3, 7, 11])
    assert storage.distances(storage.prepare(q)[0], ids) == pytest.approx(got[ids], abs=1e-5)
    pair = storage.pairwise(ids)
    for i, a in enumerate(ids):
        assert pair[i] == pytest.approx(storage.distances(storage.vector(int(a)), ids), abs=1e-4)


@pytest.mark.parametrize("metric", METRICS)
def test_exact_search_is_exact(metric: str) -> None:
    rng = np.random.default_rng(1)
    data = rng.standard_normal((300, 16)).astype(np.float32)
    storage = VectorStorage(16, metric)
    storage.append(data)
    for q in rng.standard_normal((10, 16)).astype(np.float32):
        ids, dists = exact_search(storage, q, 5)
        expected = np.argsort(brute_force(data, q, metric), kind="stable")[:5]
        assert ids.tolist() == expected.tolist()
        assert np.all(np.diff(dists) >= 0)


def test_exact_search_respects_allowed_mask() -> None:
    storage = VectorStorage(2, "l2")
    storage.append([[0, 0], [1, 0], [2, 0], [3, 0]])
    allowed = np.array([False, False, True, True])
    ids, _ = exact_search(storage, [0, 0], 3, allowed=allowed)
    assert ids.tolist() == [2, 3]
    assert exact_search(storage, [0, 0], 3, allowed=np.zeros(4, bool))[0].size == 0
    with pytest.raises(ValueError):
        exact_search(storage, [0, 0], 0)


def test_empty_storage_and_validation() -> None:
    storage = VectorStorage(3)
    assert exact_search(storage, [1, 0, 0], 3)[0].size == 0
    with pytest.raises(DimensionMismatchError):
        storage.append([[1.0, 2.0]])
    with pytest.raises(ValueError, match="NaN"):
        storage.append([[1.0, np.nan, 0.0]])
    with pytest.raises(ValueError):
        VectorStorage(0)
    with pytest.raises(ValueError):
        VectorStorage(3, "hamming")  # type: ignore[arg-type]


def test_cosine_vectors_are_normalized_and_zero_vectors_survive() -> None:
    storage = VectorStorage(2, "cosine")
    storage.append([[3.0, 4.0], [0.0, 0.0]])
    assert np.linalg.norm(storage.vector(0)) == pytest.approx(1.0)
    assert storage.vector(1).tolist() == [0.0, 0.0]


def test_growth_and_similarity_conversion() -> None:
    storage = VectorStorage(4, "cosine", capacity=1)
    for _ in range(100):
        storage.append(np.ones(4))
    assert len(storage) == 100 and storage.vectors.shape == (100, 4)
    assert storage.to_similarity(np.array([0.25], np.float32)).tolist() == [0.75]
    l2 = VectorStorage(4, "l2")
    assert l2.to_similarity(np.array([2.0], np.float32)).tolist() == [-2.0]


@pytest.mark.parametrize("metric", METRICS)
def test_state_round_trip(metric: str) -> None:
    rng = np.random.default_rng(2)
    storage = VectorStorage(6, metric)
    storage.append(rng.standard_normal((20, 6)))
    clone = VectorStorage.from_state(*storage.to_state())
    q = storage.prepare(rng.standard_normal(6))[0]
    assert clone.distances(q) == pytest.approx(storage.distances(q))
    assert clone.metric == metric and len(clone) == 20
