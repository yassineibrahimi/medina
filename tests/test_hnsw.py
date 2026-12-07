from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from conftest import clustered

from medina.vector import HNSWIndex, HNSWParams, VectorStorage, exact_search


def recall_at_k(index: HNSWIndex, queries: np.ndarray, k: int = 10, **kwargs) -> float:
    allowed = kwargs.get("allowed")
    hits = 0
    for q in queries:
        found = index.search(q, k, **kwargs)[0]
        truth = exact_search(index.storage, q, k, allowed=allowed)[0]
        hits += len(set(found.tolist()) & set(truth.tolist()))
    return hits / (k * len(queries))


@pytest.fixture(scope="module")
def built() -> tuple[HNSWIndex, np.ndarray]:
    data = clustered(2000, 32, seed=1)
    queries = clustered(50, 32, seed=2)
    index = HNSWIndex.create(32, "cosine", HNSWParams(m=12, ef_construction=100))
    index.add(data)
    return index, queries


def test_recall_is_high(built) -> None:
    index, queries = built
    assert recall_at_k(index, queries, ef=64) >= 0.95


@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_other_metrics(metric: str) -> None:
    data, queries = clustered(800, 16, seed=3), clustered(30, 16, seed=4)
    index = HNSWIndex.create(16, metric, HNSWParams(m=12, ef_construction=80))
    index.add(data)
    assert recall_at_k(index, queries, ef=64) >= 0.95


def test_narrow_layer0_variant_also_works() -> None:
    data, queries = clustered(800, 16, seed=5), clustered(30, 16, seed=6)
    index = HNSWIndex.create(16, "cosine", HNSWParams(m=12, ef_construction=80, wide_layer0=False))
    index.add(data)
    assert recall_at_k(index, queries, ef=64) >= 0.95


def test_more_ef_means_more_work_and_recall(built) -> None:
    index, queries = built
    index.distance_computations = 0
    low = recall_at_k(index, queries, ef=10)
    cheap = index.distance_computations
    index.distance_computations = 0
    high = recall_at_k(index, queries, ef=128)
    assert high >= low
    assert index.distance_computations > cheap
    assert cheap < 50 * len(index)  # far fewer distance computations than brute force


def test_graph_invariants(built) -> None:
    index, _ = built
    n, m = len(index), index.params.m
    for node in range(n):
        for layer in range(index.max_level + 1):
            links = index.neighbours(node, layer)
            if layer > index.level(node):
                assert links == []
                continue
            assert len(links) == len(set(links)), "duplicate links"
            assert node not in links, "self loop"
            assert all(0 <= x < n and index.level(x) >= layer for x in links)
            assert len(links) <= (2 * m if layer == 0 else m)
        assert index.neighbours(node, 0), "every node is reachable on layer 0"
    stats = index.stats()
    assert stats["nodes"] == n and stats["nodes_per_level"][0] == n
    assert stats["nodes_per_level"] == sorted(stats["nodes_per_level"], reverse=True)
    assert index.level(index.entry_point) == index.max_level


def test_filtered_search_only_returns_allowed_nodes(built) -> None:
    index, queries = built
    allowed = np.random.default_rng(0).random(len(index)) < 0.3
    for q in queries[:20]:
        ids, _ = index.search(q, 10, ef=64, allowed=allowed)
        assert all(allowed[i] for i in ids.tolist())
    assert recall_at_k(index, queries[:20], ef=64, allowed=allowed) >= 0.9


def test_small_and_edge_cases() -> None:
    index = HNSWIndex.create(3, "l2")
    assert index.search([0, 0, 0], 5)[0].size == 0
    index.add([[1, 0, 0]])
    assert index.search([0, 0, 0], 5)[0].tolist() == [0]
    index.add(np.ones((5, 3)))  # duplicates
    assert len(index.search([1, 1, 1], 10)[0]) == 6
    with pytest.raises(ValueError):
        index.search([0, 0, 0], 0)
    with pytest.raises(ValueError, match="storage order"):
        index.insert(3)
    with pytest.raises(IndexError):
        index.insert(len(index))


def test_params_are_validated() -> None:
    with pytest.raises(ValueError):
        HNSWParams(m=1)
    with pytest.raises(ValueError):
        HNSWParams(ef_search=0)


def test_builds_are_deterministic() -> None:
    data = clustered(300, 8, seed=7)
    a = HNSWIndex.create(8, params=HNSWParams(seed=3))
    b = HNSWIndex.create(8, params=HNSWParams(seed=3))
    a.add(data)
    b.add(data)
    assert all(a.neighbours(i) == b.neighbours(i) for i in range(300))


def test_state_round_trip(built) -> None:
    index, queries = built
    arrays, meta = index.to_state()
    clone = HNSWIndex.from_state(index.storage, arrays, json.loads(json.dumps(meta)))
    for q in queries[:10]:
        assert clone.search(q, 10)[0].tolist() == index.search(q, 10)[0].tolist()
    assert clone.stats() == index.stats()
    # The restored random state keeps future inserts identical too.
    storage_a = VectorStorage(4)
    graph_a = HNSWIndex(storage_a, HNSWParams(seed=9))
    graph_a.add(clustered(50, 4))
    graph_b = HNSWIndex.from_state(
        VectorStorage.from_state(*storage_a.to_state()), *graph_a.to_state()
    )
    extra = clustered(20, 4, seed=11)
    graph_a.add(extra)
    graph_b.add(extra)
    assert all(graph_a.neighbours(i) == graph_b.neighbours(i) for i in range(70))


def test_build_indexes_existing_storage() -> None:
    storage = VectorStorage(8)
    storage.append(clustered(100, 8))
    graph = HNSWIndex(storage)
    graph.build()
    assert len(graph) == 100
    assert graph.search(storage.vector(5), 1, prepared=True)[0].tolist() == [5]


def test_concurrent_searches_match_sequential(built) -> None:
    index, queries = built
    sequential = [index.search(q, 10)[0].tolist() for q in queries]
    with ThreadPoolExecutor(4) as pool:
        parallel = list(pool.map(lambda q: index.search(q, 10)[0].tolist(), queries))
    assert parallel == sequential
