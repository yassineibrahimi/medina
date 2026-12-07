from __future__ import annotations

import numpy as np
import pytest

from medina.fusion import (
    convex_combination,
    maximal_marginal_relevance,
    min_max,
    reciprocal_rank_fusion,
)


def test_rrf_matches_hand_computation() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=60)
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 62)
    assert sorted(fused, key=fused.__getitem__, reverse=True) == [1, 3, 2]


def test_rrf_weights_and_validation() -> None:
    fused = reciprocal_rank_fusion([[1], [2]], k=0, weights=[3.0, 1.0])
    assert fused == {1: 3.0, 2: 1.0}
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1]], weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1]], k=-1)


def test_min_max() -> None:
    assert min_max(np.array([2.0, 4.0, 3.0])).tolist() == pytest.approx([0.0, 1.0, 0.5])
    assert min_max(np.array([5.0, 5.0])).tolist() == [1.0, 1.0]
    assert min_max(np.array([])).size == 0


def test_convex_combination_endpoints() -> None:
    lexical = ([1, 2, 3], np.array([9.0, 5.0, 1.0]))
    vector = ([3, 2, 4], np.array([0.9, 0.8, 0.1]))
    by_lexical = convex_combination(lexical, vector, alpha=0.0)
    by_vector = convex_combination(lexical, vector, alpha=1.0)
    assert max(by_lexical, key=by_lexical.__getitem__) == 1
    assert max(by_vector, key=by_vector.__getitem__) == 3
    blended = convex_combination(lexical, vector, alpha=0.5)
    assert blended[2] == pytest.approx(0.5 * 0.5 + 0.5 * (0.7 / 0.8))
    assert convex_combination(([], np.array([])), vector, 0.5)[3] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        convex_combination(lexical, vector, alpha=2.0)


def test_mmr_trades_relevance_for_diversity() -> None:
    relevance = np.array([1.0, 0.95, 0.6])
    similarity = np.array([[1.0, 0.99, 0.1], [0.99, 1.0, 0.1], [0.1, 0.1, 1.0]])
    assert maximal_marginal_relevance(relevance, similarity, 2, lambda_=1.0) == [0, 1]
    assert maximal_marginal_relevance(relevance, similarity, 2, lambda_=0.5) == [0, 2]
    assert maximal_marginal_relevance(relevance, similarity, 10, lambda_=0.5) == [0, 2, 1]
    with pytest.raises(ValueError):
        maximal_marginal_relevance(relevance, similarity, 2, lambda_=1.5)
    with pytest.raises(ValueError):
        maximal_marginal_relevance(relevance, similarity[:2], 2)
