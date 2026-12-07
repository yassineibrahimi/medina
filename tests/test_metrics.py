from __future__ import annotations

import random

import pytest

from medina.eval.metrics import (
    average_precision_at_k,
    evaluate,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

RANKING = ["a", "b", "c", "d"]
JUDGED = {"a": 1, "c": 2, "e": 1, "z": 0}


def test_hand_computed_values() -> None:
    # DCG = 1/log2(2) + 0 + 2/log2(4) = 2; ideal gains (2, 1, 1) → 2 + 1/log2(3) + 1/2
    assert ndcg_at_k(RANKING, JUDGED, 3) == pytest.approx(2 / (2 + 1 / 1.5849625007 + 0.5))
    assert recall_at_k(RANKING, JUDGED, 3) == pytest.approx(2 / 3)
    assert precision_at_k(RANKING, JUDGED, 3) == pytest.approx(2 / 3)
    assert mrr_at_k(["b", "c"], JUDGED, 10) == pytest.approx(0.5)
    assert mrr_at_k(["b"], JUDGED, 10) == 0.0
    assert average_precision_at_k(RANKING, JUDGED, 3) == pytest.approx((1 + 2 / 3) / 3)


def test_queries_without_relevant_documents() -> None:
    assert ndcg_at_k(["a"], {"a": 0}, 10) == 0.0
    assert recall_at_k(["a"], {}, 10) == 0.0
    assert average_precision_at_k(["a"], {}, 10) == 0.0


def test_evaluate_counts_missing_queries_as_zero() -> None:
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}, "q3": {"x": 0}}
    scores = evaluate({"q1": ["a"]}, qrels, ["recall@10", "ndcg@10"])
    assert scores == {"recall@10": 0.5, "ndcg@10": 0.5}  # q3 has nothing relevant: ignored
    with pytest.raises(ValueError, match="unknown metric"):
        evaluate({}, qrels, ["f1@10"])
    with pytest.raises(ValueError, match="no relevant"):
        evaluate({}, {"q": {"a": 0}})


def test_metrics_agree_with_pytrec_eval() -> None:
    pytrec_eval = pytest.importorskip("pytrec_eval")
    rng = random.Random(0)
    docs = [f"d{i}" for i in range(60)]
    qrels, run = {}, {}
    for q in range(40):
        judged = rng.sample(docs, rng.randint(1, 12))
        qrels[f"q{q}"] = {d: rng.choice([0, 1, 1, 2, 3]) for d in judged}
        if not any(qrels[f"q{q}"].values()):
            qrels[f"q{q}"][judged[0]] = 1
        ranked = rng.sample(docs, 30)
        run[f"q{q}"] = {d: float(30 - i) for i, d in enumerate(ranked)}  # distinct scores
    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels, {"ndcg_cut.10", "recall.10", "recall.20", "P.10", "map_cut.10", "recip_rank"}
    )
    reference = evaluator.evaluate(run)
    rankings = {q: sorted(r, key=r.__getitem__, reverse=True) for q, r in run.items()}
    for q, judged in qrels.items():
        ref = reference[q]
        ranking = rankings[q]
        assert ndcg_at_k(ranking, judged, 10) == pytest.approx(ref["ndcg_cut_10"], abs=1e-9)
        assert recall_at_k(ranking, judged, 10) == pytest.approx(ref["recall_10"], abs=1e-9)
        assert recall_at_k(ranking, judged, 20) == pytest.approx(ref["recall_20"], abs=1e-9)
        assert precision_at_k(ranking, judged, 10) == pytest.approx(ref["P_10"], abs=1e-9)
        assert average_precision_at_k(ranking, judged, 10) == pytest.approx(
            ref["map_cut_10"], abs=1e-9
        )
        assert mrr_at_k(ranking, judged, len(ranking)) == pytest.approx(ref["recip_rank"], abs=1e-9)
