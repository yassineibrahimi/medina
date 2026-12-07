"""Standard ranking metrics, computed the way trec_eval / pytrec_eval compute them.

* ``ndcg@k``: graded gains ``rel / log2(rank + 1)``, normalized by the ideal
  ordering of all judged documents (what BEIR reports).
* ``recall@k``: relevant documents found in the top k / all relevant documents.
* ``precision@k``: relevant documents in the top k / k.
* ``mrr@k``: 1 / rank of the first relevant document (0 if none in the top k).
* ``map@k``: average precision with the ranking cut at k, divided by the total
  number of relevant documents (trec_eval's ``map_cut``).

A document is relevant when its judgment is > 0. :func:`evaluate` averages over
every judged query, so a query with no results scores 0 instead of being
skipped. The test suite checks these against pytrec_eval.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

Qrels = Mapping[str, Mapping[str, int]]
Run = Mapping[str, Sequence[str]]

DEFAULT_METRICS = ("ndcg@10", "recall@10", "recall@100", "mrr@10", "map@10", "precision@10")
_METRIC_RE = re.compile(r"^(ndcg|recall|precision|mrr|map)@(\d+)$")


def _dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranking: Sequence[str], judgments: Mapping[str, int], k: int) -> float:
    gains = [max(judgments.get(doc, 0), 0) for doc in ranking[:k]]
    ideal = sorted((max(r, 0) for r in judgments.values()), reverse=True)[:k]
    idcg = _dcg(ideal)
    return _dcg(gains) / idcg if idcg > 0 else 0.0


def recall_at_k(ranking: Sequence[str], judgments: Mapping[str, int], k: int) -> float:
    relevant = {doc for doc, r in judgments.items() if r > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranking[:k])) / len(relevant)


def precision_at_k(ranking: Sequence[str], judgments: Mapping[str, int], k: int) -> float:
    return sum(1 for doc in ranking[:k] if judgments.get(doc, 0) > 0) / k


def mrr_at_k(ranking: Sequence[str], judgments: Mapping[str, int], k: int) -> float:
    for rank, doc in enumerate(ranking[:k], start=1):
        if judgments.get(doc, 0) > 0:
            return 1.0 / rank
    return 0.0


def average_precision_at_k(ranking: Sequence[str], judgments: Mapping[str, int], k: int) -> float:
    n_relevant = sum(1 for r in judgments.values() if r > 0)
    if n_relevant == 0:
        return 0.0
    hits, total = 0, 0.0
    for rank, doc in enumerate(ranking[:k], start=1):
        if judgments.get(doc, 0) > 0:
            hits += 1
            total += hits / rank
    return total / n_relevant


_FUNCTIONS = {
    "ndcg": ndcg_at_k,
    "recall": recall_at_k,
    "precision": precision_at_k,
    "mrr": mrr_at_k,
    "map": average_precision_at_k,
}


def evaluate(run: Run, qrels: Qrels, metrics: Sequence[str] = DEFAULT_METRICS) -> dict[str, float]:
    """Mean of each metric over all queries in ``qrels`` that have a relevant document."""
    parsed = []
    for metric in metrics:
        match = _METRIC_RE.match(metric)
        if not match:
            raise ValueError(f"unknown metric {metric!r} (expected e.g. 'ndcg@10')")
        parsed.append((metric, _FUNCTIONS[match.group(1)], int(match.group(2))))
    queries = [q for q, judged in qrels.items() if any(r > 0 for r in judged.values())]
    if not queries:
        raise ValueError("qrels contain no relevant documents")
    totals = dict.fromkeys(metrics, 0.0)
    for qid in queries:
        ranking = run.get(qid, [])
        for name, fn, k in parsed:
            totals[name] += fn(ranking, qrels[qid], k)
    return {name: totals[name] / len(queries) for name in metrics}
