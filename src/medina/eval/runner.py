"""Index a dataset, run its queries in every search mode and score the runs."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from medina.collection import Collection, CollectionConfig, SearchMode
from medina.embeddings import TrainableEmbedder
from medina.eval.beir import RetrievalDataset
from medina.eval.metrics import DEFAULT_METRICS, evaluate

Progress = Callable[[int, int], None]


@dataclass
class EvalResult:
    label: str
    mode: SearchMode
    metrics: dict[str, float]
    queries_per_second: float
    options: dict[str, Any] = field(default_factory=dict)


def build_collection(
    dataset: RetrievalDataset,
    config: CollectionConfig,
    *,
    batch_size: int = 1000,
    progress: Progress | None = None,
) -> tuple[Collection, float]:
    """Index the whole corpus; returns the collection and the indexing time in seconds.

    A trainable embedder is fitted on the full corpus first (corpus text only,
    never the queries or judgments), rather than on the first batch.
    """
    collection = Collection(config, name=dataset.name)
    docs = dataset.documents()
    start = time.perf_counter()
    if isinstance(collection.embedder, TrainableEmbedder):
        collection.embedder.fit([d["text"] for d in docs])
    for offset in range(0, len(docs), batch_size):
        collection.add(docs[offset : offset + batch_size])
        if progress:
            progress(min(offset + batch_size, len(docs)), len(docs))
    return collection, time.perf_counter() - start


def run_queries(
    collection: Collection,
    dataset: RetrievalDataset,
    *,
    mode: SearchMode,
    k: int = 100,
    **options: Any,
) -> tuple[dict[str, list[str]], float]:
    """Search every judged query; returns the run and the throughput (queries/s)."""
    run: dict[str, list[str]] = {}
    start = time.perf_counter()
    for qid, text in dataset.queries.items():
        run[qid] = [hit.id for hit in collection.search(text, k=k, mode=mode, **options)]
    elapsed = max(time.perf_counter() - start, 1e-9)
    return run, len(dataset.queries) / elapsed


def evaluate_collection(
    collection: Collection,
    dataset: RetrievalDataset,
    configurations: Sequence[tuple[str, SearchMode, dict[str, Any]]],
    *,
    metrics: Sequence[str] = DEFAULT_METRICS,
    k: int = 100,
) -> list[EvalResult]:
    """Score each ``(label, mode, search options)`` configuration on the dataset."""
    results = []
    for label, mode, options in configurations:
        run, qps = run_queries(collection, dataset, mode=mode, k=k, **options)
        scores = evaluate(run, dataset.qrels, metrics)
        results.append(EvalResult(label, mode, scores, qps, dict(options)))
    return results


def to_markdown(results: Sequence[EvalResult], metrics: Sequence[str] = DEFAULT_METRICS) -> str:
    header = "| Method | " + " | ".join(metrics) + " | Queries/s |"
    rule = "|---|" + "---:|" * (len(metrics) + 1)
    rows = [
        f"| {r.label} | "
        + " | ".join(f"{r.metrics[m]:.4f}" for m in metrics)
        + f" | {r.queries_per_second:,.0f} |"
        for r in results
    ]
    return "\n".join([header, rule, *rows])
