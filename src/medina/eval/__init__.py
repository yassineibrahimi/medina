"""Information-retrieval evaluation: metrics, BEIR datasets and an experiment runner."""

from medina.eval.beir import RetrievalDataset, download_beir, load_beir
from medina.eval.metrics import (
    DEFAULT_METRICS,
    average_precision_at_k,
    evaluate,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from medina.eval.runner import EvalResult, build_collection, evaluate_collection, to_markdown

__all__ = [
    "DEFAULT_METRICS",
    "EvalResult",
    "RetrievalDataset",
    "average_precision_at_k",
    "build_collection",
    "download_beir",
    "evaluate",
    "evaluate_collection",
    "load_beir",
    "mrr_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "to_markdown",
]
