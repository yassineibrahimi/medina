from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import settings

# Shared CI runners are slow and noisy: never fail a property test on timing alone.
settings.register_profile("medina", deadline=None)
settings.load_profile("medina")

ROOT = Path(__file__).resolve().parents[1]
KB_PATH = ROOT / "examples" / "data" / "kb.jsonl"


def clustered(
    n: int, dim: int, *, clusters: int = 20, spread: float = 0.5, seed: int = 0
) -> np.ndarray:
    """Vectors grouped around random centres (realistic structure for ANN tests)."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((clusters, dim))
    labels = rng.integers(0, clusters, n)
    return (centres[labels] + spread * rng.standard_normal((n, dim))).astype(np.float32)


@pytest.fixture
def kb_docs() -> list[dict]:
    """The bundled multilingual sample, title folded into the text."""
    docs = []
    with open(KB_PATH, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            docs.append(
                {
                    "id": row["id"],
                    "text": f"{row['title']}\n{row['text']}",
                    "metadata": row["metadata"],
                }
            )
    return docs


@pytest.fixture
def tech_docs() -> list[dict]:
    return [
        {
            "id": "bm25",
            "text": "BM25 ranks documents by term frequency and inverse document frequency.",
            "metadata": {"topic": "ranking", "year": 1994},
        },
        {
            "id": "hnsw",
            "text": "HNSW is a layered graph for approximate nearest neighbour vector search.",
            "metadata": {"topic": "vectors", "year": 2016},
        },
        {
            "id": "rrf",
            "text": "Reciprocal rank fusion merges ranked lists using only their positions.",
            "metadata": {"topic": "ranking", "year": 2009},
        },
        {
            "id": "lsa",
            "text": "Latent semantic analysis factorizes the term document matrix with SVD.",
            "metadata": {"topic": "vectors", "year": 1990},
        },
        {
            "id": "rag",
            "text": "Retrieval augmented generation grounds language model answers in documents.",
            "metadata": {"topic": "llm", "year": 2020},
        },
        {
            "id": "wal",
            "text": "A write ahead log makes database writes durable before they are applied.",
            "metadata": {"topic": "storage", "year": 1992},
        },
    ]
