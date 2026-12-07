"""Medina: a hybrid search engine built from first principles.

BM25 keyword search and HNSW vector search over the same documents, fused
with reciprocal rank fusion, with a durable store (write-ahead log and
snapshots), a REST API, retrieval-augmented generation and an IR evaluation
harness.
"""

from medina.analysis import Analyzer
from medina.chunking import chunk_text, split_sentences
from medina.collection import (
    Collection,
    CollectionConfig,
    Document,
    SearchHit,
    SearchMode,
    SearchResults,
)
from medina.database import Database
from medina.embeddings import (
    Embedder,
    LSAEmbedder,
    OpenAIEmbedder,
    SentenceTransformerEmbedder,
    embedder_from_spec,
)
from medina.errors import (
    CollectionExistsError,
    CollectionNotFoundError,
    DimensionMismatchError,
    InvalidDocumentError,
    InvalidFilterError,
    MedinaError,
    NoVectorsError,
)
from medina.fusion import maximal_marginal_relevance, reciprocal_rank_fusion
from medina.lexical import BM25Params, LexicalIndex
from medina.loaders import load_documents
from medina.rag import Answer, OpenAICompatibleChat, RAGPipeline
from medina.vector import HNSWIndex, HNSWParams, VectorStorage, exact_search

__version__ = "0.1.0"

__all__ = [
    "Analyzer",
    "Answer",
    "BM25Params",
    "Collection",
    "CollectionConfig",
    "CollectionExistsError",
    "CollectionNotFoundError",
    "Database",
    "DimensionMismatchError",
    "Document",
    "Embedder",
    "HNSWIndex",
    "HNSWParams",
    "InvalidDocumentError",
    "InvalidFilterError",
    "LSAEmbedder",
    "LexicalIndex",
    "MedinaError",
    "NoVectorsError",
    "OpenAICompatibleChat",
    "OpenAIEmbedder",
    "RAGPipeline",
    "SearchHit",
    "SearchMode",
    "SearchResults",
    "SentenceTransformerEmbedder",
    "VectorStorage",
    "__version__",
    "chunk_text",
    "embedder_from_spec",
    "exact_search",
    "load_documents",
    "maximal_marginal_relevance",
    "reciprocal_rank_fusion",
    "split_sentences",
]
