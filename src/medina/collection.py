"""Collections: documents indexed for keyword, vector and hybrid search.

A :class:`Collection` keeps four structures in lockstep, all addressed by the
same internal document number (0, 1, 2, …, append-only):

* the BM25 inverted index (:class:`~medina.lexical.LexicalIndex`),
* the metadata index used for filters (:class:`~medina.filters.MetadataIndex`),
* the vector storage (:class:`~medina.vector.VectorStorage`),
* optionally an HNSW graph over that storage (:class:`~medina.vector.HNSWIndex`).

Upserts append a new number and tombstone the old one, so the indexes never
shift ids under concurrent readers. :meth:`Collection.compact` rebuilds
without tombstones.

Vector queries go through a small planner, the same idea Qdrant uses: exact
search when the candidate set is small (below ``exact_search_threshold``, or
before the HNSW graph exists), the graph otherwise. Below a few tens of
thousands of vectors, one NumPy matrix-vector product beats walking a graph in
Python, and exact search is never wrong. ``docs/BENCHMARKS.md`` measures where
the crossover is.
"""

from __future__ import annotations

import json
import logging
import math
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
from numpy.typing import ArrayLike

from medina._io import atomic_write, read_json, read_npz, write_json, write_npz
from medina._types import BoolArray, FloatArray, Int64Array
from medina._utils import grow
from medina.analysis import LANGUAGES, Analyzer
from medina.concurrency import RWLock
from medina.embeddings import (
    Embedder,
    StatefulEmbedder,
    TrainableEmbedder,
    embedder_from_spec,
    embedder_spec,
)
from medina.errors import DimensionMismatchError, InvalidDocumentError, NoVectorsError
from medina.filters import MetadataIndex
from medina.fusion import (
    convex_combination,
    maximal_marginal_relevance,
    min_max,
    reciprocal_rank_fusion,
)
from medina.lexical import BM25Params, LexicalIndex
from medina.vector import METRICS, HNSWIndex, HNSWParams, Metric, VectorStorage, exact_search

logger = logging.getLogger(__name__)

SearchMode = Literal["lexical", "vector", "hybrid"]
FusionMethod = Literal["rrf", "convex"]
VectorIndexKind = Literal["auto", "flat", "hnsw"]
FORMAT_VERSION = 1


@dataclass(frozen=True)
class CollectionConfig:
    """Everything that defines how a collection analyzes, indexes and searches.

    Attributes:
        language: Analyzer language for BM25 (stemming and stopwords).
        k1, b: BM25 parameters.
        metric: Vector distance: ``"cosine"``, ``"ip"`` or ``"l2"``.
        vector_index: ``"flat"`` (always exact search), ``"hnsw"`` (always keep a
            graph) or ``"auto"`` (build the graph once the collection reaches
            ``hnsw_build_threshold`` vectors).
        exact_search_threshold: Filtered vector queries that match at most this
            many documents use exact search even when a graph exists.
        embedder: JSON spec of the embedder (see :mod:`medina.embeddings`).
    """

    language: str = "en"
    stem: bool = True
    remove_stopwords: bool = True
    k1: float = 1.2
    b: float = 0.75
    metric: Metric = "cosine"
    vector_index: VectorIndexKind = "auto"
    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 64
    hnsw_seed: int = 42
    hnsw_build_threshold: int = 50_000
    exact_search_threshold: int = 20_000
    embedder: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.language not in LANGUAGES:
            raise ValueError(f"unsupported language {self.language!r}")
        if self.metric not in METRICS:
            raise ValueError(f"unknown metric {self.metric!r}")
        if self.vector_index not in get_args(VectorIndexKind):
            raise ValueError(f"vector_index must be one of {get_args(VectorIndexKind)}")
        if self.hnsw_build_threshold < 0 or self.exact_search_threshold < 0:
            raise ValueError("thresholds must be >= 0")
        BM25Params(self.k1, self.b)  # validates k1 and b
        HNSWParams(self.hnsw_m, self.hnsw_ef_construction, self.hnsw_ef_search, self.hnsw_seed)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["embedder"] = dict(self.embedder) if self.embedder else None
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CollectionConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Document:
    """A document: a unique id, the text to index and JSON metadata to filter on."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def coerce(cls, value: Document | Mapping[str, Any]) -> Document:
        """Accept a :class:`Document`, or a mapping with ``id``/``_id``, ``text``, ``metadata``."""
        if isinstance(value, Document):
            doc = value
        elif isinstance(value, Mapping):
            text = value.get("text")
            if not isinstance(text, str):
                raise InvalidDocumentError("every document needs a 'text' string")
            raw_id = value.get("id", value.get("_id"))
            metadata = value.get("metadata") or {}
            if not isinstance(metadata, Mapping):
                raise InvalidDocumentError("'metadata' must be an object")
            doc = cls(uuid.uuid4().hex if raw_id is None else str(raw_id), text, dict(metadata))
        else:
            raise InvalidDocumentError(f"cannot make a document from {type(value).__name__}")
        if not doc.id:
            raise InvalidDocumentError("document ids must be non-empty")
        _check_json(doc.metadata, "metadata")
        return doc


@dataclass
class SearchHit:
    """One search result."""

    id: str
    score: float
    text: str
    metadata: dict[str, Any]
    explanation: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SearchResults(list[SearchHit]):
    """The hits of a search, best first, plus how the search ran.

    Attributes:
        mode: The mode that actually ran ("hybrid" falls back to "lexical" on a
            collection without vectors).
        plan: ``"exact"`` or ``"hnsw"`` when vector search ran, else ``None``.
    """

    def __init__(
        self,
        hits: Iterable[SearchHit] = (),
        *,
        mode: SearchMode = "lexical",
        plan: str | None = None,
    ) -> None:
        super().__init__(hits)
        self.mode: SearchMode = mode
        self.plan = plan


class Collection:
    """Documents indexed for BM25, vector and hybrid search.

    Thread-safe: searches run concurrently, writes are exclusive.

    Example:
        >>> from medina import Collection
        >>> col = Collection()
        >>> col.add([{"id": "1", "text": "HNSW is a graph index"}])
        ['1']
        >>> col.search("graph index", mode="lexical")[0].id
        '1'
    """

    def __init__(
        self,
        config: CollectionConfig | None = None,
        *,
        embedder: Embedder | None = None,
        name: str = "default",
    ) -> None:
        cfg = config if config is not None else CollectionConfig()
        if embedder is not None:
            cfg = replace(cfg, embedder=embedder_spec(embedder))
            self.embedder: Embedder | None = embedder
        else:
            self.embedder = embedder_from_spec(cfg.embedder)
        self.name = name
        self.config = cfg
        self.analyzer = Analyzer(cfg.language, stem=cfg.stem, remove_stopwords=cfg.remove_stopwords)
        self._lock = RWLock()
        self._reset()

    def _reset(self) -> None:
        self._lexical = LexicalIndex(self.analyzer, BM25Params(self.config.k1, self.config.b))
        self._fields = MetadataIndex()
        self._storage: VectorStorage | None = None
        self._graph: HNSWIndex | None = None
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._metadata: list[dict[str, Any]] = []
        self._index_of: dict[str, int] = {}
        self._live: BoolArray = np.zeros(0, dtype=bool)

    # -- introspection ------------------------------------------------------

    def __len__(self) -> int:
        return len(self._index_of)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._index_of

    def __repr__(self) -> str:
        return f"Collection(name={self.name!r}, documents={len(self)})"

    @property
    def has_vectors(self) -> bool:
        return self._storage is not None

    @property
    def dim(self) -> int | None:
        return self._storage.dim if self._storage is not None else None

    def get(self, doc_id: str) -> Document | None:
        with self._lock.read():
            idx = self._index_of.get(doc_id)
            if idx is None:
                return None
            return Document(doc_id, self._texts[idx], dict(self._metadata[idx]))

    def documents(self) -> Iterator[Document]:
        """Iterate over live documents (a consistent snapshot taken up front)."""
        with self._lock.read():
            snapshot = [
                Document(self._ids[i], self._texts[i], dict(self._metadata[i]))
                for i in sorted(self._index_of.values())
            ]
        yield from snapshot

    def stats(self) -> dict[str, Any]:
        with self._lock.read():
            storage, graph = self._storage, self._graph
            return {
                "name": self.name,
                "documents": len(self._index_of),
                "deleted": len(self._ids) - len(self._index_of),
                "lexical": self._lexical.stats(),
                "vectors": len(storage) if storage is not None else 0,
                "dim": storage.dim if storage is not None else None,
                "metric": self.config.metric,
                "vector_index": "hnsw" if graph else ("flat" if storage else None),
                "graph": graph.stats() if graph is not None else None,
                "embedder": self.config.embedder,
                "fields": self._fields.fields,
            }

    # -- writes ---------------------------------------------------------------

    def add(
        self,
        documents: Iterable[Document | Mapping[str, Any]],
        vectors: ArrayLike | None = None,
    ) -> list[str]:
        """Insert or replace documents; returns their ids.

        Vectors come from ``vectors`` (one row per document) or else from the
        configured embedder. A trainable embedder (LSA) is fitted on the first
        batch it sees.
        """
        docs = self.validate_documents(documents)
        if not docs:
            return []
        prepared = self.prepare_vectors(docs, vectors)
        with self._lock.write():
            self._apply_upsert(docs, prepared)
        return [d.id for d in docs]

    def delete(self, ids: Iterable[str]) -> int:
        """Delete documents by id; returns how many existed."""
        removed = 0
        with self._lock.write():
            for doc_id in ids:
                idx = self._index_of.get(doc_id)
                if idx is not None:
                    self._remove(idx)
                    removed += 1
        return removed

    def compact(self) -> None:
        """Rebuild every index without tombstones (deleted and replaced documents)."""
        with self._lock.write():
            live = sorted(self._index_of.values())
            docs = [Document(self._ids[i], self._texts[i], self._metadata[i]) for i in live]
            vectors = self._storage.get(live) if self._storage is not None and live else None
            self._reset()
            if docs:
                self._apply_upsert(docs, vectors)

    def validate_documents(
        self, documents: Iterable[Document | Mapping[str, Any]]
    ) -> list[Document]:
        """Coerce and validate a batch; ids must be unique within the batch."""
        docs = [Document.coerce(d) for d in documents]
        seen: set[str] = set()
        for doc in docs:
            if doc.id in seen:
                raise InvalidDocumentError(f"duplicate document id {doc.id!r} in one batch")
            seen.add(doc.id)
        return docs

    def prepare_vectors(
        self, docs: Sequence[Document], vectors: ArrayLike | None = None
    ) -> FloatArray | None:
        """The vectors that :meth:`add` would store for ``docs`` (validated, not yet indexed)."""
        embedder = self.embedder
        if isinstance(embedder, TrainableEmbedder) and not embedder.is_fitted:
            with self._lock.write():
                if not embedder.is_fitted:
                    logger.info("fitting %s on %d documents", type(embedder).__name__, len(docs))
                    embedder.fit([d.text for d in docs])
        if vectors is not None:
            arr = np.asarray(vectors, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[0] != len(docs):
                raise DimensionMismatchError(
                    f"expected {len(docs)} vectors, got an array of shape {tuple(arr.shape)}"
                )
        elif embedder is not None:
            arr = np.asarray(embedder.embed_documents([d.text for d in docs]), dtype=np.float32)
        else:
            arr = None

        with self._lock.read():
            storage, has_docs = self._storage, bool(self._ids)
        if arr is None:
            if storage is not None:
                raise NoVectorsError(
                    "this collection stores vectors: pass `vectors` or configure an embedder"
                )
            return None
        if storage is not None and arr.shape[1] != storage.dim:
            raise DimensionMismatchError(f"expected dimension {storage.dim}, got {arr.shape[1]}")
        if storage is None and has_docs:
            raise NoVectorsError(
                "this collection was created without vectors; vectors cannot be added later"
            )
        return arr

    def _apply_upsert(self, docs: Sequence[Document], vectors: FloatArray | None) -> None:
        """Caller holds the write lock. Documents and vectors are already validated."""
        start = len(self._ids)
        slots: Int64Array | None = None
        if vectors is not None:
            if self._storage is None:
                self._storage = VectorStorage(vectors.shape[1], self.config.metric, len(docs))
            slots = self._storage.append(vectors)
            if int(slots[0]) != start:  # pragma: no cover - invariant
                raise RuntimeError("vector storage is out of sync with the document table")
        for doc in docs:
            old = self._index_of.get(doc.id)
            if old is not None:
                self._remove(old)
            self._append(doc)
        if slots is not None:
            if self._graph is not None:
                for idx in slots.tolist():
                    self._graph.insert(idx)
            else:
                self._maybe_build_graph()

    def _append(self, doc: Document) -> int:
        idx = len(self._ids)
        self._ids.append(doc.id)
        self._texts.append(doc.text)
        self._metadata.append(doc.metadata)
        self._index_of[doc.id] = idx
        if self._lexical.add(doc.text) != idx or self._fields.add(doc.metadata) != idx:
            raise RuntimeError("indexes are out of sync")  # pragma: no cover - invariant
        self._live = grow(self._live, idx + 1, fill=False)
        self._live[idx] = True
        return idx

    def _remove(self, idx: int) -> None:
        self._live[idx] = False
        self._lexical.delete(idx)
        if self._index_of.get(self._ids[idx]) == idx:
            del self._index_of[self._ids[idx]]
        self._texts[idx] = ""
        self._metadata[idx] = {}

    def _maybe_build_graph(self) -> None:
        storage, cfg = self._storage, self.config
        if storage is None or self._graph is not None:
            return
        wanted = cfg.vector_index == "hnsw" or (
            cfg.vector_index == "auto" and len(storage) >= cfg.hnsw_build_threshold
        )
        if not wanted:
            return
        logger.info("building HNSW graph over %d vectors", len(storage))
        graph = HNSWIndex(
            storage,
            HNSWParams(cfg.hnsw_m, cfg.hnsw_ef_construction, cfg.hnsw_ef_search, cfg.hnsw_seed),
        )
        graph.build()
        self._graph = graph

    # -- search -----------------------------------------------------------------

    def resolve_mode(self, mode: SearchMode) -> SearchMode:
        """The mode that will actually run: hybrid needs vectors, else it falls back to lexical."""
        if mode == "hybrid" and self._storage is None:
            return "lexical"
        return mode

    def search(
        self,
        query: str | None = None,
        *,
        vector: ArrayLike | None = None,
        k: int = 10,
        mode: SearchMode = "hybrid",
        filter: Mapping[str, Any] | None = None,
        fusion: FusionMethod = "rrf",
        alpha: float = 0.5,
        rrf_k: int = 60,
        candidates: int | None = None,
        ef: int | None = None,
        diversity: float | None = None,
        explain: bool = False,
    ) -> SearchResults:
        """Search the collection.

        Args:
            query: Text query (required for lexical and hybrid search).
            vector: Query vector; used instead of embedding ``query``.
            k: Number of results.
            mode: ``"lexical"`` (BM25), ``"vector"`` or ``"hybrid"`` (both, fused).
            filter: Metadata filter (see :mod:`medina.filters`).
            fusion: ``"rrf"`` (reciprocal rank fusion) or ``"convex"`` (score blend).
            alpha: Weight of the vector side in fusion, 0..1 (0.5 = equal).
            rrf_k: RRF smoothing constant.
            candidates: Results to pull from each retriever before fusing
                (default ``max(k, 100)``).
            ef: HNSW beam width for this query.
            diversity: If set (0..1), rerank with maximal marginal relevance;
                higher values favour diverse results.
            explain: Attach per-retriever ranks, scores and BM25 term
                contributions to each hit.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        if mode not in get_args(SearchMode):
            raise ValueError(f"mode must be one of {get_args(SearchMode)}")
        if fusion not in get_args(FusionMethod):
            raise ValueError(f"fusion must be one of {get_args(FusionMethod)}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if diversity is not None and not 0.0 <= diversity <= 1.0:
            raise ValueError("diversity must be between 0 and 1")
        mode = self.resolve_mode(mode)
        if mode != "vector" and not query:
            raise ValueError(f"{mode} search needs a text query")

        query_vector = self._query_vector(query, vector) if mode != "lexical" else None
        pool = k if mode != "hybrid" and diversity is None else max(k, candidates or 100)

        with self._lock.read():
            allowed = self._allowed(filter)
            lexical: tuple[Int64Array, FloatArray] | None = None
            dense: tuple[Int64Array, FloatArray] | None = None
            plan: str | None = None
            if mode != "vector":
                assert query is not None
                lexical = self._lexical.search(query, pool, allowed)
            if mode != "lexical":
                assert query_vector is not None
                ids, sims, plan = self._vector_search(query_vector, pool, allowed, ef)
                dense = (ids, sims)

            ranked = self._fuse(mode, lexical, dense, fusion, alpha, rrf_k)
            if diversity is not None and len(ranked) > 1 and self._storage is not None:
                ranked = self._diversify(ranked, k, diversity)
            ranked = ranked[:k]

            lexical_rank = _ranks(lexical)
            dense_rank = _ranks(dense)
            hits = []
            for idx, score in ranked:
                explanation = None
                if explain:
                    explanation = self._explain(
                        idx, score, query, mode, plan, fusion, lexical_rank, dense_rank
                    )
                hits.append(
                    SearchHit(
                        id=self._ids[idx],
                        score=float(score),
                        text=self._texts[idx],
                        metadata=dict(self._metadata[idx]),
                        explanation=explanation,
                    )
                )
        return SearchResults(hits, mode=mode, plan=plan)

    def highlight(self, text: str, query: str) -> list[tuple[int, int]]:
        """Character spans of ``text`` that match terms of ``query``."""
        return self.analyzer.highlight_spans(text, query)

    def idf(self, term: str) -> float:
        """BM25 idf of an analyzed term."""
        return self._lexical.idf(term)

    def _query_vector(self, query: str | None, vector: ArrayLike | None) -> FloatArray:
        if vector is not None:
            return np.asarray(vector, dtype=np.float32)
        if self.embedder is None:
            raise NoVectorsError("no embedder is configured: pass `vector=` or use mode='lexical'")
        if not query:
            raise ValueError("vector search needs a query text or a query vector")
        if isinstance(self.embedder, TrainableEmbedder) and not self.embedder.is_fitted:
            raise NoVectorsError("the embedder is not fitted yet: add documents first")
        return np.asarray(self.embedder.embed_query(query), dtype=np.float32)

    def _allowed(self, flt: Mapping[str, Any] | None) -> BoolArray:
        size = len(self._ids)
        mask: BoolArray = self._live[:size].copy()
        if flt:
            mask &= self._fields.evaluate(flt, size)
        return mask

    def _vector_search(
        self, query: FloatArray, k: int, allowed: BoolArray, ef: int | None
    ) -> tuple[Int64Array, FloatArray, str]:
        storage = self._storage
        if storage is None:
            if not self._ids:
                return np.empty(0, np.int64), np.empty(0, np.float32), "exact"
            raise NoVectorsError("this collection has no vectors")
        q = storage.prepare(query)[0]
        n_allowed = int(allowed.sum())
        # A zero query (e.g. LSA saw none of its words) has no cosine direction:
        # return nothing rather than an arbitrary order.
        if n_allowed == 0 or (self.config.metric == "cosine" and not q.any()):
            return np.empty(0, np.int64), np.empty(0, np.float32), "exact"
        mask = None if n_allowed == len(storage) else allowed
        graph = self._graph
        if graph is None or n_allowed <= self.config.exact_search_threshold:
            ids, dists = exact_search(storage, q, k, allowed=mask, prepared=True)
            plan = "exact"
        else:
            ids, dists = graph.search(q, k, ef=ef, allowed=mask, prepared=True)
            plan = "hnsw"
        return ids, storage.to_similarity(dists), plan

    def _fuse(
        self,
        mode: SearchMode,
        lexical: tuple[Int64Array, FloatArray] | None,
        dense: tuple[Int64Array, FloatArray] | None,
        fusion: FusionMethod,
        alpha: float,
        rrf_k: int,
    ) -> list[tuple[int, float]]:
        if mode == "lexical":
            assert lexical is not None
            return list(zip(lexical[0].tolist(), lexical[1].tolist(), strict=True))
        if mode == "vector":
            assert dense is not None
            return list(zip(dense[0].tolist(), dense[1].tolist(), strict=True))
        assert lexical is not None
        assert dense is not None
        if fusion == "rrf":
            fused = reciprocal_rank_fusion(
                [lexical[0].tolist(), dense[0].tolist()],
                k=rrf_k,
                weights=[2.0 * (1.0 - alpha), 2.0 * alpha],
            )
        else:
            fused = convex_combination(
                (lexical[0].tolist(), lexical[1]), (dense[0].tolist(), dense[1]), alpha
            )
        return sorted(fused.items(), key=lambda item: (-item[1], item[0]))

    def _diversify(
        self, ranked: list[tuple[int, float]], k: int, diversity: float
    ) -> list[tuple[int, float]]:
        assert self._storage is not None
        ids = np.fromiter((i for i, _ in ranked), dtype=np.int64, count=len(ranked))
        vectors = self._storage.get(ids)
        if self.config.metric != "cosine":
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.maximum(norms, np.float32(1e-12))
        relevance = min_max(np.asarray([s for _, s in ranked], dtype=np.float32))
        order = maximal_marginal_relevance(
            relevance, vectors @ vectors.T, k, lambda_=1.0 - diversity
        )
        return [ranked[i] for i in order]

    def _explain(
        self,
        idx: int,
        score: float,
        query: str | None,
        mode: SearchMode,
        plan: str | None,
        fusion: FusionMethod,
        lexical_rank: dict[int, tuple[int, float]],
        dense_rank: dict[int, tuple[int, float]],
    ) -> dict[str, Any]:
        out: dict[str, Any] = {"mode": mode, "plan": plan}
        if mode != "vector":
            rank = lexical_rank.get(idx)
            out["lexical"] = (
                None
                if rank is None
                else {
                    "rank": rank[0],
                    "score": rank[1],
                    "terms": self._lexical.explain(idx, query or ""),
                }
            )
        if mode != "lexical":
            rank = dense_rank.get(idx)
            out["vector"] = None if rank is None else {"rank": rank[0], "similarity": rank[1]}
        if mode == "hybrid":
            out["fusion"] = {"method": fusion, "score": score}
        return out

    # -- persistence --------------------------------------------------------------

    def save(self, path: str | Path, *, fsync: bool = True) -> None:
        """Write the collection to directory ``path``.

        Every file is written atomically and ``manifest.json`` is written last,
        so a directory with a manifest is always complete.
        """
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        with self._lock.read():
            components: list[str] = []
            with atomic_write(directory / "documents.jsonl", fsync=fsync) as handle:
                for i, doc_id in enumerate(self._ids):
                    record = (
                        {"id": doc_id, "text": self._texts[i], "metadata": self._metadata[i]}
                        if self._live[i]
                        else None
                    )
                    handle.write(json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n")

            parts: list[tuple[str, tuple[dict[str, Any], dict[str, Any]]]] = [
                ("lexical", self._lexical.to_state())
            ]
            if self._storage is not None:
                parts.append(("vectors", self._storage.to_state()))
            if self._graph is not None:
                parts.append(("graph", self._graph.to_state()))
            if isinstance(self.embedder, StatefulEmbedder):
                parts.append(("embedder", self.embedder.to_state()))
            for part, (arrays, meta) in parts:
                write_npz(directory / f"{part}.npz", arrays, fsync=fsync)
                write_json(directory / f"{part}.json", meta, fsync=fsync)
                components.append(part)

            write_json(
                directory / "manifest.json",
                {
                    "format": FORMAT_VERSION,
                    "name": self.name,
                    "config": self.config.to_dict(),
                    "size": len(self._ids),
                    "components": components,
                },
                fsync=fsync,
            )

    @classmethod
    def load(cls, path: str | Path, *, embedder: Embedder | None = None) -> Collection:
        """Load a collection written by :meth:`save`.

        Pass ``embedder`` if the collection uses a custom embedder that cannot
        be rebuilt from its spec.
        """
        directory = Path(path)
        manifest = read_json(directory / "manifest.json")
        if manifest.get("format") != FORMAT_VERSION:
            raise ValueError(f"unsupported collection format {manifest.get('format')!r}")
        config = CollectionConfig.from_dict(manifest["config"])
        if embedder is None and (config.embedder or {}).get("type") == "custom":
            raise ValueError("this collection uses a custom embedder: pass it to load()")
        collection = cls(config, embedder=embedder, name=manifest["name"])
        components = set(manifest["components"])

        def state(part: str) -> tuple[dict[str, Any], dict[str, Any]]:
            return read_npz(directory / f"{part}.npz"), read_json(directory / f"{part}.json")

        with open(directory / "documents.jsonl", encoding="utf-8") as handle:
            for i, line in enumerate(handle):
                record = json.loads(line)
                if record is None:
                    collection._ids.append("")
                    collection._texts.append("")
                    collection._metadata.append({})
                else:
                    collection._ids.append(record["id"])
                    collection._texts.append(record["text"])
                    collection._metadata.append(record["metadata"])
                    collection._index_of[record["id"]] = i
                collection._fields.add(collection._metadata[-1])

        size = len(collection._ids)
        if size != manifest["size"]:
            raise ValueError("documents.jsonl does not match the manifest")
        collection._lexical = LexicalIndex.from_state(*state("lexical"))
        collection._live = np.zeros(max(size, 1), dtype=bool)
        if collection._index_of:
            collection._live[np.fromiter(collection._index_of.values(), dtype=np.int64)] = True
        if "vectors" in components:
            collection._storage = VectorStorage.from_state(*state("vectors"))
        if "graph" in components and collection._storage is not None:
            collection._graph = HNSWIndex.from_state(collection._storage, *state("graph"))
        if "embedder" in components and isinstance(collection.embedder, StatefulEmbedder):
            collection.embedder.load_state(*state("embedder"))
        return collection


def _ranks(result: tuple[Int64Array, FloatArray] | None) -> dict[int, tuple[int, float]]:
    if result is None:
        return {}
    return {
        int(i): (rank, float(s))
        for rank, (i, s) in enumerate(zip(result[0].tolist(), result[1].tolist(), strict=True), 1)
    }


def _check_json(value: Any, path: str) -> None:
    """Metadata must survive a JSON round trip (it is logged and snapshotted as JSON)."""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidDocumentError(f"{path}: NaN and infinity are not allowed")
        return
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _check_json(item, f"{path}[{i}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise InvalidDocumentError(f"{path}: keys must be strings")
            _check_json(item, f"{path}.{key}")
        return
    raise InvalidDocumentError(f"{path}: {type(value).__name__} values cannot be stored")
