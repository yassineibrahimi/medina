"""An appendable inverted index with Okapi BM25 ranking.

Layout
------
* **Postings**: for every term, two growable ``array('i')`` buffers hold the ids
  of the documents containing it and the term frequency in each. Appending is
  amortized O(1), and at query time ``np.frombuffer`` gives a zero-copy NumPy
  view, so scoring a term is one vectorized expression over its postings.
* **Forward index**: for every document, its sorted term ids and frequencies.
  It is used to keep collection statistics exact when a document is deleted
  and to explain a score term by term.
* **Deletes** are tombstones: postings keep the document, but it is masked out
  at query time and removed from ``N``, ``df`` and the average length, so BM25
  statistics always describe the live collection.

Scoring
-------
``score(d, q) = Σ_t qtf(t) · idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))``
with Lucene's non-negative ``idf(t) = ln(1 + (N − df + 0.5) / (df + 0.5))``.
"""

from __future__ import annotations

import math
from array import array
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from medina._types import BoolArray, FloatArray, Int32Array, Int64Array
from medina._utils import grow, top_k_indices
from medina.analysis import Analyzer

if array("i").itemsize != 4:  # pragma: no cover - every mainstream platform has 32-bit C ints
    raise ImportError("medina needs a platform where a C int is 32 bits")


@dataclass(frozen=True)
class BM25Params:
    """BM25 free parameters.

    ``k1`` sets how quickly repeated occurrences of a term stop adding score;
    ``b`` sets how strongly long documents are penalized (0 = not at all).
    """

    k1: float = 1.2
    b: float = 0.75

    def __post_init__(self) -> None:
        if self.k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not 0.0 <= self.b <= 1.0:
            raise ValueError("b must be between 0 and 1")


def bm25_idf(n_docs: int, df: int) -> float:
    """Lucene's BM25 inverse document frequency. Never negative."""
    return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))


def _empty() -> tuple[Int64Array, FloatArray]:
    return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)


class LexicalIndex:
    """Inverted index over a sequence of documents numbered 0, 1, 2, …

    Documents are only ever appended; :meth:`add` returns the new document's
    number. This class is not thread-safe by itself; :class:`~medina.Collection`
    serializes writers and lets readers run concurrently.
    """

    def __init__(self, analyzer: Analyzer | None = None, params: BM25Params | None = None) -> None:
        self.analyzer = analyzer if analyzer is not None else Analyzer()
        self.params = params if params is not None else BM25Params()
        self._vocab: dict[str, int] = {}
        self._terms: list[str] = []
        self._post_docs: list[array[int]] = []
        self._post_tfs: list[array[int]] = []
        self._df: list[int] = []
        self._doc_len: FloatArray = np.zeros(0, dtype=np.float32)
        self._live: BoolArray = np.zeros(0, dtype=bool)
        self._fwd_terms: list[Int32Array] = []
        self._fwd_tfs: list[Int32Array] = []
        self._size = 0
        self._n_live = 0
        self._total_len = 0.0
        self._version = 0
        self._norm_cache: tuple[int, FloatArray] | None = None

    # -- size and statistics ------------------------------------------------

    def __len__(self) -> int:
        """Number of live documents."""
        return self._n_live

    @property
    def size(self) -> int:
        """Number of document slots, deleted ones included."""
        return self._size

    @property
    def vocabulary_size(self) -> int:
        return len(self._terms)

    @property
    def avg_doc_length(self) -> float:
        return self._total_len / self._n_live if self._n_live else 0.0

    def idf(self, term: str) -> float:
        """BM25 idf of an already-analyzed term (0 if absent)."""
        tid = self._vocab.get(term)
        if tid is None or self._df[tid] <= 0:
            return 0.0
        return bm25_idf(self._n_live, self._df[tid])

    def stats(self) -> dict[str, Any]:
        return {
            "documents": self._n_live,
            "deleted": self._size - self._n_live,
            "terms": len(self._terms),
            "postings": sum(len(p) for p in self._post_docs),
            "avg_doc_length": round(self.avg_doc_length, 3),
        }

    # -- writes ---------------------------------------------------------------

    def add(self, text: str) -> int:
        """Index ``text`` as the next document and return its number."""
        terms = self.analyzer.analyze(text)
        idx = self._size
        counts: dict[int, int] = {}
        vocab = self._vocab
        for term in terms:
            tid = vocab.get(term)
            if tid is None:
                tid = len(self._terms)
                vocab[term] = tid
                self._terms.append(term)
                self._post_docs.append(array("i"))
                self._post_tfs.append(array("i"))
                self._df.append(0)
            counts[tid] = counts.get(tid, 0) + 1

        for tid, tf in counts.items():
            self._post_docs[tid].append(idx)
            self._post_tfs[tid].append(tf)
            self._df[tid] += 1

        tids = np.fromiter(counts.keys(), dtype=np.int32, count=len(counts))
        tfs = np.fromiter(counts.values(), dtype=np.int32, count=len(counts))
        order = np.argsort(tids)
        self._fwd_terms.append(tids[order])
        self._fwd_tfs.append(tfs[order])

        self._doc_len = grow(self._doc_len, idx + 1)
        self._live = grow(self._live, idx + 1, fill=False)
        self._doc_len[idx] = len(terms)
        self._live[idx] = True
        self._size += 1
        self._n_live += 1
        self._total_len += len(terms)
        self._version += 1
        return idx

    def delete(self, idx: int) -> bool:
        """Tombstone document ``idx``. Returns ``False`` if it was not live."""
        if not 0 <= idx < self._size or not self._live[idx]:
            return False
        self._live[idx] = False
        self._n_live -= 1
        self._total_len -= float(self._doc_len[idx])
        for tid in self._fwd_terms[idx].tolist():
            self._df[tid] -= 1
        self._version += 1
        return True

    # -- reads ----------------------------------------------------------------

    def search(
        self, query: str, k: int = 10, allowed: BoolArray | None = None
    ) -> tuple[Int64Array, FloatArray]:
        """Top-``k`` documents for ``query`` as ``(doc ids, BM25 scores)``, best first.

        ``allowed`` (a boolean mask over document numbers) restricts the
        candidates, which is how metadata filters are applied.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        query_terms = self._query_terms(query)
        if not query_terms or self._n_live == 0:
            return _empty()
        scores = self._scores(query_terms)
        mask = self._live[: self._size] & (scores > 0)
        if allowed is not None:
            mask &= allowed[: self._size]
        candidates = np.flatnonzero(mask)
        if candidates.size == 0:
            return _empty()
        ids = candidates[top_k_indices(scores[candidates], k)].astype(np.int64)
        return ids, scores[ids]

    def score_all(self, query: str) -> FloatArray:
        """BM25 score of every document slot (deleted slots included)."""
        query_terms = self._query_terms(query)
        if not query_terms or self._n_live == 0:
            return np.zeros(self._size, dtype=np.float32)
        return self._scores(query_terms)

    def explain(self, idx: int, query: str) -> dict[str, float]:
        """Per-term BM25 contributions to the score of document ``idx``."""
        if not 0 <= idx < self._size or not self._live[idx]:
            return {}
        tids, tfs = self._fwd_terms[idx], self._fwd_tfs[idx]
        norm = float(self._length_norm()[idx])
        k1 = self.params.k1
        out: dict[str, float] = {}
        for tid, qtf in self._query_terms(query).items():
            pos = int(np.searchsorted(tids, tid))
            if pos < tids.size and tids[pos] == tid:
                tf = float(tfs[pos])
                idf = bm25_idf(self._n_live, self._df[tid])
                out[self._terms[tid]] = qtf * idf * tf * (k1 + 1.0) / (tf + norm)
        return out

    # -- internals --------------------------------------------------------------

    def _query_terms(self, query: str) -> Counter[int]:
        counts: Counter[int] = Counter()
        for term in self.analyzer.analyze(query):
            tid = self._vocab.get(term)
            if tid is not None:
                counts[tid] += 1
        return counts

    def _length_norm(self) -> FloatArray:
        """``k1 · (1 − b + b·|d|/avgdl)`` for every slot, cached until the next write."""
        cached = self._norm_cache
        if cached is not None and cached[0] == self._version:
            return cached[1]
        k1, b = self.params.k1, self.params.b
        avgdl = self._total_len / self._n_live if self._n_live and self._total_len > 0 else 1.0
        norm = (k1 * (1.0 - b + b * self._doc_len[: self._size] / avgdl)).astype(np.float32)
        self._norm_cache = (self._version, norm)
        return norm

    def _scores(self, query_terms: Counter[int]) -> FloatArray:
        # Term-at-a-time accumulation. The postings views below must not outlive
        # this call: array('i') refuses to grow while a buffer view exists, and
        # writers only run when no reader is active.
        n_live, k1 = self._n_live, self.params.k1
        norm = self._length_norm()
        scores = np.zeros(self._size, dtype=np.float32)
        for tid, qtf in query_terms.items():
            df = self._df[tid]
            if df <= 0:
                continue
            weight = np.float32(qtf * bm25_idf(n_live, df) * (k1 + 1.0))
            ids = np.frombuffer(self._post_docs[tid], dtype=np.int32)
            tf = np.frombuffer(self._post_tfs[tid], dtype=np.int32).astype(np.float32)
            # Within one term's postings every document appears once, so fancy-index
            # accumulation is exact here.
            scores[ids] += weight * tf / (tf + norm[ids])
        return scores

    # -- persistence ------------------------------------------------------------

    def to_state(self) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
        """Arrays and JSON-able metadata that :meth:`from_state` can rebuild from."""
        post_ptr = np.zeros(len(self._post_docs) + 1, dtype=np.int64)
        np.cumsum([len(p) for p in self._post_docs], out=post_ptr[1:])
        fwd_ptr = np.zeros(self._size + 1, dtype=np.int64)
        np.cumsum([t.size for t in self._fwd_terms], out=fwd_ptr[1:])
        arrays: dict[str, NDArray[Any]] = {
            "post_ptr": post_ptr,
            "post_docs": np.frombuffer(b"".join(p.tobytes() for p in self._post_docs), np.int32),
            "post_tfs": np.frombuffer(b"".join(p.tobytes() for p in self._post_tfs), np.int32),
            "df": np.asarray(self._df, dtype=np.int32),
            "doc_len": self._doc_len[: self._size].copy(),
            "live": self._live[: self._size].copy(),
            "fwd_ptr": fwd_ptr,
            "fwd_terms": _concat(self._fwd_terms),
            "fwd_tfs": _concat(self._fwd_tfs),
        }
        meta = {
            "terms": self._terms,
            "params": asdict(self.params),
            "analyzer": self.analyzer.config(),
            "size": self._size,
        }
        return arrays, meta

    @classmethod
    def from_state(cls, arrays: dict[str, NDArray[Any]], meta: dict[str, Any]) -> LexicalIndex:
        index = cls(Analyzer.from_config(meta["analyzer"]), BM25Params(**meta["params"]))
        terms: list[str] = list(meta["terms"])
        index._terms = terms
        index._vocab = {term: i for i, term in enumerate(terms)}
        ptr = arrays["post_ptr"]
        docs = np.ascontiguousarray(arrays["post_docs"], dtype=np.int32)
        tfs = np.ascontiguousarray(arrays["post_tfs"], dtype=np.int32)
        for t in range(len(terms)):
            lo, hi = int(ptr[t]), int(ptr[t + 1])
            d, f = array("i"), array("i")
            d.frombytes(docs[lo:hi].tobytes())
            f.frombytes(tfs[lo:hi].tobytes())
            index._post_docs.append(d)
            index._post_tfs.append(f)
        index._df = [int(x) for x in arrays["df"]]

        size = int(meta["size"])
        index._size = size
        index._doc_len = np.array(arrays["doc_len"], dtype=np.float32)
        index._live = np.array(arrays["live"], dtype=bool)
        fwd_ptr = arrays["fwd_ptr"]
        fwd_terms = np.asarray(arrays["fwd_terms"], dtype=np.int32)
        fwd_tfs = np.asarray(arrays["fwd_tfs"], dtype=np.int32)
        for i in range(size):
            lo, hi = int(fwd_ptr[i]), int(fwd_ptr[i + 1])
            index._fwd_terms.append(fwd_terms[lo:hi].copy())
            index._fwd_tfs.append(fwd_tfs[lo:hi].copy())
        live = index._live[:size]
        index._n_live = int(live.sum())
        index._total_len = float(index._doc_len[:size][live].sum(dtype=np.float64))
        return index


def _concat(chunks: list[Int32Array]) -> Int32Array:
    return np.concatenate(chunks).astype(np.int32) if chunks else np.zeros(0, dtype=np.int32)
