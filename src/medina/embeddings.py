"""Embedders turn text into dense vectors.

Three are built in:

* :class:`LSAEmbedder`: latent semantic analysis (TF-IDF + truncated SVD),
  implemented from scratch with randomized SVD. It is fitted on your own
  corpus, needs no download and no GPU, so it works offline and in CI.
* :class:`SentenceTransformerEmbedder`: any sentence-transformers model, for
  example BGE, E5 or MiniLM (``pip install "medina-search[transformers]"``).
* :class:`OpenAIEmbedder`: any OpenAI-compatible ``/embeddings`` endpoint
  (OpenAI, Qwen/DashScope, Jina, Ollama, vLLM, …).

Embedders are described by a JSON *spec*, for example
``{"type": "lsa", "dim": 256}``, which is stored with a collection so it can be
rebuilt on load. Secrets are never stored: the OpenAI embedder keeps only the
*name* of the environment variable that holds the key.
"""

from __future__ import annotations

import base64
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import httpx
import numpy as np
from numpy.typing import NDArray

from medina._types import FloatArray
from medina.analysis import Analyzer


@runtime_checkable
class Embedder(Protocol):
    """Anything that maps documents and queries into the same vector space."""

    def embed_documents(self, texts: Sequence[str]) -> FloatArray: ...

    def embed_query(self, text: str) -> FloatArray: ...


@runtime_checkable
class TrainableEmbedder(Embedder, Protocol):
    """An embedder that must be fitted on a corpus before use (LSA)."""

    @property
    def is_fitted(self) -> bool: ...

    def fit(self, texts: Sequence[str]) -> None: ...


@runtime_checkable
class StatefulEmbedder(Embedder, Protocol):
    """An embedder whose learned state is saved with the collection."""

    def to_state(self) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]: ...

    def load_state(self, arrays: dict[str, NDArray[Any]], meta: dict[str, Any]) -> None: ...


def _l2_normalize(x: NDArray[Any]) -> FloatArray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    unit: FloatArray = (x / np.maximum(norms, np.float32(1e-12))).astype(np.float32)
    return unit


# --------------------------------------------------------------------------- LSA


def randomized_svd(
    matrix: Any,
    rank: int,
    *,
    oversample: int = 10,
    power_iterations: int = 4,
    seed: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Truncated SVD by random projection (Halko, Martinsson & Tropp, 2011).

    Works with dense arrays and SciPy sparse matrices. Projects the matrix onto
    ``rank + oversample`` random directions, sharpens the subspace with a few
    power iterations (re-orthonormalized with QR for numerical stability),
    then takes an exact SVD of the small projected matrix. Returns
    ``(U, S, Vt)`` with ``rank`` components.
    """
    n_rows, n_cols = matrix.shape
    rank = min(rank, n_rows, n_cols)
    width = min(rank + oversample, n_rows, n_cols)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((n_cols, width))
    q, _ = np.linalg.qr(np.asarray(matrix @ omega))
    for _ in range(power_iterations):
        z, _ = np.linalg.qr(np.asarray(matrix.T @ q))
        q, _ = np.linalg.qr(np.asarray(matrix @ z))
    b = np.asarray(matrix.T @ q).T  # (width, n_cols) == Qᵀ·A
    u_small, s, vt = np.linalg.svd(b, full_matrices=False)
    u = q @ u_small
    return u[:, :rank], s[:rank], vt[:rank]


class LSAEmbedder:
    """Latent semantic analysis: TF-IDF vectors projected onto their top singular directions.

    Documents become ``tfidf(d) · Vᵀ`` (equal to ``U·Σ`` for the training set),
    and queries are "folded in" the same way, so both live in one
    ``dim``-dimensional space where cosine similarity captures co-occurrence
    ("topic") similarity that pure keyword matching misses.

    Args:
        dim: Number of latent dimensions (clamped to the corpus size).
        language: Analyzer language (shares stemming and stopwords with BM25).
        min_df: Ignore terms that appear in fewer documents than this.
        seed: Seed for the randomized SVD.
    """

    def __init__(
        self, dim: int = 256, *, language: str = "en", min_df: int = 2, seed: int = 0
    ) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.target_dim = dim
        self.language = language
        self.min_df = min_df
        self.seed = seed
        self.analyzer = Analyzer(language)
        self._vocab: dict[str, int] = {}
        self._idf: FloatArray | None = None
        self._components: FloatArray | None = None  # (dim, vocab)
        self._by_term: FloatArray | None = None  # (vocab, dim): row t is term t's direction

    @property
    def spec(self) -> dict[str, Any]:
        return {
            "type": "lsa",
            "dim": self.target_dim,
            "language": self.language,
            "min_df": self.min_df,
            "seed": self.seed,
        }

    @property
    def is_fitted(self) -> bool:
        return self._components is not None

    @property
    def dim(self) -> int:
        return int(self._components.shape[0]) if self._components is not None else self.target_dim

    def fit(self, texts: Sequence[str]) -> None:
        """Learn the vocabulary, idf weights and latent directions from ``texts``."""
        docs = [self.analyzer.analyze(t) for t in texts]
        df: Counter[str] = Counter()
        for terms in docs:
            df.update(set(terms))
        min_df = self.min_df if sum(1 for c in df.values() if c >= self.min_df) >= 2 else 1
        vocab_terms = sorted(t for t, c in df.items() if c >= min_df)
        if len(vocab_terms) < 2 or len(docs) < 2:
            raise ValueError("LSA needs at least two documents sharing at least two terms")
        self._vocab = {t: i for i, t in enumerate(vocab_terms)}
        n = len(docs)
        df_arr = np.array([df[t] for t in vocab_terms], dtype=np.float64)
        self._idf = (np.log((1.0 + n) / (1.0 + df_arr)) + 1.0).astype(np.float32)
        matrix = self._tfidf(docs)
        rank = max(1, min(self.target_dim, n - 1, len(vocab_terms) - 1))
        _, _, vt = randomized_svd(matrix, rank, seed=self.seed)
        self._set_components(vt)

    def _set_components(self, components: NDArray[Any]) -> None:
        self._components = np.ascontiguousarray(components, dtype=np.float32)
        self._by_term = np.ascontiguousarray(self._components.T)

    def embed_documents(self, texts: Sequence[str]) -> FloatArray:
        if self._components is None or self._by_term is None or self._idf is None:
            raise RuntimeError("LSAEmbedder is not fitted; call fit() first")
        docs = [self.analyzer.analyze(t) for t in texts]
        if len(docs) > 32:  # big batches: one sparse matrix product
            return _l2_normalize(np.asarray(self._tfidf(docs) @ self._by_term))
        # Small batches (queries): gather the rows of the few terms present. This
        # skips building a SciPy matrix, which dominates the cost of one query.
        out = np.zeros((len(docs), self.dim), dtype=np.float32)
        for i, terms in enumerate(docs):
            counts = Counter(self._vocab[t] for t in terms if t in self._vocab)
            if counts:
                ids = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
                tf = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
                weights = (1.0 + np.log(tf)) * self._idf[ids]
                weights /= np.linalg.norm(weights)
                out[i] = weights @ self._by_term[ids]
        return _l2_normalize(out)

    def embed_query(self, text: str) -> FloatArray:
        vector: FloatArray = self.embed_documents([text])[0]
        return vector

    def _tfidf(self, docs: Sequence[Sequence[str]]) -> Any:
        """Sparse, L2-normalized TF-IDF rows with sublinear term frequency."""
        from scipy.sparse import csr_matrix

        assert self._idf is not None
        indptr = [0]
        indices: list[int] = []
        values: list[float] = []
        for terms in docs:
            counts = Counter(self._vocab[t] for t in terms if t in self._vocab)
            for tid, tf in counts.items():
                indices.append(tid)
                values.append((1.0 + np.log(tf)) * float(self._idf[tid]))
            indptr.append(len(indices))
        matrix = csr_matrix(
            (np.asarray(values, dtype=np.float32), np.asarray(indices), np.asarray(indptr)),
            shape=(len(docs), len(self._vocab)),
        )
        norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        return csr_matrix(matrix.multiply(1.0 / norms[:, None]))

    def to_state(self) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
        if self._components is None or self._idf is None:
            return {}, {"fitted": False}
        terms = sorted(self._vocab, key=self._vocab.__getitem__)
        return (
            {"idf": self._idf, "components": self._components},
            {"fitted": True, "terms": terms},
        )

    def load_state(self, arrays: dict[str, NDArray[Any]], meta: dict[str, Any]) -> None:
        if not meta.get("fitted"):
            return
        self._vocab = {t: i for i, t in enumerate(meta["terms"])}
        self._idf = np.asarray(arrays["idf"], dtype=np.float32)
        self._set_components(arrays["components"])


# --------------------------------------------------------- sentence-transformers


class SentenceTransformerEmbedder:
    """Wraps a sentence-transformers model.

    Many retrieval models expect instruction prefixes: E5 uses
    ``query_prefix="query: "`` / ``document_prefix="passage: "``; BGE v1.5
    works without them. Vectors are L2-normalized.
    """

    def __init__(
        self,
        model: str = "BAAI/bge-small-en-v1.5",
        *,
        query_prefix: str = "",
        document_prefix: str = "",
        batch_size: int = 64,
        device: str | None = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(
                'sentence-transformers is not installed: pip install "medina-search[transformers]"'
            ) from exc
        self.model_name = model
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.batch_size = batch_size
        self._model = SentenceTransformer(model, device=device)

    @property
    def spec(self) -> dict[str, Any]:
        return {
            "type": "sentence-transformers",
            "model": self.model_name,
            "query_prefix": self.query_prefix,
            "document_prefix": self.document_prefix,
        }

    def _encode(self, texts: Sequence[str]) -> FloatArray:
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> FloatArray:
        return self._encode([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> FloatArray:
        vector: FloatArray = self._encode([self.query_prefix + text])[0]
        return vector


# ------------------------------------------------------------ OpenAI-compatible


class OpenAIEmbedder:
    """Calls an OpenAI-compatible ``POST {base_url}/embeddings`` endpoint.

    The API key is read from the environment variable named by
    ``api_key_env`` and is never written to disk.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        batch_size: int = 64,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.batch_size = batch_size
        headers = {}
        api_key = os.environ.get(api_key_env)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(timeout=timeout, headers=headers, transport=transport)

    @property
    def spec(self) -> dict[str, Any]:
        return {
            "type": "openai",
            "model": self.model,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
        }

    def embed_documents(self, texts: Sequence[str]) -> FloatArray:
        chunks: list[FloatArray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            response = self._client.post(
                f"{self.base_url}/embeddings",
                json={"model": self.model, "input": batch},
            )
            response.raise_for_status()
            items = sorted(response.json()["data"], key=lambda item: item["index"])
            chunks.append(np.stack([_decode_embedding(item["embedding"]) for item in items]))
        if not chunks:
            return np.zeros((0, 0), dtype=np.float32)
        return _l2_normalize(np.concatenate(chunks))

    def embed_query(self, text: str) -> FloatArray:
        vector: FloatArray = self.embed_documents([text])[0]
        return vector


def _decode_embedding(value: str | list[float]) -> FloatArray:
    """Embeddings arrive as base64 float32 (if the server honours it) or a JSON list."""
    if isinstance(value, str):
        return np.frombuffer(base64.b64decode(value), dtype="<f4").astype(np.float32)
    return np.asarray(value, dtype=np.float32)


# --------------------------------------------------------------------- factory


def embedder_from_spec(spec: Mapping[str, Any] | None) -> Embedder | None:
    """Build an embedder from its JSON description (``None`` → no embedder)."""
    if not spec:
        return None
    kind = spec.get("type", "none")
    if kind == "none":
        return None
    if kind == "lsa":
        return LSAEmbedder(
            int(spec.get("dim", 256)),
            language=spec.get("language", "en"),
            min_df=int(spec.get("min_df", 2)),
            seed=int(spec.get("seed", 0)),
        )
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(
            spec.get("model", "BAAI/bge-small-en-v1.5"),
            query_prefix=spec.get("query_prefix", ""),
            document_prefix=spec.get("document_prefix", ""),
        )
    if kind == "openai":
        if not spec.get("model"):
            raise ValueError("the openai embedder needs a 'model'")
        return OpenAIEmbedder(
            spec["model"],
            base_url=spec.get("base_url", "https://api.openai.com/v1"),
            api_key_env=spec.get("api_key_env", "OPENAI_API_KEY"),
        )
    if kind == "custom":
        raise ValueError(
            "a custom embedder cannot be rebuilt from its spec: pass the object itself"
        )
    raise ValueError(f"unknown embedder type {kind!r}")


def embedder_spec(embedder: Embedder | None) -> dict[str, Any] | None:
    """The JSON spec of an embedder, ``{"type": "custom"}`` if it has none."""
    if embedder is None:
        return None
    spec = getattr(embedder, "spec", None)
    return dict(spec) if isinstance(spec, Mapping) else {"type": "custom"}
