from __future__ import annotations

import base64
import json
import sys
import types

import httpx
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse import random as sparse_random

from medina.embeddings import (
    LSAEmbedder,
    OpenAIEmbedder,
    SentenceTransformerEmbedder,
    embedder_from_spec,
    embedder_spec,
    randomized_svd,
)

CORPUS = [
    "the cat sat on the mat",
    "a cat and a kitten play",
    "dogs and puppies play outside",
    "the dog chased the cat",
    "stock markets fell sharply today",
    "investors sold shares as markets fell",
    "central banks raised interest rates",
    "interest rates and inflation worry investors",
]


def test_randomized_svd_matches_exact_svd() -> None:
    rng = np.random.default_rng(0)
    u, _ = np.linalg.qr(rng.standard_normal((200, 40)))
    v, _ = np.linalg.qr(rng.standard_normal((120, 40)))
    spectrum = 10.0 * 0.8 ** np.arange(40)
    matrix = (u * spectrum) @ v.T
    _, s, vt = randomized_svd(matrix, 10, seed=1)
    exact = np.linalg.svd(matrix, compute_uv=False)[:10]
    assert s == pytest.approx(exact, rel=1e-6)
    assert vt.shape == (10, 120)
    _, s_sparse, _ = randomized_svd(csr_matrix(matrix), 10, seed=1)  # sparse code path
    assert s_sparse == pytest.approx(exact, rel=1e-6)


def test_randomized_svd_on_a_flat_spectrum_is_close() -> None:
    # Random sparse matrices have nearly equal singular values, the hardest case
    # for random projection; power iterations still get within a few percent.
    sparse = sparse_random(300, 500, density=0.02, random_state=3, format="csr")
    _, s, _ = randomized_svd(sparse, 5, power_iterations=8)
    exact = np.linalg.svd(sparse.toarray(), compute_uv=False)[:5]
    assert s == pytest.approx(exact, rel=0.03)
    assert np.all(s <= exact + 1e-9)  # projections never overestimate


def test_lsa_groups_related_documents() -> None:
    lsa = LSAEmbedder(dim=2, min_df=1)
    assert not lsa.is_fitted and lsa.dim == 2
    lsa.fit(CORPUS)
    vectors = lsa.embed_documents(CORPUS)
    assert vectors.shape == (8, 2)
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(np.ones(8), abs=1e-5)
    query = lsa.embed_query("kitten and cat")
    sims = vectors @ query
    assert set(np.argsort(-sims)[:3].tolist()) <= {0, 1, 2, 3}


def test_lsa_dimension_is_clamped_and_errors() -> None:
    lsa = LSAEmbedder(dim=500, min_df=1)
    lsa.fit(CORPUS)
    assert lsa.dim == len(CORPUS) - 1
    with pytest.raises(RuntimeError):
        LSAEmbedder().embed_query("not fitted")
    with pytest.raises(ValueError):
        LSAEmbedder().fit(["only one document"])
    with pytest.raises(ValueError):
        LSAEmbedder(dim=0)


def test_lsa_state_round_trip() -> None:
    lsa = LSAEmbedder(dim=3, min_df=1, seed=5)
    lsa.fit(CORPUS)
    arrays, meta = lsa.to_state()
    clone = LSAEmbedder(dim=3, min_df=1, seed=5)
    clone.load_state(arrays, json.loads(json.dumps(meta)))
    assert clone.embed_documents(CORPUS) == pytest.approx(lsa.embed_documents(CORPUS), abs=1e-6)
    empty = LSAEmbedder()
    empty.load_state(*LSAEmbedder().to_state())
    assert not empty.is_fitted


def test_specs_round_trip() -> None:
    lsa = embedder_from_spec({"type": "lsa", "dim": 16, "language": "fr"})
    assert isinstance(lsa, LSAEmbedder) and lsa.spec["language"] == "fr"
    assert embedder_from_spec(None) is None
    assert embedder_from_spec({"type": "none"}) is None
    with pytest.raises(ValueError):
        embedder_from_spec({"type": "openai"})
    with pytest.raises(ValueError):
        embedder_from_spec({"type": "word2vec"})
    assert embedder_spec(None) is None
    assert embedder_spec(object()) == {"type": "custom"}  # type: ignore[arg-type]


def test_sentence_transformer_wrapper(monkeypatch) -> None:
    calls: list[list[str]] = []

    class FakeModel:
        def __init__(self, name: str, device: str | None = None) -> None:
            self.name = name

        def encode(self, texts, **kwargs):
            calls.append(list(texts))
            assert kwargs["normalize_embeddings"] is True
            return np.ones((len(texts), 4), dtype=np.float64)

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    embedder = embedder_from_spec(
        {
            "type": "sentence-transformers",
            "model": "intfloat/e5-small",
            "query_prefix": "query: ",
            "document_prefix": "passage: ",
        }
    )
    assert isinstance(embedder, SentenceTransformerEmbedder)
    assert embedder.embed_documents(["a", "b"]).dtype == np.float32
    assert embedder.embed_query("c").shape == (4,)
    assert calls == [["passage: a", "passage: b"], ["query: c"]]
    assert embedder.spec["model"] == "intfloat/e5-small"


def test_openai_embedder_batches_and_decodes(monkeypatch) -> None:
    monkeypatch.setenv("MY_KEY", "sk-test")
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sk-test"
        assert request.url.path == "/v1/embeddings"
        body = json.loads(request.content)
        seen.append(body)
        data = []
        for i, _ in enumerate(body["input"]):
            vector = np.array([3.0, 4.0, float(i)], dtype="<f4")
            # Alternate the two response encodings servers use.
            embedding = base64.b64encode(vector.tobytes()).decode() if i % 2 else vector.tolist()
            data.append({"index": i, "embedding": embedding})
        return httpx.Response(200, json={"data": list(reversed(data))})

    embedder = OpenAIEmbedder(
        "text-embedding-3-small",
        base_url="https://example.test/v1/",
        api_key_env="MY_KEY",
        batch_size=2,
        transport=httpx.MockTransport(handler),
    )
    vectors = embedder.embed_documents(["a", "b", "c"])
    assert [b["input"] for b in seen] == [["a", "b"], ["c"]]
    assert vectors.shape == (3, 3)
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(np.ones(3))
    assert embedder.embed_query("q").shape == (3,)
    assert embedder.spec == {
        "type": "openai",
        "model": "text-embedding-3-small",
        "base_url": "https://example.test/v1",
        "api_key_env": "MY_KEY",
    }
    assert embedder.embed_documents([]).shape == (0, 0)
