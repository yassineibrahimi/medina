from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from medina import Database
from medina.server import create_app


class FailingLLM:
    def complete(self, messages):
        raise httpx.ConnectError("llm is down")


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path)
    yield database
    database.close()


@pytest.fixture
def client(db, kb_docs):
    app = create_app(db, api_key="")
    with TestClient(app) as test_client:
        created = test_client.post(
            "/collections", json={"name": "kb", "embedder": {"type": "lsa", "dim": 16}}
        )
        assert created.status_code == 201, created.text
        upserted = test_client.post("/collections/kb/documents", json={"documents": kb_docs})
        assert upserted.status_code == 200 and upserted.json()["count"] == 42
        yield test_client


def test_collections_crud(client) -> None:
    info = client.get("/collections/kb").json()
    assert info["documents"] == 42 and info["vectors"] == 42 and info["embedder"]["type"] == "lsa"
    assert "lang" in info["fields"]
    assert [c["name"] for c in client.get("/collections").json()] == ["kb"]
    assert client.post("/collections", json={"name": "kb"}).status_code == 409
    assert client.post("/collections", json={"name": "bad name"}).status_code == 422
    assert (
        client.post("/collections", json={"name": "x", "embedder": {"type": "openai"}}).status_code
        == 422
    )
    assert client.get("/collections/missing").status_code == 404
    assert client.post("/collections/kb/snapshot").status_code == 202
    assert client.delete("/collections/kb").status_code == 204
    assert client.get("/collections/kb").status_code == 404


def test_search_modes_snippets_and_explanations(client) -> None:
    body = client.post(
        "/collections/kb/search", json={"query": "blue walls Chefchaouen", "explain": True, "k": 3}
    ).json()
    assert body["mode"] == "hybrid" and body["plan"] == "exact" and body["took_ms"] >= 0
    top = body["hits"][0]
    assert top["id"].startswith("chefchaouen")
    assert "<mark>" in top["snippet"] and top["explanation"]["fusion"]["method"] == "rrf"
    lexical = client.post(
        "/collections/kb/search",
        json={"query": "mint tea", "mode": "lexical", "include_text": False, "snippets": False},
    ).json()
    assert lexical["hits"][0]["text"] is None and lexical["hits"][0]["snippet"] is None
    filtered = client.post(
        "/collections/kb/search", json={"query": "ville", "filter": {"lang": "fr"}, "k": 20}
    ).json()
    assert filtered["hits"] and all(h["metadata"]["lang"] == "fr" for h in filtered["hits"])


def test_search_errors(client) -> None:
    bad_filter = client.post("/collections/kb/search", json={"query": "x", "filter": {"$nope": 1}})
    assert bad_filter.status_code == 400 and "operator" in bad_filter.json()["detail"]
    assert (
        client.post("/collections/kb/search", json={"query": "x", "mode": "fuzzy"}).status_code
        == 422
    )
    assert client.post("/collections/kb/search", json={"mode": "lexical"}).status_code == 400
    assert client.post("/collections/kb/search", json={"query": "x", "k": 0}).status_code == 422
    assert client.post("/collections/kb/search", json={"query": "x", "extra": 1}).status_code == 422


def test_documents_endpoints(client) -> None:
    doc = client.get("/collections/kb/documents/wenzhou").json()
    assert doc["metadata"]["country"] == "China"
    assert client.get("/collections/kb/documents/nope").status_code == 404
    assert client.delete("/collections/kb/documents/wenzhou").status_code == 204
    assert client.delete("/collections/kb/documents/wenzhou").status_code == 404
    mixed = client.post(
        "/collections/kb/documents",
        json={
            "documents": [{"id": "a", "text": "x", "vector": [0.1] * 16}, {"id": "b", "text": "y"}]
        },
    )
    assert mixed.status_code == 422
    bad = client.post(
        "/collections/kb/documents",
        json={"documents": [{"id": "a", "text": "x", "vector": [1, 2]}]},
    )
    assert bad.status_code == 400


def test_bring_your_own_vectors(client) -> None:
    assert client.post("/collections", json={"name": "vec", "metric": "l2"}).status_code == 201
    docs = [{"id": str(i), "text": f"point {i}", "vector": [float(i), 0.0]} for i in range(5)]
    assert client.post("/collections/vec/documents", json={"documents": docs}).status_code == 200
    hits = client.post(
        "/collections/vec/search", json={"vector": [3.2, 0.0], "mode": "vector", "k": 2}
    ).json()["hits"]
    assert [h["id"] for h in hits] == ["3", "4"]


def test_ask_extractive(client) -> None:
    body = client.post(
        "/collections/kb/ask",
        json={"question": "When was the University of al-Qarawiyyin founded?"},
    ).json()
    assert body["mode"] == "extractive" and "859" in body["answer"]
    assert body["citations"][0]["id"] == "qarawiyyin"
    assert body["contexts"][0]["id"] == "qarawiyyin"
    assert client.post("/collections/kb/ask", json={"question": ""}).status_code == 422


def test_llm_failures_become_bad_gateway(db, kb_docs) -> None:
    with TestClient(create_app(db, api_key="", llm=FailingLLM())) as test_client:
        test_client.post("/collections", json={"name": "kb"})
        test_client.post("/collections/kb/documents", json={"documents": kb_docs[:5]})
        response = test_client.post("/collections/kb/ask", json={"question": "medina of Fes"})
    assert response.status_code == 502


def test_ui_health_and_metrics(client) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "<title>Medina</title>" in page.text
    assert client.get("/health").json()["status"] == "ok"
    client.post("/collections/kb/search", json={"query": "tea"})
    metrics = client.get("/metrics").text
    assert (
        'medina_requests_total{method="POST",route="/collections/{name}/search",status="200"}'
        in metrics
    )
    assert (
        'medina_request_duration_seconds_bucket{route="/collections/{name}/search",le="+Inf"}'
        in metrics
    )
    assert 'medina_documents{collection="kb"} 42' in metrics
    assert client.get("/openapi.json").json()["info"]["title"] == "Medina"


def test_api_key_is_enforced(db) -> None:
    with TestClient(create_app(db, api_key="s3cret")) as test_client:
        assert test_client.get("/collections").status_code == 401
        assert (
            test_client.get("/collections", headers={"Authorization": "Bearer wrong"}).status_code
            == 401
        )
        assert (
            test_client.get("/collections", headers={"Authorization": "Bearer s3cret"}).status_code
            == 200
        )
        assert test_client.get("/health").status_code == 200


def test_app_can_own_its_database(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MEDINA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("MEDINA_API_KEY", raising=False)
    monkeypatch.delenv("MEDINA_LLM_MODEL", raising=False)
    with TestClient(create_app()) as test_client:
        assert test_client.post("/collections", json={"name": "c"}).status_code == 201
    # The app closed (and unlocked) the database on shutdown.
    with Database(tmp_path / "data") as reopened:
        assert reopened.list_collections() == ["c"]


def test_snippets_skip_a_leading_title(client) -> None:
    doc = {
        "id": "t",
        "text": "Zellige\nZellige is mosaic tilework.",
        "metadata": {"title": "Zellige"},
    }
    client.post("/collections/kb/documents", json={"documents": [doc]})
    hits = client.post(
        "/collections/kb/search", json={"query": "zellige mosaic", "mode": "lexical", "k": 1}
    ).json()["hits"]
    assert hits[0]["id"] == "t"
    assert hits[0]["snippet"] == "<mark>Zellige</mark> is <mark>mosaic</mark> tilework."
    same_word = {"id": "w", "text": "Wenzhou is a coastal city.", "metadata": {"title": "Wenzhou"}}
    client.post("/collections/kb/documents", json={"documents": [same_word]})
    hits = client.post(
        "/collections/kb/search", json={"query": "coastal", "mode": "lexical", "k": 1}
    ).json()["hits"]
    assert hits[0]["snippet"] == "Wenzhou is a <mark>coastal</mark> city."
