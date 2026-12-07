from __future__ import annotations

import threading

import numpy as np
import pytest
from conftest import clustered

from medina import Collection, CollectionConfig, Document, LSAEmbedder
from medina.errors import DimensionMismatchError, InvalidDocumentError, NoVectorsError


@pytest.fixture
def kb(kb_docs) -> Collection:
    collection = Collection(CollectionConfig(embedder={"type": "lsa", "dim": 24}))
    collection.add(kb_docs)
    return collection


def test_add_get_and_contains(tech_docs) -> None:
    collection = Collection()
    assert collection.add(tech_docs) == [d["id"] for d in tech_docs]
    assert len(collection) == 6 and "bm25" in collection and "nope" not in collection
    doc = collection.get("hnsw")
    assert isinstance(doc, Document) and doc.metadata["year"] == 2016
    assert collection.get("nope") is None
    assert [d.id for d in collection.documents()] == [d["id"] for d in tech_docs]
    assert collection.add([]) == []
    assert "documents=6" in repr(collection)


def test_ids_are_generated_and_coerced() -> None:
    collection = Collection()
    ids = collection.add([{"text": "no id here"}, {"_id": 7, "text": "numeric id"}])
    assert len(ids[0]) == 32 and ids[1] == "7"
    assert collection.add([Document("x", "a document object")]) == ["x"]


def test_lexical_search_and_filters(tech_docs) -> None:
    collection = Collection()
    collection.add(tech_docs)
    results = collection.search("ranked lists", mode="lexical")
    assert results[0].id == "rrf" and results.mode == "lexical" and results.plan is None
    filtered = collection.search("documents", mode="lexical", filter={"year": {"$lt": 2000}})
    assert {hit.id for hit in filtered} <= {"bm25", "lsa", "wal"}
    assert collection.search("documents", mode="lexical", filter={"topic": "nothing"}) == []


def test_hybrid_falls_back_to_lexical_without_vectors(tech_docs) -> None:
    collection = Collection()
    collection.add(tech_docs)
    results = collection.search("vector search")
    assert results.mode == "lexical"
    with pytest.raises(NoVectorsError):
        collection.search("vector search", mode="vector")


def test_upsert_replaces_documents(tech_docs) -> None:
    collection = Collection()
    collection.add(tech_docs)
    collection.add(
        [{"id": "bm25", "text": "Okapi weighting, rewritten", "metadata": {"topic": "x"}}]
    )
    assert len(collection) == 6
    assert collection.get("bm25").text == "Okapi weighting, rewritten"
    assert "bm25" not in {
        h.id for h in collection.search("inverse document frequency", mode="lexical")
    }
    assert collection.search("okapi", mode="lexical")[0].id == "bm25"
    assert collection.stats()["deleted"] == 1


def test_delete_and_compact(tech_docs) -> None:
    collection = Collection(CollectionConfig(embedder={"type": "lsa", "dim": 3, "min_df": 1}))
    collection.add(tech_docs)
    assert collection.delete(["bm25", "nope", "wal"]) == 2
    assert len(collection) == 4
    before = [h.id for h in collection.search("ranked lists fusion")]
    collection.compact()
    stats = collection.stats()
    assert stats["deleted"] == 0 and stats["vectors"] == 4 and stats["documents"] == 4
    assert [h.id for h in collection.search("ranked lists fusion")] == before
    collection.delete([d["id"] for d in tech_docs])
    collection.compact()
    assert len(collection) == 0


def test_vector_search_with_given_vectors() -> None:
    vectors = clustered(60, 8, seed=3)
    collection = Collection(CollectionConfig(metric="l2"))
    collection.add([{"id": f"d{i}", "text": f"doc {i}"} for i in range(60)], vectors)
    results = collection.search(vector=vectors[17], mode="vector", k=3)
    assert results[0].id == "d17" and results[0].score == pytest.approx(0.0, abs=1e-4)
    assert results.plan == "exact" and collection.dim == 8
    with pytest.raises(DimensionMismatchError):
        collection.add([{"id": "bad", "text": "x"}], np.ones((1, 3)))
    with pytest.raises(DimensionMismatchError):
        collection.add([{"id": "bad", "text": "x"}], np.ones((2, 8)))
    with pytest.raises(NoVectorsError):
        collection.add([{"id": "novec", "text": "x"}])
    with pytest.raises(NoVectorsError):
        collection.search("doc", mode="vector")  # no embedder to embed the text


def test_vectors_cannot_be_added_to_a_text_only_collection() -> None:
    collection = Collection()
    collection.add([{"id": "a", "text": "text only"}])
    with pytest.raises(NoVectorsError):
        collection.add([{"id": "b", "text": "with vector"}], np.ones((1, 4)))


def test_validation_errors() -> None:
    collection = Collection()
    with pytest.raises(InvalidDocumentError, match="duplicate"):
        collection.add([{"id": "a", "text": "x"}, {"id": "a", "text": "y"}])
    with pytest.raises(InvalidDocumentError):
        collection.add([{"id": "a"}])
    with pytest.raises(InvalidDocumentError):
        collection.add([{"id": "", "text": "x"}])
    with pytest.raises(InvalidDocumentError):
        collection.add([{"id": "a", "text": "x", "metadata": {"bad": {1, 2}}}])
    with pytest.raises(InvalidDocumentError):
        collection.add([{"id": "a", "text": "x", "metadata": {"bad": float("nan")}}])
    with pytest.raises(InvalidDocumentError):
        collection.add([{"id": "a", "text": "x", "metadata": {"ok": [{"deep": 1}], 2: "bad"}}])
    with pytest.raises(InvalidDocumentError):
        collection.add(["just a string"])  # type: ignore[list-item]
    collection.add([{"id": "a", "text": "x"}])
    for kwargs in (
        {"k": 0},
        {"mode": "fuzzy"},
        {"fusion": "max"},
        {"alpha": 2.0},
        {"diversity": -1.0},
    ):
        with pytest.raises(ValueError):
            collection.search("x", **kwargs)
    with pytest.raises(ValueError, match="needs a text query"):
        collection.search(None, mode="lexical")


def test_config_validation() -> None:
    for kwargs in (
        {"language": "xx"},
        {"metric": "hamming"},
        {"vector_index": "ivf"},
        {"hnsw_build_threshold": -1},
        {"k1": -1.0},
        {"hnsw_m": 1},
    ):
        with pytest.raises(ValueError):
            CollectionConfig(**kwargs)
    config = CollectionConfig(embedder={"type": "lsa"})
    assert CollectionConfig.from_dict({**config.to_dict(), "future_option": 1}) == config


def test_hybrid_search_explains_both_sides(kb) -> None:
    results = kb.search("blue walls of Chefchaouen", explain=True, k=5)
    assert results.mode == "hybrid" and results.plan == "exact"
    top = results[0]
    assert top.id in {"chefchaouen", "chefchaouen-fr", "chefchaouen-ar"}
    assert top.explanation["lexical"]["rank"] >= 1 and "terms" in top.explanation["lexical"]
    assert top.explanation["fusion"]["method"] == "rrf"
    scores = [hit.score for hit in results]
    assert scores == sorted(scores, reverse=True)
    convex = kb.search("blue walls of Chefchaouen", fusion="convex", alpha=0.3, k=5)
    assert len(convex) == 5 and convex[0].score <= 1.0 + 1e-6


def test_multilingual_lexical_search(kb) -> None:
    assert kb.search("universite fes", mode="lexical")[0].id == "fes-fr"
    assert kb.search("شفشاون في جبال الريف", mode="lexical")[0].id == "chefchaouen-ar"
    assert kb.search("الشاي بالنعناع", mode="lexical")[0].id == "atay-ar"
    assert kb.search("温州大学", mode="lexical")[0].id == "wzu-zh"


def test_queries_unknown_to_the_embedder_get_no_vector_hits(kb) -> None:
    results = kb.search("zzzz qqqq", mode="vector")
    assert len(results) == 0
    hybrid = kb.search("tagine zzzz", explain=True)
    assert hybrid[0].id == "tagine" and hybrid[0].explanation["vector"] is None


def test_vector_mode_uses_the_embedder(kb) -> None:
    results = kb.search("the old medina of Fes", mode="vector", k=3, explain=True)
    assert len(results) == 3 and "lexical" not in results[0].explanation
    assert results[0].explanation["vector"]["rank"] == 1


def test_diversity_reranks_with_mmr() -> None:
    vectors = np.array([[1, 0], [0.99, 0.01], [0.98, 0.02], [0.6, 0.8]], dtype=np.float32)
    collection = Collection()
    collection.add(
        [{"id": f"d{i}", "text": "graph search engine"} for i in range(3)]
        + [{"id": "other", "text": "graph search"}],
        vectors,
    )
    plain = collection.search(vector=[1, 0], mode="vector", k=2)
    diverse = collection.search(vector=[1, 0], mode="vector", k=2, diversity=0.8)
    assert [h.id for h in plain] == ["d0", "d1"]
    assert [h.id for h in diverse] == ["d0", "other"]


def test_planner_switches_between_graph_and_exact_search() -> None:
    vectors = clustered(400, 16, seed=8)
    config = CollectionConfig(
        hnsw_build_threshold=100, exact_search_threshold=50, hnsw_ef_construction=64
    )
    collection = Collection(config)
    docs = [{"id": f"d{i}", "text": f"doc {i}", "metadata": {"group": i % 20}} for i in range(400)]
    collection.add(docs[:50], vectors[:50])
    assert collection.stats()["vector_index"] == "flat"
    collection.add(docs[50:], vectors[50:])
    assert collection.stats()["vector_index"] == "hnsw"
    assert collection.search(vector=vectors[0], mode="vector").plan == "hnsw"
    selective = collection.search(vector=vectors[0], mode="vector", filter={"group": 3})
    assert selective.plan == "exact" and all(h.metadata["group"] == 3 for h in selective)
    approx = {h.id for h in collection.search(vector=vectors[5], mode="vector", k=10, ef=128)}
    exact = {
        f"d{i}"
        for i in np.argsort(
            -(vectors / np.linalg.norm(vectors, axis=1)[:, None])
            @ (vectors[5] / np.linalg.norm(vectors[5]))
        )[:10]
    }
    assert len(approx & exact) >= 9


def test_always_hnsw_mode() -> None:
    collection = Collection(CollectionConfig(vector_index="hnsw", exact_search_threshold=0))
    vectors = clustered(30, 4)
    collection.add([{"id": str(i), "text": "x"} for i in range(30)], vectors)
    assert collection.stats()["graph"]["nodes"] == 30
    collection.add([{"id": "30", "text": "x"}], vectors[:1])
    assert collection.stats()["graph"]["nodes"] == 31
    assert collection.search(vector=vectors[3], mode="vector", k=1).plan == "hnsw"


def test_save_and_load_round_trip(tmp_path, kb) -> None:
    kb.delete(["tagine"])
    kb.add([{"id": "mint-tea", "text": "Updated: mint tea is poured from a height."}])
    kb.save(tmp_path / "kb")
    clone = Collection.load(tmp_path / "kb")
    assert len(clone) == len(kb) and clone.stats() == kb.stats()
    for query in ["blue city", "mint tea poured", "温州", "université"]:
        a = [(h.id, round(h.score, 5)) for h in kb.search(query, explain=True)]
        b = [(h.id, round(h.score, 5)) for h in clone.search(query, explain=True)]
        assert a == b
    assert clone.get("tagine") is None
    assert clone.get("mint-tea").text.startswith("Updated")


def test_save_and_load_with_graph(tmp_path) -> None:
    config = CollectionConfig(vector_index="hnsw", exact_search_threshold=0, metric="ip")
    collection = Collection(config, name="g")
    vectors = clustered(120, 8)
    collection.add([{"id": str(i), "text": f"t{i}"} for i in range(120)], vectors)
    collection.save(tmp_path / "g")
    clone = Collection.load(tmp_path / "g")
    for q in vectors[:5]:
        assert [h.id for h in clone.search(vector=q, mode="vector")] == [
            h.id for h in collection.search(vector=q, mode="vector")
        ]
    assert clone.name == "g" and clone.stats()["vector_index"] == "hnsw"


def test_custom_embedders_must_be_passed_to_load(tmp_path) -> None:
    class Fixed:
        def embed_documents(self, texts):
            return np.ones((len(texts), 3), np.float32)

        def embed_query(self, text):
            return np.ones(3, np.float32)

    collection = Collection(embedder=Fixed())
    collection.add([{"id": "a", "text": "x"}])
    collection.save(tmp_path / "c")
    with pytest.raises(ValueError, match="custom embedder"):
        Collection.load(tmp_path / "c")
    assert len(Collection.load(tmp_path / "c", embedder=Fixed())) == 1


def test_embedder_passed_directly_is_recorded() -> None:
    collection = Collection(embedder=LSAEmbedder(4))
    assert collection.config.embedder["type"] == "lsa"
    with pytest.raises(NoVectorsError, match="not fitted"):
        collection.search("anything", mode="vector")


def test_concurrent_reads_and_writes(tech_docs) -> None:
    collection = Collection()
    collection.add(tech_docs)
    errors: list[Exception] = []

    def reader() -> None:
        try:
            for _ in range(200):
                collection.search("search engines", mode="lexical")
        except Exception as exc:  # pragma: no cover - only on failure
            errors.append(exc)

    def writer() -> None:
        for i in range(200):
            collection.add([{"id": f"w{i}", "text": f"search engine note {i}"}])

    threads = [threading.Thread(target=reader) for _ in range(3)] + [
        threading.Thread(target=writer)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(collection) == 206
