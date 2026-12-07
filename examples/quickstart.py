"""A tour of the Python API on the bundled multilingual sample.

python examples/quickstart.py
"""

from __future__ import annotations

from pathlib import Path

from medina import Collection, CollectionConfig, load_documents

DATA = Path(__file__).parent / "data" / "kb.jsonl"


def show(title: str, hits) -> None:
    print(f"\n{title}  ({hits.mode} search, vector plan: {hits.plan})")
    for rank, hit in enumerate(hits, 1):
        first_line = hit.text.splitlines()[0]
        print(f"  {rank}. {hit.id:<16} {hit.score:8.4f}  {first_line}")


def main() -> None:
    # LSA embeddings are learned from the corpus itself: no model download needed.
    collection = Collection(CollectionConfig(embedder={"type": "lsa", "dim": 32}))
    collection.add(load_documents(DATA))
    print(collection)

    show("Keyword search", collection.search("medina alleys", mode="lexical", k=3))
    show("Semantic search", collection.search("old university", mode="vector", k=3))
    show("Hybrid search", collection.search("blue city in the mountains", k=3))

    # Filters run inside retrieval, so the page is never emptied after the fact.
    show(
        "Only French and Arabic documents",
        collection.search("Chefchaouen شفشاون", k=3, filter={"lang": {"$in": ["fr", "ar"]}}),
    )

    # Accent-insensitive French, Arabic without diacritics, Chinese bigrams.
    show("'universite' (no accent)", collection.search("universite fes", mode="lexical", k=1))
    show("Chinese query", collection.search("温州大学", mode="lexical", k=1))

    # Why did the top hit rank first?
    top = collection.search("old medina of Fes", k=1, explain=True)[0]
    print(f"\nWhy '{top.id}' ranked first:")
    print("  keyword side:", top.explanation["lexical"])
    print("  vector side: ", top.explanation["vector"])

    collection.save("kb-index")
    reloaded = Collection.load("kb-index")
    print(f"\nSaved and reloaded: {len(reloaded)} documents")


if __name__ == "__main__":
    main()
