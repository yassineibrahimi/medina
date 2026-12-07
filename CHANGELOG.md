# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-07

### Added

- Inverted index with Okapi BM25 (Lucene idf), exact statistics under deletes, and per-term score explanations.
- HNSW vector index (Malkov & Yashunin) with the neighbour-selection heuristic, filtered search, per-thread visited buffers, deterministic builds and persistence; exact search for small or filtered candidate sets.
- Query planner choosing between exact search and HNSW per query.
- Hybrid search with reciprocal rank fusion or convex score fusion, and MMR diversification.
- MongoDB-style metadata filters evaluated inside retrieval.
- Multilingual analyzer: accent folding, Arabic normalization and stemming, CJK bigrams, script-aware stemming, highlight offsets.
- Embedders: LSA (randomized SVD), sentence-transformers, OpenAI-compatible endpoints.
- Durable `Database`: write-ahead log with CRC32 records, atomic snapshots, crash recovery, process lock.
- Retrieval-augmented generation with citations, and an extractive fallback without an LLM.
- FastAPI service with OpenAPI docs, web UI, Prometheus metrics and optional bearer-token auth; Typer CLI; Docker image.
- IR evaluation harness (nDCG, recall, precision, MRR, MAP) with a BEIR loader, plus ANN, scaling and fusion benchmarks.
