# Medina

**A hybrid search engine built from first principles.** BM25 keyword search and HNSW vector search over the same documents, fused into one ranking, with a crash-safe store, a REST API and web UI, retrieval-augmented generation, and an evaluation harness that measures all of it.

[![CI](https://github.com/yassineibrahimi/medina/actions/workflows/ci.yml/badge.svg)](https://github.com/yassineibrahimi/medina/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![Types](https://img.shields.io/badge/mypy-strict-blue)
![Coverage](https://img.shields.io/badge/coverage-97%25-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Medina web UI: a hybrid search with each result's keyword rank, semantic rank and per-term BM25 contributions](docs/assets/ui_search.png)

The core retrieval pieces are written from scratch in Python and NumPy, not wrapped from a library: the inverted index and BM25, the HNSW graph, the metadata filter engine, rank fusion, the LSA embedder (randomized SVD) and the IR metrics. Each one is checked against a reference: BM25 against a textbook implementation with property-based tests, HNSW against exact search and FAISS, and the metrics against `pytrec_eval`.

> *Why "Medina"?* The old medina of Fes is a maze of thousands of alleys, easy to cross once you know the shortcuts. An HNSW graph works the same way: long-range links on its upper layers take a query to the right neighbourhood in a handful of hops, and only then does it search the local alleys.

## Results at a glance

| | Result | Details |
|---|---|---|
| **BM25 quality** | nDCG@10 **0.686** on BEIR SciFact | Published BM25 baselines: 0.665 (BEIR paper), 0.679 (Anserini, same "flat" setup) |
| **Hybrid search** | nDCG@10 **0.693**, recall@100 **0.938** | Fusion weight tuned on the *train* split, reported on *test* |
| **HNSW correctness** | Same recall per unit of work as **FAISS** | Within 0.01 recall@10 of FAISS at equal distance computations, for recall above 0.75 (20k vectors, 128-d) |
| **HNSW speed** | **3.9×** lower latency than exact search at 100k vectors | At ef = 64 (recall@10 0.81), pure Python + NumPy, one thread. Below ~25k vectors exact search is faster, so the query planner uses it there |
| **Durability** | Recovers from a crash mid-write | Write-ahead log with a CRC32 per record and atomic snapshots, tested by killing a writer process without closing the store |
| **Code quality** | 174 tests, 97% coverage | `mypy --strict`, `ruff`, CI on Python 3.10 to 3.13 |

Full methodology and tables: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Design decisions: [docs/DESIGN.md](docs/DESIGN.md).

## Features

- **BM25 from scratch.** An appendable inverted index whose postings are `array('i')` buffers read through zero-copy NumPy views. Deletes keep `N`, `df` and the average length exact, and `explain` breaks any score down per term.
- **HNSW from scratch** ([Malkov & Yashunin, 2018](https://arxiv.org/abs/1603.09320)). It uses the neighbour-selection heuristic, a dense layer-0 adjacency matrix, per-thread "visited" buffers and filtered traversal. Builds are deterministic and the graph can be saved and reloaded.
- **A query planner** that picks exact search or the graph per query, from the collection size and how selective the filter is (the idea behind Qdrant's `full_scan_threshold`). Its thresholds come from the scaling benchmark.
- **Hybrid ranking.** Reciprocal rank fusion or a min-max convex blend, both weighted by one `alpha` knob, plus optional MMR diversification.
- **Metadata filters.** A MongoDB-style language (`$eq $ne $in $nin $gt $gte $lt $lte $exists $and $or $not`) that compiles to bit masks applied *inside* both retrievers, so a selective filter never leaves the page empty.
- **Multilingual text analysis.** Accent-insensitive French; Arabic with diacritics stripped, hamza forms unified and its own Snowball stemmer; Chinese and Japanese as character bigrams; character offsets kept for highlighting. One query can match documents in four scripts:

  ![One query matching English, French, Chinese and Arabic documents](docs/assets/ui_multilingual.png)
- **Durable storage.** A write-ahead log (one CRC32-checked JSON record per line, vectors included) plus snapshots switched atomically through a `CURRENT` file. Recovery drops a torn final record, and refuses to open a log that is corrupted anywhere else rather than silently losing data. A lock file stops two processes from opening the same store.
- **Retrieval-augmented generation** with any OpenAI-compatible chat API (DeepSeek, Qwen, OpenAI, Ollama, vLLM). Answers cite their sources as `[1]`, `[2]`. Without an LLM it falls back to an extractive answer ranked by BM25 idf.
- **Pluggable embeddings.** LSA (TF-IDF + randomized SVD, fitted on your corpus, works offline), any sentence-transformers model (BGE, E5, MiniLM), or any OpenAI-compatible `/embeddings` endpoint. Specs are stored without secrets.
- **A service you can run.** A FastAPI REST API with OpenAPI docs, a web UI, Prometheus metrics, optional bearer-token auth, a Typer CLI and a multi-stage Docker image that runs as a non-root user.
- **An evaluation harness.** nDCG, recall, precision, MRR and MAP computed the way `trec_eval` computes them, a BEIR loader with checksum verification and zip-slip protection, and one command to score every search mode.

## Architecture

```mermaid
flowchart LR
    subgraph clients [Clients]
        CLI["CLI"]
        UI["Web UI"]
        REST["REST clients"]
    end
    CLI --> DB
    UI --> API
    REST --> API
    API["FastAPI service<br/>auth, metrics, OpenAPI"] --> DB["Database<br/>WAL + snapshots"]
    DB --> COL["Collection<br/>(readers-writer lock)"]
    COL --> AN["Analyzer<br/>en, fr, ar, zh"]
    COL --> BM["BM25<br/>inverted index"]
    COL --> MD["Metadata index<br/>filters"]
    COL --> VS["Vector storage"]
    VS --> EX["Exact search"]
    VS --> HN["HNSW graph"]
    COL --> FU["Fusion<br/>RRF, convex, MMR"]
    API --> RAG["RAG<br/>LLM or extractive"]
    RAG --> COL
```

A hybrid query runs both retrievers over the same filter mask, then fuses their ranked lists:

```mermaid
flowchart LR
    Q["query + filter"] --> F["filter → bit mask<br/>(live docs only)"]
    F --> L["BM25 top-N<br/>term-at-a-time"]
    F --> P{"planner"}
    P -->|"few candidates or no graph"| E["exact top-N<br/>one NumPy scan"]
    P -->|"large collection"| H["HNSW top-N<br/>beam search, ef"]
    L --> R["fusion<br/>RRF or convex"]
    E --> R
    H --> R
    R --> M["optional MMR"] --> O["hits + explanations"]
```

## Quickstart

```bash
git clone https://github.com/yassineibrahimi/medina.git
cd medina
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Index the bundled multilingual sample (English, French, Arabic, Chinese)
medina index examples/data/kb.jsonl --collection kb --embedder lsa --lsa-dim 32

# Search from the terminal
medina search "blue city in the mountains" --collection kb --explain
medina search "ville" --collection kb --filter '{"lang": "fr"}'
medina ask "When was the University of al-Qarawiyyin founded?" --collection kb

# Start the API and the web UI at http://127.0.0.1:8000 (API docs at /docs)
medina serve
```

With Docker:

```bash
docker compose up --build        # serves on http://127.0.0.1:8000, data in a named volume
```

In mainland China, Docker Hub is only reachable through a registry mirror (`registry-mirrors` in Docker's `daemon.json`).

### Python API

```python
from medina import Collection, CollectionConfig, RAGPipeline, load_documents

collection = Collection(CollectionConfig(language="en", embedder={"type": "lsa", "dim": 32}))
collection.add(load_documents("examples/data/kb.jsonl"))  # or a list of {"id", "text", "metadata"}

hits = collection.search(
    "the old medina of Fes",
    k=3,
    mode="hybrid",  # "lexical", "vector" or "hybrid"
    filter={"lang": {"$in": ["en", "fr"]}},
    explain=True,
)
for hit in hits:
    print(hit.id, round(hit.score, 4), hit.explanation["lexical"], hit.explanation["vector"])

collection.save("kb-index")  # later: Collection.load("kb-index")

answer = RAGPipeline(collection).ask("When was the University of al-Qarawiyyin founded?")
print(answer.answer)  # "...founded in 859 by Fatima al-Fihri. [1]"
```

For durable, concurrent use (what the server does), write through `Database`:

```python
from medina import Database

with Database("medina-data") as db:
    db.create_collection("papers")
    db.upsert("papers", [{"id": "1", "text": "..."}])  # logged before it is applied
    db.get("papers").search("...")
```

More examples: [examples/quickstart.py](examples/quickstart.py) and [examples/rag_qa.py](examples/rag_qa.py).

### REST API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | Liveness and version |
| `GET` | `/metrics` | Prometheus metrics: request counts, latency histograms, documents per collection |
| `GET` `POST` | `/collections` | List collections, or create one (language, metric, embedder, HNSW and BM25 settings) |
| `GET` `DELETE` | `/collections/{name}` | Collection statistics, or drop it |
| `POST` | `/collections/{name}/documents` | Upsert up to 5,000 documents, with optional precomputed vectors |
| `GET` `DELETE` | `/collections/{name}/documents/{id}` | Fetch or delete one document |
| `POST` | `/collections/{name}/search` | `lexical`, `vector` or `hybrid` search with filters, fusion options, MMR, highlighted snippets and explanations |
| `POST` | `/collections/{name}/ask` | RAG answer with citations and its source passages |
| `POST` | `/collections/{name}/snapshot` | Write a snapshot now and start a fresh log |

```bash
curl -s localhost:8000/collections/kb/search -H 'Content-Type: application/json' \
  -d '{"query": "mint tea", "mode": "hybrid", "k": 3, "filter": {"lang": {"$in": ["en", "fr"]}}}'
```

### Configuration

| Variable | Purpose |
|---|---|
| `MEDINA_DATA_DIR` | Database directory (default `./medina-data`) |
| `MEDINA_API_KEY` | When set, every `/collections` call needs `Authorization: Bearer <key>` |
| `MEDINA_LLM_MODEL`, `MEDINA_LLM_BASE_URL`, `MEDINA_LLM_API_KEY` | Chat model for `/ask`, e.g. `deepseek-chat` with `https://api.deepseek.com/v1`. Unset means extractive answers |

To use a sentence-transformers model, `pip install -e ".[transformers]"` and pass `--embedder st:BAAI/bge-small-en-v1.5`. In mainland China, set `HF_ENDPOINT=https://hf-mirror.com` to download models through the mirror.

## Benchmarks

All numbers below were measured on a 2-vCPU cloud VM, single-threaded. [docs/BENCHMARKS.md](docs/BENCHMARKS.md) has every table, the methodology and the commands to reproduce them.

**Retrieval quality on BEIR SciFact** (5,183 abstracts, 300 test queries). With LSA as the dense model, plain RRF *lowers* nDCG@10, because it trusts both retrievers equally and LSA is much weaker than BM25. A convex blend whose weight is tuned on the train split gets the best of both: higher nDCG@10 and higher recall@100 than BM25 alone.

![nDCG@10 on SciFact](docs/assets/beir_scifact.png)

**HNSW vs FAISS vs exact search** (20,000 vectors, 128 dimensions). Right panel: for the same recall, Medina's graph does about the same amount of work as FAISS's, so the algorithm matches the reference implementation. Left panel: FAISS's C++ and SIMD make it about 10× faster per query, which is the price of pure Python.

![Recall vs speed and recall vs work](docs/assets/ann_tradeoff.png)

**Scaling.** Exact search does N distance computations per query; HNSW stays near 1,700 from 10k to 100k vectors. In wall-clock time at ef = 64, one NumPy scan wins up to about 25–30k vectors and HNSW wins beyond. That is why the planner defaults are `exact_search_threshold=20000` and `hnsw_build_threshold=50000`.

![Latency and distance computations vs collection size](docs/assets/scaling.png)

Reproduce everything:

```bash
pip install -e ".[dev,bench]"
medina eval scifact --embedder lsa --output benchmarks/results/beir_scifact.json
python benchmarks/fusion_sweep.py ~/.cache/medina/datasets/scifact --out benchmarks/results/fusion_sweep_scifact.json
python benchmarks/ann_benchmark.py --n 20000 --dim 128 --faiss --out benchmarks/results/ann_synthetic_20k.json
python benchmarks/scaling_benchmark.py --out benchmarks/results/scaling.json
python benchmarks/plot.py
```

## Project layout

```
src/medina/
├── analysis.py        tokenization, normalization, stemming (en, fr, ar, zh, ...)
├── lexical.py         inverted index + BM25
├── vector/            storage, exact search, HNSW
├── filters.py         metadata index + filter language
├── fusion.py          RRF, convex combination, MMR
├── embeddings.py      LSA (randomized SVD), sentence-transformers, OpenAI-compatible
├── collection.py      collections: upserts, planner, hybrid search, save/load
├── database.py        write-ahead log, snapshots, crash recovery, process lock
├── rag.py             retrieval-augmented generation
├── chunking.py        sentence splitting and chunking
├── eval/              metrics, BEIR loader, experiment runner
├── server/            FastAPI app, schemas, Prometheus metrics, web UI
└── cli.py             `medina` command
benchmarks/            ANN, scaling and fusion experiments + chart rendering
tests/                 unit, property-based, crash-recovery and API tests
docs/                  design notes, benchmark report, figures
```

## Development

```bash
make check        # ruff, ruff format --check, mypy --strict, pytest
make cov          # tests with a coverage report
make demo         # index the sample and start the server
```

Tests include property-based checks against reference implementations (Hypothesis), a cross-check of every metric against `pytrec_eval`, and a durability test that kills a writer process without closing the database and then recovers.

## Limitations and next steps

- **Python speed.** The HNSW walk runs in the interpreter, so it is about 10× slower than C++ libraries at equal recall, and inserts take about 3 ms each. The algorithm is the same, so a Rust or C++ core behind the same interface (PyO3 or nanobind) is the natural next step.
- **One process, in memory.** Collections live in RAM and persist through snapshots; there is no sharding or replication.
- **Dense quality depends on the model.** LSA keeps the project dependency-free and offline. With a modern encoder such as BGE or E5, hybrid search usually clearly beats BM25 alone. Running SciFact with `--embedder st:BAAI/bge-small-en-v1.5` would show it; that run is not in this report because the benchmark machine had no access to Hugging Face.
- **Not implemented yet:** phrase queries, dynamic pruning (WAND or MaxScore), vector quantization (PQ) and a cross-encoder reranker.

## References

- S. Robertson, H. Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in IR, 2009.
- Y. Malkov, D. Yashunin. *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.* IEEE TPAMI, 2018.
- G. Cormack, C. Clarke, S. Büttcher. *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods.* SIGIR 2009.
- S. Bruch, S. Gai, A. Ingber. *An Analysis of Fusion Functions for Hybrid Retrieval.* ACM TOIS, 2023.
- J. Carbonell, J. Goldstein. *The use of MMR, diversity-based reranking for reordering documents and producing summaries.* SIGIR 1998.
- N. Halko, P.-G. Martinsson, J. Tropp. *Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions.* SIAM Review, 2011.
- N. Thakur et al. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS 2021 Datasets and Benchmarks.
- E. Kamalloo et al. *Resources for Brewing BEIR: Reproducible Reference Models and Statistical Analyses.* SIGIR 2024.

## License

[MIT](LICENSE) © 2026 Yassine Ibrahimi
