# Benchmarks

Every number in this report was produced by the scripts in [`benchmarks/`](../benchmarks) and the `medina eval` command. The raw results are in [`benchmarks/results/`](../benchmarks/results) as JSON, and the charts are rendered from those files by `benchmarks/plot.py`.

**Machine.** Cloud VM, 2 vCPUs (Intel Xeon @ 2.30 GHz), 7 GB RAM, Linux, Python 3.13, NumPy 2.5, FAISS 1.16. Every measurement is single-threaded, one query at a time. Throughput on a shared VM moves by up to ±30% between runs. Recall and quality metrics are deterministic and do not move.

## 1. Retrieval quality: BEIR SciFact

[SciFact](https://github.com/allenai/scifact) asks for the scientific abstracts that support or refute an expert-written claim. The BEIR version has 5,183 abstracts and 300 test queries (809 train queries) with human relevance judgments. The archive used here matches the MD5 checksum published by the BEIR authors (`5f7d1de60b170fc8027bb7898e2efca1`). Each document's title and abstract are indexed as one field, the "flat" setup.

```bash
medina eval scifact --embedder lsa --lsa-dim 256 --output benchmarks/results/beir_scifact.json
```

| Method | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | MAP@10 | Queries/s |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (k1 = 1.2, b = 0.75) | **0.6857** | 0.8135 | 0.9209 | 0.6509 | 0.6388 | 2,826 |
| Dense, LSA 256-d | 0.5145 | 0.6657 | 0.8800 | 0.4736 | 0.4603 | 1,900 |
| Hybrid, RRF (α = 0.5) | 0.6031 | 0.7729 | **0.9383** | 0.5581 | 0.5434 | 1,333 |
| Hybrid, convex (α = 0.5) | 0.6606 | 0.8088 | 0.9350 | 0.6199 | 0.6065 | 1,290 |

Indexing the corpus, including fitting LSA, took 8.2 s.

**Is the BM25 implementation right?** Published BM25 results on the same data: **0.665** in the BEIR paper (Elasticsearch, title and body in separate fields) and **0.679** for Anserini's "flat" BM25, the same title-plus-body setup used here (Kamalloo et al., *Resources for Brewing BEIR*, Table 3). Medina's 0.686 is within 0.01 of the reference with the same setup. The small gap is expected from differences in tokenization, stemming (Snowball English vs Porter) and parameters (k1/b of 1.2/0.75 vs 0.9/0.4).

### Tuning fusion without touching the test set

`alpha` is the weight of the vector side. It is chosen on the 809 **train** queries, then applied unchanged to the 300 **test** queries.

```bash
python benchmarks/fusion_sweep.py ~/.cache/medina/datasets/scifact --out benchmarks/results/fusion_sweep_scifact.json
```

nDCG@10 on the train queries as `alpha` grows from 0 (BM25 only) to 1 (vectors only):

| α | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RRF | **0.6937** | 0.6717 | 0.6454 | 0.6262 | 0.6060 | 0.5905 | 0.5636 | 0.5462 | 0.5280 | 0.5091 | 0.4909 |
| Convex | 0.6937 | **0.6961** | 0.6953 | 0.6863 | 0.6721 | 0.6497 | 0.6179 | 0.5844 | 0.5579 | 0.5251 | 0.4909 |

Test results with the chosen weights:

| Method | nDCG@10 | Recall@100 |
|---|---:|---:|
| BM25 | 0.6857 | 0.9209 |
| Hybrid RRF, α tuned on train (picks α = 0, so it is BM25) | 0.6857 | 0.9209 |
| Hybrid convex, α = 0.1 tuned on train | **0.6932** | **0.9377** |

![nDCG@10 on SciFact](assets/beir_scifact.png)

**What this shows.**

1. With a weak dense model, equal-weight RRF *hurts* top-10 quality: 0.603 vs 0.686. RRF gives both lists the same say however good they are, and LSA is far below BM25 on this task.
2. A convex blend keeps the size of score gaps, so a small vector weight can break BM25's near-ties without overriding its confident matches. Tuned on train, it beats BM25 on held-out queries in nDCG@10 (+0.008) and recall@100 (+0.017). This agrees with Bruch et al. (2023), who find a tuned convex combination more robust than RRF.
3. Hybrid raises recall@100 in every configuration. That matters for a second-stage reranker or for building RAG contexts, even where nDCG@10 drops.

The numbers above use LSA so that they run offline. With a modern encoder the dense side would be much stronger: the same sweep with `--embedder st:BAAI/bge-small-en-v1.5` is a one-flag change. It was not run here because the benchmark machine could not reach Hugging Face.

## 2. Approximate nearest neighbours: Medina HNSW vs FAISS vs exact search

```bash
python benchmarks/ann_benchmark.py --n 20000 --dim 128 --faiss --out benchmarks/results/ann_synthetic_20k.json
python benchmarks/ann_benchmark.py --n 20000 --dim 128 --narrow --out benchmarks/results/ann_synthetic_20k_narrow.json
```

**Data.** 20,000 vectors and 500 queries, 128 dimensions, drawn from a mixture of 200 Gaussians (cluster spread 2.0, then L2-normalized, cosine distance). Uniform random data has no structure and real embeddings have a lot; a mixture sits between the two, and with this spread the recall curve is informative rather than saturated at 1.0. Both indexes use M = 16, efConstruction = 100. Ground truth comes from exact search. "Distance computations" counts every vector compared with the query: Medina's own counter and FAISS's `hnsw_stats.ndis`.

| ef | Medina recall@10 | Medina QPS | Medina dist/query | FAISS recall@10 | FAISS QPS | FAISS dist/query |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.581 | 4,355 | 481 | 0.578 | 55,325 | 434 |
| 16 | 0.681 | 3,963 | 640 | 0.671 | 38,241 | 576 |
| 24 | 0.743 | 2,956 | 834 | 0.728 | 26,498 | 746 |
| 32 | 0.776 | 2,368 | 1,021 | 0.765 | 21,583 | 914 |
| 48 | 0.828 | 1,685 | 1,407 | 0.814 | 15,690 | 1,249 |
| 64 | 0.862 | 1,353 | 1,786 | 0.847 | 13,687 | 1,584 |
| 96 | 0.905 | 853 | 2,529 | 0.894 | 12,141 | 2,249 |
| 128 | 0.932 | 688 | 3,247 | 0.922 | 8,863 | 2,902 |
| 192 | 0.963 | 469 | 4,582 | 0.954 | 5,010 | 4,125 |
| 256 | 0.979 | 370 | 5,787 | 0.973 | 3,744 | 5,247 |

Exact search (one NumPy matrix-vector product + partial sort): recall 1.0, 1,459 QPS, 0.69 ms per query, 20,000 distance computations. Build time: Medina 55.6 s (2.8 ms per vector), FAISS 2.3 s.

![Recall vs speed and recall vs work](assets/ann_tradeoff.png)

**What this shows.**

- **The algorithm matches FAISS.** At every `ef`, Medina's recall is equal to or slightly above FAISS's, and plotted against distance computations the two curves nearly coincide. Interpolated to FAISS's work budgets, Medina's recall is within 0.01 of FAISS's for every budget above about 900 distance computations (recall above 0.75). At the smallest budgets FAISS is up to 0.03 ahead. The graph construction, the neighbour heuristic and the search are doing the same job as a mature C++ library.
- **The remaining gap is the language.** At equal recall FAISS is about 10× faster per query and builds about 24× faster. That is the cost of running the graph walk in the Python interpreter instead of compiled code with SIMD distance kernels.

### Layer-0 link density (an experiment that changed a default)

In the paper and in hnswlib, a new node links to M neighbours on layer 0. FAISS links it to 2M. Medina supports both (`HNSWParams.wide_layer0`):

| ef | 2M links: recall | QPS | 2M links: dist/query | M links: recall | QPS | M links: dist/query |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.776 | 2,368 | 1,021 | 0.759 | 2,419 | 810 |
| 64 | 0.862 | 1,353 | 1,786 | 0.828 | 1,426 | 1,402 |
| 128 | 0.932 | 688 | 3,247 | 0.903 | 758 | 2,586 |
| 256 | 0.979 | 370 | 5,787 | 0.961 | 392 | 4,710 |

At the same throughput the denser graph reaches higher recall: 0.862 at 1,353 QPS against 0.828 at 1,426 QPS. Inserts are about 2× slower (55.6 s vs 27.5 s for 20k vectors). Queries usually matter more than inserts, so 2M links is the default.

### Real embeddings: SciFact abstracts as 256-d LSA vectors

```bash
python benchmarks/ann_benchmark.py --data docs.npy --queries-file queries.npy --faiss
```

5,183 document vectors and 300 query vectors from the LSA model of section 1.

| ef | Medina recall@10 | Medina QPS | Medina dist/query | FAISS recall@10 | FAISS QPS | FAISS dist/query |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.858 | 6,288 | 256 | 0.852 | 55,629 | 244 |
| 16 | 0.920 | 4,685 | 332 | 0.915 | 43,461 | 322 |
| 32 | 0.966 | 2,819 | 515 | 0.963 | 27,436 | 506 |
| 64 | 0.990 | 1,534 | 847 | 0.987 | 15,701 | 836 |
| 128 | 0.996 | 812 | 1,415 | 0.997 | 8,180 | 1,402 |

Exact search on this set: 3,455 QPS (0.29 ms). Real embeddings are much easier than the synthetic mixture: recall@10 reaches 0.99 at ef = 64 while comparing the query with only 16% of the corpus. At 5k vectors, though, exact search is still the faster choice, which is what the planner picks.

## 3. Scaling: when does the graph pay off?

```bash
python benchmarks/scaling_benchmark.py --out benchmarks/results/scaling.json
```

One index grows from 1,000 to 100,000 vectors (same distribution as section 2). At each size it answers 300 queries at ef = 64.

| Vectors | Exact, ms | HNSW, ms | Exact ÷ HNSW | HNSW recall@10 | HNSW dist/query | Build so far, s |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.02 | 0.60 | 0.04 | 0.991 | 817 | 1 |
| 2,000 | 0.03 | 0.64 | 0.05 | 0.969 | 1,190 | 3 |
| 5,000 | 0.12 | 0.68 | 0.17 | 0.915 | 1,605 | 10 |
| 10,000 | 0.21 | 0.72 | 0.30 | 0.890 | 1,752 | 24 |
| 20,000 | 0.53 | 0.75 | 0.71 | 0.844 | 1,794 | 56 |
| 50,000 | 1.46 | 0.83 | 1.75 | 0.815 | 1,725 | 148 |
| 100,000 | 3.23 | 0.83 | **3.89** | 0.808 | 1,631 | 291 |

![Latency and distance computations vs collection size](assets/scaling.png)

**What this shows.**

- Exact search does N distance computations and its latency grows linearly. HNSW's work stays roughly flat, near 1,700 distance computations from 10k to 100k vectors. This is the logarithmic behaviour the paper predicts.
- At ef = 64, HNSW's latency crosses below exact search between 20k and 50k vectors, around 25–30k. At 100k it answers 3.9× faster.
- At a fixed `ef`, recall falls slowly as the collection grows. Holding recall constant needs a larger `ef`, which moves the crossover later.

This is where the planner's defaults come from. Collections below 50,000 vectors (`hnsw_build_threshold`) never pay to build a graph. Filtered queries that leave at most 20,000 candidates (`exact_search_threshold`) use exact search even when a graph exists, because there one vectorized scan is faster and always exact.

## 4. Correctness checks behind the numbers

- **BM25**: Hypothesis generates random corpora, queries, `k1` and `b`, and every score must match a textbook implementation to 1e-4 relative error (`tests/test_lexical.py`).
- **Metrics**: nDCG, recall, precision, MAP and MRR must match `pytrec_eval` (the Python binding of NIST's `trec_eval`) to 1e-9 on 40 random queries with graded judgments (`tests/test_metrics.py`).
- **HNSW**: recall against exact search for all three metrics, graph invariants (no self-loops, no duplicate links, degree bounds, level consistency), filtered search, determinism, save/load equivalence and concurrent searches (`tests/test_hnsw.py`).
- **Randomized SVD**: singular values must match NumPy's exact SVD (`tests/test_embeddings.py`).

## Reproducing

```bash
pip install -e ".[dev,bench]"
medina eval scifact --embedder lsa --output benchmarks/results/beir_scifact.json   # downloads SciFact
python benchmarks/fusion_sweep.py ~/.cache/medina/datasets/scifact --out benchmarks/results/fusion_sweep_scifact.json
python benchmarks/ann_benchmark.py --n 20000 --dim 128 --faiss --out benchmarks/results/ann_synthetic_20k.json
python benchmarks/ann_benchmark.py --n 20000 --dim 128 --narrow --out benchmarks/results/ann_synthetic_20k_narrow.json
python benchmarks/scaling_benchmark.py --out benchmarks/results/scaling.json
python benchmarks/plot.py
```

The SciFact download comes from the BEIR authors' server and is verified against their published checksum.
