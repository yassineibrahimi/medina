# Design notes

This document explains how Medina works and why it is built this way: the data structures, the algorithms, the concurrency and durability model, and the trade-offs behind each choice. Numbers quoted here come from [BENCHMARKS.md](BENCHMARKS.md).

## 1. Goals and non-goals

**Goals**

- Implement the core of a modern search engine (an inverted index with BM25, an HNSW vector index, rank fusion, metadata filtering) from first principles, readable enough to learn from.
- Be *correct*, and prove it: every core component is checked against a reference implementation or a published number.
- Be *operable*: durable writes, crash recovery, concurrency, a REST API, metrics, a container image.
- Be *measured*: every performance claim comes from a script in the repository.

**Non-goals**

- Competing with Lucene, FAISS or Qdrant on raw speed. The engine is pure Python + NumPy on purpose. The interfaces are kept narrow (`VectorStorage`, `HNSWIndex.search`, `LexicalIndex.search`) so a compiled core could replace a component later.
- Distribution (sharding, replication). One process owns one data directory.

## 2. The big picture

```
            write path                                   read path
            ──────────                                   ─────────
documents → validate → embed (or use given vectors)      query ─┬─ analyze → BM25 top-N ─────┐
          → append to WAL (fsync optional)                      ├─ filter → bit mask (live ∧ filter)
          → apply to Collection:                                └─ embed → planner ─ exact │ HNSW ─┤
               BM25 postings, metadata index,                                                    ├→ fuse → (MMR) → hits
               vector storage, HNSW (if built)                                                   ┘
          → every N writes: snapshot, swap CURRENT, new WAL
```

All indexes inside a collection share one *document number*: an append-only integer assigned at insertion. Every structure is an array indexed by that number:

| Structure | Indexed by doc number |
|---|---|
| `LexicalIndex` | postings hold doc numbers; `doc_len[d]`, `live[d]`, forward index `d → (terms, tfs)` |
| `MetadataIndex` | postings `field → value → [d]`, numeric columns `field[d]` |
| `VectorStorage` | row `d` of a float32 matrix |
| `HNSWIndex` | node `d` of the graph |
| `Collection` | `ids[d]`, `texts[d]`, `metadata[d]`, `live[d]` |

Because numbers only grow, no structure ever needs renumbering on write. An **upsert** appends a new number and tombstones the old one, and a **delete** only flips a bit. This is the same reason Lucene segments are immutable: readers never see ids shift. Tombstones are reclaimed by `Collection.compact()`, which rebuilds everything from live documents and reuses their stored vectors, so nothing is re-embedded.

## 3. Text analysis (`analysis.py`)

The analyzer turns text into terms. Documents and queries go through the same pipeline:

1. **Tokenize on the original string.** A regex finds runs of letters, digits *and combining marks*. Without the marks, vowelled Arabic (كَتَبَ) or Hindi would be cut into single letters. The mark ranges are computed from the Unicode database at import time instead of being hard-coded. Each token keeps its `(start, end)` offsets for highlighting.
2. **Split CJK runs.** Chinese and Japanese have no spaces, so a run of Han or kana characters becomes overlapping bigrams (北京大学 → 北京, 京大, 大学), the approach of Lucene's `CJKAnalyzer`. A query bigram matches a document bigram whatever the word segmentation would have been, without a dictionary.
3. **Fold.** NFKC (full-width letters and ligatures), case folding, removal of Latin diacritics and Arabic short vowels, hamza forms unified (أ إ آ → ا), tatweel removed. Folding happens **before** stemming: the French stemmer turns *université* into `univers` but *universite* into `universit`, so stemming first would make accents matter.
4. **Stopwords.** Lucene's 33-word English list (the one BM25 baselines use), the Snowball French list and a short Arabic list. The lists are folded the same way as the text.
5. **Stem by script.** Arabic-script tokens use the Arabic Snowball stemmer; all other tokens use the configured language's stemmer. A corpus that mixes Arabic and French, like much Moroccan web text, works without per-document language detection.
6. **Unify Arabic letter variants after stemming** (ى → ي, ة → ه).

**A bug the tests caught.** Step 6 used to happen inside step 3. The Arabic stemmer handles ة itself and becomes inconsistent if it is replaced first: it stems المدينة ("the city") and مدينة ("city") to the same term, but not المدينه. A test asserting that the definite article does not change the term failed, and moving the replacement after stemming fixed it. It shows why every language in the analyzer has its own tests.

**Performance and thread safety.** Terms are memoized per raw token (`dict`, capped at 200k entries), so the cost follows the vocabulary's size, not the corpus's. Snowball stemmers keep internal state while stemming a word, so two threads must never use one at the same time. A lock guards them, and because of the cache it is rarely taken.

## 4. Inverted index and BM25 (`lexical.py`)

**Layout.** For each term, two `array('i')` buffers: the doc numbers that contain it and the term frequency in each. `array.append` is amortized O(1). At query time `np.frombuffer` gives a zero-copy NumPy view, so scoring one term is a single vectorized expression:

```python
ids = np.frombuffer(post_docs[t], np.int32)
tf = np.frombuffer(post_tfs[t], np.int32).astype(np.float32)
scores[ids] += qtf * idf * (k1 + 1) * tf / (tf + norm[ids])
```

`scores[ids] += …` is safe here because a document appears at most once in one term's postings. Across terms the accumulation is term-at-a-time. The per-document length factor `k1·(1 − b + b·|d|/avgdl)` is cached and invalidated by a version counter that every write bumps.

A subtle invariant: an `array` refuses to grow while a buffer view of it exists (`BufferError`). Views live only inside one scoring call, and writers hold the collection's write lock, so a reader's view and a writer's append never overlap.

**Scoring.** Okapi BM25 with Lucene's idf, `ln(1 + (N − df + 0.5)/(df + 0.5))`, which never goes negative, so a very common term cannot push a document's score down. Query-term frequency multiplies the term's weight, as in Lucene's bag-of-words queries.

**Deletes keep the statistics exact.** A forward index (doc → sorted term ids and tfs) lets a delete decrement `df` for exactly the document's terms and subtract its length from the total. BM25 statistics therefore always describe the *live* collection. (Lucene instead keeps deleted documents in its statistics until segments merge.) The same forward index powers `explain(doc, query)`: one binary search per query term gives the exact per-term contributions, which sum to the score.

**Validation.** A property-based test generates random corpora, queries, `k1` and `b`, and compares every score with a ten-line textbook implementation.

## 5. Vectors: storage, exact search, HNSW

### Storage and exact search (`vector/storage.py`, `vector/exact.py`)

A growable `(n, dim)` float32 matrix whose capacity doubles as it fills. Every metric is exposed as a *distance* (lower is better), so search code never branches on the metric: cosine uses `1 − a·b` with vectors normalized on insert, inner product uses `−a·b`, and L2 uses `‖a‖² + ‖b‖² − 2a·b` with squared norms cached. Exact search is one matrix-vector product and an `argpartition`: O(n) work but fully vectorized, and always exact.

### HNSW (`vector/hnsw.py`)

A from-scratch implementation of Malkov & Yashunin's algorithm.

- **Levels.** Each node draws its top layer from an exponential distribution with mean 1/ln(M), so each layer holds about 1/M of the layer below. A seeded RNG makes builds reproducible, and its state is saved with the index so inserts after a reload match a build that never stopped.
- **Insert** (Algorithm 1): greedy descent through the layers above the new node's level, then on each lower layer a beam search of width `ef_construction`, the neighbour heuristic, and reverse links. When a reverse link overflows a node's list, the list is re-pruned with the same heuristic.
- **Neighbour heuristic** (Algorithm 4): walk the candidates from nearest to farthest and keep one only if it is closer to the new node than to every neighbour already kept. Links then spread in different directions instead of all pointing into the nearest cluster, which keeps clustered data navigable.
- **Search** (Algorithms 2 and 5): greedy descent to layer 0, then a beam search of width `ef` with a min-heap of candidates and a max-heap of results. The search stops when the nearest unexplored candidate is farther than the worst result.

**Implementation details that matter in Python**

- **Layer-0 adjacency is a dense `(n, 2M)` int32 matrix plus a degree vector.** Reading a node's neighbours is a slice view, with no list-to-array conversion in the hot loop. hnswlib lays out level 0 contiguously for the same reason. The upper layers hold about 1/M of the nodes and live in a dict.
- **One vectorized distance call per expanded node.** All unvisited neighbours are filtered with a boolean mask and their distances computed in one matrix-vector product.
- **"Visited" without clearing.** Each thread keeps a `uint32` array and a generation tag that is bumped on every search. A node counts as visited if its slot equals the current tag, so nothing is ever reset, and a fresh array is allocated only when the graph outgrows it. Per-thread buffers make concurrent searches safe, like hnswlib's `VisitedListPool`.
- **Filtering and deletes.** `search(allowed=mask)` still walks through masked nodes, so they keep the graph connected, but never returns them. Until the result heap holds `ef` allowed nodes the stop bound is infinite, so a selective filter can make the search explore much of the graph. The planner (section 6) sends those queries to exact search.

**An experiment that changed a default.** The paper and hnswlib link a new node to M neighbours on layer 0; FAISS links it to 2M. Measured both ways: at equal throughput the 2M variant reaches higher recall (0.862 vs 0.828 at about 1,400 QPS), with inserts about 2× slower. So `wide_layer0=True` is the default, and the M variant stays available.

**Is it correct?** Recall is tested against exact search for all three metrics, and the graph invariants are checked (no self-loops, no duplicate links, degree bounds, neighbours exist on the layer they are linked at). Against FAISS's C++ HNSW with the same M and efConstruction, Medina reaches equal or higher recall at every `ef`, and the same recall per distance computation within 0.01 above recall 0.75. What remains is constant-factor speed: FAISS is about 10× faster per query because its loop is compiled.

## 6. The query planner

Benchmarks show a single NumPy scan beats walking the graph in Python up to roughly 25–30k vectors (128-d). The planner turns that into two thresholds, the same idea as Qdrant's `indexing_threshold` and `full_scan_threshold`:

- `hnsw_build_threshold` (default 50,000): in `vector_index="auto"` mode the graph is built only once the collection reaches this size. It is then maintained on every insert. Smaller collections never pay roughly 3 ms per insert for a graph that would not be faster.
- `exact_search_threshold` (default 20,000): if the filter leaves at most this many candidates, use exact search over just those rows. It is faster and exact, and it avoids the filtered-graph problem from section 5.

Every result records which plan ran (`results.plan`), so it is visible in the API and the UI.

## 7. Metadata filters (`filters.py`)

Filters compile to boolean masks over doc numbers, and both retrievers accept a mask. Filtering therefore happens *inside* retrieval. Post-filtering a top-k list, the common shortcut, can return an empty page when the filter is selective.

The index has two parts:

- **Inverted:** `field → typed value → [doc numbers]`. Keys carry their type, so `1`, `"1"` and `True` are different values while `2020 == 2020.0`. Each element of a list field is indexed, so equality means membership, as in MongoDB.
- **Columnar:** each numeric field is a dense float64 column with NaN where it is missing, so `$gt`, `$gte`, `$lt` and `$lte` are one vectorized comparison, and NaN compares false.

The language follows MongoDB's semantics where they are well known; for example `$ne` and `$nin` also match documents that lack the field. Malformed filters raise `InvalidFilterError`, which the API returns as HTTP 400.

## 8. Fusion (`fusion.py`)

- **Reciprocal rank fusion:** `Σ w_i / (k + rank_i)` with `k = 60`. It needs no score calibration, but it gives every retriever the same say whatever its quality.
- **Convex combination:** `(1 − α)·minmax(BM25) + α·minmax(similarity)`. It keeps the size of score gaps, but it depends on how scores are distributed in each query.
- One knob, `alpha`, weights the vector side in both methods (RRF weights are `2(1 − α)` and `2α`, so α = 0.5 is the classic unweighted RRF).
- **MMR** reranks the fused candidates to trade relevance for diversity. RAG uses it so the LLM's context holds five different passages rather than five near-copies of one.

**What the data said.** On SciFact with LSA as the dense model, equal-weight RRF *lowers* nDCG@10 (0.603 vs 0.686 for BM25), and tuning α on the train split picks α = 0, which is plain BM25. A convex blend tuned on train (α = 0.1) beats BM25 on the test queries: nDCG@10 0.693 and recall@100 0.938. Fusion pays off when the weaker retriever's influence is limited to tie-breaking, which matches Bruch et al. (2023). The protocol of tuning on train and reporting on test matters: tuning α on the test queries would have overstated the gain.

## 9. Embeddings (`embeddings.py`)

`Embedder` is a two-method protocol (`embed_documents`, `embed_query`). Keeping these separate matters because instruction-tuned models such as E5 and BGE expect different prefixes for queries and passages.

- **LSA, from scratch.** TF-IDF with sublinear term frequency, L2-normalized rows, then a truncated SVD computed by **randomized SVD** (Halko, Martinsson & Tropp): project onto `rank + 10` random directions, run 4 power iterations re-orthonormalized with QR, then take an exact SVD of the small projected matrix. Documents become `tfidf(d)·Vᵀ` (equal to `UΣ` on the training set) and queries are folded in the same way. Embedding one query used to build a SciPy sparse matrix, which cost more than the math itself; it now gathers the rows of the few terms present, with the same result to 2e-7. Dense-mode search on SciFact went from 335 to about 2,000 queries per second.
- **sentence-transformers** for real semantic search, and **OpenAI-compatible** `/embeddings` for hosted models.
- **Specs, not objects, are persisted:** `{"type": "lsa", "dim": 256}`. The OpenAI spec stores the *name* of the environment variable that holds the key, never the key itself. A fitted LSA model is saved with the collection.
- **Zero queries.** A query with no known words embeds to the zero vector, which has no cosine direction. Rather than return an arbitrary order, vector search returns nothing and hybrid search falls back to the keyword side.

## 10. Concurrency

- **Collection:** a **writer-preferring readers-writer lock**. Searches share it; writes are exclusive. As soon as a writer is waiting, new readers queue behind it, so constant search traffic cannot starve indexing. The lock is deliberately not reentrant, and public methods never call each other while holding it.
- **Work outside the lock:** query embedding, the slowest part of a semantic search, runs before the read lock is taken. Document embedding runs before the write lock.
- **Shared mutable state inside reads** is made safe explicitly: the HNSW visited buffers are per thread, the stemmer has a lock, and the analyzer and length-normalization caches tolerate races (worst case, a value is computed twice).
- **Database:** each collection has a write mutex that serializes *log append → apply → maybe snapshot*, so the log order always equals the apply order.
- **Processes:** a `LOCK` file held with `flock` (POSIX) or `msvcrt.locking` (Windows) stops a second process from opening the same directory, for example running `medina index` while the server is up. The OS releases it if the process dies.

The test suite runs concurrent searches against concurrent writes, and concurrent graph searches against sequential ones.

## 11. Durability (`database.py`)

**On disk**

```
collections/<name>/
  CURRENT              "7": the live snapshot
  snapshot-00000007/   manifest.json, documents.jsonl, lexical.npz/json, vectors.npz, graph.npz, embedder.npz
  wal-00000007.log     every write accepted after snapshot 7
```

**Write-ahead log.** Every upsert or delete is appended *before* it is applied: one line per record, `<crc32 hex> <json>\n`. Upsert records carry the embedding vectors as base64 float32. Replay therefore never calls a model: it is fast, needs no network, and is bit-identical even if the model is nondeterministic or has changed since.

**Recovery.** Read `CURRENT`, load that snapshot, replay its log.

- A bad record at the **end** of the log is a torn write (the process died mid-append). It is dropped and the file is truncated to the last good record before new appends go after it.
- A bad record **anywhere else** means real corruption. Opening fails with `CorruptLogError` instead of silently dropping data.

**Snapshots.** After `snapshot_every` writes: save the collection to `snapshot-(n+1)`, with every file written to a temporary name and renamed into place, and `manifest.json` written last as the commit marker. Then switch `CURRENT` atomically (`os.replace`, then fsync the directory), start `wal-(n+1)`, and delete the old pair. A crash at any step leaves either the old consistent pair or the new one; leftovers from an interrupted snapshot are removed on the next open. This is the scheme LevelDB uses with its `CURRENT` file and log, and Redis with AOF plus RDB.

**fsync policy.** `Database(fsync=False)` flushes every record to the OS, so a crash of the *process* loses nothing, while an OS crash or power cut can lose the last records. `fsync=True` survives power loss at the cost of one disk flush per write. Snapshots and the `CURRENT` switch are always fsynced.

**How it is tested.** A test starts a real Python subprocess that creates a collection, writes several batches, triggers a snapshot, deletes a document, writes again, and calls `os._exit(0)` without closing anything. The parent reopens the directory and checks every document, the delete, that the LSA model came back, and that the files were compacted to a single snapshot and log. Further tests append a torn record by hand, corrupt a record in the middle, and leave orphan snapshot directories.

## 12. The service (`server/`)

- **FastAPI** with plain `def` endpoints, which run in its thread pool, so searches run in parallel under the read lock.
- **Errors** map to status codes: unknown collection or document → 404, duplicate → 409, invalid filter, document or dimension → 400, request validation → 422, LLM upstream failure → 502.
- **Auth:** optional bearer token, compared in constant time (`secrets.compare_digest`).
- **Metrics:** a small Prometheus exposition written by hand: request counters and latency histograms per *route template* (not raw path, which would explode label cardinality), plus a documents-per-collection gauge.
- **Snippets** are built on the server and HTML-escaped, with only `<mark>` added. Server offsets count Unicode code points while JavaScript strings count UTF-16 units, so building HTML on the client would misplace highlights around emoji or rare CJK characters.
- **Web UI:** one dependency-free HTML file served by the app. It uses no external fonts or CDNs, so it works offline and in mainland China. Arabic snippets use `dir="auto"`, so they render right-to-left. RAG answers are built from text nodes, never `innerHTML`, because model output is untrusted.

## 13. RAG (`rag.py`)

Retrieve `k` passages with hybrid search and MMR (diversity 0.3), number them, and ask the model to answer *only* from them, citing `[n]`. Citations are parsed back and mapped to document ids; numbers outside the range are dropped. Any OpenAI-compatible endpoint works, configured by three environment variables.

Without an LLM, the answer is **extractive**: split the retrieved passages into sentences and pick the one covering the question's rarest terms (sum of BM25 idf over shared terms, with a small bonus for higher-ranked passages). The answer is always a real sentence with a real citation, never a hallucination.

## 14. Evaluation methodology (`eval/`)

- Metrics follow `trec_eval`: graded linear gains for nDCG, "relevant" meaning judgment > 0, and MAP cut at k divided by the total number of relevant documents. All of them are tested against `pytrec_eval`.
- Every judged query counts; a query with no results scores 0. Some evaluation scripts drop such queries, which inflates averages.
- LSA is fitted on corpus text only, never on queries or judgments.
- Hyperparameters such as the fusion weight are tuned on the train split and reported on test.
- Downloaded datasets are checked against the authors' published MD5, and archives are extracted with zip-slip protection.

## 15. Testing strategy

174 tests, 97% line and branch coverage, run in CI on Python 3.10 to 3.13 along with `ruff` and `mypy --strict`.

| Kind | Examples |
|---|---|
| Property-based (Hypothesis) | BM25 vs a reference implementation; analyzer offsets on arbitrary Unicode; chunk sizes never above the limit |
| Differential | metrics vs `pytrec_eval`; randomized SVD vs exact SVD; HNSW vs exact search |
| Invariants | HNSW graph structure; deletes keep BM25 statistics exact; save → load gives identical results |
| Fault injection | process killed mid-write; torn and corrupted log records; orphan snapshot directories; second process locked out |
| Concurrency | parallel searches during writes; parallel HNSW searches; concurrent analysis |
| API and CLI | every endpoint and status code, auth, metrics output, every CLI command |

## 16. Limitations and future work

- **A compiled core.** The HNSW walk and BM25 accumulation are the hot loops. A Rust (PyO3) or C++ (nanobind) implementation behind the same interfaces would close most of the 10× gap.
- **Dynamic pruning** for BM25 (MaxScore or block-max WAND) would skip postings that cannot reach the top k; today every posting of every query term is scored.
- **Quantization** (product or scalar) to cut vector memory 4–32×, with re-scoring against full vectors.
- **Segments and background merges** instead of whole-collection snapshots, so snapshot cost tracks recent writes rather than total size.
- **Phrase and proximity queries**, which need term positions in the postings.
- **A cross-encoder reranker** as a third stage after fusion.
