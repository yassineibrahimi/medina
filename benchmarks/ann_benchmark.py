"""Recall/speed benchmark: Medina's HNSW vs exact search, with FAISS HNSW as a reference.

    python benchmarks/ann_benchmark.py --n 20000 --dim 128 --faiss --out results.json
    python benchmarks/ann_benchmark.py --data vectors.npy --queries-file queries.npy

Every number is measured on one thread, one query at a time, so it reflects
per-query latency rather than batch throughput. Recall@k is the fraction of
the exact k nearest neighbours that the index returns.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medina import __version__
from medina.vector import HNSWIndex, HNSWParams, exact_search


def gaussian_mixture(n: int, nq: int, dim: int, clusters: int, spread: float, seed: int):
    """Points around random cluster centres: structured like real embeddings, not trivially easy."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((clusters, dim)).astype(np.float32)

    def sample(count: int) -> np.ndarray:
        labels = rng.integers(0, clusters, count)
        noise = rng.standard_normal((count, dim)).astype(np.float32)
        return centres[labels] + spread * noise

    return sample(n), sample(nq)


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return len(set(found.tolist()) & set(truth.tolist())) / len(truth)


def timed_queries(fn, queries: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    results, latencies = [], np.empty(len(queries))
    for i, q in enumerate(queries):
        start = time.perf_counter()
        results.append(fn(q))
        latencies[i] = time.perf_counter() - start
    return results, latencies


def summarize(latencies: np.ndarray) -> dict[str, float]:
    return {
        "qps": float(len(latencies) / latencies.sum()),
        "mean_ms": float(latencies.mean() * 1000),
        "p50_ms": float(np.percentile(latencies, 50) * 1000),
        "p99_ms": float(np.percentile(latencies, 99) * 1000),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.data:
        data = np.load(args.data).astype(np.float32)
        queries = np.load(args.queries_file).astype(np.float32)
        dataset = f"{Path(args.data).stem} ({data.shape[0]}×{data.shape[1]})"
    else:
        data, queries = gaussian_mixture(
            args.n, args.queries, args.dim, args.clusters, args.spread, args.seed
        )
        dataset = f"gaussian mixture ({args.n}×{args.dim}, {args.clusters} clusters)"
    if args.metric == "cosine":
        data /= np.linalg.norm(data, axis=1, keepdims=True)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    k, efs = args.k, [int(e) for e in args.ef.split(",")]
    print(f"dataset: {dataset}, {len(queries)} queries, k={k}", flush=True)

    params = HNSWParams(
        m=args.m, ef_construction=args.ef_construction, seed=args.seed, wide_layer0=not args.narrow
    )
    index = HNSWIndex.create(data.shape[1], args.metric, params)
    start = time.perf_counter()
    index.add(data)
    build_s = time.perf_counter() - start
    print(
        f"medina HNSW built in {build_s:.1f}s ({1000 * build_s / len(data):.2f} ms/vector)",
        flush=True,
    )

    storage = index.storage
    truth, exact_lat = timed_queries(lambda q: exact_search(storage, q, k)[0], queries)
    report: dict[str, Any] = {
        "dataset": dataset,
        "n": len(data),
        "dim": int(data.shape[1]),
        "queries": len(queries),
        "k": k,
        "metric": args.metric,
        "hnsw_params": {
            "m": args.m,
            "ef_construction": args.ef_construction,
            "wide_layer0": not args.narrow,
        },
        "exact": summarize(exact_lat) | {"recall": 1.0, "distance_computations": len(data)},
        "medina": {
            "build_seconds": build_s,
            "levels": index.stats()["nodes_per_level"],
            "runs": [],
        },
    }
    print(
        f"exact search: {report['exact']['qps']:.0f} QPS, {report['exact']['mean_ms']:.2f} ms",
        flush=True,
    )

    for ef in efs:
        index.distance_computations = 0
        found, lat = timed_queries(lambda q, ef=ef: index.search(q, k, ef=ef)[0], queries)
        row = summarize(lat) | {
            "ef": ef,
            "recall": float(np.mean([recall(f, t) for f, t in zip(found, truth, strict=True)])),
            "distance_computations": index.distance_computations / len(queries),
        }
        report["medina"]["runs"].append(row)
        print(
            f"medina ef={ef:4d}: recall@{k}={row['recall']:.4f}  {row['qps']:7.0f} QPS  "
            f"{row['mean_ms']:.2f} ms  {row['distance_computations']:.0f} dist/query",
            flush=True,
        )

    if args.faiss:
        import faiss

        faiss.omp_set_num_threads(1)
        metric = faiss.METRIC_L2 if args.metric == "l2" else faiss.METRIC_INNER_PRODUCT
        fidx = faiss.IndexHNSWFlat(data.shape[1], args.m, metric)
        fidx.hnsw.efConstruction = args.ef_construction
        start = time.perf_counter()
        fidx.add(data)
        fbuild = time.perf_counter() - start
        report["faiss"] = {"version": faiss.__version__, "build_seconds": fbuild, "runs": []}
        print(f"faiss HNSW built in {fbuild:.1f}s", flush=True)
        for ef in efs:
            fidx.hnsw.efSearch = ef
            faiss.cvar.hnsw_stats.reset()
            found, lat = timed_queries(lambda q: fidx.search(q[None, :], k)[1][0], queries)
            row = summarize(lat) | {
                "ef": ef,
                "recall": float(np.mean([recall(f, t) for f, t in zip(found, truth, strict=True)])),
                "distance_computations": faiss.cvar.hnsw_stats.ndis / len(queries),
            }
            report["faiss"]["runs"].append(row)
            print(
                f"faiss  ef={ef:4d}: recall@{k}={row['recall']:.4f}  {row['qps']:7.0f} QPS",
                flush=True,
            )

    report["environment"] = {
        "medina": __version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n", type=int, default=20000, help="vectors (synthetic data)")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--clusters", type=int, default=200)
    parser.add_argument("--spread", type=float, default=2.0, help="cluster std (synthetic data)")
    parser.add_argument("--data", help=".npy file with the vectors to index")
    parser.add_argument("--queries-file", help=".npy file with query vectors (with --data)")
    parser.add_argument("--metric", choices=["cosine", "ip", "l2"], default="cosine")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=100)
    parser.add_argument("--ef", default="10,16,24,32,48,64,96,128,192,256")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--faiss", action="store_true", help="also benchmark FAISS IndexHNSWFlat")
    parser.add_argument(
        "--narrow", action="store_true", help="link new nodes to m (not 2m) on layer 0"
    )
    parser.add_argument("--out", type=Path, help="write the report as JSON")
    args = parser.parse_args()
    report = run(args)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
