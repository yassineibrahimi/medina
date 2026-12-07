"""How query cost grows with collection size: HNSW vs exact search.

    python benchmarks/scaling_benchmark.py --sizes 1000,5000,20000,50000 --out scaling.json

For each size the same Gaussian-mixture data is indexed, then queried at a
fixed ``ef``. Exact search does N distance computations per query; HNSW
should do far fewer, growing roughly logarithmically. Latency shows where the
graph starts to beat one vectorized NumPy scan, which is the threshold
Medina's query planner uses.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ann_benchmark import gaussian_mixture, recall, summarize, timed_queries

from medina.vector import HNSWIndex, HNSWParams, exact_search


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sizes", default="1000,2000,5000,10000,20000,50000,100000")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--clusters", type=int, default=200)
    parser.add_argument("--ef", type=int, default=64)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=100)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    sizes = [int(s) for s in args.sizes.split(",")]
    data, queries = gaussian_mixture(
        max(sizes), args.queries, args.dim, args.clusters, 2.0, args.seed
    )
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    index = HNSWIndex.create(
        args.dim, "cosine", HNSWParams(args.m, args.ef_construction, seed=args.seed)
    )
    rows = []
    built = 0
    build_seconds = 0.0
    for n in sizes:  # grow one index instead of rebuilding from scratch at each size
        start = time.perf_counter()
        index.add(data[built:n])
        build_seconds += time.perf_counter() - start
        built = n
        truth, exact_lat = timed_queries(
            lambda q: exact_search(index.storage, q, args.k)[0], queries
        )
        index.distance_computations = 0
        found, hnsw_lat = timed_queries(lambda q: index.search(q, args.k, ef=args.ef)[0], queries)
        row = {
            "n": n,
            "build_seconds_cumulative": build_seconds,
            "exact": summarize(exact_lat),
            "hnsw": summarize(hnsw_lat)
            | {
                "recall": float(np.mean([recall(f, t) for f, t in zip(found, truth, strict=True)])),
                "distance_computations": index.distance_computations / len(queries),
            },
        }
        rows.append(row)
        print(
            f"n={n:>7,}: exact {row['exact']['mean_ms']:6.2f} ms | "
            f"hnsw {row['hnsw']['mean_ms']:6.2f} ms, recall {row['hnsw']['recall']:.3f}, "
            f"{row['hnsw']['distance_computations']:.0f} dist/query",
            flush=True,
        )

    report = {
        "dim": args.dim,
        "ef": args.ef,
        "k": args.k,
        "m": args.m,
        "ef_construction": args.ef_construction,
        "queries": args.queries,
        "rows": rows,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
