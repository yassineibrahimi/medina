"""Tune the hybrid fusion weight on a BEIR train split, report on the test split.

    python benchmarks/fusion_sweep.py path/to/scifact --out results.json

``alpha`` is the weight of the vector side (0 = BM25 only, 1 = vectors only).
It is chosen on the *train* queries and then applied, unchanged, to the
*test* queries, so the test numbers are not tuned on the test set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medina import CollectionConfig
from medina.eval import build_collection, evaluate, load_beir
from medina.eval.runner import run_queries

ALPHAS = [round(0.1 * i, 1) for i in range(11)]


def ndcg(collection, dataset, **options) -> float:
    run, _ = run_queries(collection, dataset, k=100, **options)
    return evaluate(run, dataset.qrels, ["ndcg@10"])["ndcg@10"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "dataset", type=Path, help="BEIR dataset directory with train and test qrels"
    )
    parser.add_argument("--lsa-dim", type=int, default=256)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    train = load_beir(args.dataset, "train")
    test = load_beir(args.dataset, "test")
    config = CollectionConfig(embedder={"type": "lsa", "dim": args.lsa_dim}, vector_index="flat")
    collection, _ = build_collection(test, config)
    print(f"{test.name}: {len(train.queries)} train / {len(test.queries)} test queries", flush=True)

    sweep: dict[str, list[float]] = {}
    best: dict[str, float] = {}
    for fusion in ("rrf", "convex"):
        scores = [ndcg(collection, train, mode="hybrid", fusion=fusion, alpha=a) for a in ALPHAS]
        sweep[fusion] = scores
        best[fusion] = ALPHAS[max(range(len(ALPHAS)), key=scores.__getitem__)]
        print(
            f"train {fusion:6s}: "
            + "  ".join(f"{a:.1f}:{s:.4f}" for a, s in zip(ALPHAS, scores, strict=True))
        )

    rows = [
        ("BM25", {"mode": "lexical"}),
        ("Dense (LSA)", {"mode": "vector"}),
        ("Hybrid RRF, α=0.5", {"mode": "hybrid", "fusion": "rrf", "alpha": 0.5}),
        (
            f"Hybrid RRF, α={best['rrf']} (tuned on train)",
            {"mode": "hybrid", "fusion": "rrf", "alpha": best["rrf"]},
        ),
        ("Hybrid convex, α=0.5", {"mode": "hybrid", "fusion": "convex", "alpha": 0.5}),
        (
            f"Hybrid convex, α={best['convex']} (tuned on train)",
            {"mode": "hybrid", "fusion": "convex", "alpha": best["convex"]},
        ),
    ]
    results = []
    for label, options in rows:
        run, _ = run_queries(collection, test, k=100, **options)
        metrics = evaluate(run, test.qrels, ["ndcg@10", "recall@100"])
        results.append({"label": label, "options": options, "metrics": metrics})
        print(
            f"test  {label:42s} nDCG@10 {metrics['ndcg@10']:.4f}  R@100 {metrics['recall@100']:.4f}"
        )

    if args.out:
        report = {
            "dataset": test.name,
            "train_queries": len(train.queries),
            "test_queries": len(test.queries),
            "lsa_dim": args.lsa_dim,
            "alphas": ALPHAS,
            "train_ndcg@10": sweep,
            "best_alpha": best,
            "test": results,
        }
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
