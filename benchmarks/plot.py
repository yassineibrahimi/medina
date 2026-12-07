"""Render the benchmark charts in docs/assets from the JSON results.

    python benchmarks/plot.py

Colors follow one identity per entity across every chart: Medina HNSW is blue,
FAISS orange, the narrow-layer-0 variant aqua, and exact search a neutral gray
reference.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
ASSETS = ROOT / "docs" / "assets"

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
MEDINA = "#257de0"  # categorical slot 1
FAISS = "#f47230"  # slot 2
NARROW = "#00b894"  # slot 3
EXACT = "#8a8a8a"  # neutral reference, not a categorical slot

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "font.size": 10,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }
)


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def _series(ax, xs, ys, color, label, *, end_label=True, dx=0.0, dy=0.0):
    ax.plot(xs, ys, color=color, label=label, zorder=3)
    ax.scatter(xs, ys, s=42, color=color, edgecolor=SURFACE, linewidth=2, zorder=4)
    if end_label:
        ax.annotate(
            label,
            (xs[-1], ys[-1]),
            xytext=(6 + dx, dy),
            textcoords="offset points",
            color=TEXT,
            fontsize=9,
            va="center",
        )


def _thousands(value: float, _pos: int) -> str:
    if value >= 1000:
        return f"{value / 1000:g}K"
    return f"{value:g}"


def ann_chart() -> None:
    wide = json.loads((RESULTS / "ann_synthetic_20k.json").read_text(encoding="utf-8"))
    narrow = json.loads((RESULTS / "ann_synthetic_20k_narrow.json").read_text(encoding="utf-8"))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    runs = [
        (wide["medina"]["runs"], MEDINA, "Medina HNSW"),
        (narrow["medina"]["runs"], NARROW, "Medina, M links on layer 0"),
        (wide["faiss"]["runs"], FAISS, "FAISS HNSW (C++)"),
    ]
    for rows, color, label in runs:
        _series(
            left,
            [r["recall"] for r in rows],
            [r["qps"] for r in rows],
            color,
            label,
            end_label=False,
        )
        _series(
            right,
            [r["recall"] for r in rows],
            [r["distance_computations"] for r in rows],
            color,
            label,
            end_label=False,
        )
    exact = wide["exact"]
    left.scatter([1.0], [exact["qps"]], s=64, color=EXACT, edgecolor=SURFACE, linewidth=2, zorder=4)
    left.annotate(
        "Exact search\n(one NumPy scan)",
        (1.0, exact["qps"]),
        xytext=(-8, -18),
        textcoords="offset points",
        ha="right",
        color=TEXT_2,
        fontsize=9,
    )
    left.set_yscale("log")
    left.yaxis.set_major_formatter(FuncFormatter(_thousands))
    left.set_title("Speed: queries per second, one thread")
    left.set_xlabel("Recall@10")
    right.set_title("Work: distance computations per query")
    right.set_xlabel("Recall@10")
    right.yaxis.set_major_formatter(FuncFormatter(_thousands))
    right.annotate(
        f"Exact search: {exact['distance_computations']:,} per query",
        xy=(0.02, 0.95),
        xycoords="axes fraction",
        color=TEXT_2,
        fontsize=9,
        va="top",
    )
    for ax in (left, right):
        _style(ax)
        ax.set_xlim(0.55, 1.01)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    n, dim = wide["n"], wide["dim"]
    fig.text(
        0.01,
        0.01,
        f"{n:,} vectors, {dim} dimensions (Gaussian mixture), {wide['queries']} queries, "
        f"M={wide['hnsw_params']['m']}, efConstruction={wide['hnsw_params']['ef_construction']}; "
        "points are ef = 10…256.",
        color=TEXT_2,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(ASSETS / "ann_tradeoff.png", dpi=160)
    plt.close(fig)


def scaling_chart() -> None:
    data = json.loads((RESULTS / "scaling.json").read_text(encoding="utf-8"))
    rows = data["rows"]
    sizes = [r["n"] for r in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    _series(left, sizes, [r["exact"]["mean_ms"] for r in rows], EXACT, "Exact search")
    _series(left, sizes, [r["hnsw"]["mean_ms"] for r in rows], MEDINA, f"HNSW, ef={data['ef']}")
    _series(right, sizes, sizes, EXACT, "Exact search")
    _series(right, sizes, [r["hnsw"]["distance_computations"] for r in rows], MEDINA, "HNSW")
    left.set_title("Mean latency per query (ms)")
    right.set_title("Distance computations per query")
    for ax in (left, right):
        _style(ax)
        ax.set_xscale("log")
        ax.set_xlabel("Vectors in the collection")
        ax.xaxis.set_major_formatter(FuncFormatter(_thousands))
        ax.set_xlim(sizes[0] * 0.8, sizes[-1] * 2.6)
    right.set_yscale("log")
    right.yaxis.set_major_formatter(FuncFormatter(_thousands))
    recalls = ", ".join(f"{r['hnsw']['recall']:.2f}" for r in rows)
    fig.text(
        0.01,
        0.01,
        f"{data['dim']} dimensions, cosine, M={data['m']}, "
        f"efConstruction={data['ef_construction']}, "
        f"{data['queries']} queries per size. HNSW recall@10 at each size: {recalls}.",
        color=TEXT_2,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ASSETS / "scaling.png", dpi=160)
    plt.close(fig)


def beir_chart(name: str = "fusion_sweep_scifact.json") -> None:
    path = RESULTS / name
    if not path.exists():
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    # RRF tuned on train picks alpha=0, which is plain BM25: leave that duplicate out.
    rows = [r for r in report["test"] if not r["label"].startswith("Hybrid RRF, α=0.0")]
    labels = [r["label"] for r in rows]
    values = [r["metrics"]["ndcg@10"] for r in rows]
    colors = [EXACT if label == "BM25" else MEDINA for label in labels]
    fig, ax = plt.subplots(figsize=(8.8, 0.5 * len(rows) + 1.2))
    positions = list(range(len(rows)))[::-1]
    ax.barh(positions, values, height=0.36, color=colors, zorder=3)
    for y, v in zip(positions, values, strict=True):
        ax.annotate(
            f"{v:.3f}",
            (v, y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=9.5,
        )
    ax.axvline(values[labels.index("BM25")], color=EXACT, linewidth=1, zorder=2)
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", labelcolor=TEXT, labelsize=10)
    ax.set_xlim(0, max(values) * 1.12)
    ax.grid(axis="y", visible=False)
    names = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "fiqa": "FiQA"}
    dataset = names.get(report["dataset"], report["dataset"])
    ax.set_title(f"nDCG@10 on BEIR {dataset}, {report['test_queries']} test queries")
    _style(ax)
    fig.tight_layout()
    fig.savefig(ASSETS / "beir_scifact.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    ann_chart()
    scaling_chart()
    beir_chart()
    print(f"charts written to {ASSETS}")


if __name__ == "__main__":
    main()
