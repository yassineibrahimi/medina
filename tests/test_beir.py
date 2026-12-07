from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import httpx
import pytest

from medina import CollectionConfig
from medina.eval import build_collection, download_beir, evaluate_collection, load_beir, to_markdown
from medina.eval.beir import md5sum, safe_extract

CORPUS = [
    {"_id": "d1", "title": "Fes", "text": "The old medina of Fes is a maze of alleys."},
    {"_id": "d2", "title": "Chefchaouen", "text": "Blue walls in the Rif mountains."},
    {"_id": "d3", "title": "Tea", "text": "Mint tea is green tea with spearmint and sugar."},
    {"_id": "d4", "title": "Dunes", "text": "Erg Chebbi dunes near Merzouga in the Sahara."},
]
QUERIES = [
    {"_id": "q1", "text": "blue mountain town"},
    {"_id": "q2", "text": "spearmint tea"},
    {"_id": "q3", "text": "unjudged query"},
]


def write_dataset(root: Path, header: bool = True) -> Path:
    (root / "qrels").mkdir(parents=True)
    (root / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in CORPUS), encoding="utf-8")
    (root / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in QUERIES), encoding="utf-8")
    rows = ["q1\td2\t1", "q2\td3\t2", "q2\td1\t0"]
    (root / "qrels" / "test.tsv").write_text(
        "\n".join((["query-id\tcorpus-id\tscore"] if header else []) + rows) + "\n",
        encoding="utf-8",
    )
    return root


def test_load_beir(tmp_path) -> None:
    data = load_beir(write_dataset(tmp_path / "toy"))
    assert data.name == "toy" and len(data.corpus) == 4
    assert data.queries == {"q1": "blue mountain town", "q2": "spearmint tea"}
    assert data.qrels == {"q1": {"d2": 1}, "q2": {"d3": 2, "d1": 0}}
    assert data.documents()[1] == {
        "id": "d2",
        "text": "Chefchaouen Blue walls in the Rif mountains.",
    }


def test_load_beir_without_header_and_missing_queries(tmp_path) -> None:
    root = write_dataset(tmp_path / "toy", header=False)
    assert load_beir(root).qrels["q1"] == {"d2": 1}
    with open(root / "qrels" / "test.tsv", "a", encoding="utf-8") as handle:
        handle.write("q9\td1\t1\n")
    with pytest.raises(ValueError, match="missing"):
        load_beir(root)


def test_safe_extract_blocks_zip_slip(tmp_path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.txt", "gotcha")
    with pytest.raises(ValueError, match="unsafe"):
        safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def zipped_dataset(tmp_path: Path, name: str) -> bytes:
    source = write_dataset(tmp_path / "src" / name)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for path in source.rglob("*"):
            if path.is_file():
                zf.write(path, f"{name}/{path.relative_to(source).as_posix()}")
    return buffer.getvalue()


def test_download_and_checksum(tmp_path, monkeypatch) -> None:
    payload = zipped_dataset(tmp_path, "toy")
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=payload))
    )
    target = download_beir("toy", tmp_path / "cache", client=client)
    assert (target / "corpus.jsonl").exists() and load_beir(target).name == "toy"
    assert download_beir("toy", tmp_path / "cache", client=client) == target  # cached
    monkeypatch.setitem(
        __import__("medina.eval.beir", fromlist=["BEIR_MD5"]).BEIR_MD5, "toy2", "0" * 32
    )
    with pytest.raises(ValueError, match="checksum"):
        download_beir("toy2", tmp_path / "cache", client=client)
    archive = tmp_path / "a.zip"
    archive.write_bytes(payload)
    assert md5sum(archive) == hashlib.md5(payload).hexdigest()


def test_runner_end_to_end(tmp_path) -> None:
    data = load_beir(write_dataset(tmp_path / "toy"))
    progress: list[tuple[int, int]] = []
    collection, seconds = build_collection(
        data,
        CollectionConfig(embedder={"type": "lsa", "dim": 2, "min_df": 1}),
        batch_size=3,
        progress=lambda done, total: progress.append((done, total)),
    )
    assert progress == [(3, 4), (4, 4)] and seconds >= 0
    results = evaluate_collection(
        collection,
        data,
        [("BM25", "lexical", {}), ("Hybrid", "hybrid", {"fusion": "rrf"})],
        metrics=["ndcg@10", "recall@10"],
    )
    assert results[0].metrics["recall@10"] == 1.0
    assert all(0 <= v <= 1 for r in results for v in r.metrics.values())
    table = to_markdown(results, ["ndcg@10", "recall@10"])
    assert table.splitlines()[0] == "| Method | ndcg@10 | recall@10 | Queries/s |"
    assert "| BM25 | 1.0000 | 1.0000 |" in table
