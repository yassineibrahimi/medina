"""Loading (and downloading) datasets in the BEIR format.

A BEIR dataset is a directory with ``corpus.jsonl``, ``queries.jsonl`` and
``qrels/<split>.tsv``. See Thakur et al., "BEIR: A Heterogeneous Benchmark for
Zero-shot Evaluation of Information Retrieval Models" (NeurIPS 2021).
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"

#: MD5 checksums published by the BEIR authors.
BEIR_MD5 = {
    "scifact": "5f7d1de60b170fc8027bb7898e2efca1",
    "nfcorpus": "a89dba18a62ef92f7d323ec890a0d38d",
    "fiqa": "17918ed23cd04fb15047f73e6c3bd9d9",
    "arguana": "8ad3e3c2a5867cdced806d6503f29b99",
    "scidocs": "38121350fc3a4d2f48850f6aff52e4a9",
}


@dataclass
class RetrievalDataset:
    name: str
    corpus: dict[str, dict[str, str]]  # doc id → {"title": ..., "text": ...}
    queries: dict[str, str]  # query id → text (judged queries of the split only)
    qrels: dict[str, dict[str, int]]  # query id → doc id → relevance

    def documents(self) -> list[dict[str, str]]:
        """Corpus as Medina documents: title and abstract joined, as BEIR baselines do."""
        return [
            {"id": doc_id, "text": f"{doc.get('title', '')} {doc.get('text', '')}".strip()}
            for doc_id, doc in self.corpus.items()
        ]


def load_beir(path: str | Path, split: str = "test") -> RetrievalDataset:
    root = Path(path)
    corpus: dict[str, dict[str, str]] = {}
    with open(root / "corpus.jsonl", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                corpus[str(row["_id"])] = {"title": row.get("title") or "", "text": row["text"]}
    qrels: dict[str, dict[str, int]] = {}
    with open(root / "qrels" / f"{split}.tsv", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        first = next(reader, None)
        if first and len(first) >= 3 and first[2].strip().lstrip("-").isdigit():
            qrels.setdefault(first[0], {})[first[1]] = int(first[2])  # no header row
        for row in reader:
            if len(row) >= 3:
                qrels.setdefault(row[0], {})[row[1]] = int(row[2])
    queries: dict[str, str] = {}
    with open(root / "queries.jsonl", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if str(row["_id"]) in qrels:
                    queries[str(row["_id"])] = row["text"]
    missing = set(qrels) - set(queries)
    if missing:
        raise ValueError(f"{len(missing)} judged queries are missing from queries.jsonl")
    return RetrievalDataset(root.name, corpus, queries, qrels)


def md5sum(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    """Extract a zip, refusing members that would land outside ``destination`` (zip-slip)."""
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (destination / member.filename).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError(f"unsafe path in archive: {member.filename!r}")
        zf.extractall(destination)


def download_beir(
    name: str,
    cache_dir: str | Path | None = None,
    *,
    url: str | None = None,
    client: httpx.Client | None = None,
) -> Path:
    """Download and unpack a BEIR dataset (checksum-verified); returns its directory."""
    cache = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "medina" / "datasets"
    target = cache / name
    if (target / "corpus.jsonl").exists():
        return target
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        archive = Path(tmp) / f"{name}.zip"
        http = client if client is not None else httpx.Client(follow_redirects=True, timeout=120)
        try:
            with (
                http.stream("GET", url or BEIR_URL.format(name=name)) as response,
                open(archive, "wb") as handle,
            ):
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    handle.write(chunk)
        finally:
            if client is None:
                http.close()
        expected = BEIR_MD5.get(name)
        if expected and md5sum(archive) != expected:
            raise ValueError(f"checksum mismatch for {name}.zip")
        safe_extract(archive, Path(tmp) / "unpacked")
        unpacked = Path(tmp) / "unpacked" / name
        if not unpacked.exists():
            unpacked = Path(tmp) / "unpacked"
        shutil.move(str(unpacked), str(target))
    return target
