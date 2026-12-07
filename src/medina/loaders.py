"""Load documents from files: JSON Lines, JSON, CSV, or a folder of text files."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from medina.chunking import chunk_text


def load_documents(source: str | Path, *, chunk_size: int = 0) -> list[dict[str, Any]]:
    """Load documents from JSONL, JSON, CSV, or a folder of .txt/.md files.

    Records need ``text`` and may have ``id``/``_id``, ``title`` and
    ``metadata``; any other top-level field becomes metadata too. With
    ``chunk_size`` > 0, long documents are split into chunks with ids
    ``<id>#<n>``.
    """
    source = Path(source)
    records: list[dict[str, Any]] = []
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
                rel = path.relative_to(source).as_posix()
                records.append({"id": rel, "text": path.read_text(encoding="utf-8"), "path": rel})
    elif source.suffix.lower() == ".jsonl":
        with open(source, encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
    elif source.suffix.lower() == ".json":
        data = json.loads(source.read_text(encoding="utf-8"))
        records = data if isinstance(data, list) else data.get("documents", [])
    elif source.suffix.lower() == ".csv":
        with open(source, encoding="utf-8", newline="") as handle:
            records = list(csv.DictReader(handle))
    else:
        raise ValueError(f"{source}: expected a .jsonl, .json or .csv file, or a folder")

    docs: list[dict[str, Any]] = []
    for n, record in enumerate(records):
        doc_id = str(record.get("id", record.get("_id", n)))
        title = str(record.get("title") or "").strip()
        body = str(record.get("text") or "")
        metadata = dict(record.get("metadata") or {})
        metadata.update(
            {
                k: v
                for k, v in record.items()
                if k not in {"id", "_id", "text", "metadata"} and v != ""
            }
        )
        text = f"{title}\n{body}" if title and not body.startswith(title) else body
        if chunk_size > 0 and len(text) > chunk_size:
            for i, chunk in enumerate(chunk_text(text, chunk_size)):
                docs.append(
                    {
                        "id": f"{doc_id}#{i}",
                        "text": chunk,
                        "metadata": {**metadata, "parent": doc_id},
                    }
                )
        else:
            docs.append({"id": doc_id, "text": text, "metadata": metadata})
    return docs
