from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from medina import CollectionConfig, Database
from medina.database import WriteAheadLog
from medina.errors import (
    CollectionExistsError,
    CollectionNotFoundError,
    CorruptLogError,
    DatabaseLockedError,
)

LSA = CollectionConfig(embedder={"type": "lsa", "dim": 8, "min_df": 1})
SRC = Path(__file__).resolve().parents[1] / "src"


def wal_files(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


def test_create_list_get_drop(tmp_path) -> None:
    with Database(tmp_path) as db:
        db.create_collection("papers")
        db.create_collection("notes", LSA)
        assert db.list_collections() == ["notes", "papers"] and "notes" in db
        with pytest.raises(CollectionExistsError):
            db.create_collection("papers")
        with pytest.raises(ValueError):
            db.create_collection("bad name!")
        db.drop_collection("papers")
        with pytest.raises(CollectionNotFoundError):
            db.get("papers")
        with pytest.raises(CollectionNotFoundError):
            db.drop_collection("papers")
    assert not (tmp_path / "collections" / "papers").exists()


def test_writes_survive_a_clean_restart(tmp_path, tech_docs) -> None:
    with Database(tmp_path) as db:
        db.create_collection("c", LSA)
        db.upsert("c", tech_docs)
        assert db.delete("c", ["wal", "missing"]) == 1
        db.upsert("c", [{"id": "bm25", "text": "Updated BM25 text"}])
    with Database(tmp_path) as db:
        collection = db.get("c")
        assert len(collection) == 5 and collection.get("wal") is None
        assert collection.get("bm25").text == "Updated BM25 text"
        assert collection.search("graph neighbour", mode="vector")


def test_recovers_from_a_crash(tmp_path) -> None:
    """Write, then kill the process without closing: the log must bring everything back."""
    script = textwrap.dedent(
        f"""
        import os, sys
        sys.path.insert(0, {str(SRC)!r})
        from medina import CollectionConfig, Database
        db = Database({str(tmp_path)!r}, snapshot_every=3)
        lsa = {{"type": "lsa", "dim": 4, "min_df": 1}}
        db.create_collection("c", CollectionConfig(embedder=lsa))
        db.upsert("c", [{{"id": "a", "text": "the blue city of Chefchaouen"}},
                        {{"id": "b", "text": "mint tea is poured from a height"}}])
        db.upsert("c", [{{"id": "c", "text": "a blue door in a narrow alley"}}])
        # The third write triggers a snapshot.
        db.upsert("c", [{{"id": "d", "text": "camel trek in the Sahara dunes"}}])
        db.delete("c", ["b"])
        db.upsert("c", [{{"id": "e", "text": "zellige tiles with eight-pointed stars"}}])
        os._exit(0)  # no close(): simulates a crash
        """
    )
    subprocess.run([sys.executable, "-c", script], check=True)
    collection_dir = tmp_path / "collections" / "c"
    assert (collection_dir / "CURRENT").read_text().strip() == "2"
    with Database(tmp_path) as db:
        collection = db.get("c")
        assert sorted(d.id for d in collection.documents()) == ["a", "c", "d", "e"]
        assert collection.search("blue alley")[0].id in {"a", "c"}
        assert collection.search("blue city", mode="vector")  # LSA came back fitted
    assert wal_files(collection_dir) == ["CURRENT", "snapshot-00000003", "wal-00000003.log"]


def test_torn_final_record_is_dropped(tmp_path) -> None:
    with Database(tmp_path) as db:
        db.create_collection("c")
        db.upsert("c", [{"id": "a", "text": "first"}])
    db = Database(tmp_path)
    db.upsert("c", [{"id": "b", "text": "second"}])
    db._process_lock.release()  # release without snapshotting, as a crash would
    db._entries["c"].wal.close()  # a crashed process's files are closed by the OS
    with open(tmp_path / "collections" / "c" / "wal-00000002.log", "ab") as handle:
        handle.write(b'0badc0de {"op": "upsert", "docs": [{"id": "z", "te')  # torn
    with Database(tmp_path) as db2:
        assert sorted(d.id for d in db2.get("c").documents()) == ["a", "b"]


def test_corruption_in_the_middle_is_an_error(tmp_path) -> None:
    db = Database(tmp_path)
    db.create_collection("c")
    db.upsert("c", [{"id": "a", "text": "first"}])
    db.upsert("c", [{"id": "b", "text": "second"}])
    db._process_lock.release()
    wal = tmp_path / "collections" / "c" / "wal-00000001.log"
    lines = wal.read_bytes().split(b"\n")
    lines[0] = lines[0].replace(b"first", b"FIRST")  # checksum no longer matches
    wal.write_bytes(b"\n".join(lines))
    with pytest.raises(CorruptLogError):
        Database(tmp_path)


def test_wal_recover_edge_cases(tmp_path) -> None:
    assert WriteAheadLog.recover(tmp_path / "missing.log") == ([], 0)
    log = WriteAheadLog(tmp_path / "w.log")
    log.append({"op": "delete", "ids": ["x"]})
    log.close()
    with pytest.raises(RuntimeError):
        log.append({"op": "delete", "ids": []})
    data = (tmp_path / "w.log").read_bytes()
    (tmp_path / "w.log").write_bytes(data + b"ffffffff not json\n")  # bad last complete line
    records, valid = WriteAheadLog.recover(tmp_path / "w.log")
    assert records == [{"op": "delete", "ids": ["x"]}] and valid == len(data)


def test_snapshots_rotate_and_clean_up(tmp_path) -> None:
    with Database(tmp_path, snapshot_every=2) as db:
        db.create_collection("c")
        for i in range(5):
            db.upsert("c", [{"id": str(i), "text": f"document {i}"}])
        directory = tmp_path / "collections" / "c"
        assert (directory / "CURRENT").read_text().strip() == "3"
        assert wal_files(directory) == ["CURRENT", "snapshot-00000003", "wal-00000003.log"]
        (directory / "snapshot-00000009").mkdir()  # leftover of an interrupted snapshot
        (directory / "stray.tmp").write_text("x")
    with Database(tmp_path) as db:
        assert len(db.get("c")) == 5
    assert wal_files(tmp_path / "collections" / "c") == [
        "CURRENT",
        "snapshot-00000004",
        "wal-00000004.log",
    ]


def test_explicit_snapshot_and_validation(tmp_path) -> None:
    with pytest.raises(ValueError):
        Database(tmp_path, snapshot_every=0)
    with Database(tmp_path) as db:
        db.create_collection("c")
        db.upsert("c", [{"id": "a", "text": "x"}])
        db.snapshot("c")
        assert (tmp_path / "collections" / "c" / "CURRENT").read_text().strip() == "2"
        assert db.upsert("c", []) == []


def test_only_one_process_may_open_a_database(tmp_path) -> None:
    db = Database(tmp_path)
    with pytest.raises(DatabaseLockedError):
        Database(tmp_path)
    db.close()
    db.close()  # idempotent
    Database(tmp_path).close()


def test_fit_embedder_before_indexing(tmp_path, tech_docs) -> None:
    with Database(tmp_path) as db:
        db.create_collection("c", LSA)
        db.create_collection("plain")
        db.fit_embedder("c", [d["text"] for d in tech_docs])
        assert db.get("c").embedder.is_fitted
        db.upsert("c", tech_docs)
        with pytest.raises(ValueError, match="before any vectors"):
            db.fit_embedder("c", ["x y", "y z"])
        with pytest.raises(ValueError, match="no trainable embedder"):
            db.fit_embedder("plain", ["x"])
    with Database(tmp_path) as db:  # the fitted model came back from the snapshot
        assert db.get("c").search("graph vector search", mode="vector")


def test_custom_embedders_are_refused(tmp_path) -> None:
    with Database(tmp_path) as db, pytest.raises(ValueError, match="custom embedder"):
        db.create_collection("c", CollectionConfig(embedder={"type": "custom"}))


def test_vectors_are_logged_exactly(tmp_path) -> None:
    vectors = np.random.default_rng(0).standard_normal((3, 5)).astype(np.float32)
    db = Database(tmp_path)
    db.create_collection("v", CollectionConfig(metric="ip"))
    db.upsert("v", [{"id": str(i), "text": "t"} for i in range(3)], vectors)
    db._process_lock.release()
    db._entries["v"].wal.close()  # as above: the OS closes a crashed process's files
    with Database(tmp_path) as reopened:
        stored = reopened.get("v").search(vector=vectors[1], mode="vector", k=1)
        assert stored[0].id == "1"
        assert stored[0].score == pytest.approx(float(vectors[1] @ vectors[1]), rel=1e-6)
