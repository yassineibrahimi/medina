"""A durable, multi-collection store: a write-ahead log plus snapshots.

On disk::

    <root>/collections/<name>/
        CURRENT                  sequence number of the live snapshot, e.g. "7"
        snapshot-00000007/       Collection.save() output
        wal-00000007.log         every write accepted after snapshot 7

**Writes.** Every upsert or delete is appended to the WAL first (one
CRC32-checksummed JSON record per line), then applied in memory. The record
carries the embedding vectors, so replaying it never calls a model and gives
exactly the same state.

**Snapshots.** After ``snapshot_every`` writes, the collection is saved to
``snapshot-(n+1)``, ``CURRENT`` is atomically switched to ``n+1``, and a fresh
WAL starts. A crash at any point leaves either the old pair (snapshot n + WAL n)
or the new one, both consistent; leftovers are cleaned up on the next open.

**Recovery.** Load the snapshot named by ``CURRENT``, then replay its WAL. A
torn final record (a crash in the middle of an append) is dropped and the log
is truncated; a damaged record anywhere else raises
:class:`~medina.errors.CorruptLogError` instead of silently losing data.

This is the same idea as Redis' AOF + RDB pair or LevelDB's CURRENT file and
log, at small scale.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import shutil
import sys
import threading
import zlib
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Any

import numpy as np
from numpy.typing import ArrayLike

from medina._io import atomic_write, fsync_dir
from medina._types import FloatArray
from medina.collection import Collection, CollectionConfig, Document
from medina.embeddings import TrainableEmbedder
from medina.errors import (
    CollectionExistsError,
    CollectionNotFoundError,
    CorruptLogError,
    DatabaseLockedError,
)

logger = logging.getLogger(__name__)


class _ProcessLock:
    """An exclusive lock on ``<root>/LOCK``, so two processes never write the same files.

    The OS releases it when the process exits, even if it crashes.
    """

    def __init__(self, path: Path) -> None:
        self._handle: IO[bytes] | None = open(path, "a+b")  # noqa: SIM115 - held until release()
        try:
            if sys.platform == "win32":
                import msvcrt

                self._handle.seek(0)
                msvcrt.locking(self._handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._handle.close()
            self._handle = None
            raise DatabaseLockedError(
                f"{path.parent} is in use by another process (stop the server, or use its API)"
            ) from exc

    def release(self) -> None:
        if self._handle is None:
            return
        if sys.platform == "win32":
            import msvcrt

            self._handle.seek(0)
            msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
        self._handle.close()  # closing also drops a flock() lock
        self._handle = None


_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_name(name: str) -> str:
    if not _NAME_RE.match(name):
        raise ValueError(
            "collection names are 1-64 characters: letters, digits, '-' and '_', "
            "starting with a letter or digit"
        )
    return name


# --------------------------------------------------------------------------- WAL


class WriteAheadLog:
    """Append-only log; each record is ``<crc32 hex> <json>\\n``."""

    def __init__(self, path: Path, *, fsync: bool = False) -> None:
        self.path = path
        self.fsync = fsync
        self._handle: IO[bytes] | None = open(path, "ab")  # noqa: SIM115 - closed in close()

    def append(self, record: Mapping[str, Any]) -> None:
        if self._handle is None:
            raise RuntimeError("write-ahead log is closed")
        payload = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._handle.write(b"%08x %s\n" % (zlib.crc32(payload), payload))
        self._handle.flush()
        if self.fsync:
            os.fsync(self._handle.fileno())

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    @staticmethod
    def recover(path: Path) -> tuple[list[dict[str, Any]], int]:
        """Valid records and the byte length they occupy.

        A bad record is tolerated only at the very end of the file, where a
        crash during :meth:`append` can leave one.
        """
        if not path.exists():
            return [], 0
        data = path.read_bytes()
        records: list[dict[str, Any]] = []
        offset = 0
        while offset < len(data):
            end = data.find(b"\n", offset)
            if end < 0:  # partial last line: torn write
                break
            record = _decode(data[offset:end])
            if record is None:
                if data.find(b"\n", end + 1) < 0:  # the last complete line: torn write
                    logger.warning("%s: dropping a torn final record", path)
                    break
                raise CorruptLogError(f"{path}: damaged record at byte {offset}")
            records.append(record)
            offset = end + 1
        return records, offset


def _decode(line: bytes) -> dict[str, Any] | None:
    try:
        crc, payload = line.split(b" ", 1)
        if int(crc, 16) != zlib.crc32(payload):
            return None
        record = json.loads(payload)
    except (ValueError, UnicodeDecodeError):
        return None
    return record if isinstance(record, dict) else None


def _encode_vectors(vectors: FloatArray) -> dict[str, Any]:
    data = np.ascontiguousarray(vectors, dtype="<f4")
    return {"dim": int(data.shape[1]), "b64": base64.b64encode(data.tobytes()).decode("ascii")}


def _decode_vectors(payload: Mapping[str, Any]) -> FloatArray:
    raw = np.frombuffer(base64.b64decode(payload["b64"]), dtype="<f4")
    return raw.reshape(-1, int(payload["dim"])).astype(np.float32)


def _apply(collection: Collection, record: Mapping[str, Any]) -> None:
    op = record.get("op")
    if op == "upsert":
        vectors = _decode_vectors(record["vectors"]) if record.get("vectors") else None
        collection.add([Document(**d) for d in record["docs"]], vectors)
    elif op == "delete":
        collection.delete(record["ids"])
    else:
        raise CorruptLogError(f"unknown WAL operation {op!r}")


# ---------------------------------------------------------------------- database


@dataclass
class _Entry:
    collection: Collection
    directory: Path
    seq: int
    wal: WriteAheadLog
    pending: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class Database:
    """A directory of durable collections.

    Write through :meth:`upsert` and :meth:`delete` so changes reach the log;
    read through the :class:`Collection` that :meth:`get` returns.

    Args:
        path: Root directory (created if missing).
        snapshot_every: Writes between automatic snapshots.
        fsync: ``fsync`` the log after every write. Survives power loss, at
            the cost of one disk flush per write. Without it, a crash of the
            process loses nothing but an OS crash can lose the last writes.
    """

    def __init__(
        self, path: str | Path, *, snapshot_every: int = 1000, fsync: bool = False
    ) -> None:
        if snapshot_every < 1:
            raise ValueError("snapshot_every must be >= 1")
        self.path = Path(path)
        self.snapshot_every = snapshot_every
        self.fsync = fsync
        self._root = self.path / "collections"
        self._root.mkdir(parents=True, exist_ok=True)
        self._process_lock: _ProcessLock | None = _ProcessLock(self.path / "LOCK")
        self._lock = threading.Lock()
        self._entries: dict[str, _Entry] = {}
        try:
            for directory in sorted(self._root.iterdir()):
                if directory.is_dir() and (directory / "CURRENT").exists():
                    self._entries[directory.name] = self._open(directory)
        except BaseException:
            self._process_lock.release()
            raise

    # -- collections ------------------------------------------------------------

    def create_collection(self, name: str, config: CollectionConfig | None = None) -> Collection:
        """Create an empty collection.

        Its embedder is given as a spec in ``config.embedder``, so it can be
        rebuilt when the database is reopened.
        """
        validate_name(name)
        with self._lock:
            if name in self._entries:
                raise CollectionExistsError(f"collection {name!r} already exists")
            collection = Collection(config, name=name)  # validates config.embedder
            directory = self._root / name
            if directory.exists():
                shutil.rmtree(directory)  # leftover from an interrupted create
            directory.mkdir(parents=True)
            collection.save(directory / _snapshot_name(1), fsync=True)
            _write_current(directory, 1)
            wal = WriteAheadLog(directory / _wal_name(1), fsync=self.fsync)
            self._entries[name] = _Entry(collection, directory, 1, wal)
            return collection

    def get(self, name: str) -> Collection:
        return self._entry(name).collection

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def list_collections(self) -> list[str]:
        return sorted(self._entries)

    def drop_collection(self, name: str) -> None:
        with self._lock:
            entry = self._entries.pop(name, None)
        if entry is None:
            raise CollectionNotFoundError(f"collection {name!r} not found")
        with entry.lock:
            entry.wal.close()
            shutil.rmtree(entry.directory, ignore_errors=True)

    # -- writes -------------------------------------------------------------------

    def upsert(
        self,
        name: str,
        documents: Iterable[Document | Mapping[str, Any]],
        vectors: ArrayLike | None = None,
    ) -> list[str]:
        """Durably insert or replace documents."""
        entry = self._entry(name)
        collection = entry.collection
        with entry.lock:
            docs = collection.validate_documents(documents)
            if not docs:
                return []
            prepared = collection.prepare_vectors(docs, vectors)
            record: dict[str, Any] = {"op": "upsert", "docs": [asdict(d) for d in docs]}
            if prepared is not None:
                record["vectors"] = _encode_vectors(prepared)
            entry.wal.append(record)
            collection.add(docs, prepared)
            self._after_write(entry)
        return [d.id for d in docs]

    def delete(self, name: str, ids: Iterable[str]) -> int:
        """Durably delete documents; returns how many existed."""
        entry = self._entry(name)
        id_list = [str(i) for i in ids]
        with entry.lock:
            entry.wal.append({"op": "delete", "ids": id_list})
            removed = entry.collection.delete(id_list)
            self._after_write(entry)
        return removed

    def fit_embedder(self, name: str, texts: Iterable[str]) -> None:
        """Fit a trainable embedder (LSA) on a whole corpus before indexing it.

        Otherwise it is fitted on the first upserted batch. The fitted model is
        snapshotted right away, so recovery never depends on refitting.
        """
        entry = self._entry(name)
        with entry.lock:
            embedder = entry.collection.embedder
            if not isinstance(embedder, TrainableEmbedder):
                raise ValueError(f"collection {name!r} has no trainable embedder")
            if entry.collection.has_vectors:
                raise ValueError("the embedder can only be fitted before any vectors are stored")
            embedder.fit(list(texts))
            self._snapshot(entry)

    def snapshot(self, name: str) -> None:
        """Snapshot one collection now and start a fresh log."""
        entry = self._entry(name)
        with entry.lock:
            self._snapshot(entry)

    def close(self) -> None:
        """Snapshot collections with pending writes, close their logs and release the lock."""
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        try:
            for entry in entries:
                with entry.lock:
                    if entry.pending:
                        self._snapshot(entry)
                    entry.wal.close()
        finally:
            if self._process_lock is not None:
                self._process_lock.release()
                self._process_lock = None

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- internals ------------------------------------------------------------------

    def _entry(self, name: str) -> _Entry:
        entry = self._entries.get(name)
        if entry is None:
            raise CollectionNotFoundError(f"collection {name!r} not found")
        return entry

    def _after_write(self, entry: _Entry) -> None:
        entry.pending += 1
        if entry.pending >= self.snapshot_every:
            self._snapshot(entry)

    def _snapshot(self, entry: _Entry) -> None:
        """Caller holds ``entry.lock``."""
        old, new = entry.seq, entry.seq + 1
        entry.collection.save(entry.directory / _snapshot_name(new), fsync=True)
        _write_current(entry.directory, new)
        entry.wal.close()
        entry.wal = WriteAheadLog(entry.directory / _wal_name(new), fsync=self.fsync)
        entry.seq, entry.pending = new, 0
        shutil.rmtree(entry.directory / _snapshot_name(old), ignore_errors=True)
        (entry.directory / _wal_name(old)).unlink(missing_ok=True)
        logger.info("snapshot %d of collection %r written", new, entry.collection.name)

    def _open(self, directory: Path) -> _Entry:
        seq = int((directory / "CURRENT").read_text(encoding="utf-8").strip())
        collection = Collection.load(directory / _snapshot_name(seq))
        wal_path = directory / _wal_name(seq)
        records, valid_bytes = WriteAheadLog.recover(wal_path)
        for record in records:
            _apply(collection, record)
        if wal_path.exists() and wal_path.stat().st_size > valid_bytes:
            with open(wal_path, "r+b") as handle:
                handle.truncate(valid_bytes)
        # Remove what an interrupted snapshot may have left behind.
        keep = {_snapshot_name(seq), _wal_name(seq), "CURRENT"}
        for child in directory.iterdir():
            if child.name not in keep:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
        if records:
            logger.info("replayed %d WAL records for %r", len(records), directory.name)
        wal = WriteAheadLog(wal_path, fsync=self.fsync)
        return _Entry(collection, directory, seq, wal, pending=len(records))


def _snapshot_name(seq: int) -> str:
    return f"snapshot-{seq:08d}"


def _wal_name(seq: int) -> str:
    return f"wal-{seq:08d}.log"


def _write_current(directory: Path, seq: int) -> None:
    with atomic_write(directory / "CURRENT", fsync=True) as handle:
        handle.write(f"{seq}\n".encode())
    fsync_dir(directory)
