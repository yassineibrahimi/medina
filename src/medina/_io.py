"""Crash-safe file helpers."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

import numpy as np
from numpy.typing import NDArray


@contextmanager
def atomic_write(path: Path, *, fsync: bool = True) -> Iterator[IO[bytes]]:
    """Write to a temporary file, then rename it over ``path``.

    Readers see either the old file or the complete new one, never a partial
    write: ``os.replace`` is atomic on POSIX and Windows.
    """
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "wb") as handle:
            yield handle
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_json(path: Path, data: Any, *, fsync: bool = True) -> None:
    with atomic_write(path, fsync=fsync) as handle:
        handle.write(json.dumps(data, ensure_ascii=False, indent=1).encode("utf-8"))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_npz(path: Path, arrays: dict[str, NDArray[Any]], *, fsync: bool = True) -> None:
    with atomic_write(path, fsync=fsync) as handle:
        np.savez(handle, **arrays)  # type: ignore[arg-type]


def read_npz(path: Path) -> dict[str, NDArray[Any]]:
    """Load every array eagerly and close the file (Windows cannot delete open files)."""
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def fsync_dir(path: Path) -> None:
    """Persist a directory entry (rename/create). A no-op where unsupported (Windows)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
