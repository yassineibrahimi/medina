"""Metadata indexing and a small MongoDB-style filter language.

Filters compile to boolean masks over document numbers. Both the BM25 index
and the vector indexes accept such a mask, so filtering happens *inside*
retrieval instead of after it, and a selective filter can never leave a page
of results empty.

Supported syntax::

    {"lang": "fr"}                              equality (list fields: membership)
    {"year": {"$gte": 2020, "$lt": 2025}}       range on numbers
    {"tags": {"$in": ["nlp", "ir"]}}            any of
    {"lang": {"$nin": ["ar"]}}, {"$ne": ...}    negations (match missing fields too)
    {"source": {"$exists": True}}               field present
    {"$or": [{...}, {...}]}, {"$and": [...]}, {"$not": {...}}

Several keys in one object are ANDed. Equality is type-aware: ``1``, ``"1"``
and ``True`` are different values, while ``2020`` and ``2020.0`` are equal.

How it is indexed: every scalar value, and every element of a list value,
goes into an inverted index ``field → value → [doc ids]``. Scalar numbers are
also stored in a dense float64 column (NaN where absent), so a range filter is
one vectorized comparison.
"""

from __future__ import annotations

import math
from array import array
from collections.abc import Mapping
from typing import Any

import numpy as np

from medina._types import BoolArray
from medina._utils import grow
from medina.errors import InvalidFilterError

Key = tuple[str, Any]
_RANGE_OPS = {"$gt", "$gte", "$lt", "$lte"}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _key(value: Any) -> Key | None:
    """Type-tagged posting key for a scalar, or ``None`` if it cannot be indexed."""
    if isinstance(value, bool):
        return ("b", value)
    if _is_number(value):
        number = float(value)
        return None if math.isnan(number) else ("n", number)
    if isinstance(value, str):
        return ("s", value)
    return None


class MetadataIndex:
    """Inverted and columnar index over document metadata, numbered 0, 1, 2, …"""

    def __init__(self) -> None:
        self._size = 0
        self._postings: dict[str, dict[Key, array[int]]] = {}
        self._present: dict[str, array[int]] = {}
        self._numeric: dict[str, np.ndarray[Any, np.dtype[np.float64]]] = {}

    def __len__(self) -> int:
        return self._size

    @property
    def fields(self) -> list[str]:
        return sorted(self._present)

    def add(self, metadata: Mapping[str, Any]) -> int:
        """Index the metadata of the next document and return its number."""
        idx = self._size
        self._size += 1
        for name, value in metadata.items():
            self._present.setdefault(name, array("i")).append(idx)
            values = value if isinstance(value, (list, tuple)) else (value,)
            for item in values:
                key = _key(item)
                if key is not None:
                    self._postings.setdefault(name, {}).setdefault(key, array("i")).append(idx)
            if _is_number(value):
                column = self._numeric.get(name)
                if column is None:
                    column = np.full(max(idx + 1, 64), np.nan)
                column = grow(column, idx + 1, fill=np.nan)
                column[idx] = float(value)
                self._numeric[name] = column
        return idx

    def evaluate(self, flt: Mapping[str, Any], size: int | None = None) -> BoolArray:
        """Boolean mask of the documents that match ``flt``."""
        n = self._size if size is None else size
        if not isinstance(flt, Mapping):
            raise InvalidFilterError("a filter must be a JSON object")
        mask = np.ones(n, dtype=bool)
        for key, cond in flt.items():
            if key == "$and":
                for sub in self._sub_filters(key, cond):
                    mask &= self.evaluate(sub, n)
            elif key == "$or":
                union = np.zeros(n, dtype=bool)
                for sub in self._sub_filters(key, cond):
                    union |= self.evaluate(sub, n)
                mask &= union
            elif key == "$not":
                if not isinstance(cond, Mapping):
                    raise InvalidFilterError("$not expects a filter object")
                mask &= ~self.evaluate(cond, n)
            elif key.startswith("$"):
                raise InvalidFilterError(f"unknown top-level operator {key!r}")
            else:
                mask &= self._field(key, cond, n)
        return mask

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _sub_filters(op: str, cond: Any) -> list[Mapping[str, Any]]:
        if not isinstance(cond, list) or not cond:
            raise InvalidFilterError(f"{op} expects a non-empty list of filters")
        return cond

    def _field(self, name: str, cond: Any, n: int) -> BoolArray:
        if not isinstance(cond, Mapping):
            if isinstance(cond, (list, tuple)):
                raise InvalidFilterError(
                    f"use {{'{name}': {{'$in': [...]}}}} to match any of a list"
                )
            return self._eq(name, cond, n)
        mask = np.ones(n, dtype=bool)
        for op, operand in cond.items():
            if op == "$eq":
                mask &= self._eq(name, operand, n)
            elif op == "$ne":
                mask &= ~self._eq(name, operand, n)
            elif op == "$in":
                mask &= self._in(name, operand, n)
            elif op == "$nin":
                mask &= ~self._in(name, operand, n)
            elif op in _RANGE_OPS:
                mask &= self._range(name, op, operand, n)
            elif op == "$exists":
                present = self._mask(self._present.get(name), n)
                mask &= present if operand else ~present
            else:
                raise InvalidFilterError(f"unknown operator {op!r} on field {name!r}")
        return mask

    def _eq(self, name: str, value: Any, n: int) -> BoolArray:
        key = _key(value)
        if key is None:
            raise InvalidFilterError(
                f"cannot compare field {name!r} with {value!r}: use a string, number or boolean"
            )
        return self._mask(self._postings.get(name, {}).get(key), n)

    def _in(self, name: str, values: Any, n: int) -> BoolArray:
        if not isinstance(values, (list, tuple)):
            raise InvalidFilterError(f"$in/$nin on field {name!r} expects a list")
        mask = np.zeros(n, dtype=bool)
        for value in values:
            mask |= self._eq(name, value, n)
        return mask

    def _range(self, name: str, op: str, value: Any, n: int) -> BoolArray:
        if not _is_number(value):
            raise InvalidFilterError(f"{op} on field {name!r} expects a number")
        column = self._numeric.get(name)
        if column is None:
            return np.zeros(n, dtype=bool)
        col = column[:n]
        if col.shape[0] < n:
            col = np.concatenate([col, np.full(n - col.shape[0], np.nan)])
        bound = float(value)
        with np.errstate(invalid="ignore"):  # NaN (missing) compares False
            if op == "$gt":
                return col > bound
            if op == "$gte":
                return col >= bound
            if op == "$lt":
                return col < bound
            return col <= bound

    @staticmethod
    def _mask(ids: array[int] | None, n: int) -> BoolArray:
        mask = np.zeros(n, dtype=bool)
        if ids:
            idx = np.frombuffer(ids, dtype=np.int32)
            mask[idx[idx < n]] = True
        return mask
