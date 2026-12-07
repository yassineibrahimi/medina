"""Small numeric helpers shared by the indexes."""

from __future__ import annotations

from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from medina._types import Int64Array

ScalarT = TypeVar("ScalarT", bound=np.generic)


def top_k_indices(scores: NDArray[Any], k: int) -> Int64Array:
    """Positions of the ``k`` largest scores, best first; ties go to the lower position.

    ``argpartition`` finds the top k in O(n), so only those k are sorted.
    """
    n = int(scores.shape[0])
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.int64)
    part = np.argpartition(-scores, k - 1)[:k] if k < n else np.arange(n)
    order = np.lexsort((part, -scores[part]))
    best: Int64Array = part[order].astype(np.int64, copy=False)
    return best


def grow(array: NDArray[ScalarT], minimum: int, fill: Any = 0) -> NDArray[ScalarT]:
    """Return ``array`` with capacity for at least ``minimum`` rows.

    Capacity at least doubles on every reallocation, so appending one row at a
    time costs amortized O(1).
    """
    capacity = int(array.shape[0])
    if minimum <= capacity:
        return array
    new_capacity = max(minimum, 2 * capacity, 64)
    out: NDArray[ScalarT] = np.full((new_capacity, *array.shape[1:]), fill, dtype=array.dtype)
    out[:capacity] = array
    return out
