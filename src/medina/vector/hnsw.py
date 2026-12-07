"""Hierarchical Navigable Small World graphs.

A from-scratch implementation of Malkov & Yashunin, "Efficient and robust
approximate nearest neighbor search using Hierarchical Navigable Small World
graphs" (TPAMI 2018).

The graph has several layers. Every vector lives on layer 0. A vector is also
placed on layers 1..L, where L is drawn from an exponential distribution, so
each layer up holds about 1/M of the layer below. A search starts at the single
entry point on the top layer, greedily walks to the closest node it can find,
drops one layer, and repeats. On layer 0 it runs a beam search of width
``ef``. Upper layers act as an express network, so a query visits O(log n)
nodes instead of n.

Implementation notes
--------------------
* Layer-0 adjacency is a dense ``(n, 2M)`` int32 matrix plus a degree vector,
  so reading a node's neighbours is a slice view with no Python-list
  conversion (hnswlib lays out level 0 the same way). The sparse upper layers
  live in a dict.
* Distances to all unvisited neighbours of a node are computed in one
  vectorized call.
* "Visited" marks use a per-thread ``uint32`` array and a generation tag that
  is bumped on every search, so the array is never cleared. Concurrent
  searches each get their own buffer, as with hnswlib's VisitedListPool.
* Neighbours are chosen with the paper's heuristic (Algorithm 4): a candidate
  is kept only if it is closer to the new node than to any neighbour already
  kept. This spreads links in different directions and keeps clustered data
  navigable.
* Deleted or filtered-out nodes are still walked through, but never returned.
"""

from __future__ import annotations

import heapq
import math
import threading
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from medina._types import BoolArray, FloatArray, Int32Array, Int64Array
from medina._utils import grow
from medina.vector.storage import Metric, VectorStorage

_MAX_LEVEL = 16
_EMPTY: Int32Array = np.zeros(0, dtype=np.int32)
_EMPTY.flags.writeable = False


@dataclass(frozen=True)
class HNSWParams:
    """HNSW parameters.

    Attributes:
        m: Links per node on the upper layers ("M" in the paper); layer 0 allows
            ``2 * m``. More links give higher recall but use more memory and
            make inserts slower.
        ef_construction: Beam width while inserting. A higher value builds a
            better graph but takes longer.
        ef_search: Default beam width while searching. This is the main knob
            trading recall for speed.
        seed: Seed for the random level generator, so builds are reproducible.
        wide_layer0: A new node links to up to ``2 * m`` neighbours on layer 0, as
            FAISS does, instead of ``m`` (the paper, hnswlib). The denser bottom
            layer raises recall per query at the cost of slower inserts.
    """

    m: int = 16
    ef_construction: int = 200
    ef_search: int = 64
    seed: int = 42
    wide_layer0: bool = True

    def __post_init__(self) -> None:
        if self.m < 2:
            raise ValueError("m must be >= 2")
        if self.ef_construction < 1 or self.ef_search < 1:
            raise ValueError("ef_construction and ef_search must be >= 1")


class HNSWIndex:
    """An HNSW graph over the vectors of a :class:`VectorStorage`.

    The graph holds only ids; vectors stay in ``storage``, which the graph shares
    with exact search. Nodes must be inserted in storage order.
    """

    def __init__(self, storage: VectorStorage, params: HNSWParams | None = None) -> None:
        self.storage = storage
        self.params = params if params is not None else HNSWParams()
        self._m = self.params.m
        self._m0 = 2 * self.params.m
        self._level_mult = 1.0 / math.log(self.params.m)
        self._rng = np.random.default_rng(self.params.seed)
        self._levels: NDArray[np.int8] = np.zeros(0, dtype=np.int8)
        self._links0: Int32Array = np.full((0, self._m0), -1, dtype=np.int32)
        self._degree0: Int32Array = np.zeros(0, dtype=np.int32)
        self._upper: dict[int, list[Int32Array]] = {}
        self._size = 0
        self._entry = -1
        self._max_level = -1
        self._local = threading.local()
        #: Distance evaluations so far (for benchmarks; reset it freely).
        self.distance_computations = 0
        self._reserve(max(len(storage), 1024))

    @classmethod
    def create(
        cls, dim: int, metric: Metric = "cosine", params: HNSWParams | None = None
    ) -> HNSWIndex:
        """A standalone index with its own storage."""
        return cls(VectorStorage(dim, metric), params)

    def __len__(self) -> int:
        return self._size

    @property
    def max_level(self) -> int:
        return self._max_level

    @property
    def entry_point(self) -> int:
        return self._entry

    # -- building -----------------------------------------------------------

    def add(self, vectors: ArrayLike) -> Int64Array:
        """Append vectors to the storage and insert them into the graph."""
        ids = self.storage.append(vectors)
        for idx in ids.tolist():
            self.insert(idx)
        return ids

    def build(self) -> None:
        """Insert every stored vector that is not in the graph yet."""
        for idx in range(self._size, len(self.storage)):
            self.insert(idx)

    def insert(self, idx: int) -> None:
        """Insert stored vector ``idx`` (Algorithm 1 of the paper)."""
        if idx != self._size:
            raise ValueError(f"expected node {self._size} next, got {idx}: insert in storage order")
        if idx >= len(self.storage):
            raise IndexError(f"vector {idx} is not in storage")
        self._reserve(idx + 1)
        level = self._random_level()
        self._levels[idx] = level
        if level:
            self._upper[idx] = [_EMPTY] * level
        self._size += 1
        if self._entry < 0:
            self._entry, self._max_level = idx, level
            return

        q = self.storage.vector(idx)
        ep = self._entry
        d_ep = float(self._distances(q, np.array([ep]))[0])
        for layer in range(self._max_level, level, -1):
            ep, d_ep = self._greedy(q, ep, d_ep, layer)

        entries = [(d_ep, ep)]
        for layer in range(min(level, self._max_level), -1, -1):
            found = self._search_layer(q, entries, self.params.ef_construction, layer, None)
            found.sort()
            cap = self._m0 if layer == 0 else self._m
            neighbours = self._select(found, cap if self.params.wide_layer0 else self._m)
            self._set_links(idx, layer, neighbours)
            for nb in neighbours:
                self._link(nb, idx, layer, cap)
            entries = found

        if level > self._max_level:
            self._entry, self._max_level = idx, level

    # -- searching ------------------------------------------------------------

    def search(
        self,
        query: ArrayLike,
        k: int = 10,
        *,
        ef: int | None = None,
        allowed: BoolArray | None = None,
        prepared: bool = False,
    ) -> tuple[Int64Array, FloatArray]:
        """Approximate ``k`` nearest neighbours as ``(ids, distances)``, closest first.

        Args:
            query: Query vector.
            k: Number of results.
            ef: Beam width (at least ``k``); defaults to ``params.ef_search``.
            allowed: Optional boolean mask; nodes where it is ``False`` are walked
                through but never returned (filtering and deletes).
            prepared: The query is already normalized for the metric.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        if self._size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        q = np.asarray(query, dtype=np.float32) if prepared else self.storage.prepare(query)[0]
        width = max(ef if ef is not None else self.params.ef_search, k)
        ep = self._entry
        d_ep = float(self._distances(q, np.array([ep]))[0])
        for layer in range(self._max_level, 0, -1):
            ep, d_ep = self._greedy(q, ep, d_ep, layer)
        found = self._search_layer(q, [(d_ep, ep)], width, 0, allowed)
        found.sort()
        found = found[:k]
        ids = np.fromiter((n for _, n in found), dtype=np.int64, count=len(found))
        dists = np.fromiter((d for d, _ in found), dtype=np.float32, count=len(found))
        return ids, dists

    def level(self, node: int) -> int:
        """Top layer of ``node``."""
        if not 0 <= node < self._size:
            raise IndexError(node)
        return int(self._levels[node])

    def neighbours(self, node: int, layer: int = 0) -> list[int]:
        """Ids linked from ``node`` on ``layer``."""
        if not 0 <= node < self._size or layer > int(self._levels[node]):
            return []
        ids: list[int] = self._links(node, layer).tolist()
        return ids

    def stats(self) -> dict[str, Any]:
        n = self._size
        levels = self._levels[:n]
        return {
            "nodes": n,
            "max_level": self._max_level,
            "entry_point": self._entry,
            "nodes_per_level": [int((levels >= lv).sum()) for lv in range(self._max_level + 1)],
            "avg_degree_level0": round(float(self._degree0[:n].mean()), 2) if n else 0.0,
            "params": asdict(self.params),
        }

    # -- core algorithms --------------------------------------------------------

    def _search_layer(
        self,
        q: FloatArray,
        entries: list[tuple[float, int]],
        ef: int,
        layer: int,
        allowed: BoolArray | None,
    ) -> list[tuple[float, int]]:
        """Beam search on one layer (Algorithm 2). Returns up to ``ef`` (distance, id) pairs."""
        visited, tag = self._visit_buffer()
        heappush, heappop = heapq.heappush, heapq.heappop
        candidates: list[tuple[float, int]] = []  # min-heap on distance
        results: list[tuple[float, int]] = []  # max-heap on distance (stored negated)
        for d, node in entries:
            visited[node] = tag
            candidates.append((d, node))
            if allowed is None or allowed[node]:
                results.append((-d, node))
        heapq.heapify(candidates)
        heapq.heapify(results)
        while len(results) > ef:
            heappop(results)
        bound = -results[0][0] if len(results) >= ef else math.inf

        links0, degree0, upper = self._links0, self._degree0, self._upper
        while candidates:
            d_c, c = heappop(candidates)
            if d_c > bound:
                break  # every remaining candidate is farther than the worst result
            links = links0[c, : degree0[c]] if layer == 0 else upper[c][layer - 1]
            if links.size == 0:
                continue
            fresh = links[visited[links] != tag]
            if fresh.size == 0:
                continue
            visited[fresh] = tag
            dists = self._distances(q, fresh)
            for d, node in zip(dists.tolist(), fresh.tolist(), strict=True):
                if d < bound:
                    heappush(candidates, (d, node))
                    if allowed is None or allowed[node]:
                        heappush(results, (-d, node))
                        if len(results) > ef:
                            heappop(results)
                        if len(results) >= ef:
                            bound = -results[0][0]
        return [(-nd, node) for nd, node in results]

    def _greedy(self, q: FloatArray, ep: int, d_ep: float, layer: int) -> tuple[int, float]:
        """Walk to the closest reachable node on an upper layer (beam width 1)."""
        while True:
            links = self._upper[ep][layer - 1]
            if links.size == 0:
                return ep, d_ep
            dists = self._distances(q, links)
            best = int(np.argmin(dists))
            if dists[best] >= d_ep:
                return ep, d_ep
            ep, d_ep = int(links[best]), float(dists[best])

    def _select(self, candidates: list[tuple[float, int]], m: int) -> list[int]:
        """Neighbour-selection heuristic (Algorithm 4); ``candidates`` sorted by distance."""
        if len(candidates) <= m:
            return [node for _, node in candidates]
        kept: list[int] = []
        if len(candidates) <= 64:
            # Few candidates: one pairwise distance matrix, then plain comparisons.
            ids = np.fromiter((n for _, n in candidates), dtype=np.int64, count=len(candidates))
            pair = self.storage.pairwise(ids).tolist()
            kept_pos: list[int] = []
            for i, (d, node) in enumerate(candidates):
                row = pair[i]
                if all(row[j] >= d for j in kept_pos):
                    kept_pos.append(i)
                    kept.append(node)
                    if len(kept) == m:
                        break
            return kept
        # Many candidates: compute distances to the kept set lazily, since the
        # loop usually stops long before reaching the end of the list.
        for d, node in candidates:
            if kept:
                to_kept = self.storage.distances(self.storage.vector(node), np.array(kept))
                if (to_kept < d).any():
                    continue
            kept.append(node)
            if len(kept) == m:
                break
        return kept

    def _link(self, node: int, new: int, layer: int, cap: int) -> None:
        """Add the reverse link ``node → new``, re-pruning ``node``'s list if it overflows."""
        current = self._links(node, layer)
        if current.size < cap:
            if layer == 0:
                self._links0[node, current.size] = new
                self._degree0[node] += 1
            else:
                self._upper[node][layer - 1] = np.append(current, np.int32(new))
            return
        candidates = np.append(current, np.int32(new))
        dists = self._distances(self.storage.vector(node), candidates)
        order = np.argsort(dists, kind="stable")
        pairs = list(zip(dists[order].tolist(), candidates[order].tolist(), strict=True))
        self._set_links(node, layer, self._select(pairs, cap))

    # -- storage helpers ------------------------------------------------------------

    def _distances(self, q: FloatArray, ids: NDArray[np.integer[Any]]) -> FloatArray:
        self.distance_computations += int(ids.size)
        return self.storage.distances(q, ids)

    def _links(self, node: int, layer: int) -> Int32Array:
        if layer == 0:
            return self._links0[node, : self._degree0[node]]
        return self._upper[node][layer - 1]

    def _set_links(self, node: int, layer: int, ids: list[int]) -> None:
        if layer == 0:
            n = len(ids)
            self._links0[node, :n] = ids
            self._links0[node, n:] = -1
            self._degree0[node] = n
        else:
            self._upper[node][layer - 1] = np.asarray(ids, dtype=np.int32)

    def _random_level(self) -> int:
        u = float(self._rng.random())
        return min(int(-math.log(1.0 - u) * self._level_mult), _MAX_LEVEL)

    def _reserve(self, capacity: int) -> None:
        if capacity <= self._levels.shape[0]:
            return
        self._levels = grow(self._levels, capacity)
        self._links0 = grow(self._links0, capacity, fill=-1)
        self._degree0 = grow(self._degree0, capacity)

    def _visit_buffer(self) -> tuple[NDArray[np.uint32], int]:
        """This thread's visited-marks array and a fresh generation tag."""
        local = self._local
        buf: NDArray[np.uint32] | None = getattr(local, "visited", None)
        capacity = self._levels.shape[0]
        if buf is None or buf.shape[0] < capacity:
            buf = np.zeros(capacity, dtype=np.uint32)
            local.visited = buf
            local.tag = 0
        tag: int = local.tag + 1
        if tag >= 0xFFFFFFFF:
            buf.fill(0)
            tag = 1
        local.tag = tag
        return buf, tag

    # -- persistence --------------------------------------------------------------

    def to_state(self) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
        n = self._size
        upper_nodes = sorted(self._upper)
        chunks = [links for node in upper_nodes for links in self._upper[node]]
        upper_ptr = np.zeros(len(chunks) + 1, dtype=np.int64)
        np.cumsum([c.size for c in chunks], out=upper_ptr[1:])
        arrays: dict[str, NDArray[Any]] = {
            "levels": self._levels[:n].copy(),
            "links0": self._links0[:n].copy(),
            "degree0": self._degree0[:n].copy(),
            "upper_nodes": np.asarray(upper_nodes, dtype=np.int64),
            "upper_ptr": upper_ptr,
            "upper_links": np.concatenate(chunks).astype(np.int32) if chunks else _EMPTY.copy(),
        }
        meta = {
            "params": asdict(self.params),
            "size": n,
            "entry": self._entry,
            "max_level": self._max_level,
            "rng": self._rng.bit_generator.state,
        }
        return arrays, meta

    @classmethod
    def from_state(
        cls, storage: VectorStorage, arrays: dict[str, NDArray[Any]], meta: dict[str, Any]
    ) -> HNSWIndex:
        index = cls(storage, HNSWParams(**meta["params"]))
        n = int(meta["size"])
        index._reserve(max(n, 1))
        index._levels[:n] = arrays["levels"]
        index._links0[:n] = arrays["links0"]
        index._degree0[:n] = arrays["degree0"]
        ptr, links = arrays["upper_ptr"], arrays["upper_links"]
        pos = 0
        for node in arrays["upper_nodes"].tolist():
            lists: list[Int32Array] = []
            for _ in range(int(index._levels[node])):
                lists.append(np.asarray(links[ptr[pos] : ptr[pos + 1]], dtype=np.int32))
                pos += 1
            index._upper[node] = lists
        index._size = n
        index._entry = int(meta["entry"])
        index._max_level = int(meta["max_level"])
        index._rng.bit_generator.state = meta["rng"]
        return index
