"""A tiny Prometheus exposition: request counts and a latency histogram per route."""

from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Mapping

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class RequestMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, str, int], int] = defaultdict(int)
        self._buckets: dict[str, list[int]] = defaultdict(lambda: [0] * len(BUCKETS))
        self._sum: dict[str, float] = defaultdict(float)
        self._count: dict[str, int] = defaultdict(int)

    def observe(self, method: str, route: str, status: int, seconds: float) -> None:
        with self._lock:
            self._requests[(method, route, status)] += 1
            buckets = self._buckets[route]
            for i, bound in enumerate(BUCKETS):
                if seconds <= bound:
                    buckets[i] += 1
            self._sum[route] += seconds
            self._count[route] += 1

    def render(self, documents: Mapping[str, int]) -> str:
        lines = [
            "# HELP medina_requests_total HTTP requests by method, route and status.",
            "# TYPE medina_requests_total counter",
        ]
        with self._lock:
            for (method, route, status), n in sorted(self._requests.items()):
                lines.append(
                    f'medina_requests_total{{method="{method}",route="{_label(route)}",'
                    f'status="{status}"}} {n}'
                )
            lines += [
                "# HELP medina_request_duration_seconds HTTP request latency.",
                "# TYPE medina_request_duration_seconds histogram",
            ]
            for route in sorted(self._count):
                label = _label(route)
                for bound, n in zip(BUCKETS, self._buckets[route], strict=True):
                    lines.append(
                        "medina_request_duration_seconds_bucket"
                        f'{{route="{label}",le="{bound}"}} {n}'
                    )
                count = self._count[route]
                lines.append(
                    f'medina_request_duration_seconds_bucket{{route="{label}",le="+Inf"}} {count}'
                )
                lines.append(
                    f'medina_request_duration_seconds_sum{{route="{label}"}} {self._sum[route]:.6f}'
                )
                lines.append(f'medina_request_duration_seconds_count{{route="{label}"}} {count}')
        lines += [
            "# HELP medina_documents Live documents per collection.",
            "# TYPE medina_documents gauge",
        ]
        lines += [
            f'medina_documents{{collection="{_label(name)}"}} {n}'
            for name, n in sorted(documents.items())
        ]
        return "\n".join(lines) + "\n"
