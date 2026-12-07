"""HTTP service: REST API, Prometheus metrics and the demo web UI."""

from medina.server.app import create_app

__all__ = ["create_app"]
