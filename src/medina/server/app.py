"""The REST API (FastAPI) and the demo web UI.

Endpoints are plain ``def`` functions, so FastAPI runs them in its thread
pool. Searches share a collection's read lock and run in parallel; writes
take the collection's write lock and go through the write-ahead log.
"""

from __future__ import annotations

import os
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from medina import __version__
from medina.collection import Collection, CollectionConfig, SearchHit
from medina.database import Database
from medina.errors import (
    CollectionExistsError,
    CollectionNotFoundError,
    DocumentNotFoundError,
    MedinaError,
)
from medina.highlight import snippet_html
from medina.rag import ChatModel, OpenAICompatibleChat, RAGPipeline
from medina.server.metrics import RequestMetrics
from medina.server.schemas import (
    AskRequest,
    AskResponse,
    CitationOut,
    CollectionInfo,
    CreateCollectionRequest,
    DocumentOut,
    HitOut,
    SearchRequest,
    SearchResponse,
    UpsertRequest,
    UpsertResponse,
)

DEFAULT_DATA_DIR = "medina-data"

# Module level, so FastAPI can resolve it from the (postponed) annotation below.
_bearer = HTTPBearer(auto_error=False)


def _info(collection: Collection) -> CollectionInfo:
    stats = collection.stats()
    return CollectionInfo(
        name=collection.name,
        documents=stats["documents"],
        deleted=stats["deleted"],
        vectors=stats["vectors"],
        dim=stats["dim"],
        metric=stats["metric"],
        vector_index=stats["vector_index"],
        language=collection.config.language,
        embedder=stats["embedder"],
        fields=stats["fields"],
    )


def _hit(
    hit: SearchHit, collection: Collection, query: str | None, request: SearchRequest | None
) -> HitOut:
    with_snippet = request is None or request.snippets
    with_text = request is None or request.include_text
    snippet = None
    if with_snippet:
        spans = collection.highlight(hit.text, query) if query else []
        body, offset = hit.text, 0
        title = hit.metadata.get("title")
        if isinstance(title, str) and title and hit.text.startswith(title + "\n"):
            # The title is shown above the snippet, so drop its line from the snippet.
            body = hit.text[len(title) :].lstrip()
            offset = len(hit.text) - len(body)
        spans = [(s - offset, e - offset) for s, e in spans if s >= offset]
        snippet = snippet_html(body, spans)
    return HitOut(
        id=hit.id,
        score=hit.score,
        text=hit.text if with_text else None,
        snippet=snippet,
        metadata=hit.metadata,
        explanation=hit.explanation,
    )


def create_app(
    db: Database | None = None,
    *,
    data_dir: str | Path | None = None,
    api_key: str | None = None,
    llm: ChatModel | None = None,
) -> FastAPI:
    """Build the application.

    Args:
        db: An open database. If omitted, one is opened at ``data_dir`` (or
            ``$MEDINA_DATA_DIR``, default ``./medina-data``) and closed on shutdown.
        api_key: Require ``Authorization: Bearer <key>``. Defaults to
            ``$MEDINA_API_KEY``; empty disables authentication.
        llm: Chat model for ``/ask``. Defaults to the ``MEDINA_LLM_*`` variables;
            without one, answers are extractive.
    """
    owns_db = db is None
    database = (
        db
        if db is not None
        else Database(data_dir or os.environ.get("MEDINA_DATA_DIR") or DEFAULT_DATA_DIR)
    )
    key = api_key if api_key is not None else os.environ.get("MEDINA_API_KEY", "").strip()
    chat = llm if llm is not None else OpenAICompatibleChat.from_env()
    metrics = RequestMetrics()
    ui = (resources.files("medina.server") / "static" / "index.html").read_text(encoding="utf-8")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        if owns_db:
            database.close()

    app = FastAPI(
        title="Medina",
        version=__version__,
        description="Hybrid search engine: BM25 + HNSW + rank fusion, with RAG.",
        lifespan=lifespan,
    )
    app.state.db = database

    def authenticate(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    ) -> None:
        if not key:
            return
        supplied = credentials.credentials if credentials else ""
        if not secrets.compare_digest(supplied.encode(), key.encode()):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                "missing or invalid API key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    # -- errors and metrics ---------------------------------------------------

    def _error(code: int) -> Callable[[Request, Exception], Awaitable[JSONResponse]]:
        async def handler(_: Request, exc: Exception) -> JSONResponse:
            return JSONResponse({"detail": str(exc)}, status_code=code)

        return handler

    app.add_exception_handler(CollectionNotFoundError, _error(404))
    app.add_exception_handler(DocumentNotFoundError, _error(404))
    app.add_exception_handler(CollectionExistsError, _error(409))
    app.add_exception_handler(MedinaError, _error(400))
    app.add_exception_handler(ValueError, _error(400))
    app.add_exception_handler(httpx.HTTPError, _error(502))

    @app.middleware("http")
    async def record_metrics(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        route = getattr(request.scope.get("route"), "path", "unmatched")
        metrics.observe(request.method, route, response.status_code, time.perf_counter() - start)
        return response

    # -- unauthenticated endpoints ----------------------------------------------

    @app.get("/", include_in_schema=False)
    def index() -> HTMLResponse:
        return HTMLResponse(ui)

    @app.get("/health", tags=["service"])
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "collections": len(database.list_collections()),
        }

    @app.get("/metrics", include_in_schema=False)
    def prometheus() -> PlainTextResponse:
        counts = {name: len(database.get(name)) for name in database.list_collections()}
        return PlainTextResponse(metrics.render(counts), media_type="text/plain; version=0.0.4")

    # -- collections --------------------------------------------------------------

    api = APIRouter(prefix="/collections", dependencies=[Depends(authenticate)])

    @api.get("", response_model=list[CollectionInfo], tags=["collections"])
    def list_collections() -> list[CollectionInfo]:
        return [_info(database.get(name)) for name in database.list_collections()]

    @api.post("", response_model=CollectionInfo, status_code=201, tags=["collections"])
    def create_collection(body: CreateCollectionRequest) -> CollectionInfo:
        config = CollectionConfig(
            language=body.language,
            metric=body.metric,
            vector_index=body.vector_index,
            hnsw_m=body.hnsw_m,
            hnsw_ef_construction=body.hnsw_ef_construction,
            hnsw_ef_search=body.hnsw_ef_search,
            k1=body.k1,
            b=body.b,
            embedder=body.embedder.to_spec() if body.embedder else None,
        )
        return _info(database.create_collection(body.name, config))

    @api.get("/{name}", response_model=CollectionInfo, tags=["collections"])
    def get_collection(name: str) -> CollectionInfo:
        return _info(database.get(name))

    @api.delete("/{name}", status_code=204, tags=["collections"])
    def drop_collection(name: str) -> Response:
        database.drop_collection(name)
        return Response(status_code=204)

    @api.post("/{name}/snapshot", status_code=202, tags=["collections"])
    def snapshot(name: str) -> dict[str, str]:
        database.snapshot(name)
        return {"status": "snapshot written"}

    # -- documents ------------------------------------------------------------------

    @api.post("/{name}/documents", response_model=UpsertResponse, tags=["documents"])
    def upsert(name: str, body: UpsertRequest) -> UpsertResponse:
        vectors = [d.vector for d in body.documents if d.vector is not None]
        if vectors and len(vectors) != len(body.documents):
            raise HTTPException(422, "either every document carries a vector or none does")
        docs = [d.model_dump(exclude={"vector"}) for d in body.documents]
        ids = database.upsert(name, docs, vectors or None)
        return UpsertResponse(ids=ids, count=len(ids))

    @api.get("/{name}/documents/{doc_id}", response_model=DocumentOut, tags=["documents"])
    def get_document(name: str, doc_id: str) -> DocumentOut:
        doc = database.get(name).get(doc_id)
        if doc is None:
            raise DocumentNotFoundError(f"document {doc_id!r} not found in {name!r}")
        return DocumentOut(id=doc.id, text=doc.text, metadata=doc.metadata)

    @api.delete("/{name}/documents/{doc_id}", status_code=204, tags=["documents"])
    def delete_document(name: str, doc_id: str) -> Response:
        if not database.delete(name, [doc_id]):
            raise DocumentNotFoundError(f"document {doc_id!r} not found in {name!r}")
        return Response(status_code=204)

    # -- search and answers -------------------------------------------------------------

    @api.post("/{name}/search", response_model=SearchResponse, tags=["search"])
    def search(name: str, body: SearchRequest) -> SearchResponse:
        collection = database.get(name)
        start = time.perf_counter()
        results = collection.search(
            body.query,
            vector=body.vector,
            k=body.k,
            mode=body.mode,
            filter=body.filter,
            fusion=body.fusion,
            alpha=body.alpha,
            candidates=body.candidates,
            ef=body.ef,
            diversity=body.diversity,
            explain=body.explain,
        )
        took = (time.perf_counter() - start) * 1000
        hits = [_hit(h, collection, body.query, body) for h in results]
        return SearchResponse(
            hits=hits, mode=results.mode, plan=results.plan, took_ms=round(took, 3)
        )

    @api.post("/{name}/ask", response_model=AskResponse, tags=["search"])
    def ask(name: str, body: AskRequest) -> AskResponse:
        collection = database.get(name)
        start = time.perf_counter()
        answer = RAGPipeline(collection, chat).ask(body.question, k=body.k, filter=body.filter)
        took = (time.perf_counter() - start) * 1000
        return AskResponse(
            answer=answer.answer,
            mode=answer.mode,
            citations=[
                CitationOut(number=c.number, id=c.id, score=c.score) for c in answer.citations
            ],
            contexts=[_hit(h, collection, body.question, None) for h in answer.contexts],
            took_ms=round(took, 3),
        )

    app.include_router(api)
    return app
