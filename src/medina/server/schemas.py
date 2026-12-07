"""Request and response models of the REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EmbedderConfig(_Strict):
    """How a collection turns text into vectors."""

    type: Literal["none", "lsa", "sentence-transformers", "openai"] = "none"
    dim: int | None = Field(None, ge=2, le=4096, description="LSA dimensions")
    language: str | None = Field(None, description="LSA analyzer language")
    model: str | None = Field(None, description="Model name (sentence-transformers, openai)")
    query_prefix: str | None = None
    document_prefix: str | None = None
    base_url: str | None = Field(None, description="OpenAI-compatible endpoint")
    api_key_env: str | None = Field(None, description="Environment variable holding the key")

    @model_validator(mode="after")
    def _check(self) -> EmbedderConfig:
        if self.type == "openai" and not self.model:
            raise ValueError("the openai embedder needs a model")
        return self

    def to_spec(self) -> dict[str, Any] | None:
        if self.type == "none":
            return None
        return self.model_dump(exclude_none=True)


class CreateCollectionRequest(_Strict):
    name: str = Field(pattern=NAME_PATTERN, examples=["papers"])
    language: str = "en"
    metric: Literal["cosine", "ip", "l2"] = "cosine"
    embedder: EmbedderConfig | None = None
    vector_index: Literal["auto", "flat", "hnsw"] = "auto"
    hnsw_m: int = Field(16, ge=2, le=128)
    hnsw_ef_construction: int = Field(200, ge=8, le=4096)
    hnsw_ef_search: int = Field(64, ge=1, le=4096)
    k1: float = Field(1.2, ge=0, le=10)
    b: float = Field(0.75, ge=0, le=1)


class CollectionInfo(BaseModel):
    name: str
    documents: int
    deleted: int
    vectors: int
    dim: int | None
    metric: str
    vector_index: str | None
    language: str
    embedder: dict[str, Any] | None
    fields: list[str]


class DocumentIn(_Strict):
    id: str | None = Field(None, min_length=1, max_length=512)
    text: str = Field(max_length=1_000_000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    vector: list[float] | None = None


class UpsertRequest(_Strict):
    documents: list[DocumentIn] = Field(min_length=1, max_length=5000)


class UpsertResponse(BaseModel):
    ids: list[str]
    count: int


class DocumentOut(BaseModel):
    id: str
    text: str
    metadata: dict[str, Any]


class SearchRequest(_Strict):
    query: str | None = Field(None, max_length=10_000)
    vector: list[float] | None = None
    k: int = Field(10, ge=1, le=1000)
    mode: Literal["lexical", "vector", "hybrid"] = "hybrid"
    filter: dict[str, Any] | None = None
    fusion: Literal["rrf", "convex"] = "rrf"
    alpha: float = Field(0.5, ge=0, le=1)
    candidates: int | None = Field(None, ge=1, le=10_000)
    ef: int | None = Field(None, ge=1, le=10_000)
    diversity: float | None = Field(None, ge=0, le=1)
    explain: bool = False
    snippets: bool = Field(True, description="Add an HTML snippet with matches in <mark>")
    include_text: bool = True


class HitOut(BaseModel):
    id: str
    score: float
    text: str | None = None
    snippet: str | None = None
    metadata: dict[str, Any]
    explanation: dict[str, Any] | None = None


class SearchResponse(BaseModel):
    hits: list[HitOut]
    mode: str
    plan: str | None
    took_ms: float


class AskRequest(_Strict):
    question: str = Field(min_length=1, max_length=4000)
    k: int = Field(5, ge=1, le=50)
    filter: dict[str, Any] | None = None


class CitationOut(BaseModel):
    number: int
    id: str
    score: float


class AskResponse(BaseModel):
    answer: str
    mode: Literal["generative", "extractive"]
    citations: list[CitationOut]
    contexts: list[HitOut]
    took_ms: float
