"""Retrieval-augmented generation on top of a collection.

:class:`RAGPipeline` retrieves passages (hybrid search with an MMR
diversity pass, so the context is not five near-duplicates), then either:

* asks an LLM to answer *only* from those numbered passages and cite them as
  ``[1]``, ``[2]`` (any OpenAI-compatible chat endpoint: DeepSeek, Qwen,
  OpenAI, Ollama, vLLM…), or
* without an LLM, answers *extractively*: it returns the sentence from the
  retrieved passages that best covers the question's rare terms, weighted by
  BM25 idf, with its citation.

Both paths return the passages used, so every answer can be checked.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import httpx

from medina.chunking import split_sentences
from medina.collection import Collection, SearchHit, SearchMode

SYSTEM_PROMPT = (
    "You answer questions using only the numbered sources provided. "
    "Cite the sources that support each statement with their numbers in square brackets, "
    "for example [1] or [2][3]. If the sources do not contain the answer, say that you "
    "cannot answer from the provided sources. Answer in the language of the question."
)

_CITATION_RE = re.compile(r"\[(\d{1,3})\]")


class ChatModel(Protocol):
    """Anything that can complete a chat conversation."""

    def complete(self, messages: Sequence[Mapping[str, str]]) -> str: ...


class OpenAICompatibleChat:
    """Minimal client for ``POST {base_url}/chat/completions``."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 512,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(timeout=timeout, headers=headers, transport=transport)

    @classmethod
    def from_env(cls) -> OpenAICompatibleChat | None:
        """Configure from ``MEDINA_LLM_MODEL``, ``MEDINA_LLM_BASE_URL`` and ``MEDINA_LLM_API_KEY``.

        Returns ``None`` when ``MEDINA_LLM_MODEL`` is unset, which means
        extractive answers.
        """
        model = os.environ.get("MEDINA_LLM_MODEL", "").strip()
        if not model:
            return None
        return cls(
            model,
            base_url=os.environ.get("MEDINA_LLM_BASE_URL", "").strip()
            or "https://api.openai.com/v1",
            api_key=os.environ.get("MEDINA_LLM_API_KEY", "").strip() or None,
        )

    def complete(self, messages: Sequence[Mapping[str, str]]) -> str:
        response = self._client.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model,
                "messages": [dict(m) for m in messages],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
        )
        response.raise_for_status()
        content: str = response.json()["choices"][0]["message"]["content"]
        return content.strip()


@dataclass
class Citation:
    number: int
    id: str
    score: float


@dataclass
class Answer:
    answer: str
    mode: Literal["generative", "extractive"]
    citations: list[Citation] = field(default_factory=list)
    contexts: list[SearchHit] = field(default_factory=list)


class RAGPipeline:
    """Answer questions from a collection.

    Args:
        collection: Where passages come from.
        llm: A :class:`ChatModel`; ``None`` gives extractive answers.
        k: Passages to put in the context.
        mode: Retrieval mode (hybrid falls back to lexical without vectors).
        diversity: MMR diversity for context selection (``None`` disables it).
        max_context_chars: Budget for the passages sent to the LLM.
    """

    def __init__(
        self,
        collection: Collection,
        llm: ChatModel | None = None,
        *,
        k: int = 5,
        mode: SearchMode = "hybrid",
        diversity: float | None = 0.3,
        max_context_chars: int = 6000,
    ) -> None:
        self.collection = collection
        self.llm = llm
        self.k = k
        self.mode: SearchMode = mode
        self.diversity = diversity
        self.max_context_chars = max_context_chars

    def ask(
        self, question: str, *, k: int | None = None, filter: Mapping[str, Any] | None = None
    ) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("the question is empty")
        hits = list(
            self.collection.search(
                question,
                k=k or self.k,
                mode=self.collection.resolve_mode(self.mode),
                filter=filter,
                diversity=self.diversity if self.collection.has_vectors else None,
            )
        )
        if not hits:
            return Answer("No relevant passages were found for this question.", "extractive")
        if self.llm is None:
            return self._extractive(question, hits)
        return self._generative(question, hits)

    def build_messages(self, question: str, hits: Sequence[SearchHit]) -> list[dict[str, str]]:
        """The chat messages sent to the LLM: numbered sources, then the question."""
        budget = self.max_context_chars
        sources: list[str] = []
        for number, hit in enumerate(hits, 1):
            text = hit.text[: max(budget, 0)]
            if not text:
                break
            sources.append(f"[{number}] {text}")
            budget -= len(text)
        user = "Sources:\n\n" + "\n\n".join(sources) + f"\n\nQuestion: {question}"
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

    def _generative(self, question: str, hits: list[SearchHit]) -> Answer:
        assert self.llm is not None
        text = self.llm.complete(self.build_messages(question, hits))
        numbers = sorted({int(n) for n in _CITATION_RE.findall(text) if 1 <= int(n) <= len(hits)})
        citations = [Citation(n, hits[n - 1].id, hits[n - 1].score) for n in numbers]
        return Answer(text, "generative", citations, hits)

    def _extractive(self, question: str, hits: list[SearchHit]) -> Answer:
        analyzer = self.collection.analyzer
        wanted = set(analyzer.analyze(question))
        best: tuple[float, int, str] | None = None
        for number, hit in enumerate(hits, 1):
            for sentence in split_sentences(hit.text):
                terms = set(analyzer.analyze(sentence))
                if not terms:
                    continue
                # Rare question terms count more; a small bonus favours higher-ranked passages.
                score = sum(self.collection.idf(t) for t in wanted & terms)
                score *= 1.0 + 0.05 * (len(hits) - number)
                if best is None or score > best[0]:
                    best = (score, number, sentence)
        if best is None or best[0] <= 0:
            top = hits[0]
            sentence = split_sentences(top.text)[0] if split_sentences(top.text) else top.text
            best = (0.0, 1, sentence)
        _, number, sentence = best
        citation = Citation(number, hits[number - 1].id, hits[number - 1].score)
        return Answer(f"{sentence} [{number}]", "extractive", [citation], hits)
