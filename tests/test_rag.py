from __future__ import annotations

import json

import httpx
import pytest

from medina import Collection, CollectionConfig, OpenAICompatibleChat, RAGPipeline
from medina.rag import SYSTEM_PROMPT


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.messages: list = []

    def complete(self, messages):
        self.messages = list(messages)
        return self.reply


@pytest.fixture
def kb(kb_docs) -> Collection:
    collection = Collection(CollectionConfig(embedder={"type": "lsa", "dim": 16}))
    collection.add(kb_docs)
    return collection


def test_extractive_answer_cites_its_source(kb) -> None:
    answer = RAGPipeline(kb).ask("When was the University of al-Qarawiyyin founded?")
    assert answer.mode == "extractive"
    assert "859" in answer.answer and answer.answer.endswith("[1]")
    assert answer.citations[0].id == "qarawiyyin"
    assert answer.contexts[0].id == "qarawiyyin"


def test_generative_answer_maps_citations(kb) -> None:
    llm = FakeLLM("It was founded in 859 [1], in Fes [2]. See also [9].")
    answer = RAGPipeline(kb, llm, k=3).ask("When was al-Qarawiyyin founded?")
    assert answer.mode == "generative"
    assert [c.number for c in answer.citations] == [1, 2]
    assert answer.citations[0].id == answer.contexts[0].id
    system, user = llm.messages
    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    assert user["content"].startswith("Sources:\n\n[1] ")
    assert user["content"].endswith("Question: When was al-Qarawiyyin founded?")


def test_context_budget_is_respected(kb) -> None:
    pipeline = RAGPipeline(kb, max_context_chars=120)
    hits = list(kb.search("Morocco", k=5))
    content = pipeline.build_messages("q", hits)[1]["content"]
    sources = content.split("\n\nQuestion:")[0]
    assert sum(len(line) for line in sources.split("\n\n")[1:]) <= 120 + 4 * 5


def test_lexical_collections_and_edge_cases(tech_docs) -> None:
    collection = Collection()
    collection.add(tech_docs)
    pipeline = RAGPipeline(collection)
    assert pipeline.ask("What makes database writes durable?").citations[0].id == "wal"
    assert "No relevant passages" in pipeline.ask("zzzz qqqq").answer
    with pytest.raises(ValueError):
        pipeline.ask("   ")


def test_openai_compatible_chat_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://llm.test/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer key"
        body = json.loads(request.content)
        assert body["model"] == "deepseek-chat" and body["messages"][0]["role"] == "system"
        return httpx.Response(200, json={"choices": [{"message": {"content": " Answer [1] "}}]})

    chat = OpenAICompatibleChat(
        "deepseek-chat",
        base_url="https://llm.test/v1/",
        api_key="key",
        transport=httpx.MockTransport(handler),
    )
    assert (
        chat.complete([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        == "Answer [1]"
    )


def test_chat_from_environment(monkeypatch) -> None:
    monkeypatch.delenv("MEDINA_LLM_MODEL", raising=False)
    assert OpenAICompatibleChat.from_env() is None
    monkeypatch.setenv("MEDINA_LLM_MODEL", "qwen-plus")
    monkeypatch.setenv("MEDINA_LLM_BASE_URL", "https://dashscope.example/compatible-mode/v1")
    monkeypatch.setenv("MEDINA_LLM_API_KEY", "abc")
    chat = OpenAICompatibleChat.from_env()
    assert chat is not None and chat.model == "qwen-plus"
    assert chat.base_url == "https://dashscope.example/compatible-mode/v1"
