"""Question answering over the sample with citations.

    python examples/rag_qa.py
    MEDINA_LLM_MODEL=deepseek-chat MEDINA_LLM_BASE_URL=https://api.deepseek.com/v1 \
        MEDINA_LLM_API_KEY=sk-... python examples/rag_qa.py

Without the MEDINA_LLM_* variables, answers are extractive: the best-matching
sentence from the retrieved passages, with its citation.
"""

from __future__ import annotations

from pathlib import Path

from medina import Collection, CollectionConfig, OpenAICompatibleChat, RAGPipeline, load_documents

DATA = Path(__file__).parent / "data" / "kb.jsonl"
QUESTIONS = [
    "When was the University of al-Qarawiyyin founded, and by whom?",
    "How high is the highest mountain in North Africa?",
    "Why is Moroccan mint tea poured from a height?",
    "What does reciprocal rank fusion use to merge rankings?",
]


def main() -> None:
    collection = Collection(CollectionConfig(embedder={"type": "lsa", "dim": 32}))
    collection.add(load_documents(DATA))
    pipeline = RAGPipeline(collection, OpenAICompatibleChat.from_env(), k=4)
    for question in QUESTIONS:
        answer = pipeline.ask(question)
        print(f"\nQ: {question}\nA: {answer.answer}   ({answer.mode})")
        for citation in answer.citations:
            print(f"   [{citation.number}] {citation.id}")


if __name__ == "__main__":
    main()
