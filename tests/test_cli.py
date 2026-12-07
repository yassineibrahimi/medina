from __future__ import annotations

import json
import sys

import pytest
import typer
from conftest import KB_PATH
from test_beir import write_dataset
from typer.testing import CliRunner

from medina.cli import app, embedder_spec, main
from medina.loaders import load_documents

runner = CliRunner()


def invoke(*args: str):
    return runner.invoke(app, list(args), catch_exceptions=False, env={"COLUMNS": "200"})


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "db"
    result = invoke(
        "index", str(KB_PATH), "--db", str(path), "-c", "kb", "--embedder", "lsa", "--lsa-dim", "16"
    )
    assert result.exit_code == 0, result.output
    assert "Indexed 42 documents" in result.output
    return path


def test_search_and_explain(db_path) -> None:
    result = invoke(
        "search", "blue city in the mountains", "--db", str(db_path), "-c", "kb", "--explain"
    )
    assert result.exit_code == 0 and "chefchaouen" in result.output and "bm25 #" in result.output
    filtered = invoke("search", "ville", "--db", str(db_path), "-c", "kb", "-f", '{"lang": "fr"}')
    assert filtered.exit_code == 0 and "fr" in filtered.output
    bad = runner.invoke(app, ["search", "x", "--db", str(db_path), "-c", "kb", "-f", "{oops"])
    assert bad.exit_code == 2


def test_ask_and_info(db_path) -> None:
    answer = invoke(
        "ask", "When was the University of al-Qarawiyyin founded?", "--db", str(db_path), "-c", "kb"
    )
    assert answer.exit_code == 0 and "859" in answer.output and "[1]" in answer.output
    info = invoke("info", "--db", str(db_path))
    assert info.exit_code == 0 and "kb" in info.output and "42" in info.output


def test_reindexing_upserts(db_path) -> None:
    again = invoke("index", str(KB_PATH), "--db", str(db_path), "-c", "kb")
    assert again.exit_code == 0 and "now holds 42 documents" in again.output


def test_eval_command(tmp_path) -> None:
    dataset = write_dataset(tmp_path / "toy")
    out = tmp_path / "results.json"
    result = invoke(
        "eval", str(dataset), "--embedder", "lsa", "--lsa-dim", "2", "--output", str(out)
    )
    assert result.exit_code == 0, result.output
    assert "BM25" in result.output and "Hybrid (RRF)" in result.output
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["documents"] == 4 and len(report["results"]) == 4
    lexical_only = invoke("eval", str(dataset), "--embedder", "none")
    assert lexical_only.exit_code == 0 and "Dense" not in lexical_only.output


def test_read_documents_formats(tmp_path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("# Title\nBody", encoding="utf-8")
    (tmp_path / "docs" / "skip.bin").write_bytes(b"\x00")
    assert load_documents(tmp_path / "docs") == [
        {"id": "a.md", "text": "# Title\nBody", "metadata": {"path": "a.md"}}
    ]
    (tmp_path / "d.json").write_text(
        json.dumps({"documents": [{"text": "x", "lang": "en"}]}), encoding="utf-8"
    )
    assert load_documents(tmp_path / "d.json") == [
        {"id": "0", "text": "x", "metadata": {"lang": "en"}}
    ]
    (tmp_path / "d.csv").write_text("id,title,text,lang\n7,T,Body text,fr\n", encoding="utf-8")
    assert load_documents(tmp_path / "d.csv") == [
        {"id": "7", "text": "T\nBody text", "metadata": {"title": "T", "lang": "fr"}}
    ]
    long_doc = {"id": "long", "text": "Sentence number one. " * 40}
    (tmp_path / "l.jsonl").write_text(json.dumps(long_doc) + "\n", encoding="utf-8")
    chunks = load_documents(tmp_path / "l.jsonl", chunk_size=200)
    assert (
        len(chunks) > 3
        and chunks[0]["id"] == "long#0"
        and chunks[0]["metadata"]["parent"] == "long"
    )
    with pytest.raises(ValueError, match="expected"):
        load_documents(tmp_path / "docs" / "skip.bin")


def test_embedder_spec_parsing() -> None:
    assert embedder_spec("none") is None
    assert embedder_spec("lsa", lsa_dim=64, language="fr") == {
        "type": "lsa",
        "dim": 64,
        "language": "fr",
    }
    assert embedder_spec("st:BAAI/bge-small-en-v1.5")["model"] == "BAAI/bge-small-en-v1.5"
    assert embedder_spec("openai:text-embedding-3-small")["type"] == "openai"
    with pytest.raises(typer.BadParameter):
        embedder_spec("st:")


def test_index_with_empty_input(tmp_path) -> None:
    (tmp_path / "empty").mkdir()
    result = runner.invoke(app, ["index", str(tmp_path / "empty"), "--db", str(tmp_path / "db")])
    assert result.exit_code == 1 and "No documents" in result.output


def test_main_reports_library_errors(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        sys, "argv", ["medina", "search", "x", "--db", str(tmp_path / "db"), "-c", "nope"]
    )
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 1
    assert "not found" in capsys.readouterr().out
