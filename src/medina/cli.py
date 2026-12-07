"""Command-line interface. Run ``medina --help``."""

from __future__ import annotations

import json
import logging
import platform
from pathlib import Path
from typing import Annotated, Any, cast, get_args

import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from medina import __version__
from medina.collection import CollectionConfig, SearchMode
from medina.database import Database
from medina.embeddings import TrainableEmbedder
from medina.errors import MedinaError
from medina.loaders import load_documents

app = typer.Typer(
    help="Medina: a hybrid search engine (BM25 + HNSW + rank fusion).",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)
console = Console()

DbOption = Annotated[
    Path, typer.Option("--db", envvar="MEDINA_DATA_DIR", help="Database directory.")
]
CollectionOption = Annotated[str, typer.Option("--collection", "-c", help="Collection name.")]
FilterOption = Annotated[
    str | None,
    typer.Option("--filter", "-f", help='Metadata filter as JSON, e.g. \'{"lang": "fr"}\'.'),
]


def embedder_spec(value: str, *, lsa_dim: int = 256, language: str = "en") -> dict[str, Any] | None:
    """Parse ``none``, ``lsa``, ``st:<model>`` or ``openai:<model>``."""
    if value in ("", "none"):
        return None
    if value == "lsa":
        return {"type": "lsa", "dim": lsa_dim, "language": language}
    if value.startswith("st:") and len(value) > 3:
        return {"type": "sentence-transformers", "model": value[3:]}
    if value.startswith("openai:") and len(value) > 7:
        return {"type": "openai", "model": value[7:]}
    raise typer.BadParameter("use none, lsa, st:<model> or openai:<model>")


def _parse_filter(value: str | None) -> dict[str, Any] | None:
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise typer.BadParameter(f"--filter is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise typer.BadParameter("--filter must be a JSON object")
    return parsed


def _progress() -> Progress:
    return Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )


@app.command()
def index(
    source: Annotated[Path, typer.Argument(exists=True, help="File or folder to index.")],
    db: DbOption = Path("medina-data"),
    collection: CollectionOption = "default",
    language: Annotated[str, typer.Option(help="Analyzer language (en, fr, ar, ...).")] = "en",
    embedder: Annotated[
        str, typer.Option(help="none | lsa | st:<model> | openai:<model>")
    ] = "none",
    lsa_dim: Annotated[int, typer.Option(help="Dimensions of the LSA embedder.")] = 256,
    vector_index: Annotated[str, typer.Option(help="auto | flat | hnsw")] = "auto",
    chunk_size: Annotated[
        int, typer.Option(help="Split documents into chunks of N chars (0 = off).")
    ] = 0,
    batch_size: Annotated[int, typer.Option(help="Documents per write.")] = 500,
) -> None:
    """Index documents into a collection, creating it if needed."""
    try:
        docs = load_documents(source, chunk_size=chunk_size)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if not docs:
        console.print("[yellow]No documents found.[/]")
        raise typer.Exit(1)
    with Database(db) as database:
        if collection not in database:
            config = CollectionConfig(
                language=language,
                vector_index=vector_index,  # type: ignore[arg-type]
                embedder=embedder_spec(embedder, lsa_dim=lsa_dim, language=language),
            )
            database.create_collection(collection, config)
            console.print(f"Created collection [bold]{escape(collection)}[/].")
        target = database.get(collection)
        if isinstance(target.embedder, TrainableEmbedder) and not target.embedder.is_fitted:
            with console.status("Fitting the embedder on the corpus…"):
                database.fit_embedder(collection, [d["text"] for d in docs])
        with _progress() as progress:
            task = progress.add_task("Indexing", total=len(docs))
            for start in range(0, len(docs), batch_size):
                batch = docs[start : start + batch_size]
                database.upsert(collection, batch)
                progress.advance(task, len(batch))
        stats = target.stats()
    console.print(
        f"[green]Indexed {len(docs):,} documents.[/] {escape(collection)!s} now holds "
        f"{stats['documents']:,} documents, {stats['lexical']['terms']:,} terms and "
        f"{stats['vectors']:,} vectors."
    )


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="What to search for.")],
    db: DbOption = Path("medina-data"),
    collection: CollectionOption = "default",
    k: Annotated[int, typer.Option("-k", help="Number of results.")] = 10,
    mode: Annotated[str, typer.Option(help="hybrid | lexical | vector")] = "hybrid",
    filter: FilterOption = None,
    explain: Annotated[bool, typer.Option(help="Show where each hit ranked and why.")] = False,
) -> None:
    """Search a collection and print the hits."""
    if mode not in get_args(SearchMode):
        raise typer.BadParameter(f"--mode must be one of {', '.join(get_args(SearchMode))}")
    with Database(db) as database:
        target = database.get(collection)
        results = target.search(
            query,
            k=k,
            mode=cast(SearchMode, mode),
            filter=_parse_filter(filter),
            explain=explain,
        )
        table = Table(title=f"{len(results)} results ({results.mode})", show_lines=True)
        table.add_column("#", justify="right")
        table.add_column("id", overflow="fold")
        table.add_column("score", justify="right")
        table.add_column("text")
        if explain:
            table.add_column("why")
        for rank, hit in enumerate(results, 1):
            spans = target.highlight(hit.text, query)
            snippet = _rich_snippet(hit.text, spans)
            row = [str(rank), escape(hit.id), f"{hit.score:.4f}", snippet]
            if explain and hit.explanation:
                row.append(_why(hit.explanation))
            table.add_row(*row)
    console.print(table)


def _rich_snippet(text: str, spans: list[tuple[int, int]], width: int = 240) -> str:
    start = max(0, spans[0][0] - 60) if spans else 0
    if start:  # begin at a word, not halfway through one
        space = text.find(" ", start, spans[0][0])
        start = space + 1 if space != -1 else start
    end = min(len(text), start + width)
    if end < len(text):
        space = text.rfind(" ", start, end)
        end = space if space > start else end
    out, pos = [], start
    for s, e in spans:
        if s < pos or e > end:
            continue
        out.append(escape(text[pos:s]))
        out.append(f"[bold black on yellow]{escape(text[s:e])}[/]")
        pos = e
    out.append(escape(text[pos:end]))
    return ("… " if start else "") + "".join(out) + (" …" if end < len(text) else "")


def _why(explanation: dict[str, Any]) -> str:
    parts = []
    lexical, vector = explanation.get("lexical"), explanation.get("vector")
    if "lexical" in explanation:
        parts.append(f"bm25 #{lexical['rank']}" if lexical else "bm25 –")
    if "vector" in explanation:
        parts.append(f"vector #{vector['rank']}" if vector else "vector –")
    if lexical and lexical.get("terms"):
        top = sorted(lexical["terms"].items(), key=lambda kv: -kv[1])[:3]
        parts.append(", ".join(f"{escape(t)} {v:.2f}" for t, v in top))
    return "\n".join(parts)


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question to answer from the collection.")],
    db: DbOption = Path("medina-data"),
    collection: CollectionOption = "default",
    k: Annotated[int, typer.Option("-k", help="Passages to retrieve.")] = 5,
    filter: FilterOption = None,
) -> None:
    """Answer a question with retrieval-augmented generation.

    Uses the LLM configured by MEDINA_LLM_MODEL / MEDINA_LLM_BASE_URL /
    MEDINA_LLM_API_KEY, or an extractive answer when none is set.
    """
    from medina.rag import OpenAICompatibleChat, RAGPipeline

    with Database(db) as database:
        pipeline = RAGPipeline(database.get(collection), OpenAICompatibleChat.from_env(), k=k)
        answer = pipeline.ask(question, filter=_parse_filter(filter))
    console.print(f"\n[bold]{escape(answer.answer)}[/]\n")
    console.print(f"[dim]{answer.mode} answer, sources:[/]")
    for n, hit in enumerate(answer.contexts, 1):
        console.print(f"  [{n}] {escape(hit.id)}  [dim]{escape(hit.text[:100])}…[/]")


@app.command()
def info(db: DbOption = Path("medina-data")) -> None:
    """List the collections in a database."""
    with Database(db) as database:
        table = Table(title=str(db))
        for column in (
            "collection",
            "documents",
            "deleted",
            "terms",
            "vectors",
            "index",
            "embedder",
        ):
            table.add_column(column)
        for name in database.list_collections():
            stats = database.get(name).stats()
            table.add_row(
                escape(name),
                f"{stats['documents']:,}",
                f"{stats['deleted']:,}",
                f"{stats['lexical']['terms']:,}",
                f"{stats['vectors']:,}",
                str(stats["vector_index"] or "-"),
                json.dumps(stats["embedder"]) if stats["embedder"] else "-",
            )
    console.print(table)


@app.command()
def serve(
    db: DbOption = Path("medina-data"),
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
) -> None:
    """Start the REST API and web UI (docs at /docs)."""
    import uvicorn

    from medina.server import create_app

    console.print(f"Medina {__version__} on http://{host}:{port}  (API docs: /docs)")
    uvicorn.run(create_app(data_dir=db), host=host, port=port, log_level="info")


@app.command("eval")
def evaluate(
    dataset: Annotated[str, typer.Argument(help="BEIR dataset name (downloaded) or directory.")],
    split: Annotated[str, typer.Option(help="Qrels split.")] = "test",
    embedder: Annotated[str, typer.Option(help="none | lsa | st:<model> | openai:<model>")] = "lsa",
    lsa_dim: Annotated[int, typer.Option(help="Dimensions of the LSA embedder.")] = 256,
    language: Annotated[str, typer.Option(help="Analyzer language.")] = "en",
    k1: Annotated[float, typer.Option(help="BM25 k1.")] = 1.2,
    b: Annotated[float, typer.Option(help="BM25 b.")] = 0.75,
    vector_index: Annotated[str, typer.Option(help="flat | hnsw | auto")] = "flat",
    output: Annotated[Path | None, typer.Option(help="Write results as JSON here.")] = None,
    cache_dir: Annotated[Path | None, typer.Option(help="Where datasets are downloaded.")] = None,
) -> None:
    """Evaluate BM25, dense and hybrid retrieval on a BEIR dataset."""
    from medina.eval import (
        build_collection,
        download_beir,
        evaluate_collection,
        load_beir,
        to_markdown,
    )
    from medina.eval.metrics import DEFAULT_METRICS

    path = Path(dataset)
    if not path.exists():
        with console.status(f"Downloading {dataset}…"):
            path = download_beir(dataset, cache_dir)
    data = load_beir(path, split)
    spec = embedder_spec(embedder, lsa_dim=lsa_dim, language=language)
    config = CollectionConfig(
        language=language,
        k1=k1,
        b=b,
        embedder=spec,
        vector_index=vector_index,  # type: ignore[arg-type]
    )
    console.print(
        f"{data.name}: {len(data.corpus):,} documents, "
        f"{len(data.queries):,} judged queries ({split})"
    )
    with _progress() as progress:
        task = progress.add_task("Indexing", total=len(data.corpus))
        collection, seconds = build_collection(
            data, config, progress=lambda done, _total: progress.update(task, completed=done)
        )

    dense = f"Dense ({embedder.upper() if embedder == 'lsa' else embedder})"
    configurations: list[tuple[str, SearchMode, dict[str, Any]]] = [("BM25", "lexical", {})]
    if spec:
        configurations += [
            (dense, "vector", {}),
            ("Hybrid (RRF)", "hybrid", {"fusion": "rrf"}),
            ("Hybrid (convex, α=0.5)", "hybrid", {"fusion": "convex"}),
        ]
    results = evaluate_collection(collection, data, configurations)

    table = Table(title=f"{data.name} ({split}), indexed in {seconds:.1f}s")
    table.add_column("method")
    for metric in DEFAULT_METRICS:
        table.add_column(metric, justify="right")
    table.add_column("queries/s", justify="right")
    for result in results:
        table.add_row(
            result.label,
            *(f"{result.metrics[m]:.4f}" for m in DEFAULT_METRICS),
            f"{result.queries_per_second:,.0f}",
        )
    console.print(table)
    console.print(to_markdown(results), markup=False)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "dataset": data.name,
            "split": split,
            "documents": len(data.corpus),
            "queries": len(data.queries),
            "index_seconds": round(seconds, 2),
            "config": config.to_dict(),
            "results": [
                {
                    "label": r.label,
                    "mode": r.mode,
                    "options": r.options,
                    "metrics": r.metrics,
                    "queries_per_second": r.queries_per_second,
                }
                for r in results
            ],
            "environment": {
                "medina": __version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor() or platform.machine(),
            },
        }
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        console.print(f"Results written to {output}")


def main() -> None:
    """Console-script entry point: turn library errors into one clean line."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        app()
    except MedinaError as exc:
        console.print(f"[red]Error:[/] {escape(str(exc))}")
        raise SystemExit(1) from exc


if __name__ == "__main__":  # pragma: no cover
    main()
