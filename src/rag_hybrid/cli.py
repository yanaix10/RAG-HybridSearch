"""Typer CLI for one-command re-indexing, querying, and serving the Hybrid RAG pipeline."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Literal, Optional

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rag_hybrid.config import get_settings
from rag_hybrid.generation.synthesizer import GroundedRAGPipeline
from rag_hybrid.ingest.indexer import index_corpus, ingest_single_path
from rag_hybrid.models import SearchMode
from rag_hybrid.retrieval.searcher import HybridSearcher

app = typer.Typer(
    name="rag-cli",
    help="Hybrid Search RAG CLI: one-command re-indexing, grounded Q&A, search comparison, and server.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def download(
    target_dir: Optional[Path] = typer.Option(None, help="Target handbook directory."),
    force: bool = typer.Option(False, "--force", help="Re-download even if docs already exist."),
) -> None:
    """Download the PostHog public company handbook (400+ real Markdown docs)."""
    settings = get_settings()
    dst = target_dir or settings.docs_dir
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "download_handbook.py"
    cmd = [sys.executable, str(script_path), "--target-dir", str(dst)]
    if force:
        cmd.append("--force")
    subprocess.run(cmd, check=True)


@app.command()
def reindex(
    docs_dir: Optional[Path] = typer.Option(None, help="Directory of Markdown/MDX documents."),
    recreate: bool = typer.Option(True, "--recreate/--incremental", help="Recreate collection to purge stale docs."),
    refresh_docs: bool = typer.Option(False, "--download", help="Refresh handbook docs from GitHub first."),
    batch_size: int = typer.Option(64, help="Embedding and Qdrant upsert batch size."),
) -> None:
    """Load, clean, chunk by headings, embed (Dense + BM25), and index all docs in one command."""
    settings = get_settings()
    target_dir = docs_dir or settings.docs_dir
    if refresh_docs or not target_dir.exists():
        download(target_dir=target_dir, force=refresh_docs)

    console.print(f"[bold cyan]Indexing corpus from[/bold cyan] {target_dir} -> Qdrant collection [bold]{settings.qdrant_collection}[/bold]...")
    summary = index_corpus(
        settings=settings,
        docs_dir=target_dir,
        recreate=recreate,
        batch_size=batch_size,
        show_progress=True,
    )

    table = Table(title="Qdrant Hybrid Re-Index Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Documents Loaded", str(summary.docs_loaded))
    table.add_row("Chunks Indexed", str(summary.chunks_indexed))
    table.add_row("Collection", summary.collection_name)
    table.add_row("Points in Collection", str(summary.points_in_collection))
    table.add_row("Recreated Cleanly", str(summary.recreated))
    table.add_row("Elapsed Time", f"{summary.elapsed_seconds}s")
    console.print(table)


@app.command()
def ingest(
    path: Path = typer.Argument(..., help="Path to a .md/.mdx/.html/.txt/.pdf file or directory."),
    title: Optional[str] = typer.Option(None, "--title", help="Optional custom document title."),
    url: Optional[str] = typer.Option(None, "--url", help="Optional canonical source URL."),
) -> None:
    """Incrementally ingest a single document or directory without wiping existing chunks."""
    settings = get_settings()
    doc, summary = ingest_single_path(path, settings=settings, title=title, url=url)
    console.print(
        f"[bold green]Ingested[/bold green] [bold]{doc.title}[/bold] "
        f"({summary.chunks_indexed} chunks, total collection points: {summary.points_in_collection}) "
        f"in {summary.elapsed_seconds}s."
    )


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query."),
    mode: SearchMode = typer.Option("hybrid_rerank", help="Retrieval mode: hybrid_rerank, hybrid_rrf, dense, bm25."),
    top_k: int = typer.Option(5, help="Number of results to display."),
) -> None:
    """Run hybrid or dense/BM25 retrieval against Qdrant without generation."""
    searcher = HybridSearcher()
    chunks, timings = searcher.search(query, mode=mode, top_k=top_k)

    table = Table(title=f"Search Results ({mode}) — {timings}")
    table.add_column("#", width=3)
    table.add_column("Score", width=8)
    table.add_column("Chunk ID", style="cyan")
    table.add_column("Title / Section", style="yellow")
    table.add_column("Snippet")
    for c in chunks:
        snippet = " ".join(c.text.split())[:100] + "..."
        table.add_row(str(c.rank), f"{c.score:.3f}", c.chunk_id, f"{c.title}\n{c.section}", snippet)
    console.print(table)


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to answer from the handbook."),
    mode: SearchMode = typer.Option("hybrid_rerank", help="Retrieval mode."),
    citation_mode: Literal["drop", "flag"] = typer.Option("drop", help="How to handle unverified citations."),
) -> None:
    """Answer a question strictly from retrieved chunks with citation verification."""
    pipeline = GroundedRAGPipeline()
    res = pipeline.ask(question, mode=mode, citation_mode=citation_mode)

    status_color = "red" if res.refused else ("green" if res.verification_status == "verified" else "yellow")
    console.print(
        Panel(
            res.answer,
            title=f"[{status_color}]Answer ({res.verification_status} | {res.verified_claim_count}/{res.total_claim_count} claims verified)[/{status_color}]",
            subtitle=f"mode={res.search_mode} | provider={res.llm_provider_used} | total={res.latency_ms.get('total_ms', 0)}ms",
        )
    )
    if res.sources:
        src_table = Table(title="Sources")
        src_table.add_column("Chunk ID", style="cyan")
        src_table.add_column("Title")
        src_table.add_column("Section")
        src_table.add_column("URL", style="blue")
        for s in res.sources[:5]:
            src_table.add_row(s.chunk_id, s.title, s.section, s.url)
        console.print(src_table)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host."),
    port: int = typer.Option(8080, help="Bind port."),
    reload: bool = typer.Option(False, help="Enable auto-reload for development."),
) -> None:
    """Start the FastAPI backend and interactive web UI."""
    uvicorn.run("rag_hybrid.api.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
