"""FastAPI backend serving the grounded Hybrid RAG pipeline, search comparison, and eval metrics."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_hybrid.config import Settings, get_settings
from rag_hybrid.generation.synthesizer import GroundedRAGPipeline
from rag_hybrid.ingest.indexer import index_corpus
from rag_hybrid.models import AskResponse, RetrievedChunk, SearchMode

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    mode: SearchMode = "hybrid_rerank"
    top_k: int = Field(default=6, ge=1, le=15)
    citation_mode: Literal["drop", "flag"] | None = None


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)


class ReindexRequest(BaseModel):
    recreate: bool = True


def create_app(
    settings: Settings | None = None,
    pipeline: GroundedRAGPipeline | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    rag = pipeline or GroundedRAGPipeline(settings=cfg)
    reindex_lock = threading.Lock()

    application = FastAPI(
        title="Hybrid Search RAG Pipeline",
        description="Qdrant Hybrid Search (Dense + BM25 + RRF) + Cross-Encoder Reranking + Citation Verification",
        version="0.1.0",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    async def root() -> FileResponse:
        index_html = STATIC_DIR / "index.html"
        if not index_html.exists():
            raise HTTPException(status_code=404, detail="UI assets not found")
        return FileResponse(index_html)

    @application.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> FileResponse:
        logo_png = STATIC_DIR / "logo.png"
        if not logo_png.exists():
            raise HTTPException(status_code=404, detail="Favicon not found")
        return FileResponse(logo_png)

    @application.get("/api/health")
    async def health() -> dict[str, Any]:
        ready, count = await run_in_threadpool(rag.searcher.collection_ready)
        return {
            "status": "ok" if ready else "needs_indexing",
            "collection": cfg.qdrant_collection,
            "chunks_indexed": count,
            "models": {
                "dense": cfg.dense_model,
                "sparse": cfg.sparse_model,
                "reranker": cfg.reranker_model,
                "llm": f"{cfg.llm_provider}:{cfg.gemini_model if cfg.llm_provider == 'gemini' else cfg.ollama_model}",
            },
        }

    @application.post("/api/ask", response_model=AskResponse)
    async def ask(req: AskRequest) -> AskResponse:
        ready, _ = await run_in_threadpool(rag.searcher.collection_ready)
        if not ready:
            raise HTTPException(
                status_code=503,
                detail="Vector index is empty. Run re-indexing first (`rag-cli reindex`).",
            )
        return await run_in_threadpool(
            rag.ask,
            req.question,
            mode=req.mode,
            top_k=req.top_k,
            citation_mode=req.citation_mode,
        )

    @application.post("/api/compare")
    async def compare(req: CompareRequest) -> dict[str, list[RetrievedChunk]]:
        ready, _ = await run_in_threadpool(rag.searcher.collection_ready)
        if not ready:
            raise HTTPException(
                status_code=503,
                detail="Vector index is empty. Run re-indexing first (`rag-cli reindex`).",
            )
        return await run_in_threadpool(rag.searcher.compare_modes, req.question, req.top_k)

    @application.post("/api/reindex")
    async def reindex(req: ReindexRequest | None = None) -> dict[str, Any]:
        recreate = req.recreate if req else True
        if not reindex_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Re-indexing is already in progress.")
        try:
            summary = await run_in_threadpool(
                index_corpus,
                settings=cfg,
                recreate=recreate,
                client=rag.searcher.client,
                embedder=rag.searcher.embedder,
            )
            return {
                "status": "completed",
                "docs_loaded": summary.docs_loaded,
                "chunks_indexed": summary.chunks_indexed,
                "points_in_collection": summary.points_in_collection,
                "elapsed_seconds": summary.elapsed_seconds,
            }
        finally:
            reindex_lock.release()

    @application.get("/api/eval")
    async def get_eval_results() -> dict[str, Any]:
        path = cfg.eval_results_path
        if not path.exists():
            return {"available": False, "message": "Evaluation has not been run yet."}
        data = json.loads(path.read_text(encoding="utf-8"))
        return {"available": True, **data}

    return application


app = create_app()
