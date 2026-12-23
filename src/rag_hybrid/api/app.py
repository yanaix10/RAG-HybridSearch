"""FastAPI backend serving the grounded Hybrid RAG pipeline, search comparison, and eval metrics."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_hybrid.config import Settings, get_settings
from rag_hybrid.generation.synthesizer import GroundedRAGPipeline
from rag_hybrid.ingest.indexer import index_corpus, ingest_uploaded_bytes
from rag_hybrid.ingest.loader import SUPPORTED_EXTENSIONS
from rag_hybrid.models import AskResponse, RetrievedChunk, SearchMode

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    mode: SearchMode = "hybrid_rerank"
    top_k: int = Field(default=6, ge=1, le=15)
    citation_mode: Literal["drop", "flag"] | None = None
    use_cache: bool = True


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
        payload: dict[str, Any] = {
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
        if not ready:
            parsed_q = urlparse(cfg.qdrant_url.strip())
            payload["qdrant_target"] = parsed_q.netloc or cfg.qdrant_url.strip()
            err = getattr(rag.searcher, "last_qdrant_error", None)
            if isinstance(err, str) and err:
                payload["qdrant_error"] = err
        return payload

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
            use_cache=req.use_cache,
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

    @application.post("/api/ingest")
    async def ingest_document(
        file: UploadFile = File(...),
        title: str | None = Form(None),
        url: str | None = Form(None),
    ) -> dict[str, Any]:
        filename = Path(file.filename or "document.txt").name
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(SUPPORTED_EXTENSIONS)}",
            )

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 15 MB limit.")

        if not reindex_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Indexing is already in progress.")
        try:
            doc, summary = await run_in_threadpool(
                ingest_uploaded_bytes,
                filename,
                raw_bytes,
                settings=cfg,
                title=title,
                url=url,
                client=rag.searcher.client,
                embedder=rag.searcher.embedder,
            )
            if hasattr(rag, "cache"):
                rag.cache.invalidate()
            return {
                "status": "ingested",
                "doc_id": doc.doc_id,
                "title": doc.title,
                "url": doc.url,
                "chunks_indexed": summary.chunks_indexed,
                "points_in_collection": summary.points_in_collection,
                "elapsed_seconds": summary.elapsed_seconds,
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            reindex_lock.release()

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
            if hasattr(rag, "cache"):
                rag.cache.invalidate()
            return {
                "status": "completed",
                "docs_loaded": summary.docs_loaded,
                "chunks_indexed": summary.chunks_indexed,
                "points_in_collection": summary.points_in_collection,
                "elapsed_seconds": summary.elapsed_seconds,
            }
        finally:
            reindex_lock.release()

    @application.get("/api/cache/stats")
    async def cache_stats() -> dict[str, Any]:
        return rag.cache.stats()

    @application.post("/api/cache/clear")
    async def cache_clear() -> dict[str, Any]:
        cleared = rag.cache.invalidate()
        return {"status": "cleared", "entries_removed": cleared}

    @application.get("/api/eval")
    async def get_eval_results() -> dict[str, Any]:
        path = cfg.eval_results_path
        if not path.exists():
            return {"available": False, "message": "Evaluation has not been run yet."}
        data = json.loads(path.read_text(encoding="utf-8"))
        return {"available": True, **data}

    return application


app = create_app()
