"""Hybrid retrieval engine: Dense, BM25, Qdrant RRF fusion, and Cross-Encoder reranking."""

from __future__ import annotations

import logging
import time
from typing import Any

from qdrant_client import QdrantClient, models

from rag_hybrid.config import Settings, get_settings
from rag_hybrid.ingest.indexer import create_qdrant_client
from rag_hybrid.models import RetrievedChunk, SearchMode
from rag_hybrid.retrieval.embedder import HybridEmbedder, get_embedder

logger = logging.getLogger(__name__)


def _point_to_chunk(
    point: Any,
    rank: int,
    *,
    dense_score: float | None = None,
    bm25_score: float | None = None,
    rrf_score: float | None = None,
    rerank_score: float | None = None,
) -> RetrievedChunk:
    payload = point.payload or {}
    return RetrievedChunk(
        chunk_id=str(payload.get("chunk_id", "")),
        doc_id=str(payload.get("doc_id", "")),
        title=str(payload.get("title", "")),
        url=str(payload.get("url", "")),
        section=str(payload.get("section", "")),
        source_path=str(payload.get("source_path", "")),
        text=str(payload.get("text", "")),
        score=float(point.score),
        dense_score=dense_score,
        bm25_score=bm25_score,
        rrf_score=rrf_score,
        rerank_score=rerank_score,
        rank=rank,
    )


class HybridSearcher:
    """Executes Dense, BM25, Hybrid RRF, and Hybrid+Rerank queries against Qdrant."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: QdrantClient | None = None,
        embedder: HybridEmbedder | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or create_qdrant_client(self.settings)
        self.embedder = embedder or get_embedder(self.settings)
        self.last_qdrant_error: str | None = None

    def collection_ready(self) -> tuple[bool, int]:
        """Return (exists_and_non_empty, point_count)."""
        try:
            if not self.client.collection_exists(self.settings.qdrant_collection):
                self.last_qdrant_error = f"Collection '{self.settings.qdrant_collection}' does not exist."
                return False, 0
            count = self.client.count(collection_name=self.settings.qdrant_collection, exact=False).count
            self.last_qdrant_error = None if count > 0 else "Collection exists but has 0 points."
            return count > 0, int(count)
        except Exception as exc:
            self.last_qdrant_error = f"{type(exc).__name__}: {str(exc)[:180]}"
            return False, 0

    def search(
        self,
        query: str,
        mode: SearchMode = "hybrid_rerank",
        top_k: int | None = None,
        prefetch_limit: int | None = None,
        rrf_limit: int | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        """Run retrieval in the specified mode and return (chunks, stage_timings_ms)."""
        k = top_k or self.settings.final_top_k
        pf_limit = max(k, prefetch_limit or self.settings.retrieval_prefetch_limit)
        fusion_limit = max(k, rrf_limit or self.settings.rrf_fusion_limit)
        timings: dict[str, float] = {}

        t_embed = time.perf_counter()
        dense_vec = self.embedder.embed_query_dense(query) if mode != "bm25" else None
        sparse_vec = self.embedder.embed_query_sparse(query) if mode != "dense" else None
        timings["embed_ms"] = round((time.perf_counter() - t_embed) * 1000, 2)

        t_qdrant = time.perf_counter()
        if mode == "dense":
            res = self.client.query_points(
                collection_name=self.settings.qdrant_collection,
                query=dense_vec,
                using="dense",
                limit=k,
                with_payload=True,
            )
            timings["qdrant_ms"] = round((time.perf_counter() - t_qdrant) * 1000, 2)
            chunks = [
                _point_to_chunk(pt, rank=idx, dense_score=float(pt.score))
                for idx, pt in enumerate(res.points, start=1)
            ]
            return chunks, timings

        if mode == "bm25":
            res = self.client.query_points(
                collection_name=self.settings.qdrant_collection,
                query=sparse_vec,
                using="bm25",
                limit=k,
                with_payload=True,
            )
            timings["qdrant_ms"] = round((time.perf_counter() - t_qdrant) * 1000, 2)
            chunks = [
                _point_to_chunk(pt, rank=idx, bm25_score=float(pt.score))
                for idx, pt in enumerate(res.points, start=1)
            ]
            return chunks, timings

        # Hybrid RRF (used directly for "hybrid_rrf" and as stage-1 for "hybrid_rerank").
        fused_limit = k if mode == "hybrid_rrf" else fusion_limit
        prefetch = [
            models.Prefetch(query=dense_vec, using="dense", limit=pf_limit),
            models.Prefetch(query=sparse_vec, using="bm25", limit=pf_limit),
        ]
        res = self.client.query_points(
            collection_name=self.settings.qdrant_collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=fused_limit,
            with_payload=True,
        )
        timings["qdrant_ms"] = round((time.perf_counter() - t_qdrant) * 1000, 2)

        candidates = [
            _point_to_chunk(pt, rank=idx, rrf_score=float(pt.score))
            for idx, pt in enumerate(res.points, start=1)
        ]

        if mode == "hybrid_rrf" or not candidates:
            return candidates[:k], timings

        # Stage 2: Cross-encoder reranking over top RRF candidates.
        t_rerank = time.perf_counter()
        rerank_inputs = [f"{c.title} — {c.section}\n{c.text}" for c in candidates]
        scores = self.embedder.rerank(query, rerank_inputs)
        timings["rerank_ms"] = round((time.perf_counter() - t_rerank) * 1000, 2)

        for chunk, r_score in zip(candidates, scores, strict=True):
            chunk.pre_rerank_rank = chunk.rank
            chunk.rerank_score = r_score
            chunk.score = r_score

        reranked = sorted(candidates, key=lambda c: c.score, reverse=True)[:k]
        for idx, chunk in enumerate(reranked, start=1):
            chunk.rank = idx

        shifts = [
            f"{c.chunk_id}(RRF #{c.pre_rerank_rank}->#{c.rank}:{c.score:.2f})"
            for c in reranked
        ]
        logger.info("Cross-encoder reranked %d -> %d chunks: %s", len(candidates), len(reranked), ", ".join(shifts))

        return reranked, timings

    def expand_neighbors(
        self,
        chunks: list[RetrievedChunk],
        seed_count: int = 2,
        max_total: int = 10,
    ) -> list[RetrievedChunk]:
        """Fetch immediate +/-1 adjacent chunks from the top-ranked docs to preserve multi-section context."""
        if not chunks or len(chunks) >= max_total:
            return chunks

        existing_ids = {c.chunk_id for c in chunks}
        expanded = list(chunks)

        for seed in chunks[:seed_count]:
            if len(expanded) >= max_total:
                break
            # Parse trailing -cNN index from chunk_id deterministically.
            parts = seed.chunk_id.rsplit("-c", 1)
            if len(parts) != 2 or not parts[1].isdigit():
                continue
            base_idx = int(parts[1])
            neighbor_indices = [i for i in (base_idx - 1, base_idx + 1) if i >= 1]
            if not neighbor_indices:
                continue

            try:
                pts, _ = self.client.scroll(
                    collection_name=self.settings.qdrant_collection,
                    scroll_filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="doc_id",
                                match=models.MatchValue(value=seed.doc_id),
                            ),
                            models.FieldCondition(
                                key="chunk_index",
                                match=models.MatchAny(any=neighbor_indices),
                            ),
                        ]
                    ),
                    limit=4,
                    with_payload=True,
                )
            except Exception:
                continue

            pts_sorted = sorted(pts, key=lambda p: int((p.payload or {}).get("chunk_index", 0)))
            for pt in pts_sorted:
                payload = pt.payload or {}
                cid = str(payload.get("chunk_id", ""))
                if not cid or cid in existing_ids:
                    continue
                existing_ids.add(cid)
                expanded.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        doc_id=str(payload.get("doc_id", "")),
                        title=str(payload.get("title", "")),
                        url=str(payload.get("url", "")),
                        section=str(payload.get("section", "")),
                        source_path=str(payload.get("source_path", "")),
                        text=str(payload.get("text", "")),
                        score=seed.score * 0.95,
                        rerank_score=seed.rerank_score,
                        rank=len(expanded) + 1,
                    )
                )
                if len(expanded) >= max_total:
                    break

        return expanded

    def is_relevant(self, query: str, chunks: list[RetrievedChunk], mode: SearchMode) -> tuple[bool, str | None]:
        """Determine whether retrieved results meet minimum grounding relevance thresholds."""
        if not chunks:
            return False, "No matching handbook passages were retrieved."

        top = chunks[0]
        if mode == "hybrid_rerank":
            score = top.rerank_score if top.rerank_score is not None else top.score
            if score < self.settings.min_rerank_score:
                return (
                    False,
                    f"Top cross-encoder relevance score ({score:.2f}) fell below threshold ({self.settings.min_rerank_score:.2f}).",
                )
            return True, None

        if mode == "dense":
            if top.score < self.settings.min_dense_score:
                return (
                    False,
                    f"Top dense cosine similarity ({top.score:.2f}) fell below threshold ({self.settings.min_dense_score:.2f}).",
                )
            return True, None

        if mode == "bm25":
            if top.score < self.settings.min_bm25_score:
                return (
                    False,
                    f"Top BM25 score ({top.score:.2f}) fell below threshold ({self.settings.min_bm25_score:.2f}).",
                )
            return True, None

        # For hybrid_rrf (rank-based scores), check dense cosine similarity of top fused chunks against query.
        q_vec = self.embedder.embed_query_dense(query)
        doc_vecs = self.embedder.embed_documents_dense([f"{c.title} — {c.section}\n{c.text}" for c in chunks[:3]])
        max_cos = max(sum(a * b for a, b in zip(q_vec, d_vec, strict=True)) for d_vec in doc_vecs)
        if max_cos < self.settings.min_dense_score:
            return (
                False,
                f"Top fused passage cosine similarity ({max_cos:.2f}) fell below threshold ({self.settings.min_dense_score:.2f}).",
            )
        return True, None

    def compare_modes(self, query: str, top_k: int = 5) -> dict[str, list[RetrievedChunk]]:
        """Run Dense-only, BM25-only, Hybrid RRF, and Hybrid+Rerank side by side."""
        return {
            "dense": self.search(query, mode="dense", top_k=top_k)[0],
            "bm25": self.search(query, mode="bm25", top_k=top_k)[0],
            "hybrid_rrf": self.search(query, mode="hybrid_rrf", top_k=top_k)[0],
            "hybrid_rerank": self.search(query, mode="hybrid_rerank", top_k=top_k)[0],
        }
