"""Lazy-loaded FastEmbed models for dense embeddings, BM25 sparse vectors, and cross-encoder reranking."""

from __future__ import annotations

import threading
from functools import lru_cache
from typing import Iterable

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import models

from rag_hybrid.config import Settings, get_settings


class HybridEmbedder:
    """Thread-safe container for dense, sparse BM25, and cross-encoder models."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._dense: TextEmbedding | None = None
        self._sparse: SparseTextEmbedding | None = None
        self._reranker: TextCrossEncoder | None = None
        self._dense_dim: int | None = None

    @property
    def dense(self) -> TextEmbedding:
        if self._dense is None:
            with self._lock:
                if self._dense is None:
                    self._dense = TextEmbedding(
                        model_name=self.settings.dense_model,
                        threads=self.settings.embedder_threads,
                    )
        return self._dense

    @property
    def sparse(self) -> SparseTextEmbedding:
        if self._sparse is None:
            with self._lock:
                if self._sparse is None:
                    self._sparse = SparseTextEmbedding(
                        model_name=self.settings.sparse_model,
                        threads=self.settings.embedder_threads,
                    )
        return self._sparse

    @property
    def reranker(self) -> TextCrossEncoder:
        if self._reranker is None:
            with self._lock:
                if self._reranker is None:
                    self._reranker = TextCrossEncoder(
                        model_name=self.settings.reranker_model,
                        threads=self.settings.embedder_threads,
                    )
        return self._reranker

    @property
    def dense_dimension(self) -> int:
        if self._dense_dim is None:
            probe = next(iter(self.dense.embed(["dimension probe"])))
            self._dense_dim = len(probe)
        return self._dense_dim

    def embed_documents_dense(self, texts: Iterable[str], batch_size: int = 64) -> list[list[float]]:
        """Encode document passages into dense normalized vectors."""
        return [vec.tolist() for vec in self.dense.embed(list(texts), batch_size=batch_size)]

    def embed_query_dense(self, query: str) -> list[float]:
        """Encode a search query into a dense vector."""
        vec = next(iter(self.dense.query_embed(query)))
        return vec.tolist()

    def embed_documents_sparse(self, texts: Iterable[str], batch_size: int = 64) -> list[models.SparseVector]:
        """Encode document passages into Qdrant BM25 sparse vectors."""
        out: list[models.SparseVector] = []
        for sparse_emb in self.sparse.embed(list(texts), batch_size=batch_size):
            out.append(
                models.SparseVector(
                    indices=sparse_emb.indices.tolist(),
                    values=sparse_emb.values.tolist(),
                )
            )
        return out

    def embed_query_sparse(self, query: str) -> models.SparseVector:
        """Encode a search query into a Qdrant BM25 sparse vector."""
        sparse_emb = next(iter(self.sparse.query_embed(query)))
        return models.SparseVector(
            indices=sparse_emb.indices.tolist(),
            values=sparse_emb.values.tolist(),
        )

    def rerank(self, query: str, documents: list[str], batch_size: int = 32) -> list[float]:
        """Score (query, document) pairs using the cross-encoder reranker."""
        if not documents:
            return []
        scores = list(self.reranker.rerank(query, documents, batch_size=batch_size))
        return [float(s) for s in scores]


@lru_cache(maxsize=1)
def _cached_embedder(
    dense_model: str,
    sparse_model: str,
    reranker_model: str,
    embedder_threads: int | None,
) -> HybridEmbedder:
    settings = get_settings()
    return HybridEmbedder(settings)


def get_embedder(settings: Settings | None = None) -> HybridEmbedder:
    """Return a cached HybridEmbedder aligned with active settings."""
    cfg = settings or get_settings()
    return _cached_embedder(cfg.dense_model, cfg.sparse_model, cfg.reranker_model, cfg.embedder_threads)
