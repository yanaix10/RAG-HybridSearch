"""Application settings loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for ingestion, retrieval, generation, and API."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    llm_provider: Literal["gemini", "ollama", "openai_compatible"] = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:latest"
    openai_base_url: str = "http://localhost:8000/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    llm_max_output_tokens: int = 1024

    # Qdrant configuration
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_local_path: Path = Path("data/qdrant_local")
    qdrant_collection: str = "handbook_hybrid"

    # FastEmbed models (dense, sparse BM25, cross-encoder reranker)
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    embedder_threads: int | None = None

    # Chunking & contextual retrieval
    chunk_max_words: int = 320
    chunk_overlap_words: int = 60
    min_chunk_words: int = 12
    contextual_retrieval: bool = True

    # Retrieval & refusal gating
    retrieval_prefetch_limit: int = 30
    rrf_fusion_limit: int = 20
    final_top_k: int = 6
    min_rerank_score: float = Field(default=0.0)
    min_dense_score: float = Field(default=0.72)
    min_bm25_score: float = Field(default=1.5)

    # Citation verification
    citation_mode: Literal["drop", "flag"] = "drop"
    min_citation_overlap: float = 0.28

    # Exact + semantic query response cache
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = 0.97
    semantic_cache_max_entries: int = 128
    semantic_cache_ttl_seconds: int = 3600

    # Corpus source
    docs_dir: Path = Path("data/handbook")
    base_docs_url: str = "https://posthog.com/handbook"
    eval_results_path: Path = Path("eval/results/latest_eval.json")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
