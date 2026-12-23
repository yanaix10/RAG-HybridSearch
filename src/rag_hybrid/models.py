"""Domain models shared across ingestion, retrieval, verification, and API."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


SearchMode = Literal["hybrid_rerank", "hybrid_rrf", "dense", "bm25"]


class HandbookDocument(BaseModel):
    """A cleaned source document loaded from disk."""

    doc_id: str
    title: str
    url: str
    source_path: str
    content: str
    summary_prefix: str = ""


class DocumentChunk(BaseModel):
    """A heading-aware chunk with metadata and contextual retrieval text."""

    chunk_id: str
    doc_id: str
    title: str
    url: str
    section: str
    source_path: str
    chunk_index: int
    word_count: int
    text: str
    contextual_text: str


class RetrievedChunk(BaseModel):
    """A retrieved chunk with stage scores."""

    chunk_id: str
    doc_id: str
    title: str
    url: str
    section: str
    source_path: str
    text: str
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    rank: int = 1
    pre_rerank_rank: int | None = None


class ClaimAudit(BaseModel):
    """Verification outcome for a single answer sentence/claim."""

    claim: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    supported: bool
    matched_chunk_id: str | None = None
    evidence_snippet: str = ""
    overlap_score: float = 0.0
    reason: str = ""
    action: Literal["kept", "dropped", "flagged"] = "kept"


class SourceReference(BaseModel):
    """A source chunk surfaced to the user with clickable URL."""

    chunk_id: str
    title: str
    url: str
    section_url: str = ""
    section: str
    score: float
    rerank_score: float | None = None
    pre_rerank_rank: int | None = None
    snippet: str
    text: str


class AskResponse(BaseModel):
    """End-to-end grounded RAG response payload."""

    question: str
    answer: str
    raw_answer: str
    search_mode: SearchMode
    refused: bool
    refusal_reason: str | None = None
    verification_status: Literal["verified", "partially_filtered", "flagged", "refused"]
    verified_claim_count: int
    total_claim_count: int
    dropped_claim_count: int
    claim_audits: list[ClaimAudit] = Field(default_factory=list)
    sources: list[SourceReference] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    llm_provider_used: str = ""
    cache_hit: Literal["none", "exact", "semantic"] = "none"
    cache_similarity: float | None = None
