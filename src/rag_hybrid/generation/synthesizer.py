"""Grounded answer synthesis pipeline with strict refusal and citation verification."""

from __future__ import annotations

import time
from typing import Literal

from rag_hybrid.config import Settings, get_settings
from rag_hybrid.generation.llm import LLMClient
from rag_hybrid.generation.verifier import verify_citations
from rag_hybrid.ingest.loader import build_section_url
from rag_hybrid.models import AskResponse, RetrievedChunk, SearchMode, SourceReference
from rag_hybrid.retrieval.cache import SemanticResponseCache
from rag_hybrid.retrieval.searcher import HybridSearcher

REFUSAL_SENTINEL = "REFUSE_INSUFFICIENT_EVIDENCE"

SYSTEM_PROMPT = f"""You are a precise documentation assistant for the PostHog Company Handbook.

STRICT GROUNDING RULES:
1. Answer ONLY using facts explicitly stated in the provided <context> chunks. Never rely on outside or prior knowledge.
2. Cite the exact chunk_id in square brackets immediately after every factual sentence or bullet point, e.g. [company-culture-c02] or [chunk-a, chunk-b].
3. Use ONLY chunk_ids present in <context>. Never invent, merge, or alter chunk_ids.
4. Do NOT speculate or extrapolate beyond what the retrieved chunks say.
5. If the retrieved chunks do NOT contain information to answer the question at all, reply starting with "{REFUSAL_SENTINEL}" followed by one polite sentence explaining what could not be found. If only part of a multi-part question is supported, answer ONLY the supported part with citations and briefly note which part is not covered—do NOT output "{REFUSAL_SENTINEL}" when any part is answered."""


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for chunk in chunks:
        blocks.append(
            "\n".join(
                [
                    f'<chunk id="{chunk.chunk_id}">',
                    f"Title: {chunk.title}",
                    f"Section: {chunk.section}",
                    f"URL: {chunk.url}",
                    f"Content:\n{chunk.text}",
                    "</chunk>",
                ]
            )
        )
    return "\n\n".join(blocks)


def _polite_refusal_message(reason: str | None = None) -> str:
    base = (
        "I cannot answer this from the PostHog handbook because no sufficiently relevant "
        "handbook passages were found to support an answer."
    )
    if reason:
        return f"{base} ({reason})"
    return base


def _to_sources(chunks: list[RetrievedChunk], cited_ids: list[str]) -> list[SourceReference]:
    """Order cited chunks first, followed by remaining retrieved context chunks."""
    cited_set = set(cited_ids)
    ordered = [c for c in chunks if c.chunk_id in cited_set] + [
        c for c in chunks if c.chunk_id not in cited_set
    ]
    sources: list[SourceReference] = []
    for c in ordered:
        first_line = next((ln.strip() for ln in c.text.splitlines() if ln.strip()), "")
        snippet = first_line[:220] + ("..." if len(first_line) > 220 else "")
        sources.append(
            SourceReference(
                chunk_id=c.chunk_id,
                title=c.title,
                url=c.url,
                section_url=build_section_url(c.url, c.section, title=c.title),
                section=c.section,
                score=round(c.score, 4),
                rerank_score=round(c.rerank_score, 4) if c.rerank_score is not None else None,
                pre_rerank_rank=c.pre_rerank_rank,
                snippet=snippet,
                text=c.text,
            )
        )
    return sources


class GroundedRAGPipeline:
    """End-to-end Hybrid Retrieval -> Grounded Generation -> Citation Verification pipeline."""

    def __init__(
        self,
        settings: Settings | None = None,
        searcher: HybridSearcher | None = None,
        llm: LLMClient | None = None,
        cache: SemanticResponseCache | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.searcher = searcher or HybridSearcher(self.settings)
        self.llm = llm or LLMClient(self.settings)
        self.cache = cache or SemanticResponseCache(
            enabled=self.settings.semantic_cache_enabled,
            threshold=self.settings.semantic_cache_threshold,
            max_entries=self.settings.semantic_cache_max_entries,
            ttl_seconds=self.settings.semantic_cache_ttl_seconds,
        )

    def ask(
        self,
        question: str,
        *,
        mode: SearchMode = "hybrid_rerank",
        top_k: int | None = None,
        citation_mode: Literal["drop", "flag"] | None = None,
        use_cache: bool = True,
    ) -> AskResponse:
        """Answer a user question with grounded citations or polite refusal."""
        t_total = time.perf_counter()
        query = question.strip()
        verify_mode = citation_mode or self.settings.citation_mode

        query_vec: list[float] | None = None
        if use_cache and self.cache.enabled:
            cached, hit_type, hit_sim, query_vec = self.cache.lookup(
                query,
                mode=mode,
                top_k=top_k,
                citation_mode=verify_mode,
                embed_fn=self.searcher.embedder.embed_query_dense,
            )
            if cached is not None:
                cache_ms = round((time.perf_counter() - t_total) * 1000, 2)
                cached.question = query
                cached.cache_hit = hit_type
                cached.cache_similarity = hit_sim
                cached.latency_ms = {"cache_ms": cache_ms, "total_ms": cache_ms}
                return cached

        t_ret = time.perf_counter()
        chunks, retrieval_timings = self.searcher.search(query, mode=mode, top_k=top_k)
        relevant, refusal_reason = self.searcher.is_relevant(query, chunks, mode=mode)
        if relevant and mode == "hybrid_rerank":
            chunks = self.searcher.expand_neighbors(chunks, seed_count=3, max_total=10)
        retrieve_ms = round((time.perf_counter() - t_ret) * 1000, 2)

        if not relevant:
            total_ms = round((time.perf_counter() - t_total) * 1000, 2)
            msg = _polite_refusal_message(refusal_reason)
            return AskResponse(
                question=query,
                answer=msg,
                raw_answer="",
                search_mode=mode,
                refused=True,
                refusal_reason=refusal_reason,
                verification_status="refused",
                verified_claim_count=0,
                total_claim_count=0,
                dropped_claim_count=0,
                claim_audits=[],
                sources=_to_sources(chunks[:3], []),
                latency_ms={**retrieval_timings, "retrieve_ms": retrieve_ms, "total_ms": total_ms},
                llm_provider_used="retrieval_gate",
            )

        user_prompt = (
            f"<context>\n{_format_context(chunks)}\n</context>\n\n"
            f"Question: {query}\n\n"
            "Provide a concise, accurate answer grounded strictly in the chunks above with inline [chunk_id] citations."
        )

        t_gen = time.perf_counter()
        llm_out = self.llm.generate(SYSTEM_PROMPT, user_prompt)
        generate_ms = round((time.perf_counter() - t_gen) * 1000, 2)

        raw_answer = llm_out.text.strip()
        if raw_answer.startswith(REFUSAL_SENTINEL):
            explanation = raw_answer.replace(REFUSAL_SENTINEL, "").strip(" :-.\n")
            final_msg = explanation or _polite_refusal_message("The retrieved handbook passages do not cover this question.")
            total_ms = round((time.perf_counter() - t_total) * 1000, 2)
            return AskResponse(
                question=query,
                answer=final_msg,
                raw_answer=raw_answer,
                search_mode=mode,
                refused=True,
                refusal_reason="LLM abstained due to insufficient evidence in retrieved chunks.",
                verification_status="refused",
                verified_claim_count=0,
                total_claim_count=0,
                dropped_claim_count=0,
                claim_audits=[],
                sources=_to_sources(chunks, []),
                latency_ms={
                    **retrieval_timings,
                    "retrieve_ms": retrieve_ms,
                    "generate_ms": generate_ms,
                    "total_ms": total_ms,
                },
                llm_provider_used=llm_out.provider,
            )

        cleaned_raw = raw_answer.replace(REFUSAL_SENTINEL, "").strip()
        t_ver = time.perf_counter()
        ver = verify_citations(
            cleaned_raw,
            chunks,
            mode=verify_mode,
            min_overlap=self.settings.min_citation_overlap,
            rerank_fn=self.searcher.embedder.rerank,
        )
        verify_ms = round((time.perf_counter() - t_ver) * 1000, 2)
        total_ms = round((time.perf_counter() - t_total) * 1000, 2)

        if ver.verification_status == "refused":
            refusal_msg = (
                "I found potentially related handbook pages, but could not verify specific "
                "claims directly against the retrieved passages."
            )
            return AskResponse(
                question=query,
                answer=refusal_msg,
                raw_answer=raw_answer,
                search_mode=mode,
                refused=True,
                refusal_reason="All generated claims failed post-generation citation verification.",
                verification_status="refused",
                verified_claim_count=0,
                total_claim_count=ver.total_claim_count,
                dropped_claim_count=ver.dropped_claim_count,
                claim_audits=ver.claim_audits,
                sources=_to_sources(chunks, []),
                latency_ms={
                    **retrieval_timings,
                    "retrieve_ms": retrieve_ms,
                    "generate_ms": generate_ms,
                    "verify_ms": verify_ms,
                    "total_ms": total_ms,
                },
                llm_provider_used=llm_out.provider,
            )

        response = AskResponse(
            question=query,
            answer=ver.verified_answer,
            raw_answer=raw_answer,
            search_mode=mode,
            refused=False,
            refusal_reason=None,
            verification_status=ver.verification_status,
            verified_claim_count=ver.verified_claim_count,
            total_claim_count=ver.total_claim_count,
            dropped_claim_count=ver.dropped_claim_count,
            claim_audits=ver.claim_audits,
            sources=_to_sources(chunks, ver.cited_chunk_ids),
            latency_ms={
                **retrieval_timings,
                "retrieve_ms": retrieve_ms,
                "generate_ms": generate_ms,
                "verify_ms": verify_ms,
                "total_ms": total_ms,
            },
            llm_provider_used=llm_out.provider,
        )
        if use_cache and self.cache.enabled:
            if query_vec is None:
                query_vec = self.searcher.embedder.embed_query_dense(query)
            self.cache.store(
                query,
                response,
                mode=mode,
                top_k=top_k,
                citation_mode=verify_mode,
                query_vec=query_vec,
            )
        return response
