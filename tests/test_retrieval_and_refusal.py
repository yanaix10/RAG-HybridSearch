"""Integration tests for hybrid indexing, search modes, and polite refusal behavior."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from qdrant_client import QdrantClient, models

from rag_hybrid.config import Settings
from rag_hybrid.generation.llm import LLMClient, LLMOutput
from rag_hybrid.generation.synthesizer import GroundedRAGPipeline, REFUSAL_SENTINEL
from rag_hybrid.ingest.indexer import index_corpus, ingest_uploaded_bytes
from rag_hybrid.retrieval.cache import SemanticResponseCache
from rag_hybrid.retrieval.searcher import HybridSearcher


class StubEmbedder:
    """Lightweight deterministic embedder for fast unit/integration tests without ONNX downloads."""

    dense_dimension = 4

    def _encode_dense(self, text: str) -> list[float]:
        t = text.lower()
        v = [
            float(sum(k in t for k in ("remote", "country", "countries", "culture"))),
            float(sum(k in t for k in ("money", "limit", "equipment", "500", "spend"))),
            float(sum(k in t for k in ("vacation", "holiday", "pto", "time off"))),
            0.1,
        ]
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def _encode_sparse(self, text: str) -> models.SparseVector:
        words = sorted({w.strip(".,?!:;()[]\"'").lower() for w in text.split() if len(w) >= 3})
        indices = [abs(hash(w)) % 10000 for w in words]
        # Deduplicate potential hash collisions cleanly.
        dedup: dict[int, float] = {}
        for idx in indices:
            dedup[idx] = dedup.get(idx, 0.0) + 1.0
        sorted_items = sorted(dedup.items())
        return models.SparseVector(
            indices=[k for k, _ in sorted_items],
            values=[v for _, v in sorted_items],
        )

    def embed_documents_dense(self, texts, batch_size: int = 64):
        return [self._encode_dense(t) for t in texts]

    def embed_query_dense(self, query: str):
        return self._encode_dense(query)

    def embed_documents_sparse(self, texts, batch_size: int = 64):
        return [self._encode_sparse(t) for t in texts]

    def embed_query_sparse(self, query: str):
        return self._encode_sparse(query)

    def rerank(self, query: str, documents: list[str], batch_size: int = 32) -> list[float]:
        q_terms = {w.lower() for w in query.split() if len(w) >= 3}
        scores: list[float] = []
        for doc in documents:
            d_terms = {w.lower().strip(".,?!") for w in doc.split()}
            overlap = len(q_terms & d_terms)
            scores.append(2.0 * overlap - 4.0)
        return scores


def _build_fixture_docs(tmp_path: Path) -> Path:
    docs_dir = tmp_path / "handbook"
    (docs_dir / "company").mkdir(parents=True)
    (docs_dir / "people").mkdir(parents=True)
    (docs_dir / "company" / "culture.md").write_text(
        "---\ntitle: Culture\n---\n\n## Remote work\n\nPostHog is 100% remote across more than 20 countries worldwide.\n",
        encoding="utf-8",
    )
    (docs_dir / "people" / "spending-money.md").write_text(
        "---\ntitle: Spending money\n---\n\n## User Limit\n\nTeammates receive a $500 monthly User Limit for coworking and equipment.\n",
        encoding="utf-8",
    )
    return docs_dir


def test_hybrid_indexing_retrieval_and_polite_refusal(tmp_path: Path) -> None:
    docs_dir = _build_fixture_docs(tmp_path)
    cfg = Settings(
        qdrant_url=":memory:",
        qdrant_collection="test_hybrid",
        docs_dir=docs_dir,
        min_chunk_words=4,
        min_rerank_score=-2.5,
        semantic_cache_enabled=False,
    )
    client = QdrantClient(":memory:")
    embedder = StubEmbedder()

    summary = index_corpus(settings=cfg, docs_dir=docs_dir, recreate=True, client=client, embedder=embedder)
    assert summary.docs_loaded == 2
    assert summary.chunks_indexed == 2

    searcher = HybridSearcher(settings=cfg, client=client, embedder=embedder)
    for mode in ("dense", "bm25", "hybrid_rrf", "hybrid_rerank"):
        chunks, _ = searcher.search("monthly User Limit equipment 500", mode=mode, top_k=2)
        assert len(chunks) >= 1
        assert chunks[0].doc_id == "people-spending-money"

    llm = MagicMock()
    llm.generate.return_value = LLMOutput(
        text="Teammates get a $500 monthly User Limit for equipment [people-spending-money-c01].",
        provider="stub-llm",
    )
    pipeline = GroundedRAGPipeline(settings=cfg, searcher=searcher, llm=llm)

    ok_res = pipeline.ask("What is the monthly User Limit for equipment?")
    assert not ok_res.refused
    assert ok_res.verification_status == "verified"
    assert ok_res.sources[0].url == "https://posthog.com/handbook/people/spending-money"
    assert ok_res.sources[0].section_url == "https://posthog.com/handbook/people/spending-money#user-limit"
    assert ok_res.sources[0].pre_rerank_rank == 1

    # Out-of-scope query should be caught by retrieval gate without calling LLM.
    llm.generate.reset_mock()
    refusal_res = pipeline.ask("Explain quantum chromodynamics quark confinement")
    assert refusal_res.refused is True
    assert refusal_res.verification_status == "refused"
    llm.generate.assert_not_called()

    # In-domain gate pass where LLM itself signals insufficient evidence.
    llm.generate.return_value = LLMOutput(
        text=f"{REFUSAL_SENTINEL} The handbook excerpt does not specify exact flight class rules.",
        provider="stub-llm",
    )
    llm_refusal = pipeline.ask("What is the exact User Limit business flight class rule?")
    assert llm_refusal.refused is True
    assert llm_refusal.verification_status == "refused"

    # Partial answer followed by trailing REFUSAL_SENTINEL should preserve verified facts.
    llm.generate.return_value = LLMOutput(
        text=(
            "Teammates receive a $500 monthly User Limit for equipment [people-spending-money-c01]. "
            f"{REFUSAL_SENTINEL} Exact flight class rules are not stated."
        ),
        provider="stub-llm",
    )
    partial_res = pipeline.ask("What is the User Limit and flight class rule?")
    assert partial_res.refused is False
    assert "$500 monthly User Limit" in partial_res.answer
    assert REFUSAL_SENTINEL not in partial_res.answer


def test_neighbor_expansion_pulls_adjacent_chunks(tmp_path: Path) -> None:
    docs_dir = tmp_path / "handbook"
    (docs_dir / "company").mkdir(parents=True)
    (docs_dir / "company" / "story.md").write_text(
        (
            "---\ntitle: Story\n---\n\n"
            "## Books\n\nWe read No Rules Rules and Principles to shape our culture.\n\n"
            "## Companies\n\nAtlassian, AWS, and GitLab inspired our multi-product strategy.\n"
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        qdrant_url=":memory:",
        qdrant_collection="test_neighbors",
        docs_dir=docs_dir,
        min_chunk_words=4,
    )
    client = QdrantClient(":memory:")
    embedder = StubEmbedder()
    index_corpus(settings=cfg, docs_dir=docs_dir, recreate=True, client=client, embedder=embedder)

    searcher = HybridSearcher(settings=cfg, client=client, embedder=embedder)
    top1, _ = searcher.search("Atlassian AWS GitLab", mode="hybrid_rerank", top_k=1)
    assert len(top1) == 1
    expanded = searcher.expand_neighbors(top1, seed_count=1, max_total=3)
    ids = {c.chunk_id for c in expanded}
    assert len(ids) == 2
    assert "company-story-c01" in ids and "company-story-c02" in ids


def test_incremental_html_ingest_semantic_cache_and_openai_gateway(tmp_path: Path, monkeypatch) -> None:
    docs_dir = _build_fixture_docs(tmp_path)
    cfg = Settings(
        qdrant_url=":memory:",
        qdrant_collection="test_cache_ingest",
        docs_dir=docs_dir,
        min_chunk_words=4,
        min_rerank_score=-2.5,
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.98,
    )
    client = QdrantClient(":memory:")
    embedder = StubEmbedder()
    index_corpus(settings=cfg, docs_dir=docs_dir, recreate=True, client=client, embedder=embedder)

    html_payload = b"<html><head><title>Holidays Guide</title></head><body><h2>Annual PTO</h2><p>Teammates take generous paid holiday vacation and time off each year.</p></body></html>"
    doc, summary = ingest_uploaded_bytes(
        "holidays-guide.html",
        html_payload,
        settings=cfg,
        client=client,
        embedder=embedder,
    )
    assert doc.title == "Holidays Guide"
    assert summary.chunks_indexed >= 1
    assert summary.points_in_collection >= 3

    searcher = HybridSearcher(settings=cfg, client=client, embedder=embedder)
    llm = MagicMock()
    llm.generate.return_value = LLMOutput(
        text="Teammates receive generous paid holiday vacation and time off [holidays-guide-c01].",
        provider="stub-llm",
    )
    cache = SemanticResponseCache(enabled=True, threshold=0.98, max_entries=16, ttl_seconds=60)
    pipeline = GroundedRAGPipeline(settings=cfg, searcher=searcher, llm=llm, cache=cache)

    first = pipeline.ask("What is the paid holiday vacation time off policy?")
    assert first.cache_hit == "none"
    assert llm.generate.call_count == 1

    exact = pipeline.ask("  what is the paid   holiday vacation time off policy? ")
    assert exact.cache_hit == "exact"
    assert llm.generate.call_count == 1

    semantic = pipeline.ask("Tell me about holiday vacation and PTO time off")
    assert semantic.cache_hit == "semantic"
    assert llm.generate.call_count == 1

    assert cache.invalidate() == 1
    assert cache.stats()["entries"] == 0

    # Test OpenAI-compatible / LLM Gateway client routing without network access.
    import httpx

    seen_urls: list[str] = []

    class FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": {"content": "Gateway ok [chunk-1]."}}]}

    class FakeHttpClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def post(self, url, headers=None, json=None):
            seen_urls.append(url)
            return FakeResp()

    monkeypatch.setattr(httpx, "Client", FakeHttpClient)
    gw_cfg = Settings(
        llm_provider="openai_compatible",
        openai_base_url="https://llmgateway.example.com/v1",
        openai_api_key="gw-test-key",
        openai_model="gpt-4o-mini",
    )
    gw_out = LLMClient(gw_cfg).generate("sys", "user")
    assert gw_out.provider == "openai_compatible:gpt-4o-mini"
    assert gw_out.text == "Gateway ok [chunk-1]."
    assert seen_urls == ["https://llmgateway.example.com/v1/chat/completions"]

    from rag_hybrid.ingest.indexer import create_qdrant_client

    https_q = create_qdrant_client(Settings(qdrant_url="https://rag-hybrid-qdrant.onrender.com", qdrant_api_key="k"))
    assert https_q._client.rest_uri == "https://rag-hybrid-qdrant.onrender.com:443"
    explicit_q = create_qdrant_client(Settings(qdrant_url="https://cluster.cloud.qdrant.io:6333", qdrant_api_key="k"))
    assert explicit_q._client.rest_uri == "https://cluster.cloud.qdrant.io:6333"
