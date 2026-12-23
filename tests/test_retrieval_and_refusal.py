"""Integration tests for hybrid indexing, search modes, and polite refusal behavior."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from qdrant_client import QdrantClient, models

from rag_hybrid.config import Settings
from rag_hybrid.generation.llm import LLMOutput
from rag_hybrid.generation.synthesizer import GroundedRAGPipeline, REFUSAL_SENTINEL
from rag_hybrid.ingest.indexer import index_corpus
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
