"""FastAPI endpoint tests using an isolated stubbed RAG pipeline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from rag_hybrid.api.app import create_app
from rag_hybrid.config import Settings
from rag_hybrid.models import AskResponse, ClaimAudit, RetrievedChunk, SourceReference


def _make_test_client(tmp_path: Path) -> TestClient:
    eval_file = tmp_path / "latest_eval.json"
    eval_file.write_text('{"retrieval_comparison": {"dense": {"doc_recall_at_5": 0.7}}}', encoding="utf-8")
    cfg = Settings(eval_results_path=eval_file)

    pipeline = MagicMock()
    pipeline.searcher.collection_ready.return_value = (True, 42)
    pipeline.ask.return_value = AskResponse(
        question="What is PostHog's User Limit?",
        answer="Teammates get a monthly User Limit [people-spending-money-c01].",
        raw_answer="Teammates get a monthly User Limit [people-spending-money-c01].",
        search_mode="hybrid_rerank",
        refused=False,
        verification_status="verified",
        verified_claim_count=1,
        total_claim_count=1,
        dropped_claim_count=0,
        claim_audits=[
            ClaimAudit(
                claim="Teammates get a monthly User Limit",
                cited_chunk_ids=["people-spending-money-c01"],
                supported=True,
                matched_chunk_id="people-spending-money-c01",
                overlap_score=0.8,
                action="kept",
            )
        ],
        sources=[
            SourceReference(
                chunk_id="people-spending-money-c01",
                title="Spending money",
                url="https://posthog.com/handbook/people/spending-money",
                section="User Limit",
                score=5.2,
                rerank_score=5.2,
                snippet="Teammates get a monthly User Limit...",
                text="Teammates get a monthly User Limit of $500.",
            )
        ],
        latency_ms={"total_ms": 120.0},
        llm_provider_used="stub",
    )
    sample_chunk = RetrievedChunk(
        chunk_id="people-spending-money-c01",
        doc_id="people-spending-money",
        title="Spending money",
        url="https://posthog.com/handbook/people/spending-money",
        section="User Limit",
        source_path="people/spending-money.md",
        text="Teammates get a monthly User Limit.",
        score=0.88,
    )
    pipeline.searcher.compare_modes.return_value = {
        "dense": [sample_chunk],
        "bm25": [sample_chunk],
        "hybrid_rrf": [sample_chunk],
        "hybrid_rerank": [sample_chunk],
    }

    app = create_app(settings=cfg, pipeline=pipeline)
    return TestClient(app)


def test_api_endpoints_health_ask_compare_eval(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)

    home = client.get("/")
    assert home.status_code == 200
    assert "Handbook Search" in home.text

    fav = client.get("/favicon.ico")
    assert fav.status_code == 200

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["chunks_indexed"] == 42

    ask = client.post("/api/ask", json={"question": "What is PostHog's User Limit?"})
    assert ask.status_code == 200
    body = ask.json()
    assert body["verification_status"] == "verified"
    assert body["sources"][0]["url"].startswith("https://posthog.com/handbook")

    cmp_res = client.post("/api/compare", json={"question": "User Limit"})
    assert cmp_res.status_code == 200
    assert set(cmp_res.json().keys()) == {"dense", "bm25", "hybrid_rrf", "hybrid_rerank"}

    ev = client.get("/api/eval")
    assert ev.status_code == 200
    assert ev.json()["available"] is True
