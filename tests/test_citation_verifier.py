"""Unit tests for the post-generation citation verifier."""

from __future__ import annotations

from rag_hybrid.generation.verifier import verify_citations
from rag_hybrid.models import RetrievedChunk


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="company-culture-c01",
            doc_id="company-culture",
            title="Culture",
            url="https://posthog.com/handbook/company/culture",
            section="We're 100% remote",
            source_path="company/culture.md",
            text=(
                "Our team is 100% remote and distributed across more than 20 countries. "
                "Your monthly User Limit covers coworking space or coffee shop expenses."
            ),
            score=0.9,
        ),
        RetrievedChunk(
            chunk_id="people-spending-money-c02",
            doc_id="people-spending-money",
            title="Spending money",
            url="https://posthog.com/handbook/people/spending-money",
            section="User Limit",
            source_path="people/spending-money.md",
            text="Every teammate gets a monthly User Limit of $500 per month for workspace and equipment.",
            score=0.85,
        ),
    ]


def test_verifier_keeps_valid_grounded_claims() -> None:
    chunks = _sample_chunks()
    answer = (
        "PostHog is 100% remote across more than 20 countries [company-culture-c01]. "
        "Teammates receive a monthly User Limit of $500 for workspace and equipment [people-spending-money-c02]."
    )
    res = verify_citations(answer, chunks, mode="drop")
    assert res.verification_status == "verified"
    assert res.verified_claim_count == 2
    assert res.dropped_claim_count == 0
    assert "company-culture-c01" in res.cited_chunk_ids
    assert "people-spending-money-c02" in res.cited_chunk_ids


def test_verifier_drops_numeric_hallucinations_and_wrong_chunk_citations() -> None:
    chunks = _sample_chunks()
    answer = (
        "PostHog is 100% remote across more than 20 countries [company-culture-c01]. "
        "Teammates receive a monthly User Limit of $9000 for workspace expenses [people-spending-money-c02]. "
        "The team is distributed across 20 countries [people-spending-money-c02]."
    )
    res = verify_citations(answer, chunks, mode="drop")
    assert res.verification_status == "partially_filtered"
    assert res.verified_claim_count == 1
    assert res.dropped_claim_count == 2
    assert "$9000" not in res.verified_answer
    assert "20 countries [company-culture-c01]" in res.verified_answer


def test_verifier_flags_unsupported_or_unknown_ids_in_flag_mode() -> None:
    chunks = _sample_chunks()
    answer = "PostHog gives free cars to employees [nonexistent-chunk-c99]."
    res = verify_citations(answer, chunks, mode="flag")
    assert res.verification_status == "flagged"
    assert res.verified_claim_count == 0
    assert "[UNVERIFIED:" in res.verified_answer


def test_verifier_refuses_when_all_claims_dropped() -> None:
    chunks = _sample_chunks()
    answer = "PostHog offers unlimited rocket fuel stipends without any source."
    res = verify_citations(answer, chunks, mode="drop")
    assert res.verification_status == "refused"
    assert res.verified_answer == ""
    assert res.dropped_claim_count == 1


def test_verifier_preserves_bold_lead_in_headers() -> None:
    chunks = _sample_chunks()
    answer = (
        "**Key guidelines include:**\n"
        "- PostHog is 100% remote across more than 20 countries [company-culture-c01]."
    )
    res = verify_citations(answer, chunks, mode="drop")
    assert res.verification_status == "verified"
    assert res.verified_claim_count == 1
    assert res.dropped_claim_count == 0
    assert "**Key guidelines include:**" in res.verified_answer
