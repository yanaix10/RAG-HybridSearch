"""Post-generation citation verifier: validates every claim against its cited chunk."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Literal

from rag_hybrid.models import ClaimAudit, RetrievedChunk

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "while", "where",
    "is", "are", "was", "were", "be", "been", "being", "am", "have", "has", "had", "do",
    "does", "did", "can", "could", "will", "would", "shall", "should", "may", "might",
    "must", "to", "of", "in", "on", "at", "by", "for", "with", "from", "as", "into",
    "about", "over", "under", "between", "through", "during", "before", "after", "above",
    "below", "up", "down", "out", "off", "that", "this", "these", "those", "it", "its",
    "they", "their", "them", "we", "our", "us", "you", "your", "he", "she", "his", "her",
    "who", "which", "what", "whom", "whose", "there", "here", "also", "more", "most",
    "other", "some", "such", "only", "own", "same", "so", "than", "too", "very", "just",
    "not", "no", "nor", "any", "all", "each", "both", "few", "many", "much", "per",
    "via", "using", "used", "use", "based", "according", "specifically", "including",
}

# Match citation brackets like [doc-c01] or [doc-c01, doc-c02] not followed by markdown link (...).
CITATION_GROUP_RE = re.compile(r"\[([A-Za-z0-9_.:-]+(?:\s*,\s*[A-Za-z0-9_.:-]+)*)\](?!\()")
LEADING_BULLET_RE = re.compile(r"^(\s*(?:[-*+]|\d+[.)])\s+)")
MARKDOWN_PREFIX_RE = re.compile(r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s+)")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`*\"'])")
NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9-])(\$?\d[\d,]*(?:\.\d+)?%?)")
WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class VerificationResult:
    """Outcome of running citation verification across a full generated answer."""

    verified_answer: str
    verification_status: Literal["verified", "partially_filtered", "flagged", "refused"]
    claim_audits: list[ClaimAudit]
    verified_claim_count: int
    total_claim_count: int
    dropped_claim_count: int
    cited_chunk_ids: list[str]


def _normalize_number(token: str) -> str:
    return token.replace(",", "").replace("$", "").rstrip("%").lower()


def _extract_numbers(text: str) -> set[str]:
    """Extract numeric tokens after stripping citation tags."""
    clean = CITATION_GROUP_RE.sub("", text)
    return {_normalize_number(m.group(1)) for m in NUMBER_TOKEN_RE.finditer(clean) if m.group(1)}


def _extract_content_tokens(text: str) -> list[str]:
    clean = CITATION_GROUP_RE.sub("", text).lower()
    tokens = WORD_TOKEN_RE.findall(clean)
    return [t for t in tokens if len(t) >= 3 and t not in STOPWORDS]


def _token_matches(claim_tok: str, chunk_tokens: set[str]) -> float:
    if claim_tok in chunk_tokens:
        return 1.0
    if len(claim_tok) >= 5:
        prefix = claim_tok[:5]
        if any(ct.startswith(prefix) for ct in chunk_tokens if len(ct) >= 5):
            return 0.85
    elif len(claim_tok) >= 4:
        prefix = claim_tok[:4]
        if any(ct.startswith(prefix) for ct in chunk_tokens if len(ct) >= 4):
            return 0.75
    return 0.0


def _best_evidence_in_chunk(claim_clean: str, chunk: RetrievedChunk) -> tuple[float, str, bool]:
    """Score claim against a specific chunk, checking numeric consistency and token recall."""
    claim_nums = _extract_numbers(claim_clean)
    chunk_combined = f"{chunk.title}. {chunk.section}. {chunk.text}"
    chunk_nums = _extract_numbers(chunk_combined)

    missing_nums = [n for n in claim_nums if n not in chunk_nums]
    if missing_nums:
        return 0.0, "", False

    claim_tokens = _extract_content_tokens(claim_clean)
    if not claim_tokens:
        return 1.0, chunk.text.splitlines()[0][:180] if chunk.text else "", True

    chunk_tokens = set(_extract_content_tokens(chunk_combined))
    full_score = sum(_token_matches(t, chunk_tokens) for t in claim_tokens) / len(claim_tokens)

    # Also locate the best matching sentence/line inside the chunk for transparent evidence snippets.
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", chunk.text) if len(s.strip()) >= 15]
    best_sent = sentences[0] if sentences else chunk.text[:180]
    best_sent_score = 0.0
    for sent in sentences:
        sent_tokens = set(_extract_content_tokens(f"{chunk.title} {chunk.section} {sent}"))
        s_score = sum(_token_matches(t, sent_tokens) for t in claim_tokens) / len(claim_tokens)
        if s_score > best_sent_score:
            best_sent_score = s_score
            best_sent = sent

    combined_score = max(full_score, best_sent_score)
    return round(combined_score, 3), best_sent[:240], True


def _split_line_into_claims(line: str) -> list[str]:
    """Split a non-empty line into sentence claims while protecting citation groups at sentence ends."""
    stripped = line.strip()
    if not stripped:
        return []
    # Keep bullet/list lines intact if short or split multi-sentence prose carefully.
    parts = SENTENCE_BOUNDARY_RE.split(stripped)
    merged: list[str] = []
    for part in parts:
        p = part.strip()
        if not p:
            continue
        # If a standalone trailing citation group split onto its own segment, attach to previous claim.
        if merged and CITATION_GROUP_RE.fullmatch(p):
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged


def _extract_cited_ids(claim: str) -> list[str]:
    ids: list[str] = []
    for match in CITATION_GROUP_RE.finditer(claim):
        for raw_id in match.group(1).split(","):
            cid = raw_id.strip()
            if cid and cid not in ids:
                ids.append(cid)
    return ids


def verify_citations(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    *,
    mode: Literal["drop", "flag"] = "drop",
    min_overlap: float = 0.28,
    rerank_fn: Callable[[str, list[str]], list[float]] | None = None,
) -> VerificationResult:
    """Verify every cited claim appears in the chunk it cites; drop or flag unsupported claims."""
    chunk_map: dict[str, RetrievedChunk] = {c.chunk_id: c for c in retrieved_chunks}
    lines = answer.splitlines()

    audits: list[ClaimAudit] = []
    verified_lines: list[str] = []
    cited_ids_used: list[str] = []

    for raw_line in lines:
        stripped_line = raw_line.strip()
        if not stripped_line:
            if verified_lines and verified_lines[-1] != "":
                verified_lines.append("")
            continue

        # Preserve pure markdown headers or lead-in colons provisionally; evaluate factual claims.
        if stripped_line.startswith("#"):
            verified_lines.append(raw_line)
            continue

        claims = _split_line_into_claims(raw_line)
        kept_segments: list[str] = []

        # Preserve bullet prefix if multiple sentences existed on a bullet line and first gets dropped.
        bullet_match = LEADING_BULLET_RE.match(raw_line)
        bullet_prefix = bullet_match.group(1) if bullet_match else ""

        for seg_idx, claim in enumerate(claims):
            claim_no_prefix = MARKDOWN_PREFIX_RE.sub("", claim).strip()
            cited_ids = _extract_cited_ids(claim)
            claim_prose = CITATION_GROUP_RE.sub("", claim_no_prefix).strip()

            # Short transitional lead-in ending with ':' (e.g. "Key guidelines include:" or "**Key guidelines:**")
            # doesn't assert a factual claim by itself.
            lead_in_check = claim_prose.strip("*_ ")
            if lead_in_check.endswith(":") and len(lead_in_check.split()) <= 10 and not _extract_numbers(lead_in_check):
                kept_segments.append(claim)
                continue

            if not cited_ids:
                audit = ClaimAudit(
                    claim=claim_prose or claim,
                    cited_chunk_ids=[],
                    supported=False,
                    overlap_score=0.0,
                    reason="No chunk ID cited for factual claim.",
                    action="dropped" if mode == "drop" else "flagged",
                )
                audits.append(audit)
                if mode == "flag":
                    kept_segments.append(f"{claim} [UNVERIFIED: missing citation]")
                continue

            valid_ids = [cid for cid in cited_ids if cid in chunk_map]
            invalid_ids = [cid for cid in cited_ids if cid not in chunk_map]

            if not valid_ids:
                audit = ClaimAudit(
                    claim=claim_prose or claim,
                    cited_chunk_ids=cited_ids,
                    supported=False,
                    overlap_score=0.0,
                    reason=f"Cited chunk ID(s) not in retrieved context: {', '.join(invalid_ids)}.",
                    action="dropped" if mode == "drop" else "flagged",
                )
                audits.append(audit)
                if mode == "flag":
                    kept_segments.append(f"{claim} [UNVERIFIED: unknown chunk ID]")
                continue

            best_chunk_id: str | None = None
            best_score = -1.0
            best_snippet = ""
            any_num_ok = False

            for cid in valid_ids:
                chunk = chunk_map[cid]
                overlap, snippet, num_ok = _best_evidence_in_chunk(claim_prose, chunk)
                if num_ok:
                    any_num_ok = True
                if overlap > best_score:
                    best_score = overlap
                    best_chunk_id = cid
                    best_snippet = snippet

            supported = any_num_ok and best_score >= min_overlap

            # Optional cross-encoder semantic check for valid paraphrases when numeric consistency passes.
            if not supported and any_num_ok and best_score >= max(0.14, min_overlap * 0.5) and rerank_fn is not None:
                candidate_texts = [chunk_map[cid].text for cid in valid_ids]
                ce_scores = rerank_fn(claim_prose, candidate_texts)
                if ce_scores and max(ce_scores) >= -0.5:
                    best_idx = max(range(len(ce_scores)), key=lambda i: ce_scores[i])
                    best_chunk_id = valid_ids[best_idx]
                    supported = True

            reason = "Verified against cited chunk." if supported else (
                "Numeric or factual discrepancy with cited chunk."
                if not any_num_ok
                else f"Insufficient claim overlap ({best_score:.2f} < {min_overlap:.2f}) in cited chunk."
            )
            if invalid_ids and supported:
                reason = f"Verified against {best_chunk_id}; dropped unknown ID(s): {', '.join(invalid_ids)}."

            action: Literal["kept", "dropped", "flagged"] = (
                "kept" if supported else ("dropped" if mode == "drop" else "flagged")
            )
            audits.append(
                ClaimAudit(
                    claim=claim_prose or claim,
                    cited_chunk_ids=cited_ids,
                    supported=supported,
                    matched_chunk_id=best_chunk_id if supported else None,
                    evidence_snippet=best_snippet if supported else "",
                    overlap_score=max(0.0, best_score),
                    reason=reason,
                    action=action,
                )
            )

            if supported:
                # Strip any fabricated chunk IDs if partial invalid IDs accompanied a valid one.
                cleaned_claim = claim
                if invalid_ids:
                    cleaned_claim = f"{claim_prose} [{', '.join(valid_ids)}]"
                    if seg_idx == 0 and bullet_prefix and not cleaned_claim.startswith(bullet_prefix.strip()):
                        cleaned_claim = f"{bullet_prefix}{cleaned_claim}"
                kept_segments.append(cleaned_claim)
                for cid in valid_ids:
                    if cid not in cited_ids_used:
                        cited_ids_used.append(cid)
            elif mode == "flag":
                kept_segments.append(f"{claim} [UNVERIFIED: {reason}]")

        if kept_segments:
            joined = " ".join(kept_segments)
            if bullet_prefix and not joined.startswith(bullet_prefix.strip()) and not kept_segments[0].startswith(("-", "*", "•")):
                joined = f"{bullet_prefix}{joined}"
            verified_lines.append(joined)

    # Clean trailing/dangling blank lines or orphan lead-in colons if all child claims dropped.
    final_lines: list[str] = []
    for line in verified_lines:
        if line == "" and (not final_lines or final_lines[-1] == ""):
            continue
        final_lines.append(line)
    while final_lines and final_lines[-1] == "":
        final_lines.pop()

    verified_count = sum(1 for a in audits if a.supported)
    dropped_count = sum(1 for a in audits if a.action == "dropped")
    flagged_count = sum(1 for a in audits if a.action == "flagged")
    total_count = len(audits)

    if total_count > 0 and verified_count == 0 and mode == "drop":
        return VerificationResult(
            verified_answer="",
            verification_status="refused",
            claim_audits=audits,
            verified_claim_count=0,
            total_claim_count=total_count,
            dropped_claim_count=dropped_count,
            cited_chunk_ids=[],
        )

    if flagged_count > 0:
        status: Literal["verified", "partially_filtered", "flagged", "refused"] = "flagged"
    elif dropped_count > 0:
        status = "partially_filtered"
    else:
        status = "verified"

    return VerificationResult(
        verified_answer="\n".join(final_lines).strip(),
        verification_status=status,
        claim_audits=audits,
        verified_claim_count=verified_count,
        total_claim_count=total_count,
        dropped_claim_count=dropped_count,
        cited_chunk_ids=cited_ids_used,
    )
