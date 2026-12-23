#!/usr/bin/env python3
"""Run 50-question Retrieval (Dense vs BM25 vs Hybrid RRF vs Hybrid+Rerank), Ragas, and Refusal evaluation."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from ragas.embeddings import BaseRagasEmbedding
from ragas.llms import InstructorBaseRagasLLM, llm_factory
from ragas.metrics.collections import AnswerRelevancy, Faithfulness

from rag_hybrid.config import get_settings
from rag_hybrid.generation.synthesizer import GroundedRAGPipeline
from rag_hybrid.models import SearchMode
from rag_hybrid.retrieval.embedder import HybridEmbedder, get_embedder
from rag_hybrid.retrieval.searcher import HybridSearcher

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = ROOT / "eval" / "questions_50.json"
REFUSALS_PATH = ROOT / "eval" / "refusal_probes.json"
RESULTS_DIR = ROOT / "eval" / "results"
RETRY_DELAY_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


class FastEmbedRagasEmbedding(BaseRagasEmbedding):
    """Adapts local FastEmbed dense vectors to Ragas 0.4 BaseRagasEmbedding."""

    def __init__(self, embedder: HybridEmbedder) -> None:
        super().__init__()
        self.embedder = embedder

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self.embedder.embed_query_dense(text)

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text)


def _dcg_at_k(relevances: list[int], k: int) -> float:
    return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(relevances[:k]) if rel > 0)


def evaluate_retrieval(
    searcher: HybridSearcher,
    questions: list[dict[str, Any]],
    modes: tuple[SearchMode, ...] = ("dense", "bm25", "hybrid_rrf", "hybrid_rerank"),
    top_k: int = 5,
) -> dict[str, dict[str, float]]:
    """Compute Recall@1/@3/@5, MRR@5, NDCG@5, and retrieval latency across all modes."""
    summary: dict[str, dict[str, float]] = {}
    for mode in modes:
        r1, r3, r5, mrrs, ndcgs, latencies = [], [], [], [], [], []
        for item in questions:
            gold = set(item["gold_doc_ids"])
            t0 = time.perf_counter()
            chunks, _ = searcher.search(item["question"], mode=mode, top_k=top_k)
            latencies.append((time.perf_counter() - t0) * 1000)

            seen_docs: list[str] = []
            for c in chunks:
                if c.doc_id not in seen_docs:
                    seen_docs.append(c.doc_id)

            r1.append(1.0 if any(d in gold for d in seen_docs[:1]) else 0.0)
            r3.append(1.0 if any(d in gold for d in seen_docs[:3]) else 0.0)
            r5.append(1.0 if any(d in gold for d in seen_docs[:5]) else 0.0)

            rr = 0.0
            for rank_idx, doc_id in enumerate(seen_docs[:5], start=1):
                if doc_id in gold:
                    rr = 1.0 / rank_idx
                    break
            mrrs.append(rr)

            rels = [1 if d in gold else 0 for d in seen_docs[:5]]
            idcg = _dcg_at_k([1] * min(len(gold), 5), 5)
            ndcgs.append(_dcg_at_k(rels, 5) / idcg if idcg > 0 else 0.0)

        sorted_lat = sorted(latencies)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
        summary[mode] = {
            "doc_recall_at_1": round(sum(r1) / len(r1), 4),
            "doc_recall_at_3": round(sum(r3) / len(r3), 4),
            "doc_recall_at_5": round(sum(r5) / len(r5), 4),
            "mrr_at_5": round(sum(mrrs) / len(mrrs), 4),
            "ndcg_at_5": round(sum(ndcgs) / len(ndcgs), 4),
            "p50_latency_ms": round(statistics.median(sorted_lat), 2),
            "p95_latency_ms": round(sorted_lat[p95_idx], 2),
        }
        print(f"[eval:retrieval] {mode}: {summary[mode]}", flush=True)
    return summary


def _extract_retry_sleep(exc: Exception, attempt: int) -> float:
    m = RETRY_DELAY_RE.search(str(exc))
    if m:
        return min(float(m.group(1)) + 2.0, 65.0)
    return min(5.0 * (2**attempt), 45.0)


async def _score_sample_with_retry(
    faith_metric: Faithfulness,
    rel_metric: AnswerRelevancy,
    rec: dict[str, Any],
    max_retries: int = 5,
) -> dict[str, Any]:
    """Score one sample with Ragas Faithfulness and AnswerRelevancy, honoring API retry delays."""
    if rec["refused"]:
        return {
            "id": rec["id"],
            "faithfulness": None,
            "answer_relevancy": 0.0,
            "refused": True,
        }

    faith_val: float | None = None
    rel_val: float | None = None

    for attempt in range(max_retries):
        try:
            if faith_val is None:
                f_res = await asyncio.wait_for(
                    faith_metric.ascore(
                        user_input=rec["question"],
                        response=rec["answer"],
                        retrieved_contexts=rec["contexts"],
                    ),
                    timeout=45,
                )
                if f_res.value is not None and not math.isnan(float(f_res.value)):
                    faith_val = float(f_res.value)
            if rel_val is None:
                r_res = await asyncio.wait_for(
                    rel_metric.ascore(
                        user_input=rec["question"],
                        response=rec["answer"],
                    ),
                    timeout=45,
                )
                if r_res.value is not None and not math.isnan(float(r_res.value)):
                    rel_val = float(r_res.value)
            break
        except Exception as exc:
            if attempt == max_retries - 1:
                print(f"[eval:ragas] Warning: {rec['id']} failed scoring: {str(exc)[:180]}", flush=True)
                break
            wait_s = _extract_retry_sleep(exc, attempt)
            print(f"[eval:ragas] Rate-limit/transient error on {rec['id']}, sleeping {wait_s:.1f}s...", flush=True)
            await asyncio.sleep(wait_s)

    return {
        "id": rec["id"],
        "faithfulness": faith_val,
        "answer_relevancy": rel_val,
        "refused": False,
    }


async def _score_batch_async(
    records: list[dict[str, Any]],
    ragas_llm: InstructorBaseRagasLLM,
    ragas_emb: FastEmbedRagasEmbedding,
    cache_scores_file: Path,
    pace_seconds: float = 12.2,
) -> list[dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    if cache_scores_file.exists():
        for row in json.loads(cache_scores_file.read_text(encoding="utf-8")):
            if row.get("refused") or (row.get("faithfulness") is not None and row.get("answer_relevancy") is not None):
                existing[row["id"]] = row

    faith_metric = Faithfulness(llm=ragas_llm)
    rel_metric = AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb, strictness=1)

    pending = [r for r in records if r["id"] not in existing]
    for idx, rec in enumerate(pending, start=1):
        t0 = time.perf_counter()
        scored = await _score_sample_with_retry(faith_metric, rel_metric, rec)
        existing[scored["id"]] = scored
        cache_scores_file.write_text(json.dumps(list(existing.values()), indent=2), encoding="utf-8")
        if idx % 5 == 0 or idx == len(pending):
            print(f"[eval:ragas] Scored {idx}/{len(pending)} pending samples", flush=True)
        # Pace non-refused calls (~3 LLM requests/sample) under 15 RPM free-tier ceiling.
        if not rec["refused"] and idx < len(pending):
            elapsed = time.perf_counter() - t0
            if elapsed < pace_seconds:
                await asyncio.sleep(pace_seconds - elapsed)

    return [existing[r["id"]] for r in records if r["id"] in existing]


def run_generation_and_ragas(
    pipeline: GroundedRAGPipeline,
    questions: list[dict[str, Any]],
    mode: SearchMode,
    ragas_llm: InstructorBaseRagasLLM,
    ragas_emb: FastEmbedRagasEmbedding,
    cache_dir: Path,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Generate grounded answers for all 50 questions and score with Ragas Faithfulness & AnswerRelevancy."""
    cache_file = cache_dir / f"answers_{mode}.json"
    cached_rows: dict[str, dict[str, Any]] = {}
    if cache_file.exists():
        for row in json.loads(cache_file.read_text(encoding="utf-8")):
            cached_rows[row["id"]] = row

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(questions, start=1):
        qid = item["id"]
        if qid in cached_rows and cached_rows[qid].get("answer"):
            records.append(cached_rows[qid])
            continue

        t_gen = time.perf_counter()
        res = pipeline.ask(item["question"], mode=mode, top_k=6, citation_mode="drop", use_cache=False)
        rec = {
            "id": qid,
            "question": item["question"],
            "reference": item["reference_answer"],
            "answer": res.answer,
            "refused": res.refused,
            "verification_status": res.verification_status,
            "verified_claim_count": res.verified_claim_count,
            "total_claim_count": res.total_claim_count,
            "dropped_claim_count": res.dropped_claim_count,
            "contexts": [f"{s.title} — {s.section}\n{s.text}" for s in res.sources],
            "total_ms": res.latency_ms.get("total_ms", 0.0),
        }
        records.append(rec)
        cached_rows[qid] = rec
        cache_file.write_text(json.dumps(list(cached_rows.values()), indent=2), encoding="utf-8")
        if idx % 10 == 0 or idx == len(questions):
            print(f"[eval:gen:{mode}] Completed {idx}/{len(questions)}", flush=True)
        # Pace LLM calls gently below 15 RPM if LLM was called.
        if res.llm_provider_used != "retrieval_gate" and idx < len(questions):
            elapsed = time.perf_counter() - t_gen
            if elapsed < 4.1:
                time.sleep(4.1 - elapsed)

    cache_file.write_text(json.dumps(records, indent=2), encoding="utf-8")

    scores_file = cache_dir / f"ragas_scores_{mode}.json"
    print(f"[eval:ragas:{mode}] Scoring {len(records)} samples with Ragas...", flush=True)
    scored_rows = asyncio.run(_score_batch_async(records, ragas_llm, ragas_emb, scores_file))

    faith_vals = [r["faithfulness"] for r in scored_rows if r.get("faithfulness") is not None]
    rel_vals = [r["answer_relevancy"] for r in scored_rows if r.get("answer_relevancy") is not None]

    non_refused = [r for r in records if not r["refused"]]
    total_claims = sum(r["total_claim_count"] for r in non_refused)
    verified_claims = sum(r["verified_claim_count"] for r in non_refused)

    ragas_summary = {
        "faithfulness": round(sum(faith_vals) / len(faith_vals), 4) if faith_vals else 0.0,
        "answer_relevancy": round(sum(rel_vals) / len(rel_vals), 4) if rel_vals else 0.0,
        "faithfulness_scored_count": len(faith_vals),
        "relevancy_scored_count": len(rel_vals),
    }
    guard_summary = {
        "answer_rate": round(len(non_refused) / len(records), 4),
        "citation_verified_rate": round(verified_claims / total_claims, 4) if total_claims else 0.0,
        "verified_claims": verified_claims,
        "total_claims": total_claims,
        "p50_e2e_ms": round(statistics.median([r["total_ms"] for r in records]), 1),
    }
    print(f"[eval:ragas:{mode}] Ragas={ragas_summary} Guardrails={guard_summary}", flush=True)
    return ragas_summary, guard_summary


def evaluate_refusals(pipeline: GroundedRAGPipeline, probes: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure refusal accuracy on out-of-scope / unanswerable probes."""
    results = []
    for p in probes:
        res = pipeline.ask(p["question"], mode="hybrid_rerank", use_cache=False)
        results.append(
            {
                "id": p["id"],
                "question": p["question"],
                "refused": res.refused,
                "reason": res.refusal_reason or res.answer[:120],
            }
        )
        if res.llm_provider_used != "retrieval_gate":
            time.sleep(3.5)
    correct = sum(1 for r in results if r["refused"])
    return {
        "refusal_accuracy": round(correct / len(results), 4) if results else 0.0,
        "refused_count": correct,
        "total_probes": len(results),
        "details": results,
    }


def write_markdown_report(report: dict[str, Any], out_path: Path) -> None:
    ret = report["retrieval_comparison"]
    ragas = report["ragas"]
    guard = report["guardrails"]

    def pct(v: float | None) -> str:
        return f"{v * 100:.1f}%" if v is not None else "—"

    def fmt(v: float | None) -> str:
        return f"{v:.3f}" if v is not None else "—"

    lines = [
        "# Evaluation Report: 50-Question PostHog Handbook Benchmark",
        "",
        f"- **Questions**: {report['num_questions']} curated handbook questions + {report['refusal_probes']['total_probes']} out-of-scope refusal probes",
        f"- **Answer Generator**: `{report['models']['llm']}` | **Ragas Judge**: `{report['models']['ragas_judge']}`",
        f"- **Dense Model**: `{report['models']['dense']}` | **Sparse**: `{report['models']['sparse']}` | **Reranker**: `{report['models']['reranker']}`",
        "",
        "## Before vs After: Retrieval & Ragas Quality",
        "",
        "| Pipeline Mode | Recall@1 | Recall@5 | MRR@5 | NDCG@5 | Answer Rate | Ragas Faithfulness | Ragas Answer Relevance | P50 Retrieval (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = [
        ("dense", "Dense Only (Baseline)"),
        ("bm25", "BM25 Sparse Only"),
        ("hybrid_rrf", "Hybrid (Dense + BM25 RRF)"),
        ("hybrid_rerank", "Hybrid + RRF + Rerank (Production)"),
    ]
    by_mode = report.get("guardrails_by_mode", {})
    for key, label in labels:
        r = ret.get(key, {})
        g = ragas.get(key, {})
        gm = by_mode.get(key, {})
        lines.append(
            f"| {label} | {pct(r.get('doc_recall_at_1'))} | {pct(r.get('doc_recall_at_5'))} | "
            f"{fmt(r.get('mrr_at_5'))} | {fmt(r.get('ndcg_at_5'))} | "
            f"{pct(gm.get('answer_rate'))} | {fmt(g.get('faithfulness'))} | {fmt(g.get('answer_relevancy'))} | "
            f"{r.get('p50_latency_ms', '—')} |"
        )

    lines.extend(
        [
            "",
            "## Production Guardrails (Hybrid + RRF + Rerank)",
            "",
            f"- **Answer Rate on 50 In-Domain Questions**: {pct(guard.get('answer_rate'))}",
            f"- **Citation Verification Pass Rate**: {pct(guard.get('citation_verified_rate'))} ({guard.get('verified_claims', 0)}/{guard.get('total_claims', 0)} claims verified)",
            f"- **Out-of-Scope Refusal Accuracy**: {pct(guard.get('refusal_accuracy'))} ({report['refusal_probes']['refused_count']}/{report['refusal_probes']['total_probes']} probes refused)",
            f"- **P50 End-to-End Answer Latency**: {guard.get('p50_e2e_ms', '—')} ms",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run 50-question Hybrid RAG + Ragas evaluation.")
    parser.add_argument("--limit", type=int, default=50, help="Number of questions to evaluate (default: 50).")
    parser.add_argument("--judge-model", type=str, default="gemini-3.5-flash-lite", help="Gemini judge model for Ragas.")
    parser.add_argument("--skip-dense-ragas", action="store_true", help="Only score hybrid_rerank with Ragas.")
    args = parser.parse_args()

    settings = get_settings()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = RESULTS_DIR / "checkpoints"
    cache_dir.mkdir(parents=True, exist_ok=True)

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))[: args.limit]
    probes = json.loads(REFUSALS_PATH.read_text(encoding="utf-8"))

    embedder = get_embedder(settings)
    searcher = HybridSearcher(settings=settings, embedder=embedder)
    ready, count = searcher.collection_ready()
    if not ready:
        raise RuntimeError("Qdrant collection is empty. Run `./scripts/reindex.sh` first.")
    print(f"[eval] Connected to Qdrant ({settings.qdrant_collection}, {count} chunks).", flush=True)

    ret_cache = cache_dir / "retrieval_comparison.json"
    if ret_cache.exists():
        retrieval_cmp = json.loads(ret_cache.read_text(encoding="utf-8"))
        print("[eval:retrieval] Loaded cached retrieval comparison.", flush=True)
    else:
        retrieval_cmp = evaluate_retrieval(searcher, questions)
        ret_cache.write_text(json.dumps(retrieval_cmp, indent=2), encoding="utf-8")

    api_key = settings.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for Ragas evaluation.")

    genai_client = genai.Client(api_key=api_key, http_options={"timeout": 25000})
    ragas_llm = llm_factory(args.judge_model, provider="google", client=genai_client)
    ragas_emb = FastEmbedRagasEmbedding(embedder)
    pipeline = GroundedRAGPipeline(settings=settings, searcher=searcher)

    ragas_results: dict[str, dict[str, float]] = {}
    guard_by_mode: dict[str, dict[str, Any]] = {}

    eval_modes: list[SearchMode] = ["hybrid_rerank"] if args.skip_dense_ragas else ["dense", "hybrid_rerank"]
    for m in eval_modes:
        r_sum, g_sum = run_generation_and_ragas(pipeline, questions, m, ragas_llm, ragas_emb, cache_dir)
        ragas_results[m] = r_sum
        guard_by_mode[m] = g_sum

    refusal_summary = evaluate_refusals(pipeline, probes)
    print(f"[eval:refusals] {refusal_summary['refused_count']}/{refusal_summary['total_probes']} refused.", flush=True)

    prod_guard = dict(guard_by_mode["hybrid_rerank"])
    prod_guard["refusal_accuracy"] = refusal_summary["refusal_accuracy"]

    report = {
        "num_questions": len(questions),
        "chunks_indexed": count,
        "models": {
            "dense": settings.dense_model,
            "sparse": settings.sparse_model,
            "reranker": settings.reranker_model,
            "llm": f"{settings.llm_provider}:{settings.gemini_model}",
            "ragas_judge": args.judge_model,
        },
        "retrieval_comparison": retrieval_cmp,
        "ragas": ragas_results,
        "guardrails": prod_guard,
        "guardrails_by_mode": guard_by_mode,
        "refusal_probes": refusal_summary,
    }

    out_json = RESULTS_DIR / "latest_eval.json"
    out_md = RESULTS_DIR / "eval_report.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown_report(report, out_path=out_md)
    print(f"[eval] Saved {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
