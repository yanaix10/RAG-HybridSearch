# Evaluation Report: 50-Question PostHog Handbook Benchmark

- **Questions**: 50 curated handbook questions + 10 out-of-scope refusal probes
- **Answer Generator**: `gemini:gemini-3.1-flash-lite` | **Ragas Judge**: `gemini-3.1-flash-lite`
- **Dense Model**: `BAAI/bge-small-en-v1.5` | **Sparse**: `Qdrant/bm25` | **Reranker**: `Xenova/ms-marco-MiniLM-L-6-v2`

## Before vs After: Retrieval & Ragas Quality

| Pipeline Mode | Recall@1 | Recall@5 | MRR@5 | NDCG@5 | Answer Rate | Ragas Faithfulness | Ragas Answer Relevance | P50 Retrieval (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense Only (Baseline) | 70.0% | 82.0% | 0.753 | 0.763 | 70.0% | 0.966 | 0.619 | 9.52 |
| BM25 Sparse Only | 80.0% | 96.0% | 0.868 | 0.884 | — | — | — | 2.13 |
| Hybrid (Dense + BM25 RRF) | 80.0% | 96.0% | 0.861 | 0.878 | — | — | — | 10.55 |
| Hybrid + RRF + Rerank (Production) | 82.0% | 98.0% | 0.888 | 0.904 | 96.0% | 0.954 | 0.838 | 898.57 |

## Production Guardrails (Hybrid + RRF + Rerank)

- **Answer Rate on 50 In-Domain Questions**: 96.0%
- **Citation Verification Pass Rate**: 85.6% (173/202 claims verified)
- **Out-of-Scope Refusal Accuracy**: 100.0% (10/10 probes refused)
- **P50 End-to-End Answer Latency**: 2632.1 ms
