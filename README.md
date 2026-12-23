# RAG Pipeline with Hybrid Search, Reranking & Citation Verification

Production-grade Retrieval-Augmented Generation (RAG) pipeline built over **406 real PostHog Company Handbook pages (4,887 heading-aware chunks)** using **Qdrant** hybrid vector search (**Dense + BM25 + Reciprocal Rank Fusion**), **Cross-Encoder Reranking**, **Anthropic-style Contextual Retrieval**, **Claim-Level Citation Verification**, **Polite Out-of-Scope Refusal**, and **Ragas Evaluation**.

> **Measured Impact (50-Question Benchmark):** Upgrading from Dense-only retrieval to Hybrid (Dense + BM25 + RRF) + Cross-Encoder Reranking boosted **Doc Recall@5 from 82.0% → 98.0% (+16.0 pts)**, **In-Domain Answer Rate from 70.0% → 96.0% (+26.0 pts)**, and **Ragas Answer Relevance from 0.619 → 0.838 (+0.219)**, while maintaining **0.954 Ragas Faithfulness** and **100.0% (10/10) out-of-scope refusal accuracy**.

---

## Architecture

```mermaid
flowchart LR
    Docs["406 Real Handbook Docs (.md / .mdx)"] --> Clean["MDX Cleaner & Metadata Parser"]
    Clean --> Chunk["Heading-Aware Chunker (320w max, 60w overlap)"]
    Chunk --> Ctx["Contextual Prefix (Title + Section + URL + Intro)"]
    Ctx --> Dense["Dense Embed (BAAI/bge-small-en-v1.5)"]
    Ctx --> BM25["Sparse BM25 (Qdrant/bm25 + IDF)"]
    Dense --> Qdrant[("Qdrant: handbook_hybrid")]
    BM25 --> Qdrant

    Q["User Query"] --> QDense["Query Dense"]
    Q --> QBM25["Query BM25"]
    QDense --> RRF["Qdrant Prefetch (30+30) + RRF Fusion (Top 20)"]
    QBM25 --> RRF
    RRF --> Rerank["Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)"]
    Rerank --> Gate{"Relevance Gate (>= 0.0)"}
    Gate -- "Below Threshold" --> Refuse["Polite Refusal"]
    Gate -- "Relevant" --> Neighbor["Expand +/-1 Neighbor Chunks (Top 3 Seeds)"]
    Neighbor --> LLM["Grounded LLM (Gemini Flash / Ollama)"]
    LLM --> Verify["Citation Verifier (ID + Numeric + Lexical + Semantic)"]
    Verify -- "Verified / Filtered" --> Out["Cited Answer + Clickable Handbook URLs"]
    Verify -- "No Verified Claims" --> Refuse
```

---

## Before vs. After Benchmark (50 Questions + 10 Refusal Probes)

Evaluated on [`eval/questions_50.json`](eval/questions_50.json) (curated directly from 50 distinct PostHog handbook pages) and [`eval/refusal_probes.json`](eval/refusal_probes.json) using [`eval/run_eval.py`](eval/run_eval.py) and Ragas `0.4.4`:

| Pipeline Mode | Recall@1 | Recall@5 | MRR@5 | NDCG@5 | Answer Rate | Ragas Faithfulness | Ragas Answer Relevance | P50 Retrieval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dense Only (Before)** | 70.0% | 82.0% | 0.753 | 0.763 | 70.0% | 0.966 | 0.619 | 9.52 ms |
| **BM25 Sparse Only** | 80.0% | 96.0% | 0.868 | 0.884 | — | — | — | 2.13 ms |
| **Hybrid (Dense + BM25 RRF)** | 80.0% | 96.0% | 0.861 | 0.878 | — | — | — | 10.55 ms |
| **Hybrid + RRF + Rerank (After)** | **82.0%** | **98.0%** | **0.888** | **0.904** | **96.0%** | **0.954** | **0.838** | 898.57 ms |

### Guardrail Metrics (Production Pipeline)

- **In-Domain Answer Rate**: **96.0%** (48/50 questions answered; Dense-only answered 35/50)
- **Citation Verification Pass Rate**: **85.6%** (`173/202` generated claims verified directly against their cited chunks; unsupported claims dropped automatically)
- **Out-of-Scope Refusal Accuracy**: **100.0%** (`10/10` unanswerable/off-topic probes politely refused—9 intercepted pre-LLM by the calibrated reranker gate, 1 refused by LLM abstention)
- **P50 End-to-End Latency**: **2,632.1 ms**

Full machine-readable and Markdown evaluation outputs live in [`eval/results/latest_eval.json`](eval/results/latest_eval.json) and [`eval/results/eval_report.md`](eval/results/eval_report.md).

---

## Production-Grade Features

1. **Real Corpus Ingestion & Heading-Aware Chunking** ([`src/rag_hybrid/ingest/`](src/rag_hybrid/ingest/)):
   - Downloads 400+ real Markdown/MDX files from [`PostHog/posthog.com`](https://github.com/PostHog/posthog.com) via git sparse checkout ([`scripts/download_handbook.py`](scripts/download_handbook.py)).
   - Cleans YAML frontmatter, MDX JSX tags (`<SmallTeam>`, `<TeamMember>`, `<PrivateLink>`), and links while preserving code blocks and inline backtick spans.
   - Splits at Markdown headings (`H1`–`H4`) with `60`-word overlap, stores `title`, `url`, and `section` metadata, and prepends Anthropic-style contextual headers for both Dense and BM25 indexing.
2. **Qdrant Native Hybrid Search + Cross-Encoder Reranking** ([`src/rag_hybrid/retrieval/`](src/rag_hybrid/retrieval/)):
   - Single Qdrant collection (`handbook_hybrid`) storing named `"dense"` (`BAAI/bge-small-en-v1.5`, 384-d Cosine) and `"bm25"` (`Qdrant/bm25` with `Modifier.IDF`) sparse vectors.
   - Executes parallel prefetch + `FusionQuery(fusion=Fusion.RRF)`, cross-encoder reranks with `Xenova/ms-marco-MiniLM-L-6-v2`, and expands `±1` neighbor chunks from Qdrant for top-ranked documents to preserve multi-section context.
3. **Grounded Generation & Post-Generation Citation Verifier** ([`src/rag_hybrid/generation/`](src/rag_hybrid/generation/)):
   - Enforces inline `[chunk_id]` citations on every factual statement and two-stage polite refusal (`MIN_RERANK_SCORE=0.0` retrieval gate + `REFUSE_INSUFFICIENT_EVIDENCE` abstention).
   - Verifies every claim strictly against ONLY the chunk(s) it cites—validating chunk ID membership, numeric/currency fidelity, content-token overlap, and semantic cross-encoder alignment—and drops or flags unverified claims.
4. **One-Command Re-Indexing & Interactive Web UI**:
   - Re-index cleanly in one command (`./scripts/reindex.sh`, `make reindex`, or `docker compose exec app rag-cli reindex`).
   - FastAPI + Web UI at `http://localhost:8080` featuring Grounded Q&A with clickable source URLs and Claim Audit Inspector, side-by-side Dense vs. BM25 vs. RRF vs. Rerank comparison, and a live 50-question Evaluation Dashboard.

---

## Quickstart

### Option 1: Docker Compose (Recommended)

```bash
cp .env.example .env
export GEMINI_API_KEY="your-key-here"   # Or set LLM_PROVIDER=ollama in .env

# Start Qdrant + FastAPI Web UI on http://localhost:8080
docker compose up -d --build

# One-command download + clean + chunk + hybrid re-index (406 docs -> 4,887 chunks)
docker compose exec app rag-cli reindex --download
```

Open **[http://localhost:8080](http://localhost:8080)** in your browser.

### Option 2: Local Python (`uv`) + Docker Qdrant

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[eval,dev]"

# Start Qdrant
docker compose up -d qdrant

# Download 406 handbook docs & index in one command
./scripts/reindex.sh --download

# Start the web UI & API
.venv/bin/rag-cli serve --port 8080
```

### Useful CLI Commands

```bash
rag-cli ask "What is PostHog's monthly User Limit in Brex?"
rag-cli search "SOC 2 MFA compliance" --mode hybrid_rerank
rag-cli reindex --download            # Re-sync and cleanly rebuild Qdrant collection
.venv/bin/python eval/run_eval.py     # Re-run 50-question Ragas + Retrieval benchmark
.venv/bin/pytest -v                   # Run unit and integration tests
```

### Option 3: Zero-Card Cloud Deployment (Render Blueprint + Vercel)

No credit card or external vector SaaS account required — [`render.yaml`](render.yaml) deploys both a pre-indexed Qdrant service (auto-restoring the `4,887`-chunk snapshot from GitHub Releases) and the FastAPI backend on Render's Free tier:

1. **Deploy the Blueprint on Render:** Choose **New + → Blueprint** and connect `yanaix10/RAG-HybridSearch`. Render creates `rag-hybrid-qdrant` (auto-generating `QDRANT__SERVICE__API_KEY`) and `rag-hybrid-search` (wiring `QDRANT_API_KEY` automatically).
2. **Set the two prompted secrets on `rag-hybrid-search`:**
   - `GEMINI_API_KEY`: Your Gemini API key
   - `QDRANT_URL`: Copy the `https://rag-hybrid-qdrant-...onrender.com` URL assigned to your `rag-hybrid-qdrant` service
3. **Update API proxy on Vercel (if hostname differs):** Replace the Render URL in [`vercel.json`](vercel.json) if Render assigned a suffixed hostname for `rag-hybrid-search`, then push to `main`.

*(Prefer Qdrant Cloud instead? Delete the `rag-hybrid-qdrant` block in `render.yaml`, seed Qdrant Cloud with `QDRANT_URL="https://YOUR-CLUSTER.cloud.qdrant.io:6333" QDRANT_API_KEY="YOUR_KEY" ./scripts/reindex.sh`, and set `QDRANT_URL` + `QDRANT_API_KEY` directly.)*

---

## What Broke & Engineering Notes

Real bugs, edge cases, and latency/API failure modes encountered during development—including MDX regex over-capture, Dense cosine failure on internal jargon vs. fabricated benefit probes, multi-section chunk fragmentation, and Ragas 0.4 Free-Tier timeouts—are documented in [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md).

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for system design details.

---

## Resume Bullet

> Built a production Hybrid RAG pipeline on Qdrant (Dense `bge-small-en-v1.5` + `Qdrant/bm25` + RRF + `ms-marco-MiniLM` cross-encoder reranking) with Anthropic-style contextual chunking and a claim-level citation verifier over 406 company handbook docs (4,887 chunks), improving **Recall@5 from 82.0% to 98.0%**, **Answer Rate from 70.0% to 96.0%**, and **Ragas Answer Relevance from 0.619 to 0.838** with **0.954 Faithfulness** and **100% out-of-scope refusal accuracy**.
