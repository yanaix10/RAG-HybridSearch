# Hybrid Search RAG

A question-answering system over 406 PostHog Company Handbook pages (with support for uploading custom `.md`, `.html`, `.pdf`, and `.txt` documents). It pairs Qdrant hybrid retrieval (dense embeddings + BM25) with cross-encoder reranking, claim-level citation verification, and out-of-scope refusal.

## Architecture

```mermaid
flowchart LR
    Docs["Docs (.md / .mdx / .html / .pdf)"] --> Chunk["Heading-Aware Chunker + Context Prefix"]
    Chunk --> Qdrant[("Qdrant (bge-small Dense + BM25 IDF)")]

    Query["User Query"] --> Search["Hybrid Search (Prefetch + RRF)"]
    Qdrant --> Search
    Search --> Rerank["Cross-Encoder Reranker (ms-marco-MiniLM)"]
    Rerank --> Gate{"Relevance Gate (>= 0.0)"}
    Gate -- "Below threshold" --> Refuse["Refuse Answer"]
    Gate -- "Relevant" --> LLM["Gemini / Ollama / Gateway LLM"]
    LLM --> Verify["Claim & Citation Verifier"]
    Verify -- "Grounded" --> Answer["Answer + Section Citations"]
    Verify -- "Unverified" --> Refuse
```

### Stack

- **API & UI:** FastAPI serving a static HTML/CSS/JS frontend (`Ask Handbook`, `Compare Retrieval`, `Benchmarks`)
- **Vector Store:** Qdrant with named `dense` (`BAAI/bge-small-en-v1.5`) and `bm25` (`Qdrant/bm25` + IDF) vectors fused via Reciprocal Rank Fusion
- **Reranker:** `Xenova/ms-marco-MiniLM-L-6-v2` via FastEmbed (ONNX)
- **Generation:** Google Gemini (`gemini-3.1-flash-lite`), local Ollama, or any OpenAI-compatible gateway
- **Evaluation:** Ragas (`0.4.x`) on a 50-question curated test set plus 10 out-of-scope refusal probes

More details on system design and failure fixes are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md).

## Evaluation

Before-and-after results across [`eval/questions_50.json`](eval/questions_50.json) and [`eval/refusal_probes.json`](eval/refusal_probes.json):

| Pipeline | Recall@5 | Answer Rate | Faithfulness | Answer Relevance |
|---|---:|---:|---:|---:|
| Dense Only | 82.0% | 70.0% | 0.966 | 0.619 |
| BM25 Only | 96.0% | — | — | — |
| Hybrid (Dense + BM25 RRF) | 96.0% | — | — | — |
| Hybrid + RRF + Rerank | 98.0% | 96.0% | 0.954 | 0.838 |

Out-of-scope refusal accuracy on the production pipeline: `100.0%` (`10/10` off-topic probes rejected). Raw outputs are saved in [`eval/results/latest_eval.json`](eval/results/latest_eval.json).

## Setup Guide

### 1. Docker Compose (Recommended)

```bash
cp .env.example .env
# Add your GEMINI_API_KEY in .env (or set LLM_PROVIDER=ollama)

docker compose up -d --build
docker compose exec app rag-cli reindex --download
```

Open `http://localhost:8080`.

### 2. Local Python (`uv`) + Qdrant

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[eval,dev]"

docker compose up -d qdrant
./scripts/reindex.sh --download
.venv/bin/rag-cli serve --port 8080
```

### 3. Common Commands

```bash
.venv/bin/rag-cli ask "What is PostHog's monthly User Limit in Brex?"
.venv/bin/rag-cli search "SOC 2 MFA compliance" --mode hybrid_rerank
.venv/bin/rag-cli ingest ./notes.pdf
.venv/bin/python eval/run_eval.py
.venv/bin/pytest -v
```

### 4. Cloud Deployment (Render + Vercel)

- **Backend & Qdrant (`render.yaml`):** Deploy as a Render Blueprint (`rag-hybrid-qdrant` restores the pre-built 4,887-chunk snapshot automatically; set `GEMINI_API_KEY` and `QDRANT_URL` on `rag-hybrid-search`).
- **Frontend (`vercel.json`):** Serves `src/rag_hybrid/static` and proxies `/api/*` to the Render backend URL.

---

Thank you.
