# Hybrid Search RAG

Grounded question-answering over 406 PostHog Company Handbook pages (with custom `.md`, `.mdx`, `.html`, `.pdf`, and `.txt` ingestion). Pairs Qdrant dual-vector hybrid retrieval (dense embeddings + BM25) with FastEmbed cross-encoder reranking, claim-level citation verification, and relevance-gated refusal.

## Table of Contents

- [Architecture](#architecture)
- [Stack](#stack)
- [Evaluation](#evaluation)
- [Setup Guide](#setup-guide)
  - [1. Containerized Deployment (Docker Compose)](#1-containerized-deployment-docker-compose)
  - [2. Local Development Environment (uv + Qdrant)](#2-local-development-environment-uv--qdrant)
  - [3. CLI Operations, Evaluation and Test Suite](#3-cli-operations-evaluation-and-test-suite)
  - [4. Production Deployment (Render Blueprint + Vercel)](#4-production-deployment-render-blueprint--vercel)

## Architecture

```mermaid
flowchart TD
    A["Documents<br/>.md · .mdx · .html · .pdf · .txt"] --> B["Heading-Aware Chunker<br/>Markdown / HTML split + context prefix"]
    B --> C["Qdrant Vector Store<br/>dense: bge-small · sparse: BM25 IDF"]
    Q["User Query"] --> D["Hybrid Search<br/>Prefetch + Reciprocal Rank Fusion"]
    C --> D
    D --> E["Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2"]
    E --> F{"Relevance Gate<br/>score ≥ 0.0"}
    F -->|below threshold| G["Refuse Answer<br/>Insufficient evidence"]
    F -->|meets threshold| H["LLM Generation<br/>Gemini · Ollama · OpenAI-compatible"]
    H --> V{"Claim & Citation Verifier<br/>Source lexical audit"}
    V -->|grounded| I["Cited, grounded answer"]
    V -->|no verified claims| G
```

## Stack

- **ASGI Server & UI:** FastAPI + Uvicorn serving a static HTML/CSS/JS frontend (`Ask Handbook`, `Compare Retrieval`, `Benchmarks`)
- **Vector Store:** Qdrant with named `dense` (`BAAI/bge-small-en-v1.5`) and `bm25` (`Qdrant/bm25` + IDF) vectors fused via Reciprocal Rank Fusion
- **Reranker:** `Xenova/ms-marco-MiniLM-L-6-v2` via FastEmbed (ONNX)
- **LLM Generation:** Google Gemini (`gemini-3.1-flash-lite`), local Ollama, or any OpenAI-compatible gateway
- **Evaluation Harness:** Ragas (`0.4.x`) across a 50-question benchmark set and 10 out-of-scope refusal probes

> Architectural decisions and retrieval failure analyses are documented in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md).

## Evaluation

Before-and-after results across [`eval/questions_50.json`](eval/questions_50.json) and [`eval/refusal_probes.json`](eval/refusal_probes.json):

| Pipeline | Recall@5 | Answer Rate | Faithfulness | Answer Relevance |
|---|---:|---:|---:|---:|
| Dense Only | 82.0% | 70.0% | 0.966 | 0.619 |
| BM25 Only | 96.0% | — | — | — |
| Hybrid (Dense + BM25 RRF) | 96.0% | — | — | — |
| Hybrid + RRF + Rerank | 98.0% | 96.0% | 0.954 | 0.838 |

Out-of-scope refusal accuracy on the production pipeline: **100.0%** (`10/10` off-topic probes rejected). Raw outputs are recorded in [`eval/results/latest_eval.json`](eval/results/latest_eval.json).

## Setup Guide

### 1. Containerized Deployment (Docker Compose)

```bash
cp .env.example .env
# Set GEMINI_API_KEY in .env (or set LLM_PROVIDER=ollama for local inference)

docker compose up -d --build
docker compose exec app rag-cli reindex --download
```

Access the application and OpenAPI docs at `http://localhost:8080`.

### 2. Local Development Environment (`uv` + Qdrant)

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[eval,dev]"

docker compose up -d qdrant
./scripts/reindex.sh --download
.venv/bin/rag-cli serve --port 8080
```

### 3. CLI Operations, Evaluation and Test Suite

```bash
# Grounded Q&A with relevance gate and claim-level citation verification
.venv/bin/rag-cli ask "What is PostHog's monthly User Limit in Brex?"

# Retrieval inspection (modes: hybrid_rerank | hybrid_rrf | dense | bm25)
.venv/bin/rag-cli search "SOC 2 MFA compliance" --mode hybrid_rerank

# Incremental document ingestion (.md, .mdx, .html, .txt, .pdf)
.venv/bin/rag-cli ingest ./notes.pdf

# End-to-end retrieval + Ragas benchmark runner
.venv/bin/python eval/run_eval.py

# Unit and API integration test suite
.venv/bin/pytest -v
```

### 4. Production Deployment (Render Blueprint + Vercel)

- **Backend & Vector Store** ([`render.yaml`](render.yaml)): Render Blueprint provisioning two containerized web services:
  - `rag-hybrid-qdrant` ([`docker/qdrant/Dockerfile`](docker/qdrant/Dockerfile)): Bundles the pre-indexed, 4,887-chunk Qdrant snapshot (`handbook_hybrid.snapshot.gz`, Release `v0.1.0-index`) and restores it on boot via `POST /collections/handbook_hybrid/snapshots/upload`, authenticated with `QDRANT__SERVICE__API_KEY`.
  - `rag-hybrid-search` ([`Dockerfile`](Dockerfile)): Runs the FastAPI/Uvicorn ASGI server and FastEmbed ONNX inference (`EMBEDDER_THREADS=1`, `MALLOC_ARENA_MAX=2`), receiving `QDRANT_API_KEY` via Render `fromService` with `QDRANT_URL` and `GEMINI_API_KEY` configured in environment variables.
- **Static Frontend & Reverse Proxy** ([`vercel.json`](vercel.json)): Serves static UI assets from `src/rag_hybrid/static` on Vercel and configures `/api/:path*` rewrites forwarding API requests to the Render backend origin.

---

**Thank you.**
