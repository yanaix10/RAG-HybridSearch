# System Architecture

## End-to-End Pipeline

```mermaid
flowchart LR
    Docs["406 PostHog Handbook Docs + Custom Uploads (.md/.mdx/.html/.pdf/.txt)"] --> Cleaner["Document Cleaner & Metadata Parser"]
    Cleaner --> Chunker["Heading-Aware Chunker (with 60w Overlap & Contextual Prefix)"]
    Chunker --> Dense["FastEmbed Dense (BAAI/bge-small-en-v1.5, 384d)"]
    Chunker --> Sparse["FastEmbed BM25 Sparse (Qdrant/bm25 + IDF)"]
    Dense --> Qdrant[("Qdrant Collection: handbook_hybrid")]
    Sparse --> Qdrant

    Query["User Question"] --> QDense["Query Dense Embed"]
    Query --> QBM25["Query BM25 Embed"]
    QDense --> RRF["Qdrant Prefetch (30+30) + FusionQuery(RRF, top 20)"]
    QBM25 --> RRF
    RRF --> Rerank["Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2, top 6)"]
    Rerank --> Gate{"Relevance Threshold Gate"}
    Gate -- "Below Threshold" --> Refuse["Polite Refusal (Zero Hallucination)"]
    Gate -- "Relevant" --> LLM["Grounded LLM Generator (Gemini 3.1 Flash Lite / Ollama / Gateway)"]
    LLM --> Verifier["Post-Gen Citation Verifier (Numeric + Lexical + Semantic Check)"]
    Verifier -- "Verified / Filtered" --> Answer["Cited Answer + Clickable Handbook URLs"]
    Verifier -- "All Claims Unsupported" --> Refuse
```

## Key Design Decisions

1. **Heading-Aware Chunking + Anthropic-Style Contextual Retrieval** (`src/rag_hybrid/ingest/chunker.py`)
   - Tracks Markdown heading stacks (`H1 > H2 > H3 > H4`) while respecting fenced code blocks so `# comments` inside code are never split as sections.
   - Packs paragraphs up to `320` words with `60`-word overlap across chunk boundaries.
   - Builds `contextual_text` containing `[Document: <title> | Section: <breadcrumb> | URL: <url>]` plus the document's opening summary sentence, feeding **both** dense and BM25 indexing while preserving clean `text` for LLM display and citation verification.

2. **Native Qdrant Hybrid Search + Cross-Encoder Reranking** (`src/rag_hybrid/retrieval/searcher.py`)
   - Uses named vectors (`"dense"` Cosine + `"bm25"` IDF sparse) inside a single Qdrant collection.
   - Executes parallel prefetch (`limit=30` per branch) merged natively via Qdrant `FusionQuery(fusion=Fusion.RRF)`, then reranks the top 20 fused candidates using `Xenova/ms-marco-MiniLM-L-6-v2` down to `top_k=6`.

3. **Two-Stage Polite Refusal & Post-Generation Citation Verification** (`src/rag_hybrid/generation/`)
   - **Pre-LLM Gate**: Rejects off-topic queries whose top reranked score falls below calibrated `MIN_RERANK_SCORE`.
   - **LLM Abstention**: System prompt enforces `REFUSE_INSUFFICIENT_EVIDENCE` when retrieved chunks lack sufficient proof.
   - **Claim-Level Verifier** (`verifier.py`): Splits the answer into individual claims, validates that every `[chunk_id]` exists in the retrieved context, checks strict numeric/currency fidelity and content-token/semantic grounding against ONLY the cited chunk, and either **drops** or **flags** unsupported claims.
