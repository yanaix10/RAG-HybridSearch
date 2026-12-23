# Engineering Notes: What Broke & How We Fixed It

This document captures real bugs, failure modes, and architectural bottlenecks encountered while building and benchmarking this Hybrid Search RAG pipeline across 406 real PostHog handbook pages (4,887 chunks).

---

## 1. Self-Closing MDX Regex Over-Capture & Inline Code Stripping

**What broke:** PostHog's public handbook uses MDX components such as `<SmallTeam slug="website" />`, `<SmallTeam slug="blitzscale">Blitzscale team</SmallTeam>`, `<TeamMember name="Eli Kinsey" />`, and `<PrivateLink url="...">label</PrivateLink>`. Our first cleaner ran the paired `<SmallTeam ...>(.*?)</SmallTeam>` regex *before* the self-closing regex. Because `<SmallTeam slug="website" />` ends with `>`, the paired pattern matched the self-closing tag as an opening tag and swallowed everything across multiple lines until the next `</SmallTeam>`, dropping `"website team"` completely. In addition, splitting on inline backtick spans caused `line.rstrip()` to strip spaces right before inline code like `` `<Link>` ``.

**How we fixed it:**
- Replaced inline code spans (`\`...\``) with null-byte placeholders before cleaning, restoring them untouched after Markdown/MDX unwrapping.
- Matched self-closing `<SmallTeam .../>` and `<TeamMember .../>` **before** paired tags, and added a negative lookbehind `(?<!/)>` on opening-tag regexes so self-closing tags can never over-capture.
- Added unit tests in [`tests/test_cleaner_chunker.py`](../tests/test_cleaner_chunker.py) specifically locking down adjacent self-closing + paired MDX tags and fenced code blocks.

---

## 2. Dense-Only Blind Spots vs. Cross-Encoder Refusal Calibration

**What broke:**
- On exact handbook queries containing internal terminology or concise section titles—such as PostHog's `"default alive"` growth rate and `"five rules for fundraising"` (`finance`)—dense-only cosine search (`BAAI/bge-small-en-v1.5`) returned **0 hits** from `finance` in the top 20, while `Qdrant/bm25` surfaced all four relevant `finance` chunks at ranks 1–4.
- Conversely, on fabricated out-of-scope queries that mimic company phrasing (e.g., *"Does PostHog offer a corporate submarine leasing benefit?"*), dense cosine similarity scored **0.767**—higher than several genuine in-domain questions (min **0.731**)! Relying on a dense similarity threshold alone could not separate real policy queries from plausible-sounding nonsense.

**How we fixed it:**
- Combined Qdrant native Dense + BM25 IDF prefetch (`limit=30` each) with `FusionQuery(fusion=Fusion.RRF)`, followed by cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) over the top 20 fused results.
- Calibrated the pre-LLM refusal gate on empirical distributions: in-domain cross-encoder scores ranged from `+0.617` to `+7.849`, whereas the `"submarine leasing"` probe scored `-3.024`. Setting `MIN_RERANK_SCORE=0.0` achieved **100% refusal accuracy (10/10)** on out-of-scope probes while passing **100%** of in-domain queries.

---

## 3. Multi-Section Chunk Fragmentation & Partial Refusal Sentinel Bug

**What broke:** In our first full 50-question evaluation run, `hybrid_rerank` achieved **98.0% Doc Recall@5**, yet end-to-end `Answer Rate` stalled at **78.0% (39/50)**. Inspecting the 11 failed queries revealed two separate bugs:
1. **Mid-answer refusal sentinel:** On two-part questions where one sub-question was present and the second wasn't in the top-6 chunks, the LLM answered Part 1 with valid citations and appended `REFUSE_INSUFFICIENT_EVIDENCE` for Part 2. Because `synthesizer.py` checked `if REFUSAL_SENTINEL in raw_answer:`, it discarded the valid Part 1 answer and marked the entire response `refused=True`.
2. **Heading-chunk splitting:** Neighboring sections of the exact same winning document (e.g., `story-c01` Books vs. `story-c02` Companies, `finance-c01` Default Alive vs. `finance-c02` Fundraising Principles) were split at Markdown headings, and top-6 reranking occasionally surfaced `c02` without `c01`.

**How we fixed it:**
- Updated `synthesizer.py` to treat `REFUSE_INSUFFICIENT_EVIDENCE` as a full refusal **only** when the response starts with it (`raw_answer.startswith(REFUSAL_SENTINEL)`), and updated the system prompt so partial answers keep verified claims cleanly.
- Added `HybridSearcher.expand_neighbors()` to fetch `chunk_index ± 1` adjacent chunks from Qdrant via payload filtering (`doc_id` + `chunk_index`) for the top-3 reranked hits after relevance gating. On our 11-question regression set, this immediately recovered **9 of the 11** failed multi-section queries with verified citations.

---

## 4. Ragas 0.4 Structured Judging Under Free-Tier Rate Limits & Stalls

**What broke:**
- `ragas==0.4.4` legacy `LangchainLLMWrapper(ChatGoogleGenerativeAI(...))` hung on `AnswerRelevancy` (`n>1` candidate calls) and emitted deprecation warnings, while `ragas.llms.llm_factory(..., provider="google")` failed at runtime until `jsonref` was installed for `instructor`'s Gemini schema mapper.
- `google-genai` defaults to no HTTP request timeout, causing `instructor` retries to hang indefinitely when `gemini-3.1-flash-lite` returned intermittent `504 DEADLINE_EXCEEDED` responses, and unpaced parallel workers hit the 15 RPM Free-Tier limit (`429 RESOURCE_EXHAUSTED`).

**How we fixed it:**
- Migrated `eval/run_eval.py` to Ragas 0.4 `collections` metrics (`Faithfulness`, `AnswerRelevancy`) with `llm_factory`, local `FastEmbedRagasEmbedding` (zero embedding API quota), explicit `http_options={"timeout": 25000}`, `asyncio.wait_for(..., timeout=45)`, `retryDelay`-aware backoff, request pacing, and incremental per-sample JSON checkpoints.
