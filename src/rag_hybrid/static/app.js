const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function cleanSnippet(text, maxLen = 170) {
  const cleaned = String(text ?? "")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/__([^_]+)__/g, "$1")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/\|?-{2,}\|?/g, " ")
    .replace(/\|/g, " ")
    .replace(/[\u{1F300}-\u{1FAFF}\u2600-\u27BF]/gu, "")
    .replace(/\s+/g, " ")
    .trim();
  if (cleaned.length <= maxLen) return cleaned;
  return `${cleaned.slice(0, maxLen).trim()}...`;
}

function formatInlineMarkdown(escapedText) {
  let out = escapedText
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
  return out.replace(/\[([A-Za-z0-9_.:-]+(?:\s*,\s*[A-Za-z0-9_.:-]+)*)\]/g, (match, group) => {
    if (group.startsWith("UNVERIFIED")) {
      return `<span class="badge badge-red">${match}</span>`;
    }
    return group
      .split(",")
      .map((id) => {
        const clean = id.trim();
        return `<a href="#src-${escapeHtml(clean)}" class="cite-pill" data-cid="${escapeHtml(clean)}">${escapeHtml(clean)}</a>`;
      })
      .join(" ");
  });
}

function renderAnswerHtml(text) {
  const lines = String(text ?? "").split(/\r?\n/);
  const blocks = [];
  let listItems = [];

  const flushList = () => {
    if (listItems.length) {
      blocks.push(`<ul>${listItems.map((li) => `<li>${li}</li>`).join("")}</ul>`);
      listItems = [];
    }
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushList();
      continue;
    }
    const bulletMatch = trimmed.match(/^(?:[-*+]|\d+[.)])\s+(.+)$/);
    if (bulletMatch) {
      listItems.push(formatInlineMarkdown(escapeHtml(bulletMatch[1])));
    } else {
      flushList();
      blocks.push(`<p>${formatInlineMarkdown(escapeHtml(trimmed))}</p>`);
    }
  }
  flushList();
  return blocks.join("");
}

const STATUS_ICONS = {
  ok: '<svg class="status-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>',
  warn: '<svg class="status-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>',
  err: '<svg class="status-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/></svg>',
  neutral: '<svg class="status-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.1 2.182a10 10 0 0 1 3.8 0"/><path d="M13.9 21.818a10 10 0 0 1-3.8 0"/><path d="M17.609 3.721a10 10 0 0 1 2.69 2.7"/><path d="M2.182 13.9a10 10 0 0 1 0-3.8"/><path d="M20.279 17.609a10 10 0 0 1-2.7 2.69"/><path d="M21.818 10.1a10 10 0 0 1 0 3.8"/><path d="M3.721 6.391a10 10 0 0 1 2.7-2.69"/><path d="M6.391 20.279a10 10 0 0 1-2.69-2.7"/></svg>',
};

function setHealthTag(variant, label) {
  const badge = $("#health-badge");
  badge.className = `status-pill status-${variant}`;
  badge.innerHTML = `${STATUS_ICONS[variant] || ""}<span>${escapeHtml(label)}</span>`;
}

async function refreshHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.status === "ok") {
      setHealthTag("ok", `Indexed · ${Number(data.chunks_indexed).toLocaleString()}`);
    } else {
      setHealthTag("warn", "Not Indexed · 0");
    }
  } catch {
    setHealthTag("err", "API Offline");
  }
}

const tabHoverIndicator = $("#tab-hover-indicator");
const tabActiveIndicator = $("#tab-active-indicator");

function syncActiveTabIndicator(el) {
  if (!el || !tabActiveIndicator) return;
  tabActiveIndicator.style.left = `${el.offsetLeft}px`;
  tabActiveIndicator.style.width = `${el.offsetWidth}px`;
}

$$(".tab").forEach((btn) => {
  btn.addEventListener("mouseenter", () => {
    if (!tabHoverIndicator) return;
    tabHoverIndicator.style.left = `${btn.offsetLeft}px`;
    tabHoverIndicator.style.width = `${btn.offsetWidth}px`;
    tabHoverIndicator.style.opacity = "1";
  });

  btn.addEventListener("mouseleave", () => {
    if (tabHoverIndicator) tabHoverIndicator.style.opacity = "0";
  });

  btn.addEventListener("click", () => {
    $$(".tab").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    $$(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    syncActiveTabIndicator(btn);
    $(`#tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "eval") loadEval();
  });
});

requestAnimationFrame(() => syncActiveTabIndicator($(".tab.active")));
window.addEventListener("resize", () => syncActiveTabIndicator($(".tab.active")));

function formatProviderLabel(rawProvider) {
  if (!rawProvider) return "";
  if (rawProvider === "retrieval_gate") return "Retrieval Gate";
  if (rawProvider.startsWith("gemini:")) {
    const model = rawProvider.slice("gemini:".length).replace(/^gemini-/i, "");
    return `Gemini ${model.replaceAll("-", " ").replace(/\bflash lite\b/i, "Flash Lite")}`;
  }
  return rawProvider;
}

$$(".sample-link").forEach((btn) => {
  btn.addEventListener("click", () => {
    $("#question-input").value = btn.dataset.q;
    $("#ask-form").requestSubmit();
  });
});

$("#ask-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("#question-input").value.trim();
  if (!question) return;

  $("#qa-loading").classList.remove("hidden");
  $("#qa-error").classList.add("hidden");
  $("#qa-results").classList.add("hidden");
  $("#ask-btn").disabled = true;
  $$(".sample-link").forEach((b) => (b.disabled = true));

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        mode: "hybrid_rerank",
        citation_mode: "drop",
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Request failed (${res.status})`);
    }
    const data = await res.json();
    renderAskResponse(data);
  } catch (err) {
    $("#qa-error").textContent = err.message;
    $("#qa-error").classList.remove("hidden");
  } finally {
    $("#qa-loading").classList.add("hidden");
    $("#ask-btn").disabled = false;
    $$(".sample-link").forEach((b) => (b.disabled = false));
  }
});

function formatAuditClaim(rawClaim) {
  const cleaned = String(rawClaim ?? "").replace(/\s+([.,!?;:])/g, "$1").trim();
  return formatInlineMarkdown(escapeHtml(cleaned));
}

function renderAskResponse(data) {
  const vBadge = $("#verification-badge");
  if (data.refused) {
    vBadge.className = "badge badge-red";
    vBadge.textContent = "Refused — Insufficient Handbook Evidence";
  } else if (data.verification_status === "verified") {
    vBadge.className = "badge badge-green";
    vBadge.textContent = `Verified · ${data.verified_claim_count}/${data.total_claim_count} claims grounded`;
  } else if (data.verification_status === "partially_filtered") {
    vBadge.className = "badge badge-amber";
    vBadge.textContent = `Filtered · ${data.dropped_claim_count} unsupported claim(s) dropped`;
  } else {
    vBadge.className = "badge badge-amber";
    vBadge.textContent = `Flagged · ${data.verified_claim_count}/${data.total_claim_count} verified`;
  }

  $("#provider-badge").textContent = formatProviderLabel(data.llm_provider_used);
  $("#answer-body").innerHTML = renderAnswerHtml(data.answer);

  const lat = data.latency_ms || {};
  const timingParts = [];
  if (data.cache_hit && data.cache_hit !== "none") {
    const simText =
      data.cache_similarity && data.cache_hit === "semantic"
        ? ` (${Number(data.cache_similarity).toFixed(2)})`
        : "";
    timingParts.push(`<span>Cache: <strong>${escapeHtml(data.cache_hit)}${simText}</strong></span>`);
  }
  if (lat.total_ms !== undefined) timingParts.push(`<span>Total: <strong>${escapeHtml(lat.total_ms)} ms</strong></span>`);
  if (lat.retrieve_ms !== undefined) timingParts.push(`<span>Retrieval: <strong>${escapeHtml(lat.retrieve_ms)} ms</strong></span>`);
  if (lat.generate_ms !== undefined) timingParts.push(`<span>Generation: <strong>${escapeHtml(lat.generate_ms)} ms</strong></span>`);
  $("#latency-strip").innerHTML = timingParts.join("");

  const audits = data.claim_audits || [];
  $("#audit-summary").textContent = audits.length
    ? `${data.verified_claim_count} of ${data.total_claim_count} claims verified`
    : data.refusal_reason || "No claims checked";

  const checkIcon = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>';
  const errIcon = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/></svg>';

  $("#audit-list").innerHTML = audits.length
    ? audits
        .map((a) => {
          const isKept = a.action === "kept";
          const sourceLinks = a.cited_chunk_ids.length
            ? a.cited_chunk_ids
                .map(
                  (cid) =>
                    `<a href="#src-${escapeHtml(cid)}" class="cite-pill" data-cid="${escapeHtml(cid)}">${escapeHtml(cid)}</a>`
                )
                .join("")
            : '<span class="audit-overlap">No source</span>';

          return `
      <div class="audit-item ${escapeHtml(a.action)}">
        <div class="audit-header">
          <div class="audit-badges">
            <span class="audit-pill ${isKept ? "audit-pill-ok" : "audit-pill-err"}">
              ${isKept ? checkIcon : errIcon}
              <span>${escapeHtml(isKept ? "Verified" : a.action === "dropped" ? "Dropped" : "Flagged")}</span>
            </span>
            <span class="audit-overlap">${(a.overlap_score * 100).toFixed(0)}% match</span>
          </div>
          <div class="audit-sources">${sourceLinks}</div>
        </div>
        <div class="audit-claim">${formatAuditClaim(a.claim)}</div>
        ${!isKept && a.reason ? `<div class="audit-reason">${escapeHtml(a.reason)}</div>` : ""}
        ${
          a.evidence_snippet
            ? `<details class="audit-details"><summary>View matched passage</summary><div class="evidence-quote">"${escapeHtml(cleanSnippet(a.evidence_snippet, 240))}"</div></details>`
            : ""
        }
      </div>`;
        })
        .join("")
    : `<div class="meta-text">${escapeHtml(data.refusal_reason || "No statements required verification.")}</div>`;

  const sources = data.sources || [];
  $("#sources-count").textContent = `${sources.length} passages`;
  $("#sources-list").innerHTML = sources
    .map((s, idx) => {
      const rankMoved = s.pre_rerank_rank && s.pre_rerank_rank !== idx + 1;
      return `
    <div id="src-${escapeHtml(s.chunk_id)}" class="source-card">
      <div class="source-top">
        <a class="source-title" href="${escapeHtml(s.section_url || s.url)}" target="_blank" rel="noopener">${escapeHtml(s.title)}</a>
        <div class="source-badges">
          ${rankMoved ? `<span class="rank-shift">RRF #${s.pre_rerank_rank} &rarr; #${idx + 1}</span>` : ""}
          <span class="source-score">${s.rerank_score !== null ? `rerank ${s.rerank_score}` : `score ${s.score}`}</span>
        </div>
      </div>
      <div class="source-section">${escapeHtml(s.section)}</div>
      <div class="source-preview">${escapeHtml(cleanSnippet(s.text, 150))}</div>
      <details class="source-details">
        <summary>Full passage · <span class="source-id">${escapeHtml(s.chunk_id)}</span></summary>
        <div class="source-text">${escapeHtml(s.text)}</div>
      </details>
    </div>`;
    })
    .join("");

  $$(".cite-pill").forEach((el) => {
    el.addEventListener("click", (evt) => {
      evt.preventDefault();
      $$(".source-card").forEach((c) => c.classList.remove("highlight"));
      const target = document.getElementById(`src-${el.dataset.cid}`);
      if (target) {
        target.classList.add("highlight");
        target.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
  });

  $("#qa-results").classList.remove("hidden");
}

$("#compare-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("#compare-input").value.trim();
  if (!question) return;
  $("#compare-loading").classList.remove("hidden");
  $("#compare-grid").innerHTML = "";
  $("#compare-btn").disabled = true;

  try {
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: 5 }),
    });
    const data = await res.json();
    const columns = [
      { key: "dense", title: "Dense Vector (Baseline)", featured: false },
      { key: "bm25", title: "BM25 Keyword", featured: false },
      { key: "hybrid_rrf", title: "Hybrid (RRF)", featured: false },
      { key: "hybrid_rerank", title: "Hybrid + Rerank (Production)", featured: true },
    ];
    $("#compare-grid").innerHTML = columns
      .map(({ key, title, featured }) => {
        const items = data[key] || [];
        return `
        <div class="compare-col ${featured ? "compare-featured" : ""}">
          <div class="compare-col-header">
            <h3>${title}</h3>
            ${featured ? '<span class="badge badge-blue">Active</span>' : ""}
          </div>
          ${items
            .map(
              (c, idx) => `
            <div class="compare-item">
              <div class="source-top">
                <a class="source-title" href="${escapeHtml(c.url)}" target="_blank" rel="noopener">#${idx + 1} ${escapeHtml(c.title)}</a>
                <div class="source-badges">
                  ${c.pre_rerank_rank && c.pre_rerank_rank !== idx + 1 ? `<span class="rank-shift">RRF #${c.pre_rerank_rank} &rarr; #${idx + 1}</span>` : ""}
                  <span class="source-score">${c.score.toFixed(3)}</span>
                </div>
              </div>
              <div class="source-section">${escapeHtml(c.section)}</div>
              <div class="source-preview">${escapeHtml(cleanSnippet(c.text, 145))}</div>
            </div>`
            )
            .join("")}
        </div>`;
      })
      .join("");
  } finally {
    $("#compare-loading").classList.add("hidden");
    $("#compare-btn").disabled = false;
  }
});

async function loadEval() {
  const container = $("#eval-container");
  try {
    const res = await fetch("/api/eval");
    const data = await res.json();
    if (!data.available) {
      container.innerHTML = `<div class="panel"><h2>Benchmark Metrics Not Available</h2><p class="meta-text">Run <code>make eval</code> or <code>.venv/bin/python eval/run_eval.py</code> to populate the 50-question evaluation report.</p></div>`;
      return;
    }

    const ret = data.retrieval_comparison || {};
    const dense = ret.dense || {};
    const bm25 = ret.bm25 || {};
    const rrf = ret.hybrid_rrf || {};
    const rerank = ret.hybrid_rerank || {};
    const ragas = data.ragas || {};
    const guard = data.guardrails || {};
    const byMode = data.guardrails_by_mode || {};

    const pct = (v) => (v !== undefined && v !== null ? `${(v * 100).toFixed(1)}%` : "—");
    const num = (v) => (v !== undefined && v !== null ? v.toFixed(3) : "—");

    container.innerHTML = `
      <div class="eval-grid">
        <div class="metric-card">
          <div class="metric-label">Doc Recall@5 (50 Questions)</div>
          <div class="metric-value">${pct(rerank.doc_recall_at_5)}</div>
          <div class="metric-delta">vs Dense-only ${pct(dense.doc_recall_at_5)} (+${((rerank.doc_recall_at_5 - dense.doc_recall_at_5) * 100).toFixed(1)} pts)</div>
        </div>
        <div class="metric-card">
          <div class="metric-label">In-Domain Answer Rate</div>
          <div class="metric-value">${pct(guard.answer_rate)}</div>
          <div class="metric-delta">vs Dense-only ${pct(byMode.dense?.answer_rate)} (+${(((guard.answer_rate ?? 0) - (byMode.dense?.answer_rate ?? 0)) * 100).toFixed(1)} pts)</div>
        </div>
        <div class="metric-card">
          <div class="metric-label">Ragas Answer Relevance</div>
          <div class="metric-value">${num(ragas.hybrid_rerank?.answer_relevancy)}</div>
          <div class="metric-delta">vs Dense-only ${num(ragas.dense?.answer_relevancy)} (+${((ragas.hybrid_rerank?.answer_relevancy ?? 0) - (ragas.dense?.answer_relevancy ?? 0)).toFixed(3)})</div>
        </div>
        <div class="metric-card">
          <div class="metric-label">Ragas Faithfulness</div>
          <div class="metric-value">${num(ragas.hybrid_rerank?.faithfulness)}</div>
          <div class="metric-delta">${guard.verified_claims ?? 0}/${guard.total_claims ?? 0} claims verified (${pct(guard.citation_verified_rate)})</div>
        </div>
        <div class="metric-card">
          <div class="metric-label">Out-of-Scope Refusal</div>
          <div class="metric-value">${pct(guard.refusal_accuracy)}</div>
          <div class="metric-delta">${data.refusal_probes?.refused_count ?? 10}/${data.refusal_probes?.total_probes ?? 10} off-topic probes rejected</div>
        </div>
      </div>

      <div class="table-wrap">
        <table class="eval-table">
          <thead>
            <tr>
              <th>Retrieval Pipeline</th>
              <th>Recall@1</th>
              <th>Recall@5</th>
              <th>MRR@5</th>
              <th>NDCG@5</th>
              <th>Answer Rate</th>
              <th>Ragas Faithfulness</th>
              <th>Ragas Relevance</th>
              <th>P50 Retrieval</th>
            </tr>
          </thead>
          <tbody>
            ${[
              ["Dense Only (Before)", dense, ragas.dense, byMode.dense, false],
              ["BM25 Keyword Only", bm25, null, null, false],
              ["Hybrid (Dense + BM25 RRF)", rrf, ragas.hybrid_rrf, null, false],
              ["Hybrid + RRF + Rerank (After)", rerank, ragas.hybrid_rerank, byMode.hybrid_rerank, true],
            ]
              .map(
                ([label, r, g, gm, hi]) => `
              <tr class="${hi ? "row-highlight" : ""}">
                <td><strong>${label}</strong></td>
                <td>${pct(r?.doc_recall_at_1)}</td>
                <td>${pct(r?.doc_recall_at_5)}</td>
                <td>${num(r?.mrr_at_5)}</td>
                <td>${num(r?.ndcg_at_5)}</td>
                <td>${pct(gm?.answer_rate)}</td>
                <td>${num(g?.faithfulness)}</td>
                <td>${num(g?.answer_relevancy)}</td>
                <td>${r?.p50_latency_ms ? `${r.p50_latency_ms.toFixed(1)} ms` : "—"}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>
    `;
  } catch (err) {
    container.innerHTML = `<div class="state-banner state-error">Failed to load evaluation metrics: ${escapeHtml(err.message)}</div>`;
  }
}

$("#ingest-form")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = $("#ingest-file");
  const file = fileInput?.files?.[0];
  if (!file) return;

  const btn = $("#ingest-btn");
  const statusEl = $("#reindex-status");
  btn.disabled = true;
  btn.textContent = "Uploading...";
  statusEl.textContent = `Chunking and indexing ${file.name}...`;
  statusEl.classList.remove("hidden");

  try {
    const body = new FormData();
    body.append("file", file);
    const res = await fetch("/api/ingest", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    await refreshHealth();
    fileInput.value = "";
    statusEl.textContent = `Indexed "${data.title}" (${data.chunks_indexed} chunks, ${data.points_in_collection} total points in collection) in ${data.elapsed_seconds}s.`;
  } catch (err) {
    statusEl.textContent = `Upload error: ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Upload & Index";
  }
});

$("#reindex-btn").addEventListener("click", async () => {
  const confirmed = window.confirm(
    "Rebuilding the full Qdrant index re-embeds all documents on disk (~6 minutes on CPU). Continue?"
  );
  if (!confirmed) return;

  const btn = $("#reindex-btn");
  const statusEl = $("#reindex-status");
  btn.disabled = true;
  btn.textContent = "Rebuilding...";
  statusEl.textContent = "Re-indexing corpus from disk...";
  statusEl.classList.remove("hidden");

  try {
    const res = await fetch("/api/reindex", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ recreate: true }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Re-index failed");
    await refreshHealth();
    statusEl.textContent = `Completed: ${data.docs_loaded} docs, ${data.chunks_indexed} chunks indexed in ${data.elapsed_seconds}s.`;
    btn.textContent = "Rebuild Index";
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
    btn.textContent = "Rebuild Index";
  } finally {
    btn.disabled = false;
  }
});

refreshHealth();
