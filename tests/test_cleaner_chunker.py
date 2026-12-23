"""Unit tests for Markdown/MDX document cleaning and heading-aware chunking."""

from __future__ import annotations

from pathlib import Path

from rag_hybrid.ingest.chunker import chunk_document
from rag_hybrid.ingest.loader import (
    build_doc_url,
    clean_markdown,
    load_handbook_documents,
    parse_frontmatter,
)
from rag_hybrid.models import HandbookDocument


def test_clean_markdown_preserves_mdx_semantics_and_code() -> None:
    raw = """---
title: Community Guide
---
import { CalloutBox } from '../../components/CalloutBox'

Contact <TeamMember name="Eli Kinsey" showOnlyFirstName /> or the <SmallTeam slug="website" />.
Also ask <SmallTeam slug="blitzscale">Blitzscale team</SmallTeam> via <PrivateLink url="https://slack.com/1">#team-help</PrivateLink>.
We use the `<Link>` tag inside MDX, e.g.:

```mdx
# Not a heading inside code
<TeamMember name="Sample User" />
```

Read the [team page](/people) for details.
"""
    fm, body = parse_frontmatter(raw)
    assert fm["title"] == "Community Guide"
    cleaned = clean_markdown(body)

    assert "import { CalloutBox }" not in cleaned
    assert "Eli Kinsey" in cleaned
    assert "website team" in cleaned
    assert "Blitzscale team" in cleaned
    assert "#team-help" in cleaned
    assert "`<Link>`" in cleaned
    assert '<TeamMember name="Sample User" />' in cleaned
    assert "Read the team page for details." in cleaned


def test_build_doc_url_handles_index_and_nested_paths() -> None:
    assert build_doc_url(Path("index.md"), "https://posthog.com/handbook") == "https://posthog.com/handbook"
    assert (
        build_doc_url(Path("company/index.mdx"), "https://posthog.com/handbook")
        == "https://posthog.com/handbook/company"
    )
    assert (
        build_doc_url(Path("company/culture.md"), "https://posthog.com/handbook")
        == "https://posthog.com/handbook/company/culture"
    )


def test_heading_chunker_tracks_hierarchy_overlap_and_code_fences() -> None:
    long_para = " ".join(f"word{i}" for i in range(180))
    doc = HandbookDocument(
        doc_id="company-culture",
        title="Culture",
        url="https://posthog.com/handbook/company/culture",
        source_path="company/culture.md",
        summary_prefix="PostHog is an open-source remote company.",
        content=(
            "## Remote Work\n\n"
            "We work across twenty countries with full autonomy.\n\n"
            "### Equipment Budget\n\n"
            "```bash\n# This hash is a bash comment, not a heading\necho hello\n```\n\n"
            f"{long_para}."
        ),
    )

    chunks = chunk_document(doc, max_words=100, overlap_words=20, min_words=5, contextual=True)
    assert len(chunks) >= 3
    assert chunks[0].section == "Culture > Remote Work" if False else chunks[0].section == "Remote Work"
    assert all(c.section == "Remote Work > Equipment Budget" for c in chunks[1:])
    assert any("# This hash is a bash comment" in c.text for c in chunks[1:])
    assert chunks[0].chunk_id == "company-culture-c01"
    assert "[Document: Culture | Section: Remote Work > Equipment Budget" in chunks[1].contextual_text

    # Verify consecutive chunks in oversized paragraph share tail/head overlap.
    words_c2 = set(chunks[2].text.split())
    words_c3 = set(chunks[3].text.split())
    assert len(words_c2 & words_c3) >= 10


def test_real_corpus_loads_over_200_docs_if_downloaded() -> None:
    handbook_dir = Path("data/handbook")
    if not handbook_dir.exists():
        return
    docs = load_handbook_documents(handbook_dir)
    assert len(docs) >= 200
    assert all(d.title and d.url.startswith("https://posthog.com/handbook") for d in docs)
