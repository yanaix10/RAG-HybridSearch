"""Load and clean Markdown/MDX handbook documents with URL/title metadata."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from rag_hybrid.models import HandbookDocument

FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
FENCE_RE = re.compile(r"(```[\s\S]*?```|~~~[\s\S]*?~~~)")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
SMALL_TEAM_SELF_RE = re.compile(r'<SmallTeam\b[^>]*?\bslug=["\']([^"\']+)["\'][^>]*?/>')
SMALL_TEAM_PAIRED_RE = re.compile(r"<SmallTeam\b[^>]*?(?<!/)>(.*?)</SmallTeam>", re.DOTALL)
TEAM_MEMBER_SELF_RE = re.compile(r'<TeamMember\b[^>]*?\bname=["\']([^"\']+)["\'][^>]*?/>')
TEAM_MEMBER_PAIRED_RE = re.compile(r"<TeamMember\b[^>]*?(?<!/)>(.*?)</TeamMember>", re.DOTALL)
PAIRED_TEXT_TAG_RE = re.compile(
    r"<(?:PrivateLink|AppLink|Link|CalloutBox|Tab|Caption|Step|AdvisoryAnchor|a|strong|em|b|i|span|p|div|li|ul|ol|blockquote)\b[^>]*?(?<!/)>(.*?)</(?:PrivateLink|AppLink|Link|CalloutBox|Tab|Caption|Step|AdvisoryAnchor|a|strong|em|b|i|span|p|div|li|ul|ol|blockquote)>",
    re.DOTALL,
)
SELF_CLOSING_JSX_RE = re.compile(r"<[A-Za-z][A-Za-z0-9.]*\b[^>]*/>")
RESIDUAL_HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9.]*\b[^>]*>")
MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
BLANK_LINES_RE = re.compile(r"\n{3,}")


def parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Extract YAML frontmatter dictionary and return (metadata, body)."""
    match = FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text
    yaml_block = match.group(1)
    body = raw_text[match.end() :]
    try:
        parsed = yaml.safe_load(yaml_block) or {}
        if not isinstance(parsed, dict):
            parsed = {}
    except yaml.YAMLError:
        parsed = {}
    return parsed, body


def _clean_non_code_segment(segment: str) -> str:
    """Clean MDX syntax, imports, comments, and Markdown link noise outside code fences."""
    inline_codes: list[str] = []

    def _stash_inline(match: re.Match[str]) -> str:
        token = f"\x00INLINECODE{len(inline_codes)}\x00"
        inline_codes.append(match.group(0))
        return token

    text = INLINE_CODE_RE.sub(_stash_inline, segment)
    text = HTML_COMMENT_RE.sub("", text)

    cleaned_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("import ", "export ")) and (
            " from " in stripped or stripped.startswith("export default") or stripped.startswith("export const")
        ):
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)

    # Convert self-closing team/person components before paired ones so closing tags don't over-capture.
    text = SMALL_TEAM_SELF_RE.sub(lambda m: f"{m.group(1).replace('-', ' ')} team", text)
    text = SMALL_TEAM_PAIRED_RE.sub(lambda m: m.group(1).strip(), text)
    text = TEAM_MEMBER_SELF_RE.sub(lambda m: m.group(1).strip(), text)
    text = TEAM_MEMBER_PAIRED_RE.sub(lambda m: m.group(1).strip(), text)

    # Unwrap nested inline/callout components while preserving prose.
    for _ in range(3):
        updated = PAIRED_TEXT_TAG_RE.sub(lambda m: m.group(1), text)
        if updated == text:
            break
        text = updated

    text = SELF_CLOSING_JSX_RE.sub("", text)
    text = RESIDUAL_HTML_TAG_RE.sub("", text)

    # Strip image embeds; unwrap Markdown links to readable anchor text.
    text = MD_IMAGE_RE.sub(lambda m: m.group(1).strip(), text)
    text = MD_LINK_RE.sub(lambda m: m.group(1).strip(), text)

    # Restore inline code spans intact.
    for idx, code in enumerate(inline_codes):
        text = text.replace(f"\x00INLINECODE{idx}\x00", code)

    # Normalize trailing spaces per line while preserving trailing newline boundary before code fences.
    had_trailing_newline = segment.endswith("\n")
    text = "\n".join(line.rstrip() for line in text.splitlines())
    if had_trailing_newline and not text.endswith("\n"):
        text += "\n"
    text = BLANK_LINES_RE.sub("\n\n", text)
    return text


def clean_markdown(body: str) -> str:
    """Clean Markdown/MDX body while keeping fenced and inline code spans untouched."""
    parts = FENCE_RE.split(body)
    cleaned_parts: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            cleaned_parts.append(part)
        else:
            cleaned_parts.append(_clean_non_code_segment(part))
    return BLANK_LINES_RE.sub("\n\n", "".join(cleaned_parts)).strip()


def build_doc_url(rel_path: Path, base_url: str) -> str:
    """Map relative handbook file path to its canonical public URL."""
    base = base_url.rstrip("/")
    posix = rel_path.with_suffix("").as_posix()
    if posix == "index":
        return base
    if posix.endswith("/index"):
        posix = posix[: -len("/index")]
    return f"{base}/{posix}"


def build_doc_id(rel_path: Path) -> str:
    """Generate a deterministic, URL-safe document slug ID."""
    posix = rel_path.with_suffix("").as_posix()
    if posix.endswith("/index"):
        posix = posix[: -len("/index")]
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", posix).strip("-").lower()
    return slug or "handbook-home"


def _extract_title(frontmatter: dict[str, Any], body: str, rel_path: Path) -> str:
    """Determine document title from frontmatter, first H1 heading, or filename."""
    fm_title = frontmatter.get("title")
    if isinstance(fm_title, str) and fm_title.strip():
        return fm_title.strip()
    for line in body.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    stem = rel_path.parent.name if rel_path.stem == "index" else rel_path.stem
    return stem.replace("-", " ").replace("_", " ").title() or "Handbook"


def _extract_summary_prefix(cleaned_body: str, max_words: int = 45) -> str:
    """Extract the opening non-heading paragraph as a concise document intro prefix."""
    for para in cleaned_body.split("\n\n"):
        stripped = para.strip().lstrip(">").strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("```") or stripped.startswith("|"):
            continue
        words = stripped.split()
        if len(words) < 6:
            continue
        if len(words) > max_words:
            return " ".join(words[:max_words]) + "..."
        return stripped
    return ""


def load_handbook_documents(
    docs_dir: Path,
    base_url: str = "https://posthog.com/handbook",
) -> list[HandbookDocument]:
    """Load and clean all non-snippet Markdown/MDX documents under docs_dir."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    files = sorted(list(docs_dir.rglob("*.md")) + list(docs_dir.rglob("*.mdx")))
    documents: list[HandbookDocument] = []

    for path in files:
        rel_path = path.relative_to(docs_dir)
        # Skip partial snippet files (prefixed with '_' such as _snippets/*).
        if any(part.startswith("_") for part in rel_path.parts):
            continue

        raw_text = path.read_text(encoding="utf-8", errors="ignore")
        frontmatter, body = parse_frontmatter(raw_text)
        cleaned = clean_markdown(body)
        if not cleaned or len(cleaned.split()) < 10:
            continue

        title = _extract_title(frontmatter, cleaned, rel_path)
        doc_id = build_doc_id(rel_path)
        url = build_doc_url(rel_path, base_url)
        summary_prefix = _extract_summary_prefix(cleaned)

        documents.append(
            HandbookDocument(
                doc_id=doc_id,
                title=title,
                url=url,
                source_path=rel_path.as_posix(),
                content=cleaned,
                summary_prefix=summary_prefix,
            )
        )

    return documents
