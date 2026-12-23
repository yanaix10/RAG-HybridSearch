"""Load and clean Markdown, MDX, HTML, PDF, and plain-text documents with URL/title metadata."""

from __future__ import annotations

import io
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import yaml

from rag_hybrid.models import HandbookDocument

SUPPORTED_EXTENSIONS = (".md", ".mdx", ".html", ".htm", ".txt", ".pdf")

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


def build_section_anchor(section: str, title: str = "") -> str:
    """Convert the leaf heading in a breadcrumb section path into a URL anchor slug."""
    leaf = section.split(" > ")[-1].strip()
    if not leaf or leaf.lower() == title.strip().lower() or leaf.lower() == "document":
        return ""
    slug = re.sub(r"[^a-z0-9\s-]", "", leaf.lower())
    slug = re.sub(r"\s+", "-", slug.strip())
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    return slug


def build_section_url(url: str, section: str, title: str = "") -> str:
    """Append a normalized #section-anchor fragment when the chunk belongs to a subsection."""
    if not url or "#" in url:
        return url
    anchor = build_section_anchor(section, title=title)
    return f"{url}#{anchor}" if anchor else url


class _HTMLToMarkdownParser(HTMLParser):
    """Lightweight stdlib HTML-to-Markdown converter preserving headings, lists, and code."""

    _SKIP_TAGS = {"script", "style", "noscript", "nav", "footer", "svg"}
    _HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
    _BLOCK_TAGS = {"p", "div", "section", "article", "blockquote", "tr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._in_title = False
        self._in_pre = False
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = True
        elif t in self._HEADING_TAGS:
            self._parts.append(f"\n\n{'#' * self._HEADING_TAGS[t]} ")
        elif t == "li":
            self._parts.append("\n- ")
        elif t == "pre":
            self._in_pre = True
            self._parts.append("\n\n```\n")
        elif t == "br":
            self._parts.append("\n")
        elif t in self._BLOCK_TAGS:
            self._parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = False
        elif t == "pre" and self._in_pre:
            self._in_pre = False
            self._parts.append("\n```\n\n")
        elif t in self._HEADING_TAGS or t in self._BLOCK_TAGS:
            self._parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title += data
            return
        if self._in_pre:
            self._parts.append(data)
        else:
            collapsed = re.sub(r"[ \t\r\n]+", " ", data)
            if collapsed:
                self._parts.append(collapsed)

    def markdown(self) -> str:
        raw = "".join(self._parts)
        return BLANK_LINES_RE.sub("\n\n", raw).strip()


def clean_html(raw_html: str) -> tuple[str, str]:
    """Extract (page_title, cleaned_markdown) from an HTML document."""
    parser = _HTMLToMarkdownParser()
    parser.feed(raw_html)
    parser.close()
    md = clean_markdown(parser.markdown())
    return parser.title.strip(), md


def extract_pdf_markdown(pdf_bytes: bytes) -> str:
    """Extract text page-by-page from PDF bytes formatted with Markdown page headings."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    sections: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        normalized = re.sub(r"\n{3,}", "\n\n", text)
        sections.append(f"## Page {page_num}\n\n{normalized}")
    return "\n\n".join(sections).strip()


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


def load_document_from_bytes(
    rel_path: Path,
    raw_bytes: bytes,
    *,
    base_url: str = "https://posthog.com/handbook",
    title_override: str | None = None,
    url_override: str | None = None,
) -> HandbookDocument | None:
    """Clean and normalize a single Markdown, MDX, HTML, PDF, or plain-text document."""
    ext = rel_path.suffix.lower()
    frontmatter: dict[str, Any] = {}
    html_title = ""

    if ext in (".md", ".mdx"):
        raw_text = raw_bytes.decode("utf-8", errors="ignore")
        frontmatter, body = parse_frontmatter(raw_text)
        cleaned = clean_markdown(body)
    elif ext in (".html", ".htm"):
        raw_html = raw_bytes.decode("utf-8", errors="ignore")
        html_title, cleaned = clean_html(raw_html)
    elif ext == ".pdf":
        cleaned = extract_pdf_markdown(raw_bytes)
    elif ext == ".txt":
        cleaned = BLANK_LINES_RE.sub("\n\n", raw_bytes.decode("utf-8", errors="ignore")).strip()
    else:
        raise ValueError(f"Unsupported document extension '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}")

    if not cleaned or len(cleaned.split()) < 10:
        return None

    title = (title_override or "").strip() or html_title or _extract_title(frontmatter, cleaned, rel_path)
    doc_id = build_doc_id(rel_path)
    url = (url_override or "").strip() or build_doc_url(rel_path, base_url)
    summary_prefix = _extract_summary_prefix(cleaned)

    return HandbookDocument(
        doc_id=doc_id,
        title=title,
        url=url,
        source_path=rel_path.as_posix(),
        content=cleaned,
        summary_prefix=summary_prefix,
    )


def load_handbook_documents(
    docs_dir: Path,
    base_url: str = "https://posthog.com/handbook",
) -> list[HandbookDocument]:
    """Load and clean all supported Markdown/MDX/HTML/PDF/text documents under docs_dir."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    files = sorted(
        path
        for path in docs_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    documents: list[HandbookDocument] = []

    for path in files:
        rel_path = path.relative_to(docs_dir)
        # Skip partial snippet files (prefixed with '_' such as _snippets/*).
        if any(part.startswith("_") for part in rel_path.parts):
            continue

        doc = load_document_from_bytes(rel_path, path.read_bytes(), base_url=base_url)
        if doc is not None:
            documents.append(doc)

    return documents


load_documents = load_handbook_documents
