"""Heading-aware Markdown chunker with overlap and contextual enrichment."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag_hybrid.models import DocumentChunk, HandbookDocument

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
FENCE_TOGGLE_RE = re.compile(r"^\s*(```|~~~)")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class _SectionBlock:
    section_path: str
    content: str


def split_by_headings(doc: HandbookDocument) -> list[_SectionBlock]:
    """Split document Markdown into sections while preserving code blocks and heading hierarchy."""
    lines = doc.content.splitlines()
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    sections: list[_SectionBlock] = []
    in_fence = False

    def current_section_label() -> str:
        if not heading_stack:
            return doc.title
        return " > ".join(h for _, h in heading_stack)

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.append(_SectionBlock(section_path=current_section_label(), content=text))
        buffer.clear()

    for line in lines:
        if FENCE_TOGGLE_RE.match(line):
            in_fence = not in_fence
            buffer.append(line)
            continue

        if not in_fence:
            heading_match = HEADING_RE.match(line)
            if heading_match:
                flush()
                level = len(heading_match.group(1))
                title_text = heading_match.group(2).strip().rstrip("#").strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title_text))
                continue

        buffer.append(line)

    flush()
    return sections


def _split_oversized_paragraph(para: str, max_words: int, overlap_words: int) -> list[str]:
    """Split a long paragraph along sentence/word boundaries with overlap."""
    sentences = SENTENCE_SPLIT_RE.split(para.strip())
    if len(sentences) == 1:
        words = para.split()
        step = max(1, max_words - overlap_words)
        chunks: list[str] = []
        for start in range(0, len(words), step):
            piece = " ".join(words[start : start + max_words])
            if piece:
                chunks.append(piece)
            if start + max_words >= len(words):
                break
        return chunks

    chunks = []
    current_sents: list[str] = []
    current_words = 0

    for sent in sentences:
        sent_words = len(sent.split())
        if sent_words > max_words:
            if current_sents:
                chunks.append(" ".join(current_sents))
                current_sents = []
                current_words = 0
            chunks.extend(_split_oversized_paragraph(sent, max_words, overlap_words))
            continue

        if current_words + sent_words > max_words and current_sents:
            chunks.append(" ".join(current_sents))
            # Retain trailing sentences up to overlap_words for context continuity.
            overlap_sents: list[str] = []
            overlap_count = 0
            for prev in reversed(current_sents):
                w = len(prev.split())
                if overlap_count + w > overlap_words and overlap_sents:
                    break
                overlap_sents.insert(0, prev)
                overlap_count += w
            current_sents = overlap_sents
            current_words = overlap_count

        current_sents.append(sent)
        current_words += sent_words

    if current_sents:
        chunks.append(" ".join(current_sents))
    return chunks


def _pack_paragraphs_with_overlap(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Pack paragraphs inside a section into bounded chunks with trailing word overlap."""
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for para in raw_paras:
        if len(para.split()) > max_words:
            units.extend(_split_oversized_paragraph(para, max_words, overlap_words))
        else:
            units.append(para)

    if not units:
        return []

    packed: list[str] = []
    current_units: list[str] = []
    current_words = 0

    for unit in units:
        unit_words = len(unit.split())
        if current_words + unit_words > max_words and current_units:
            packed.append("\n\n".join(current_units))
            # Carry tail overlap words into next chunk.
            tail_words = " ".join(current_units).split()[-overlap_words:] if overlap_words > 0 else []
            if tail_words and unit_words + len(tail_words) <= max_words:
                overlap_text = " ".join(tail_words)
                current_units = [overlap_text, unit]
                current_words = len(tail_words) + unit_words
            else:
                current_units = [unit]
                current_words = unit_words
        else:
            current_units.append(unit)
            current_words += unit_words

    if current_units:
        packed.append("\n\n".join(current_units))

    return packed


def _build_contextual_text(
    doc: HandbookDocument,
    section: str,
    chunk_text: str,
    is_opening_chunk: bool,
    contextual: bool,
) -> str:
    """Create Anthropic-style contextualized text for both dense and BM25 indexing."""
    if not contextual:
        return chunk_text

    header = f"[Document: {doc.title} | Section: {section} | URL: {doc.url}]"
    if not is_opening_chunk and doc.summary_prefix:
        return f"{header}\nContext: {doc.summary_prefix}\n\n{chunk_text}"
    return f"{header}\n\n{chunk_text}"


def chunk_document(
    doc: HandbookDocument,
    max_words: int = 320,
    overlap_words: int = 60,
    min_words: int = 12,
    contextual: bool = True,
) -> list[DocumentChunk]:
    """Chunk a handbook document by headings with overlap and contextual metadata."""
    sections = split_by_headings(doc)
    raw_chunks: list[tuple[str, str]] = []

    for sec in sections:
        pieces = _pack_paragraphs_with_overlap(sec.content, max_words=max_words, overlap_words=overlap_words)
        for piece in pieces:
            wc = len(piece.split())
            if wc < min_words and raw_chunks:
                # Merge tiny trailing fragments into the preceding chunk if within reasonable bounds.
                prev_sec, prev_text = raw_chunks[-1]
                if len(prev_text.split()) + wc <= max_words + 60:
                    raw_chunks[-1] = (prev_sec, f"{prev_text}\n\n{piece}")
                    continue
            raw_chunks.append((sec.section_path, piece))

    if not raw_chunks and doc.content.strip():
        raw_chunks.append((doc.title, doc.content.strip()))

    chunks: list[DocumentChunk] = []
    for idx, (section, text) in enumerate(raw_chunks, start=1):
        word_count = len(text.split())
        if word_count < min_words and len(raw_chunks) > 1:
            continue
        chunk_id = f"{doc.doc_id}-c{idx:02d}"
        contextual_text = _build_contextual_text(
            doc=doc,
            section=section,
            chunk_text=text,
            is_opening_chunk=(idx == 1),
            contextual=contextual,
        )
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                doc_id=doc.doc_id,
                title=doc.title,
                url=doc.url,
                section=section,
                source_path=doc.source_path,
                chunk_index=idx,
                word_count=word_count,
                text=text,
                contextual_text=contextual_text,
            )
        )
    return chunks


def chunk_documents(
    docs: list[HandbookDocument],
    max_words: int = 320,
    overlap_words: int = 60,
    min_words: int = 12,
    contextual: bool = True,
) -> list[DocumentChunk]:
    """Chunk a list of documents into flat DocumentChunk records."""
    all_chunks: list[DocumentChunk] = []
    for doc in docs:
        all_chunks.extend(
            chunk_document(
                doc,
                max_words=max_words,
                overlap_words=overlap_words,
                min_words=min_words,
                contextual=contextual,
            )
        )
    return all_chunks
