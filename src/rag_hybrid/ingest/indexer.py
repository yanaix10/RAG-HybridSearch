"""Qdrant client factory, hybrid schema management, and one-command re-indexing."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from qdrant_client import QdrantClient, models

from rag_hybrid.config import Settings, get_settings
from rag_hybrid.ingest.chunker import chunk_documents
from rag_hybrid.ingest.loader import load_document_from_bytes, load_handbook_documents
from rag_hybrid.models import DocumentChunk, HandbookDocument
from rag_hybrid.retrieval.embedder import HybridEmbedder, get_embedder


@dataclass
class IndexSummary:
    """Summary metrics from an ingestion / re-indexing run."""

    docs_loaded: int
    chunks_indexed: int
    collection_name: str
    recreated: bool
    elapsed_seconds: float
    points_in_collection: int


def create_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    """Create a QdrantClient supporting remote HTTP/gRPC or local disk mode."""
    cfg = settings or get_settings()
    url = cfg.qdrant_url.strip()
    if url in (":memory:", "memory"):
        return QdrantClient(location=":memory:")
    if url in (":local:", "local"):
        cfg.qdrant_local_path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(cfg.qdrant_local_path))
    if url and "://" not in url:
        scheme = "https" if ("onrender.com" in url or "qdrant.io" in url) else "http"
        url = f"{scheme}://{url}"
    parsed = urlparse(url)
    kwargs: dict[str, object] = {"url": url, "api_key": cfg.qdrant_api_key or None, "timeout": 60}
    if parsed.scheme == "https" and parsed.port is None:
        # Render / reverse-proxied HTTPS URLs listen on 443 rather than Qdrant's default 6333.
        kwargs["port"] = 443
    return QdrantClient(**kwargs)


def chunk_point_id(chunk_id: str) -> str:
    """Generate a deterministic UUID string for idempotent Qdrant point upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"rag-hybrid:{chunk_id}"))


def ensure_hybrid_collection(
    client: QdrantClient,
    collection_name: str,
    dense_dim: int,
    recreate: bool = False,
) -> None:
    """Create or recreate Qdrant collection with named dense + BM25 IDF sparse vectors."""
    exists = client.collection_exists(collection_name)
    if exists and recreate:
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=dense_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        payload_indexes = {
            "doc_id": models.PayloadSchemaType.KEYWORD,
            "title": models.PayloadSchemaType.KEYWORD,
            "section": models.PayloadSchemaType.KEYWORD,
            "chunk_index": models.PayloadSchemaType.INTEGER,
        }
        for field_name, field_schema in payload_indexes.items():
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )


def upsert_chunks(
    client: QdrantClient,
    embedder: HybridEmbedder,
    collection_name: str,
    chunks: list[DocumentChunk],
    batch_size: int = 64,
    show_progress: bool = False,
) -> int:
    """Embed and upsert document chunks into Qdrant in batches."""
    total = 0
    total_chunks = len(chunks)
    for start in range(0, total_chunks, batch_size):
        batch = chunks[start : start + batch_size]
        texts = [c.contextual_text for c in batch]
        dense_vecs = embedder.embed_documents_dense(texts, batch_size=batch_size)
        sparse_vecs = embedder.embed_documents_sparse(texts, batch_size=batch_size)

        points: list[models.PointStruct] = []
        for chunk, dense_vec, sparse_vec in zip(batch, dense_vecs, sparse_vecs, strict=True):
            points.append(
                models.PointStruct(
                    id=chunk_point_id(chunk.chunk_id),
                    vector={
                        "dense": dense_vec,
                        "bm25": sparse_vec,
                    },
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "title": chunk.title,
                        "url": chunk.url,
                        "section": chunk.section,
                        "source_path": chunk.source_path,
                        "chunk_index": chunk.chunk_index,
                        "word_count": chunk.word_count,
                        "text": chunk.text,
                        "contextual_text": chunk.contextual_text,
                    },
                )
            )

        client.upsert(collection_name=collection_name, points=points, wait=True)
        total += len(points)
        if show_progress and (total % (batch_size * 4) == 0 or total == total_chunks):
            print(f"[reindex] Indexed {total}/{total_chunks} chunks...", flush=True)
    return total


def index_documents(
    docs: list[HandbookDocument],
    *,
    settings: Settings | None = None,
    recreate: bool = False,
    batch_size: int = 64,
    client: QdrantClient | None = None,
    embedder: HybridEmbedder | None = None,
    show_progress: bool = False,
) -> IndexSummary:
    """Chunk, embed (Dense + BM25), and upsert a list of loaded documents into Qdrant."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    chunks = chunk_documents(
        docs,
        max_words=cfg.chunk_max_words,
        overlap_words=cfg.chunk_overlap_words,
        min_words=cfg.min_chunk_words,
        contextual=cfg.contextual_retrieval,
    )

    emb = embedder or get_embedder(cfg)
    qclient = client or create_qdrant_client(cfg)
    ensure_hybrid_collection(
        qclient,
        collection_name=cfg.qdrant_collection,
        dense_dim=emb.dense_dimension,
        recreate=recreate,
    )

    indexed = upsert_chunks(
        qclient,
        emb,
        collection_name=cfg.qdrant_collection,
        chunks=chunks,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    count_res = qclient.count(collection_name=cfg.qdrant_collection, exact=True)
    elapsed = round(time.perf_counter() - t0, 2)
    return IndexSummary(
        docs_loaded=len(docs),
        chunks_indexed=indexed,
        collection_name=cfg.qdrant_collection,
        recreated=recreate,
        elapsed_seconds=elapsed,
        points_in_collection=int(count_res.count),
    )


def index_corpus(
    settings: Settings | None = None,
    docs_dir: Path | None = None,
    recreate: bool = True,
    batch_size: int = 64,
    client: QdrantClient | None = None,
    embedder: HybridEmbedder | None = None,
    show_progress: bool = False,
) -> IndexSummary:
    """Load docs from disk, chunk by headings, embed dense+BM25, and index into Qdrant."""
    cfg = settings or get_settings()
    target_docs_dir = docs_dir or cfg.docs_dir
    docs = load_handbook_documents(target_docs_dir, base_url=cfg.base_docs_url)
    return index_documents(
        docs,
        settings=cfg,
        recreate=recreate,
        batch_size=batch_size,
        client=client,
        embedder=embedder,
        show_progress=show_progress,
    )


def ingest_single_path(
    path: Path,
    *,
    settings: Settings | None = None,
    title: str | None = None,
    url: str | None = None,
    client: QdrantClient | None = None,
    embedder: HybridEmbedder | None = None,
) -> tuple[HandbookDocument, IndexSummary]:
    """Incrementally ingest a single .md/.mdx/.html/.txt/.pdf file without wiping the index."""
    cfg = settings or get_settings()
    if path.is_dir():
        docs = load_handbook_documents(path, base_url=cfg.base_docs_url)
        if not docs:
            raise ValueError(f"No ingestible documents found under {path}")
        summary = index_documents(docs, settings=cfg, recreate=False, client=client, embedder=embedder)
        return docs[0], summary

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    doc = load_document_from_bytes(
        Path(path.name),
        path.read_bytes(),
        base_url=cfg.base_docs_url,
        title_override=title,
        url_override=url,
    )
    if doc is None:
        raise ValueError(f"Document '{path.name}' was empty or shorter than minimum word threshold.")
    summary = index_documents([doc], settings=cfg, recreate=False, client=client, embedder=embedder)
    return doc, summary


def ingest_uploaded_bytes(
    filename: str,
    raw_bytes: bytes,
    *,
    settings: Settings | None = None,
    title: str | None = None,
    url: str | None = None,
    client: QdrantClient | None = None,
    embedder: HybridEmbedder | None = None,
) -> tuple[HandbookDocument, IndexSummary]:
    """Incrementally clean, chunk, and index an uploaded document payload into Qdrant."""
    cfg = settings or get_settings()
    safe_name = Path(filename).name
    doc = load_document_from_bytes(
        Path(safe_name),
        raw_bytes,
        base_url=cfg.base_docs_url,
        title_override=title,
        url_override=url,
    )
    if doc is None:
        raise ValueError(f"Uploaded document '{safe_name}' contained too little text to index.")
    summary = index_documents([doc], settings=cfg, recreate=False, client=client, embedder=embedder)
    return doc, summary
