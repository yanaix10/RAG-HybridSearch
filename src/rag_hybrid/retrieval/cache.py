"""Thread-safe exact and semantic cosine-similarity query cache with TTL and LRU eviction."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Literal

from rag_hybrid.models import AskResponse, SearchMode


def _normalize_query(question: str) -> str:
    return " ".join(question.lower().split())


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class _CacheEntry:
    normalized_query: str
    mode: SearchMode
    top_k: int | None
    citation_mode: str
    vector: list[float] | None
    response: AskResponse
    created_at: float


class SemanticResponseCache:
    """In-memory two-tier (exact + dense semantic) LRU/TTL response cache."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        threshold: float = 0.97,
        max_entries: int = 128,
        ttl_seconds: int = 3600,
    ) -> None:
        self.enabled = enabled
        self.threshold = threshold
        self.max_entries = max(1, max_entries)
        self.ttl_seconds = max(1, ttl_seconds)
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str, int | None, str], _CacheEntry] = OrderedDict()
        self.exact_hits = 0
        self.semantic_hits = 0
        self.misses = 0

    def _evict_expired(self, now: float) -> None:
        expired_keys = [
            key for key, entry in self._entries.items() if now - entry.created_at > self.ttl_seconds
        ]
        for key in expired_keys:
            del self._entries[key]

    def lookup(
        self,
        question: str,
        *,
        mode: SearchMode,
        top_k: int | None,
        citation_mode: str,
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> tuple[AskResponse | None, Literal["none", "exact", "semantic"], float | None, list[float] | None]:
        """Look up exact normalized match first, then dense cosine semantic match."""
        if not self.enabled:
            return None, "none", None, None

        norm_q = _normalize_query(question)
        exact_key = (norm_q, mode, top_k, citation_mode)
        now = time.monotonic()

        with self._lock:
            self._evict_expired(now)
            exact = self._entries.get(exact_key)
            if exact is not None:
                self._entries.move_to_end(exact_key)
                self.exact_hits += 1
                return exact.response.model_copy(deep=True), "exact", 1.0, exact.vector

            candidates = [
                (k, e)
                for k, e in self._entries.items()
                if e.mode == mode
                and e.top_k == top_k
                and e.citation_mode == citation_mode
                and e.vector is not None
            ]

        query_vec: list[float] | None = None
        if embed_fn is not None and candidates:
            query_vec = embed_fn(question)
            best_key: tuple[str, str, int | None, str] | None = None
            best_entry: _CacheEntry | None = None
            best_sim = -1.0
            for key, entry in candidates:
                sim = _cosine_similarity(query_vec, entry.vector or [])
                if sim > best_sim:
                    best_sim = sim
                    best_key = key
                    best_entry = entry

            if best_entry is not None and best_sim >= self.threshold:
                with self._lock:
                    if best_key in self._entries:
                        self._entries.move_to_end(best_key)
                    self.semantic_hits += 1
                return best_entry.response.model_copy(deep=True), "semantic", round(best_sim, 4), query_vec

        with self._lock:
            self.misses += 1
        return None, "none", None, query_vec

    def store(
        self,
        question: str,
        response: AskResponse,
        *,
        mode: SearchMode,
        top_k: int | None,
        citation_mode: str,
        query_vec: list[float] | None = None,
    ) -> None:
        """Store a response in the cache with bounded LRU eviction."""
        if not self.enabled:
            return

        norm_q = _normalize_query(question)
        key = (norm_q, mode, top_k, citation_mode)
        now = time.monotonic()

        with self._lock:
            self._evict_expired(now)
            self._entries[key] = _CacheEntry(
                normalized_query=norm_q,
                mode=mode,
                top_k=top_k,
                citation_mode=citation_mode,
                vector=query_vec,
                response=response.model_copy(deep=True),
                created_at=now,
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def invalidate(self) -> int:
        """Clear all cached responses, returning the number of cleared entries."""
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            return count

    def stats(self) -> dict[str, Any]:
        """Return current cache utilization and hit/miss counters."""
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            return {
                "enabled": self.enabled,
                "entries": len(self._entries),
                "max_entries": self.max_entries,
                "ttl_seconds": self.ttl_seconds,
                "threshold": self.threshold,
                "exact_hits": self.exact_hits,
                "semantic_hits": self.semantic_hits,
                "misses": self.misses,
            }
