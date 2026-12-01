"""Record types of the index."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Posting:
    """One term in one document. Frozen -> hashable; slots -> no per-instance __dict__."""

    doc_id: int
    tf: int
    positions: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class DocMeta:
    path: str  # relative file path, or URL for crawled pages
    title: str
    offset: int = -1  # byte offset in a .jsonl corpus; -1 for a directory corpus
