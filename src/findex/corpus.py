"""Lazy corpus reader: one document at a time, never the whole corpus.

Two corpus layouts are supported:

* a directory tree of text files (``.txt``, ``.rst``, ``.md``) - one file is one
  document;
* a JSON-lines file (``*.jsonl``) - one line is one document, with a ``"text"``
  field and optional ``"title"``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

log = logging.getLogger(__name__)

TEXT_SUFFIXES = frozenset({".txt", ".rst", ".md"})


class Document(NamedTuple):
    doc_id: int
    path: str
    text: str


def iter_paths(root: Path) -> Iterator[Path]:
    """Yield corpus files under *root* in a stable (sorted) order.

    Sorting needs the list of *paths* (a few hundred KB), not of documents.
    A stable order makes doc_ids reproducible between runs and machines.
    """
    yield from sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES)


def read_text(path: Path) -> str:
    """Read one file as UTF-8; on bad bytes log a warning and replace them."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        log.warning("undecodable bytes in %s; replacing them with U+FFFD", path)
        return path.read_text(encoding="utf-8", errors="replace")


def iter_jsonl(path: Path, start_id: int = 0) -> Iterator[Document]:
    with path.open(encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, start=1):  # the file object is a lazy iterator of lines
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                log.warning("bad JSON on %s:%d, skipped", path, lineno)
                continue
            yield Document(start_id, f"{path}:{lineno}", str(record.get("text", "")))
            start_id += 1


def iter_documents(root: Path) -> Iterator[Document]:
    """Stream documents from *root* (a directory or a ``.jsonl`` file).

    This is a generator: calling it does no I/O. Each ``next()`` opens one
    file, yields its text, and moves on; only the current document is alive.
    """
    if root.is_file() and root.suffix == ".jsonl":
        yield from iter_jsonl(root)
        return
    for doc_id, path in enumerate(iter_paths(root)):
        yield Document(doc_id, path.relative_to(root).as_posix(), read_text(path))
