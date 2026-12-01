"""Where a document's full text lives: a file under the corpus root, or a line of a .jsonl corpus."""

from __future__ import annotations

from pathlib import Path

from findex.corpus import read_jsonl_text
from findex.index import Index


def document_text(index: Index, doc_id: int) -> str | None:
    """Full text of *doc_id*, read from the corpus; None if the corpus is not available."""
    if index.root is None:
        return None
    meta = index.meta(doc_id)
    root = Path(index.root)
    try:
        if meta.offset >= 0 and root.is_file():
            return read_jsonl_text(root, meta.offset)
        return (root / meta.path).read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return None
