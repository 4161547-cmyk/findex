"""Build the inverted index in one streaming pass.

python -m findex.index data/ --out index.bin [--positions] [--format pickle|json|binary] [--limit N]
"""

from __future__ import annotations

import argparse
import itertools
import logging
import re
import time
import tracemalloc
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from findex.corpus import Document, iter_documents
from findex.models import ArrayPostings, DocMeta, FatPosting, Posting
from findex.tokenize import tokenize

Kind = Literal["dataclass", "slots", "array"]

_MARKUP_LINE = re.compile(r"^[\W_]*$")  # rst underlines, blank lines, "----", "***"


@dataclass
class InvertedIndex:
    """Lab 2 index: plain dictionaries (Lab 3 turns this into a real class)."""

    postings: dict[str, Any] = field(default_factory=dict)  # term -> sorted postings
    doc_lengths: dict[int, int] = field(default_factory=dict)  # doc_id -> number of tokens
    doc_meta: dict[int, DocMeta] = field(default_factory=dict)  # doc_id -> path/title
    has_positions: bool = False

    def doc_ids(self, term: str) -> Sequence[int]:
        """Sorted doc_ids of *term*, whatever the postings representation."""
        plist = self.postings.get(term)
        if plist is None:
            return []
        if isinstance(plist, ArrayPostings):
            return plist.doc_ids
        return [p.doc_id for p in plist]


_RST_UNDERLINE = re.compile(r"^([=\-~^*#+\"'`])\1{2,}\s*$")
_RST_ROLE = re.compile(r":[\w:-]+:`[!~]?([^`<]*?)\s*(?:<[^>]*>)?`")
_MD_ANCHOR = re.compile(r"\s*\{\s*#[^}]*\}\s*$")  # FastAPI docs: "Title { #anchor }"


def _clean_title(line: str) -> str:
    line = _MD_ANCHOR.sub("", _RST_ROLE.sub(r"\1", line.lstrip("#").strip()))
    return line.replace("``", "").replace("**", "").strip()[:120]


def title_of(text: str, path: str) -> str:
    """Title of a document: the first rst heading (a line followed by ``====``)
    or Markdown ``# heading``; otherwise the first non-markup line; otherwise the path.
    """
    lines = text.splitlines()[:80]
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("# "):
            return _clean_title(stripped)
        if (
            stripped
            and not _MARKUP_LINE.match(stripped)
            and i + 1 < len(lines)
            and _RST_UNDERLINE.match(lines[i + 1].strip())
        ):
            return _clean_title(stripped)
    for line in lines:
        stripped = line.strip()
        if stripped and not _MARKUP_LINE.match(stripped) and not stripped.startswith(("..", ":", "{", "<")):
            return _clean_title(stripped)
    return path


def build_index(docs: Iterable[Document], *, positions: bool = False, kind: Kind = "slots") -> InvertedIndex:
    """One pass over the (lazy) document stream.

    Per document we keep only that document's term counts, then flush them into
    the postings. doc_ids arrive in increasing order, so every postings list is
    sorted by doc_id without an explicit sort.
    """
    if positions and kind != "slots":
        raise ValueError("positions are only supported with kind='slots'")
    postings: defaultdict[str, Any] = defaultdict(ArrayPostings if kind == "array" else list)
    index = InvertedIndex(has_positions=positions)
    make = FatPosting if kind == "dataclass" else Posting

    for doc in docs:
        n_tokens = 0
        if positions:
            pos: defaultdict[str, list[int]] = defaultdict(list)
            for n_tokens, tok in enumerate(tokenize(doc.text), start=1):
                pos[tok].append(n_tokens - 1)
            for term, plist in pos.items():
                postings[term].append(Posting(doc.doc_id, len(plist), tuple(plist)))
        else:
            counts = Counter(tokenize(doc.text))
            n_tokens = counts.total()
            for term, tf in counts.items():
                if kind == "array":
                    postings[term].append(doc.doc_id, tf)
                else:
                    postings[term].append(make(doc.doc_id, tf))
        index.doc_lengths[doc.doc_id] = n_tokens
        index.doc_meta[doc.doc_id] = DocMeta(doc.path, title_of(doc.text, doc.path))

    index.postings = dict(postings)  # freeze: no more auto-creation of keys on lookup
    return index


def main(argv: list[str] | None = None) -> None:
    from findex import store  # local import: store depends on this module

    parser = argparse.ArgumentParser(prog="python -m findex.index", description="Build and save the index")
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--positions", action="store_true", help="also store token positions")
    parser.add_argument("--format", choices=store.FORMATS, default="pickle")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    docs = iter_documents(args.root)
    if args.limit is not None:
        docs = itertools.islice(docs, args.limit)

    tracemalloc.start()
    t0 = time.perf_counter()
    index = build_index(docs, positions=args.positions)
    t_build = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    t0 = time.perf_counter()
    store.save(index, args.out, args.format)
    t_save = time.perf_counter() - t0

    print(f"documents:   {len(index.doc_lengths):,}")
    print(f"terms:       {len(index.postings):,}")
    print(f"postings:    {sum(len(p) for p in index.postings.values()):,}")
    print(f"build:       {t_build:.2f} s (peak memory {peak / 2**20:.1f} MiB)")
    print(f"save:        {t_save:.2f} s -> {args.out} ({args.out.stat().st_size / 2**20:.1f} MiB, {args.format})")


if __name__ == "__main__":
    main()
