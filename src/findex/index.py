"""The inverted index as a Python object, and its one-pass builder.

python -m findex.index data/ --out index.bin [--positions] [--format pickle|json|binary] [--limit N]
"""

from __future__ import annotations

import argparse
import functools
import itertools
import logging
import re
import time
import tracemalloc
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from findex.corpus import Document, iter_documents
from findex.models import DocMeta, Posting
from findex.timing import timed
from findex.tokenize import tokenize

log = logging.getLogger(__name__)


class Index(Mapping[str, list[Posting]]):
    """term -> postings list sorted by doc_id.

    Inheriting ``collections.abc.Mapping`` means implementing ``__getitem__``,
    ``__len__`` and ``__iter__``; ``keys()``, ``items()``, ``get()``, ``==`` and
    ``in`` come for free. ``__contains__`` is overridden only because a direct
    dict lookup is faster than Mapping's try/except around ``__getitem__``.
    """

    def __init__(
        self,
        postings: dict[str, list[Posting]],
        doc_lengths: dict[int, int],
        doc_meta: dict[int, DocMeta],
        *,
        has_positions: bool = False,
        root: str | None = None,
    ) -> None:
        self._postings = postings
        self._doc_lengths = doc_lengths
        self._doc_meta = doc_meta
        self.has_positions = has_positions
        self.root = root  # corpus directory, used to read text for snippets

    # ---- the Mapping protocol -------------------------------------------------
    def __getitem__(self, term: str) -> list[Posting]:
        return self._postings[term]  # KeyError if absent, as a Mapping must

    def __len__(self) -> int:
        return len(self._postings)

    def __iter__(self) -> Iterator[str]:
        return iter(self._postings)

    def __contains__(self, term: object) -> bool:
        return term in self._postings

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(terms={len(self):_}, docs={self.num_docs:_}, "
            f"positions={self.has_positions}, root={self.root!r})"
        )

    # Pickle only the data; a cached_property value is recomputed after loading.
    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state.pop("avg_doc_length", None)
        return state

    # ---- derived attributes ---------------------------------------------------
    @property
    def num_docs(self) -> int:
        return len(self._doc_lengths)

    @functools.cached_property
    def avg_doc_length(self) -> float:
        """Computed once per index (BM25 needs it for every scored posting)."""
        return sum(self._doc_lengths.values()) / self.num_docs if self.num_docs else 0.0

    @property
    def doc_lengths(self) -> Mapping[int, int]:
        return self._doc_lengths

    @property
    def doc_meta(self) -> Mapping[int, DocMeta]:
        return self._doc_meta

    def doc_length(self, doc_id: int) -> int:
        return self._doc_lengths[doc_id]

    def meta(self, doc_id: int) -> DocMeta:
        return self._doc_meta[doc_id]

    def df(self, term: str) -> int:
        """Document frequency: in how many documents *term* occurs (0 if never)."""
        plist = self._postings.get(term)
        return len(plist) if plist is not None else 0

    def doc_ids(self, term: str) -> list[int]:
        """Sorted doc_ids of *term* ([] if absent)."""
        return [p.doc_id for p in self._postings.get(term, ())]

    def all_doc_ids(self) -> list[int]:
        return sorted(self._doc_lengths)

    def close(self) -> None:
        """Release the data. With an mmap-backed index this would close the file."""
        self._postings = {}
        self._doc_lengths = {}
        self._doc_meta = {}
        self.__dict__.pop("avg_doc_length", None)


# ---------------------------------------------------------------- titles

_MARKUP_LINE = re.compile(r"^[\W_]*$")  # rst underlines, blank lines, "----", "***"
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


# ---------------------------------------------------------------- build


@timed
def build_index(docs: Iterable[Document], *, positions: bool = False, root: str | None = None) -> Index:
    """One pass over the (lazy) document stream.

    Per document we keep only that document's term counts (or positions), then
    flush them into the postings. doc_ids arrive in increasing order, so every
    postings list is sorted by doc_id without an explicit sort.
    """
    postings: defaultdict[str, list[Posting]] = defaultdict(list)
    doc_lengths: dict[int, int] = {}
    doc_meta: dict[int, DocMeta] = {}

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
                postings[term].append(Posting(doc.doc_id, tf))
        doc_lengths[doc.doc_id] = n_tokens
        doc_meta[doc.doc_id] = DocMeta(doc.path, doc.title or title_of(doc.text, doc.path), doc.offset)

    # dict(...) freezes the defaultdict: a lookup of an unknown term must not create it
    return Index(dict(postings), doc_lengths, doc_meta, has_positions=positions, root=root)


def main(argv: list[str] | None = None) -> None:
    from findex import store  # local import: store depends on this module

    parser = argparse.ArgumentParser(prog="python -m findex.index", description="Build and save the index")
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--positions", action="store_true", help="also store token positions")
    parser.add_argument("--format", choices=store.FORMATS, default="pickle")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true", help="log timings")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )

    docs = iter_documents(args.root)
    if args.limit is not None:
        docs = itertools.islice(docs, args.limit)

    tracemalloc.start()
    t0 = time.perf_counter()
    index = build_index(docs, positions=args.positions, root=str(args.root.resolve()))
    t_build = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    t0 = time.perf_counter()
    store.save(index, args.out, args.format)
    t_save = time.perf_counter() - t0

    print(repr(index))
    print(f"postings:    {sum(len(p) for p in index.values()):,}")
    print(f"build:       {t_build:.2f} s (peak memory {peak / 2**20:.1f} MiB)")
    print(f"save:        {t_save:.2f} s -> {args.out} ({args.out.stat().st_size / 2**20:.1f} MiB, {args.format})")


if __name__ == "__main__":
    main()
