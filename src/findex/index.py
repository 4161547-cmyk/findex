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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from findex.corpus import Document, iter_documents
from findex.models import DocMeta, Posting
from findex.timing import timed
from findex.tokenize import tokenize

log = logging.getLogger(__name__)


type IntArray = npt.NDArray[np.int32]


@dataclass(frozen=True, slots=True)
class TermPostings:
    """The postings of one term as NumPy views into the index's flat arrays (no copies)."""

    doc_ids: IntArray  # sorted
    tfs: IntArray
    positions: IntArray | None  # all positions of this term, posting after posting (len == tfs.sum())

    def __len__(self) -> int:
        return len(self.doc_ids)

    def to_postings(self) -> list[Posting]:
        """Materialize Lab 2 ``Posting`` objects (for the Lab 3 API; slow on big lists)."""
        ids = self.doc_ids.tolist()
        tfs = self.tfs.tolist()
        if self.positions is None:
            return [Posting(d, f) for d, f in zip(ids, tfs, strict=True)]
        flat = self.positions.tolist()
        out: list[Posting] = []
        k = 0
        for d, f in zip(ids, tfs, strict=True):
            out.append(Posting(d, f, tuple(flat[k : k + f])))
            k += f
        return out


class Index(Mapping[str, list[Posting]]):
    """term -> postings list sorted by doc_id.

    Since Lab 8 the postings live in a few flat NumPy ``int32`` arrays (CSR layout):
    ``doc_ids[term_starts[t] : term_starts[t + 1]]`` are the documents of term *t*,
    ``tfs`` the matching term frequencies, and ``positions`` every position of every
    posting, in the same order. One array object per column instead of one Python
    object per posting: 1.09 M postings take ~9 MB instead of ~70 MB, and loading is
    a ``np.frombuffer`` (zero copy) instead of creating a million objects.

    The Lab 3 protocol is unchanged: ``ix[term]`` still returns ``list[Posting]``
    (built on demand), ``len``, ``in``, iteration, ``Mapping`` equality.
    """

    def __init__(
        self,
        terms: list[str],
        term_starts: npt.NDArray[np.int64],
        doc_ids: IntArray,
        tfs: IntArray,
        positions: IntArray | None,
        doc_lengths: dict[int, int],
        doc_meta: dict[int, DocMeta],
        *,
        root: str | None = None,
    ) -> None:
        self._terms = terms
        self._term_ids = {t: i for i, t in enumerate(terms)}
        self._term_starts = term_starts
        self._doc_ids = doc_ids
        self._tfs = tfs
        self._positions = positions
        # where each posting's positions start in `positions` (cumulative tf)
        self._pos_starts: npt.NDArray[np.int64] | None = (
            np.concatenate(([0], np.cumsum(tfs, dtype=np.int64))) if positions is not None else None
        )
        self._doc_lengths = doc_lengths
        self._doc_meta = doc_meta
        n = max(doc_lengths, default=-1) + 1
        self._doc_len = np.zeros(n, dtype=np.int32)
        if doc_lengths:
            self._doc_len[np.fromiter(doc_lengths.keys(), np.int64, len(doc_lengths))] = np.fromiter(
                doc_lengths.values(), np.int32, len(doc_lengths)
            )
        self.has_positions = positions is not None
        self.root = root  # corpus directory (or .jsonl file), used to read text for snippets

    @classmethod
    def from_postings(
        cls,
        postings: Mapping[str, list[Posting]],
        doc_lengths: dict[int, int],
        doc_meta: dict[int, DocMeta],
        *,
        has_positions: bool = False,
        root: str | None = None,
    ) -> Index:
        """Build from Lab 2-style ``term -> list[Posting]`` (one pass, then flat arrays)."""
        terms = list(postings)
        counts = np.fromiter((len(postings[t]) for t in terms), np.int64, len(terms))
        starts = np.zeros(len(terms) + 1, dtype=np.int64)
        np.cumsum(counts, out=starts[1:])
        ids = np.fromiter((p.doc_id for t in terms for p in postings[t]), np.int32, int(starts[-1]))
        tfs = np.fromiter((p.tf for t in terms for p in postings[t]), np.int32, int(starts[-1]))
        pos = None
        if has_positions:
            pos = np.fromiter((x for t in terms for p in postings[t] for x in p.positions), np.int32, int(tfs.sum()))
        return cls(terms, starts, ids, tfs, pos, doc_lengths, doc_meta, root=root)

    # ---- the Mapping protocol -------------------------------------------------
    def __getitem__(self, term: str) -> list[Posting]:
        tp = self.arrays(term)
        if tp is None:
            raise KeyError(term)  # as a Mapping must
        return tp.to_postings()

    def __len__(self) -> int:
        return len(self._terms)

    def __iter__(self) -> Iterator[str]:
        return iter(self._terms)

    def __contains__(self, term: object) -> bool:
        return term in self._term_ids

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(terms={len(self):_}, docs={self.num_docs:_}, "
            f"positions={self.has_positions}, root={self.root!r})"
        )

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state.pop("avg_doc_length", None)  # cached_property values: recomputed after loading
        state.pop("all_doc_id_array", None)
        return state

    # ---- array access (Lab 8) -------------------------------------------------
    def arrays(self, term: str) -> TermPostings | None:
        """Views (no copies) of *term*'s doc_ids, tfs and positions; None if absent."""
        t = self._term_ids.get(term)
        if t is None:
            return None
        a, b = int(self._term_starts[t]), int(self._term_starts[t + 1])
        pos = None
        if self._positions is not None and self._pos_starts is not None:
            pos = self._positions[int(self._pos_starts[a]) : int(self._pos_starts[b])]
        return TermPostings(self._doc_ids[a:b], self._tfs[a:b], pos)

    def doc_id_array(self, term: str) -> IntArray:
        tp = self.arrays(term)
        return tp.doc_ids if tp is not None else np.empty(0, dtype=np.int32)

    @property
    def doc_len_array(self) -> IntArray:
        """Document lengths indexed by doc_id."""
        return self._doc_len

    def flat_arrays(self) -> tuple[list[str], npt.NDArray[np.int64], IntArray, IntArray, IntArray | None]:
        """(terms, term_starts, doc_ids, tfs, positions) - for persistence."""
        return self._terms, self._term_starts, self._doc_ids, self._tfs, self._positions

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
        t = self._term_ids.get(term)
        return 0 if t is None else int(self._term_starts[t + 1] - self._term_starts[t])

    def doc_ids(self, term: str) -> list[int]:
        """Sorted doc_ids of *term* ([] if absent)."""
        return self.doc_id_array(term).tolist()

    def all_doc_ids(self) -> list[int]:
        return sorted(self._doc_lengths)

    @functools.cached_property
    def all_doc_id_array(self) -> IntArray:
        return np.array(sorted(self._doc_lengths), dtype=np.int32)

    def close(self) -> None:
        """Release the data. With an mmap-backed index this would also close the file."""
        empty = np.empty(0, dtype=np.int32)
        self._terms, self._term_ids = [], {}
        self._term_starts = np.zeros(1, dtype=np.int64)
        self._doc_ids = self._tfs = empty
        self._positions = None
        self._pos_starts = None
        self._doc_lengths, self._doc_meta = {}, {}
        self._doc_len = empty
        self.__dict__.pop("avg_doc_length", None)
        self.__dict__.pop("all_doc_id_array", None)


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
    return Index.from_postings(postings, doc_lengths, doc_meta, has_positions=positions, root=root)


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
