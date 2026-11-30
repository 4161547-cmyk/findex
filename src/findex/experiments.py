"""Alternative postings representations, used only by the Lab 2 memory study
(``scripts/bench_lab02.py``). The real index uses ``list[Posting]`` with slots.
"""

from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from findex.corpus import Document
from findex.models import Posting
from findex.tokenize import tokenize

Kind = Literal["dataclass", "slots", "array"]


@dataclass(frozen=True)
class FatPosting:
    """Same fields as :class:`~findex.models.Posting` but *without* slots."""

    doc_id: int
    tf: int
    positions: tuple[int, ...] = ()


class ArrayPostings:
    """Postings of one term as two parallel ``array('I')`` columns: no object per posting."""

    __slots__ = ("doc_ids", "tfs")

    def __init__(self) -> None:
        self.doc_ids = array("I")
        self.tfs = array("I")

    def append(self, doc_id: int, tf: int) -> None:
        self.doc_ids.append(doc_id)
        self.tfs.append(tf)

    def __len__(self) -> int:
        return len(self.doc_ids)

    def __reduce__(self) -> tuple[object, tuple[bytes, bytes]]:
        # pickle as two byte buffers, not as millions of ints
        return (_rebuild_array_postings, (self.doc_ids.tobytes(), self.tfs.tobytes()))


def _rebuild_array_postings(doc_ids: bytes, tfs: bytes) -> ArrayPostings:
    ap = ArrayPostings()
    ap.doc_ids.frombytes(doc_ids)
    ap.tfs.frombytes(tfs)
    return ap


def build_postings_variant(
    docs: Iterable[Document], kind: Kind
) -> dict[str, list[FatPosting]] | dict[str, list[Posting]] | dict[str, ArrayPostings]:
    """Same one-pass build as ``build_index`` (no positions), different storage."""
    if kind == "array":
        arrays: defaultdict[str, ArrayPostings] = defaultdict(ArrayPostings)
        for doc in docs:
            for term, tf in Counter(tokenize(doc.text)).items():
                arrays[term].append(doc.doc_id, tf)
        return dict(arrays)
    if kind == "dataclass":
        fat: defaultdict[str, list[FatPosting]] = defaultdict(list)
        for doc in docs:
            for term, tf in Counter(tokenize(doc.text)).items():
                fat[term].append(FatPosting(doc.doc_id, tf))
        return dict(fat)
    thin: defaultdict[str, list[Posting]] = defaultdict(list)
    for doc in docs:
        for term, tf in Counter(tokenize(doc.text)).items():
            thin[term].append(Posting(doc.doc_id, tf))
    return dict(thin)
