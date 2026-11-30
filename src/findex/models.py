"""Record types of the index."""

from __future__ import annotations

from array import array
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Posting:
    """One term in one document. Frozen -> hashable; slots -> no per-instance __dict__."""

    doc_id: int
    tf: int
    positions: tuple[int, ...] = ()


@dataclass(frozen=True)
class FatPosting:
    """Same fields as :class:`Posting` but *without* slots: used only by the memory study."""

    doc_id: int
    tf: int
    positions: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class DocMeta:
    path: str
    title: str


class ArrayPostings:
    """Postings of one term as two parallel ``array('I')`` columns: no Python objects per posting."""

    __slots__ = ("doc_ids", "tfs")

    def __init__(self) -> None:
        self.doc_ids = array("I")
        self.tfs = array("I")

    def append(self, doc_id: int, tf: int) -> None:
        self.doc_ids.append(doc_id)
        self.tfs.append(tf)

    def __len__(self) -> int:
        return len(self.doc_ids)

    def __reduce__(self):  # pickle as two byte buffers, not as millions of ints
        return (_rebuild_array_postings, (self.doc_ids.tobytes(), self.tfs.tobytes()))


def _rebuild_array_postings(doc_ids: bytes, tfs: bytes) -> ArrayPostings:
    ap = ArrayPostings()
    ap.doc_ids.frombytes(doc_ids)
    ap.tfs.frombytes(tfs)
    return ap
