"""Save and load the index in three formats, and ``open_index`` as a context manager.

* ``pickle`` - one call, fast, handles any object graph.
  SECURITY: ``pickle.load`` executes code chosen by whoever wrote the file
  (a pickle stream can say "call os.system with this string" via
  ``__reduce__``). Loading *our own* index file is fine; never load a pickle
  downloaded from the internet or received over the network.
* ``json`` - safe and human-readable, but bigger and slower; ints as dict
  keys become strings, tuples become lists, so we store columns instead.
* ``binary`` - a JSON header followed by raw little-endian ``int32``/``int64``
  sections (Lab 8 "v2": the Index's flat arrays, read back with
  ``np.frombuffer`` without copying). Safe (no code execution) and compact.
  Lab 2-7 files ("v1": one blob per term) still load.
"""

from __future__ import annotations

import json
import pickle
import struct
import sys
from array import array
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np

from findex.index import Index
from findex.models import DocMeta, Posting
from findex.timing import timed

Format = Literal["pickle", "json", "binary"]
FORMATS: tuple[Format, ...] = ("pickle", "json", "binary")
MAGIC_V1 = b"FIDX\x01"
MAGIC = b"FIDX\x02"


@timed
def save(index: Index, path: Path, fmt: Format = "pickle") -> None:
    if fmt == "pickle":
        with path.open("wb") as f:
            pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
    elif fmt == "json":
        _save_json(index, path)
    else:
        _save_binary(index, path)


@timed
def load(path: Path) -> Index:
    """Load an index file; the format is detected from the first bytes."""
    with path.open("rb") as f:
        head = f.read(len(MAGIC))
    if head == MAGIC:
        return _load_binary(path)
    if head == MAGIC_V1:
        return _load_binary_v1(path)
    if head[:1] == b"{":
        return _load_json(path)
    # Only ever call this on index files you created yourself (see module docstring).
    with path.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, Index):
        raise TypeError(f"{path} does not contain a findex index")
    return obj


@contextmanager
def open_index(path: Path) -> Generator[Index]:
    """``with open_index(p) as ix:`` - load, and always release, even on an exception.

    Everything before ``yield`` is ``__enter__``; the ``finally`` is ``__exit__``.
    """
    index = load(path)
    try:
        yield index
    finally:
        index.close()


# ---------------------------------------------------------------- shared helpers


def _header(index: Index) -> dict[str, Any]:
    return {
        "has_positions": index.has_positions,
        "root": index.root,
        "doc_lengths": list(index.doc_lengths.items()),
        "doc_meta": [[i, m.path, m.title, m.offset] for i, m in index.doc_meta.items()],
    }


def _doc_tables(header: dict[str, Any]) -> tuple[dict[int, int], dict[int, DocMeta]]:
    lengths = {int(i): n for i, n in header["doc_lengths"]}
    meta = {int(row[0]): DocMeta(*row[1:]) for row in header["doc_meta"]}  # 3 columns before Lab 6, 4 after
    return lengths, meta


def _from_postings(header: dict[str, Any], postings: dict[str, list[Posting]]) -> Index:
    lengths, meta = _doc_tables(header)
    return Index.from_postings(postings, lengths, meta, has_positions=header["has_positions"], root=header.get("root"))


# ---------------------------------------------------------------- json


def _save_json(index: Index, path: Path) -> None:
    data = _header(index)
    cols: dict[str, list[list[int]]] = {}
    for term in index:
        tp = index.arrays(term)
        assert tp is not None
        cols[term] = [tp.doc_ids.tolist(), tp.tfs.tolist()]
        if tp.positions is not None:
            cols[term].append(tp.positions.tolist())  # flat: posting i owns the next tfs[i] values
    data["postings"] = cols
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def _load_json(path: Path) -> Index:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    terms = list(data["postings"])
    cols = [data["postings"][t] for t in terms]
    starts = np.zeros(len(terms) + 1, dtype=np.int64)
    np.cumsum([len(c[0]) for c in cols], out=starts[1:])
    ids = np.fromiter((d for c in cols for d in c[0]), np.int32, int(starts[-1]))
    tfs = np.fromiter((f for c in cols for f in c[1]), np.int32, int(starts[-1]))
    pos = None
    if data["has_positions"]:
        pos = np.fromiter((p for c in cols for p in c[2]), np.int32, int(tfs.sum()))
    lengths, meta = _doc_tables(data)
    return Index(terms, starts, ids, tfs, pos, lengths, meta, root=data.get("root"))


# ---------------------------------------------------------------- binary v2 (flat arrays)


def _save_binary(index: Index, path: Path) -> None:
    terms, starts, ids, tfs, pos = index.flat_arrays()
    sections: list[tuple[str, np.ndarray[Any, Any]]] = [
        ("term_starts", starts.astype("<i8")),
        ("doc_ids", ids.astype("<i4")),
        ("tfs", tfs.astype("<i4")),
    ]
    if pos is not None:
        sections.append(("positions", pos.astype("<i4")))
    header = _header(index)
    header["terms"] = terms
    layout: dict[str, list[Any]] = {}
    offset = 0
    for name, arr in sections:
        layout[name] = [offset, arr.dtype.str, len(arr)]
        offset += arr.nbytes
    header["sections"] = layout
    raw_header = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pad = (-(len(MAGIC) + 8 + len(raw_header))) % 8  # 8-byte align the data block
    with path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(raw_header) + pad))
        f.write(raw_header + b" " * pad)
        for _, arr in sections:
            f.write(arr.tobytes())


def _load_binary(path: Path) -> Index:
    raw = path.read_bytes()
    (hlen,) = struct.unpack_from("<Q", raw, len(MAGIC))
    data_start = len(MAGIC) + 8 + hlen
    header = json.loads(raw[len(MAGIC) + 8 : data_start].decode("utf-8"))

    def section(name: str) -> np.ndarray[Any, Any] | None:
        if name not in header["sections"]:
            return None
        off, dtype, count = header["sections"][name]
        # a view into `raw`: no copy; .astype(copy=False) is a no-op on little-endian machines
        return np.frombuffer(raw, dtype=dtype, count=count, offset=data_start + off)

    starts, ids, tfs, pos = (section(n) for n in ("term_starts", "doc_ids", "tfs", "positions"))
    assert starts is not None and ids is not None and tfs is not None
    lengths, meta = _doc_tables(header)
    return Index(
        header["terms"],
        starts.astype(np.int64, copy=False),
        ids.astype(np.int32, copy=False),
        tfs.astype(np.int32, copy=False),
        None if pos is None else pos.astype(np.int32, copy=False),
        lengths,
        meta,
        root=header.get("root"),
    )


# ---------------------------------------------------------------- binary v1 (Labs 2-7), read-only


def _load_binary_v1(path: Path) -> Index:
    raw = path.read_bytes()
    (hlen,) = struct.unpack_from("<Q", raw, len(MAGIC_V1))
    start = len(MAGIC_V1) + 8
    header = json.loads(raw[start : start + hlen].decode("utf-8"))
    data = memoryview(raw)[start + hlen :]
    swap = header["byteorder"] != sys.byteorder

    def ints(off: int, count: int) -> array[int]:
        a = array("I")
        a.frombytes(data[off : off + 4 * count])
        if swap:
            a.byteswap()
        return a

    postings: dict[str, list[Posting]] = {}
    for term, (off, n, npos) in header["terms"].items():
        ids, tfs = ints(off, n), ints(off + 4 * n, n)
        if npos:
            flat = ints(off + 8 * n, npos)
            plist: list[Posting] = []
            k = 0
            for d, f in zip(ids, tfs, strict=True):
                plist.append(Posting(d, f, tuple(flat[k : k + f])))
                k += f
            postings[term] = plist
        else:
            postings[term] = [Posting(d, f) for d, f in zip(ids, tfs, strict=True)]
    return _from_postings(header, postings)
