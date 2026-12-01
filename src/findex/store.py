"""Save and load the index in three formats, and ``open_index`` as a context manager.

* ``pickle`` - one call, fast, handles any object graph.
  SECURITY: ``pickle.load`` executes code chosen by whoever wrote the file
  (a pickle stream can say "call os.system with this string" via
  ``__reduce__``). Loading *our own* index file is fine; never load a pickle
  downloaded from the internet or received over the network.
* ``json`` - safe and human-readable, but bigger and slower; ints as dict
  keys become strings, tuples become lists, so we store columns instead.
* ``binary`` - a small JSON header (term -> offset, count) followed by raw
  ``array('I')`` buffers. Safe (no code execution) and compact.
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

from findex.index import Index
from findex.models import DocMeta, Posting
from findex.timing import timed

Format = Literal["pickle", "json", "binary"]
FORMATS: tuple[Format, ...] = ("pickle", "json", "binary")
MAGIC = b"FIDX\x01"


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


def _columns(plist: list[Posting]) -> tuple[list[int], list[int], list[list[int]]]:
    return [p.doc_id for p in plist], [p.tf for p in plist], [list(p.positions) for p in plist]


def _header(index: Index) -> dict[str, Any]:
    return {
        "has_positions": index.has_positions,
        "root": index.root,
        "doc_lengths": list(index.doc_lengths.items()),
        "doc_meta": [[i, m.path, m.title, m.offset] for i, m in index.doc_meta.items()],
    }


def _from_header(header: dict[str, Any], postings: dict[str, list[Posting]]) -> Index:
    return Index(
        postings,
        {int(i): n for i, n in header["doc_lengths"]},
        {int(row[0]): DocMeta(*row[1:]) for row in header["doc_meta"]},  # 3 columns before Lab 6, 4 after
        has_positions=header["has_positions"],
        root=header.get("root"),
    )


# ---------------------------------------------------------------- json


def _save_json(index: Index, path: Path) -> None:
    data = _header(index)
    data["postings"] = {t: _columns(pl) if index.has_positions else _columns(pl)[:2] for t, pl in index.items()}
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def _load_json(path: Path) -> Index:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    postings: dict[str, list[Posting]] = {}
    for term, cols in data["postings"].items():
        if data["has_positions"]:
            ids, tfs, pos = cols
            postings[term] = [Posting(d, f, tuple(p)) for d, f, p in zip(ids, tfs, pos, strict=True)]
        else:
            ids, tfs = cols
            postings[term] = [Posting(d, f) for d, f in zip(ids, tfs, strict=True)]
    return _from_header(data, postings)


# ---------------------------------------------------------------- binary


def _save_binary(index: Index, path: Path) -> None:
    terms: dict[str, list[int]] = {}
    chunks: list[bytes] = []
    offset = 0
    for term, plist in index.items():
        ids, tfs, pos = _columns(plist)
        flat = array("I", (p for ps in pos for p in ps)) if index.has_positions else array("I")
        blob = array("I", ids).tobytes() + array("I", tfs).tobytes() + flat.tobytes()
        terms[term] = [offset, len(ids), len(flat)]
        chunks.append(blob)
        offset += len(blob)
    header = _header(index)
    header["byteorder"] = sys.byteorder
    header["terms"] = terms
    raw_header = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(raw_header)))
        f.write(raw_header)
        for blob in chunks:
            f.write(blob)


def _load_binary(path: Path) -> Index:
    raw = path.read_bytes()
    pos = len(MAGIC)
    (hlen,) = struct.unpack_from("<Q", raw, pos)
    pos += 8
    header = json.loads(raw[pos : pos + hlen].decode("utf-8"))
    data = memoryview(raw)[pos + hlen :]
    swap = header["byteorder"] != sys.byteorder

    def ints(start: int, count: int) -> array[int]:
        a = array("I")
        a.frombytes(data[start : start + 4 * count])
        if swap:
            a.byteswap()
        return a

    postings: dict[str, list[Posting]] = {}
    for term, (off, n, npos) in header["terms"].items():
        ids = ints(off, n)
        tfs = ints(off + 4 * n, n)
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
    return _from_header(header, postings)
