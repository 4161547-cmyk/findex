"""Save and load the index in three formats.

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
from pathlib import Path
from typing import Any, Literal

from findex.index import InvertedIndex
from findex.models import ArrayPostings, DocMeta, Posting

Format = Literal["pickle", "json", "binary"]
FORMATS: tuple[Format, ...] = ("pickle", "json", "binary")
MAGIC = b"FIDX\x01"


def save(index: InvertedIndex, path: Path, fmt: Format = "pickle") -> None:
    if fmt == "pickle":
        with path.open("wb") as f:
            pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
    elif fmt == "json":
        _save_json(index, path)
    else:
        _save_binary(index, path)


def load(path: Path) -> InvertedIndex:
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
    if not isinstance(obj, InvertedIndex):
        raise TypeError(f"{path} does not contain a findex index")
    return obj


# ---------------------------------------------------------------- json


def _columns(plist: Any) -> tuple[list[int], list[int], list[list[int]]]:
    if isinstance(plist, ArrayPostings):
        return plist.doc_ids.tolist(), plist.tfs.tolist(), []
    return [p.doc_id for p in plist], [p.tf for p in plist], [list(p.positions) for p in plist]


def _save_json(index: InvertedIndex, path: Path) -> None:
    data = {
        "has_positions": index.has_positions,
        "doc_lengths": list(index.doc_lengths.items()),
        "doc_meta": [[i, m.path, m.title] for i, m in index.doc_meta.items()],
        "postings": {t: _columns(pl) if index.has_positions else _columns(pl)[:2] for t, pl in index.postings.items()},
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def _load_json(path: Path) -> InvertedIndex:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    index = InvertedIndex(has_positions=data["has_positions"])
    index.doc_lengths = {int(i): n for i, n in data["doc_lengths"]}
    index.doc_meta = {int(i): DocMeta(p, t) for i, p, t in data["doc_meta"]}
    for term, cols in data["postings"].items():
        if index.has_positions:
            ids, tfs, pos = cols
            index.postings[term] = [Posting(d, f, tuple(p)) for d, f, p in zip(ids, tfs, pos, strict=True)]
        else:
            ids, tfs = cols
            index.postings[term] = [Posting(d, f) for d, f in zip(ids, tfs, strict=True)]
    return index


# ---------------------------------------------------------------- binary


def _save_binary(index: InvertedIndex, path: Path) -> None:
    terms: dict[str, list[int]] = {}
    chunks: list[bytes] = []
    offset = 0
    for term, plist in index.postings.items():
        ids, tfs, pos = _columns(plist)
        flat = array("I", (p for ps in pos for p in ps)) if index.has_positions else array("I")
        blob = array("I", ids).tobytes() + array("I", tfs).tobytes() + flat.tobytes()
        terms[term] = [offset, len(ids), len(flat)]
        chunks.append(blob)
        offset += len(blob)
    header = json.dumps(
        {
            "byteorder": sys.byteorder,
            "has_positions": index.has_positions,
            "doc_lengths": list(index.doc_lengths.items()),
            "doc_meta": [[i, m.path, m.title] for i, m in index.doc_meta.items()],
            "terms": terms,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    with path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        for blob in chunks:
            f.write(blob)


def _load_binary(path: Path) -> InvertedIndex:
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

    index = InvertedIndex(has_positions=header["has_positions"])
    index.doc_lengths = {int(i): n for i, n in header["doc_lengths"]}
    index.doc_meta = {int(i): DocMeta(p, t) for i, p, t in header["doc_meta"]}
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
            index.postings[term] = plist
        else:
            index.postings[term] = [Posting(d, f) for d, f in zip(ids, tfs, strict=True)]
    return index
