"""Boolean search over the inverted index.

    python -m findex.search index.bin "query" [--engine merge|set] [--k 10]

Query syntax (Lab 2, evaluated left to right): ``a b`` = a AND b,
``a OR b``, ``a NOT b``. Example: ``async await NOT asyncio``.
"""

from __future__ import annotations

import argparse
import time
import tracemalloc
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from findex.index import InvertedIndex
from findex.tokenize import tokenize

Engine = Literal["merge", "set"]


# ------------------------------------------------------- two-pointer merges


def merge_and(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """Intersection of two sorted lists in O(len(a) + len(b)), no hashing."""
    out: list[int] = []
    i = j = 0
    while i < len(a) and j < len(b):
        x, y = a[i], b[j]
        if x == y:
            out.append(x)
            i += 1
            j += 1
        elif x < y:
            i += 1
        else:
            j += 1
    return out


def merge_or(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """Union of two sorted lists, each doc_id once."""
    out: list[int] = []
    i = j = 0
    while i < len(a) and j < len(b):
        x, y = a[i], b[j]
        if x == y:
            out.append(x)
            i += 1
            j += 1
        elif x < y:
            out.append(x)
            i += 1
        else:
            out.append(y)
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out


def merge_not(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """Elements of *a* that are not in *b* (``a NOT b``)."""
    out: list[int] = []
    i = j = 0
    while i < len(a):
        if j >= len(b) or a[i] < b[j]:
            out.append(a[i])
            i += 1
        elif a[i] == b[j]:
            i += 1
            j += 1
        else:
            j += 1
    return out


# ------------------------------------------------------- set equivalents


def set_and(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return sorted(set(a) & set(b))


def set_or(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return sorted(set(a) | set(b))


def set_not(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return sorted(set(a) - set(b))


Op = Callable[[Sequence[int], Sequence[int]], list[int]]
ENGINES: dict[str, dict[str, Op]] = {
    "merge": {"AND": merge_and, "OR": merge_or, "NOT": merge_not},
    "set": {"AND": set_and, "OR": set_or, "NOT": set_not},
}


def boolean_search(index: InvertedIndex, query: str, engine: Engine = "merge") -> list[int]:
    """Left-to-right evaluation: ``a b OR c NOT d`` = ((a AND b) OR c) NOT d."""
    ops = ENGINES[engine]
    result: Sequence[int] | None = None
    pending = "AND"
    for word in query.split():
        if word in ("AND", "OR", "NOT"):
            pending = word
            continue
        for term in tokenize(word):  # "event-loop" -> event AND loop
            ids = index.doc_ids(term)
            result = ids if result is None else ops[pending](result, ids)
            pending = "AND"
    return list(result) if result is not None else []


def main(argv: list[str] | None = None) -> None:
    from findex import store

    parser = argparse.ArgumentParser(prog="python -m findex.search", description="Boolean search")
    parser.add_argument("index", type=Path)
    parser.add_argument("query")
    parser.add_argument("--engine", choices=("merge", "set"), default="merge")
    parser.add_argument("--k", type=int, default=10, help="how many results to print")
    args = parser.parse_args(argv)

    tracemalloc.start()
    t0 = time.perf_counter()
    index = store.load(args.index)
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    hits = boolean_search(index, args.query, args.engine)
    t_search = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"{len(hits):,} documents match {args.query!r}")
    for doc_id in hits[: args.k]:
        meta = index.doc_meta[doc_id]
        print(f"  [{doc_id:>5}] {meta.title}  ({meta.path})")
    print(f"load {t_load:.2f} s, search {t_search * 1000:.2f} ms ({args.engine}), peak memory {peak / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
