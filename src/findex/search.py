"""Boolean merges, and the search command.

    python -m findex.search index.bin "query" ["query2" ...] [--scorer bm25|tfidf] [--engine merge|set] [-v]

The two-pointer merges (Lab 2) are used by the query tree (``findex.query``)
to evaluate AND / OR / NOT; ``--engine set`` swaps them for set operations.
``boolean_search`` is the Lab 2 left-to-right evaluator, kept for comparison.
"""

from __future__ import annotations

import argparse
import time
import tracemalloc
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from findex.index import Index
from findex.tokenize import tokenize

Engine = Literal["merge", "set"]
# what a search runs on: "numpy" (Lab 8: array set operations + vectorized scoring) or a Lab 2-3 engine
SearchEngine = Literal["numpy", "merge", "set"]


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


def boolean_search(index: Index, query: str, engine: Engine = "merge") -> list[int]:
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
    import logging

    from findex.query import PositionsRequiredError, QuerySyntaxError
    from findex.ranking import SCORERS, Searcher
    from findex.store import open_index

    parser = argparse.ArgumentParser(prog="python -m findex.search", description="Ranked search")
    parser.add_argument("index", type=Path)
    parser.add_argument("queries", nargs="+", help="one or more queries (repeat one to see the cache hit)")
    parser.add_argument("--scorer", choices=sorted(SCORERS), default="bm25")
    parser.add_argument("--engine", choices=("merge", "set"), default="merge", help="Boolean evaluation engine")
    parser.add_argument("--k", type=int, default=10, help="how many results to print")
    parser.add_argument("-v", "--verbose", action="store_true", help="log timings and cache hits")
    parser.add_argument("--trace-memory", action="store_true", help="report peak memory (slows loading ~5x)")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )

    if args.trace_memory:
        tracemalloc.start()
    t_start = time.perf_counter()
    with open_index(args.index) as index:
        searcher = Searcher(index)
        for query in args.queries:
            t0 = time.perf_counter()
            try:
                results = searcher.search(query, SCORERS[args.scorer], args.k, engine=args.engine)
            except (QuerySyntaxError, PositionsRequiredError) as e:
                print(f"error in {query!r}: {e}")
                continue
            elapsed = time.perf_counter() - t0
            print(f"\n{query!r}: top {len(results)} ({args.scorer}, {elapsed * 1000:.1f} ms)")
            for r in results:
                print(f"  {r}")
                if r.snippet:
                    print(f"      {r.snippet}")
        print(f"\ncache: {searcher.cache_info()}")
    print(f"total {time.perf_counter() - t_start:.2f} s (load + queries)")
    if args.trace_memory:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(f"peak memory {peak / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
