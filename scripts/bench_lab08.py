"""Lab 8 M2: the Lab 3 scorer vs the NumPy scorer, and the end-to-end effect.

    uv run python scripts/bench_lab08.py index.bin

Scorer table: the same query, ranked by
  * the Lab 3 code path - Python merge for the Boolean part, one ``scorer(term,
    posting, index)`` call per posting, ``heapq.nlargest`` (postings given as the
    ``list[Posting]`` objects the Lab 3-7 index held in memory), and
  * ``rank_numpy`` - NumPy set operations, one array expression per term, ``np.partition``.
Both produce the same ranking (tests/test_numpy.py). Median of many runs.
"""

from __future__ import annotations

import argparse
import heapq
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from findex import store
from findex.index import Index
from findex.models import Posting
from findex.query import Node, parse
from findex.ranking import BM25, Scorer, Searcher, rank_numpy


def lab3_rank(index: Index, plists: dict[str, list[Posting]], node: Node, scorer: Scorer, k: int) -> list[int]:
    matched = node.evaluate(index, "merge")
    matched_set = set(matched)
    scores: defaultdict[int, float] = defaultdict(float)
    for d in matched:
        scores[d] = 0.0
    for term in dict.fromkeys(node.terms()):
        for posting in plists.get(term, ()):
            if posting.doc_id in matched_set:
                scores[posting.doc_id] += scorer(term, posting, index)
    return [d for d, _ in heapq.nlargest(k, scores.items(), key=lambda kv: (kv[1], -kv[0]))]


def median_ms(fn: Callable[[], object], repeat: int) -> float:
    fn()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("--repeat", type=int, default=50)
    args = p.parse_args()

    t0 = time.perf_counter()
    index = store.load(args.index)
    print(f"load: {(time.perf_counter() - t0) * 1000:.0f} ms\n")
    scorer = BM25()
    queries = [
        ("common term", "the"),
        ("rare term", "memoryview"),
        ("3-term query", "python async await"),
        ("3-term OR query", "python OR async OR await"),
        ("phrase + NOT", 'python (async OR await) NOT java "event loop"'),
    ]
    print("| Query | Docs matched | Lab 3 scorer (ms) | NumPy scorer (ms) | Speedup |")
    print("|---|---|---|---|---|")
    for label, q in queries:
        node = parse(q)
        terms = list(dict.fromkeys(node.terms()))
        plists = {t: index[t] for t in terms if t in index}  # what Labs 3-7 kept in memory
        matched = node.evaluate_array(index)
        assert lab3_rank(index, plists, node, scorer, 10) == [
            d for d, _ in rank_numpy(index, matched, terms, scorer, 10)[1]
        ]
        slow = median_ms(lambda p=plists, n=node: lab3_rank(index, p, n, scorer, 10), args.repeat)
        fast = median_ms(lambda n=node, t=terms: rank_numpy(index, n.evaluate_array(index), t, scorer, 10), args.repeat)
        print(f"| {label}: `{q}` | {len(matched):,} | {slow:.2f} | {fast:.2f} | {slow / fast:.1f}× |", flush=True)

    print("\n| Query | `search()` with snippets, cache off (ms) |")
    print("|---|---|")
    searcher = Searcher(index, cache_size=0)
    for _, q in queries:
        print(f"| `{q}` | {median_ms(lambda q=q: searcher.search(q), 10):.1f} |", flush=True)


if __name__ == "__main__":
    main()
