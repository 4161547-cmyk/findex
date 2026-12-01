"""Lab 8 M1: where does `search` spend its time? (cProfile, search only - the index is loaded first)

uv run python scripts/profile_lab08.py index.bin "python async await" --repeat 30 -o docs/profiles/search_hot.prof
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import time
from pathlib import Path

from findex import store
from findex.ranking import Searcher


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("query")
    p.add_argument("--repeat", type=int, default=30)
    p.add_argument("--snippets", action="store_true")
    p.add_argument("-o", "--out", type=Path, default=Path("docs/profiles/search_hot.prof"))
    args = p.parse_args()

    t0 = time.perf_counter()
    index = store.load(args.index)
    print(f"load: {time.perf_counter() - t0:.2f} s (not profiled)")
    searcher = Searcher(index, cache_size=0)
    searcher.search(args.query, snippets=args.snippets)  # warm up

    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    for _ in range(args.repeat):
        searcher.search(args.query, snippets=args.snippets)
    prof.disable()
    per_query = (time.perf_counter() - t0) / args.repeat * 1000
    print(f"{args.query!r}: {per_query:.1f} ms per query under cProfile ({args.repeat} runs)\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    prof.dump_stats(args.out)
    pstats.Stats(prof).sort_stats("tottime").print_stats(12)


if __name__ == "__main__":
    main()
