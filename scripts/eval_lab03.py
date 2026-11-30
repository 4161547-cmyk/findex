"""Lab 3 M4: precision@5 of TF-IDF vs BM25 on hand-labeled queries.

    uv run python scripts/eval_lab03.py index.bin [--queries eval/queries.json]

P@5 = (number of the top-5 results that are in the query's "relevant" list) / 5.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from findex.ranking import SCORERS, Searcher
from findex.store import open_index


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("--queries", type=Path, default=Path("eval/queries.json"))
    p.add_argument("--show", action="store_true", help="print the top 5 of every query")
    args = p.parse_args()
    queries = json.loads(args.queries.read_text(encoding="utf-8"))

    with open_index(args.index) as index:
        searcher = Searcher(index)
        totals = {name: 0.0 for name in ("tfidf", "bm25")}
        print("| Query | P@5 TF-IDF | P@5 BM25 |")
        print("|---|---|---|")
        for q in queries:
            relevant = set(q["relevant"])
            row = []
            for name in totals:
                top = searcher.search(q["query"], SCORERS[name], k=5, snippets=False)
                p5 = sum(r.path in relevant for r in top) / 5
                totals[name] += p5
                row.append(p5)
                if args.show:
                    marks = ["+" if r.path in relevant else "-" for r in top]
                    print(f"<!-- {name} {q['query']!r}: {list(zip(marks, [r.path for r in top], strict=True))} -->")
            print(f"| `{q['query']}` | {row[0]:.1f} | {row[1]:.1f} |")
        n = len(queries)
        print(f"| **mean** | **{totals['tfidf'] / n:.2f}** | **{totals['bm25'] / n:.2f}** |")


if __name__ == "__main__":
    main()
