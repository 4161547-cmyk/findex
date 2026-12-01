"""Lab 8 M3: precision@5 for keyword / semantic / hybrid on 15 labeled queries.

    uv run findex embed index.bin                 # once: ~1-3 min on a laptop CPU
    uv run python scripts/eval_lab08.py index.bin [--show]

10 queries from Lab 3 plus 5 paraphrases ("paraphrase": true) that avoid the
words the relevant documents use. Without embeddings only the keyword column
is computed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from findex.ranking import SCORERS, Searcher
from findex.semantic import FastEmbedder, Mode, SemanticIndex
from findex.store import open_index


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("--queries", type=Path, default=Path("eval/queries.json"))
    p.add_argument("--show", action="store_true")
    args = p.parse_args()
    queries = json.loads(args.queries.read_text(encoding="utf-8"))

    semantic = SemanticIndex.load(args.index)
    embedder = FastEmbedder(semantic.model) if semantic else None
    modes: list[Mode] = ["keyword", "semantic", "hybrid"] if semantic else ["keyword"]
    with open_index(args.index) as index:
        searcher = Searcher(index, semantic=semantic, embedder=embedder)
        totals = dict.fromkeys(modes, 0.0)
        para = dict.fromkeys(modes, 0.0)
        header = " | ".join(f"P@5 {m}" for m in modes)
        print(f"| Query | {header} |")
        print("|---|" + "---|" * len(modes))
        for q in queries:
            relevant = set(q["relevant"])
            row = []
            for m in modes:
                top = searcher.search(q["query"], SCORERS["bm25"], k=5, snippets=False, mode=m)
                p5 = sum(r.path in relevant for r in top) / 5
                totals[m] += p5
                if q.get("paraphrase"):
                    para[m] += p5
                row.append(f"{p5:.1f}")
                if args.show:
                    marks = ["+" if r.path in relevant else "-" for r in top]
                    print(f"<!-- {m} {q['query']!r}: {list(zip(marks, [r.path for r in top], strict=True))} -->")
            label = f"*{q['query']}* (paraphrase)" if q.get("paraphrase") else f"`{q['query']}`"
            print(f"| {label} | {' | '.join(row)} |")
        n_para = sum(1 for q in queries if q.get("paraphrase"))
        n_orig = len(queries) - n_para
        print(
            "| **mean, 10 original** | " + " | ".join(f"**{(totals[m] - para[m]) / n_orig:.2f}**" for m in modes) + " |"
        )
        print("| **mean, 5 paraphrases** | " + " | ".join(f"**{para[m] / n_para:.2f}**" for m in modes) + " |")
        print("| **mean, all 15** | " + " | ".join(f"**{totals[m] / len(queries):.2f}**" for m in modes) + " |")


if __name__ == "__main__":
    main()
