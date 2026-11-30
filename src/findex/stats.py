"""Corpus statistics in one streaming pass.

    python -m findex.stats data/ [--limit N] [--top 50] [--eager]

Prints document count, token count, vocabulary size, the top terms, the
elapsed wall time and the peak memory traced by ``tracemalloc``.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import time
import tracemalloc
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from findex.corpus import Document, iter_documents
from findex.tokenize import tokenize


@dataclass
class CorpusStats:
    documents: int
    tokens: int
    counts: Counter[str]

    @property
    def vocabulary(self) -> int:
        return len(self.counts)


def compute_stats(docs: Iterable[Document]) -> CorpusStats:
    """Lazy version: one document is alive at a time; only the Counter grows."""
    counts: Counter[str] = Counter()
    n_docs = 0
    for doc in docs:
        n_docs += 1
        counts.update(tokenize(doc.text))  # Counter.update consumes the generator
    return CorpusStats(n_docs, counts.total(), counts)


def compute_stats_eager(docs: Iterable[Document]) -> CorpusStats:
    """Deliberately eager version (Lab 1, M4): everything becomes a list first."""
    all_docs = list(docs)  # 1. every document text in RAM
    all_tokens = [list(tokenize(d.text)) for d in all_docs]  # 2. a list of lists of str
    counts: Counter[str] = Counter()
    for doc_tokens in all_tokens:  # 3. only now count
        counts.update(doc_tokens)
    return CorpusStats(len(all_docs), sum(len(t) for t in all_tokens), counts)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m findex.stats", description="Corpus statistics")
    parser.add_argument("root", type=Path, help="corpus directory or .jsonl file")
    parser.add_argument("--limit", type=int, default=None, help="only the first N documents")
    parser.add_argument("--top", type=int, default=50, help="how many top terms to print")
    parser.add_argument("--eager", action="store_true", help="use the eager (list-based) version")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    docs = iter_documents(args.root)
    if args.limit is not None:
        docs = itertools.islice(docs, args.limit)  # lazy "first N", no list

    tracemalloc.start()
    t0 = time.perf_counter()
    stats = (compute_stats_eager if args.eager else compute_stats)(docs)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"version:     {'eager (lists)' if args.eager else 'lazy (generators)'}")
    print(f"documents:   {stats.documents:,}")
    print(f"tokens:      {stats.tokens:,}")
    print(f"vocabulary:  {stats.vocabulary:,}")
    print(f"elapsed:     {elapsed:.2f} s")
    print(f"peak memory: {peak / 2**20:.1f} MiB")
    print(f"\ntop {args.top} terms:")
    for rank, (term, count) in enumerate(stats.counts.most_common(args.top), start=1):
        print(f"{rank:>3}. {term:<20} {count:>10,}")


if __name__ == "__main__":
    main()
