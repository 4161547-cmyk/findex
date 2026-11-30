"""Lab 3 M2: the three ranking sanity checks, on the real corpus.

uv run python scripts/sanity_lab03.py index.bin
"""

from __future__ import annotations

import argparse
from pathlib import Path

from findex.models import Posting
from findex.ranking import BM25, Searcher, TfIdf
from findex.store import open_index


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    args = p.parse_args()
    bm25, tfidf = BM25(), TfIdf()

    with open_index(args.index) as ix:
        avg = ix.avg_doc_length
        print(f"{ix!r}, avg_doc_length = {avg:.0f} tokens\n")

        # 1. rare term beats common term ---------------------------------------
        common, rare = "function", "memoryview"
        print(f"1) Rare beats common: df({common!r}) = {ix.df(common)}, df({rare!r}) = {ix.df(rare)}")
        print(f"   idf BM25: {bm25.idf(common, ix):.3f} vs {bm25.idf(rare, ix):.3f}")
        target = min(ix.doc_lengths, key=lambda d: abs(ix.doc_length(d) - avg))  # an average-length doc
        one = Posting(target, 1)
        print(
            f"   one occurrence in an average doc -> BM25 {common!r}: {bm25(common, one, ix):.3f}, "
            f"{rare!r}: {bm25(rare, one, ix):.3f}"
        )
        res = Searcher(ix).search(f"{common} OR {rare}", bm25, k=3, snippets=False)
        has_rare = {pp.doc_id for pp in ix[rare]}
        print(f"   query '{common} OR {rare}' top 3: ")
        for r in res:
            print(f"     {r.score:6.2f} {r.path}  contains {rare!r}: {r.doc_id in has_rare}")

        # 2. saturation: the 20th repetition adds almost nothing --------------
        term = "generator"
        print(f"\n2) Saturation (term {term!r}, document of average length)")
        print("   tf | BM25   | +gain  | TF-IDF | +gain")
        prev_b = prev_t = 0.0
        for tf in (1, 2, 3, 5, 10, 19, 20):
            post = Posting(target, tf)
            b, t = bm25(term, post, ix), tfidf(term, post, ix)
            print(f"   {tf:>2} | {b:6.3f} | {b - prev_b:+.3f} | {t:6.3f} | {t - prev_t:+.3f}")
            prev_b, prev_t = b, t
        b19, b20 = bm25(term, Posting(target, 19), ix), bm25(term, Posting(target, 20), ix)
        b1, b2 = bm25(term, Posting(target, 1), ix), bm25(term, Posting(target, 2), ix)
        ratio = (b20 - b19) / (b2 - b1)
        print(f"   gain of the 2nd occurrence: {b2 - b1:.3f}; of the 20th: {b20 - b19:.4f} ({ratio:.1%})")
        print(f"   upper bound as tf -> inf: idf * (k1 + 1) = {bm25.idf(term, ix) * (bm25.k1 + 1):.3f}")

        # 3. short doc with one match beats a long doc with one match ---------
        term = "decorator"
        ones = [pp for pp in ix[term] if pp.tf == 1]
        short = min(ones, key=lambda pp: ix.doc_length(pp.doc_id))
        long_ = max(ones, key=lambda pp: ix.doc_length(pp.doc_id))
        print(f"\n3) Length normalization (term {term!r}, tf = 1 in both)")
        for label, pp in (("short", short), ("long", long_)):
            print(
                f"   {label:<5} {ix.meta(pp.doc_id).path:<48} {ix.doc_length(pp.doc_id):>7} tokens  "
                f"BM25 {bm25(term, pp, ix):.3f}  TF-IDF {tfidf(term, pp, ix):.3f}"
            )
        print(f"   with b = 0 (no length normalization) both get {BM25(b=0)(term, short, ix):.3f}")


if __name__ == "__main__":
    main()
