"""Lab 1 pipeline: the lazy and eager statistics agree."""

from pathlib import Path

from findex.corpus import iter_documents
from findex.stats import compute_stats, compute_stats_eager


def test_lazy_and_eager_agree(corpus_dir: Path) -> None:
    lazy = compute_stats(iter_documents(corpus_dir))
    eager = compute_stats_eager(iter_documents(corpus_dir))
    assert (lazy.documents, lazy.tokens, lazy.vocabulary) == (eager.documents, eager.tokens, eager.vocabulary)
    assert lazy.counts == eager.counts
    assert lazy.documents == 6 and lazy.counts["event"] == 3


def test_stats_consumes_a_generator_once(corpus_dir: Path) -> None:
    docs = iter_documents(corpus_dir)
    assert compute_stats(docs).documents == 6
    assert compute_stats(docs).documents == 0  # exhausted: generators are single-pass
