"""Lab 8: performance regression tests (pytest-benchmark). CI fails if a budget is exceeded.

Budgets are ~10-40x the time on a laptop, so only a real regression (e.g. losing
vectorization) trips them, not a slow CI runner.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from pytest_benchmark.fixture import BenchmarkFixture

from findex.corpus import iter_documents
from findex.index import Index, build_index
from findex.ranking import Searcher


def measure[T](benchmark: BenchmarkFixture, fn: Callable[[], T]) -> tuple[T, float | None]:
    """Run *fn* under pytest-benchmark; return its result and the mean time (None if disabled)."""
    result = cast(T, benchmark(fn))
    stats: Any = benchmark.stats  # pytest-benchmark's stats objects carry no type information
    return result, None if stats is None else float(stats.stats.mean)


def test_bench_search_numpy(benchmark: BenchmarkFixture, small_index: Index) -> None:
    searcher = Searcher(small_index, cache_size=0)
    results, mean = measure(benchmark, lambda: searcher.search('(event OR hash) NOT java "event loop"', snippets=False))
    assert results
    assert mean is None or mean < 0.005


def test_bench_search_with_snippets(benchmark: BenchmarkFixture, small_index: Index) -> None:
    searcher = Searcher(small_index, cache_size=0)
    results, mean = measure(benchmark, lambda: searcher.search("event loop"))
    assert results and results[0].snippet
    assert mean is None or mean < 0.01


def test_bench_build_index(benchmark: BenchmarkFixture, corpus_dir: Path) -> None:
    docs = list(iter_documents(corpus_dir))
    index, mean = measure(benchmark, lambda: build_index(docs, positions=True))
    assert index.num_docs == 6
    assert mean is None or mean < 0.05
