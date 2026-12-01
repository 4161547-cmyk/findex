"""Ranking: TF-IDF and BM25 scorers, top-k search with a query cache.

A *scorer* is anything callable as ``scorer(term, posting, index) -> float``.
That contract is the :class:`Scorer` ``typing.Protocol``. ``TfIdf`` and ``BM25``
do not inherit from it: pyright checks *structurally* that their ``__call__``
has a compatible signature.
"""

from __future__ import annotations

import functools
import heapq
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Literal, Protocol

from findex.documents import document_text
from findex.index import Index
from findex.models import Posting
from findex.query import parse
from findex.search import Engine
from findex.snippets import make_snippet
from findex.timing import timed

log = logging.getLogger(__name__)


class Scorer(Protocol):
    """Structural interface: any hashable object callable like this is a scorer.

    Hashable because scorers are part of the query-cache key.
    """

    def __call__(self, term: str, posting: Posting, index: Index, /) -> float: ...

    def __hash__(self) -> int: ...


type ScorerName = Literal["bm25", "tfidf"]


@dataclass(frozen=True)
class TfIdf:
    """score = (1 + log tf) * log(N / df). Frozen -> hashable -> usable as a cache key."""

    def __call__(self, term: str, posting: Posting, index: Index, /) -> float:
        df = index.df(term)
        if not df or not posting.tf:
            return 0.0
        return (1.0 + math.log(posting.tf)) * math.log(index.num_docs / df)


@dataclass(frozen=True)
class BM25:
    """Okapi BM25.

    * ``k1`` - term-frequency saturation: the tf part tends to ``k1 + 1`` as tf grows.
    * ``b`` - length normalization: 0 = ignore document length, 1 = full normalization.
    """

    k1: float = 1.5
    b: float = 0.75

    def idf(self, term: str, index: Index) -> float:
        df = index.df(term)
        return math.log(1.0 + (index.num_docs - df + 0.5) / (df + 0.5))

    def tf_part(self, tf: int, doc_len: int, avg_len: float) -> float:
        norm = self.k1 * (1.0 - self.b + self.b * doc_len / avg_len)
        return tf * (self.k1 + 1.0) / (tf + norm)

    def __call__(self, term: str, posting: Posting, index: Index, /) -> float:
        return self.idf(term, index) * self.tf_part(posting.tf, index.doc_length(posting.doc_id), index.avg_doc_length)


SCORERS: dict[ScorerName, Scorer] = {"bm25": BM25(), "tfidf": TfIdf()}


@dataclass(frozen=True, order=True)
class SearchResult:
    """``order=True`` compares fields in order: score first, then doc_id."""

    score: float
    doc_id: int
    title: str = field(compare=False)
    path: str = field(compare=False)
    snippet: str = field(default="", compare=False)

    def __str__(self) -> str:
        return f"{self.score:7.3f}  {self.title}  ({self.path})"


class Searcher:
    """Runs ranked queries against one index, with an LRU cache of query -> ranked ids.

    The cache lives on the instance (``lru_cache`` around a bound method), so it
    is dropped together with the index it belongs to.
    """

    def __init__(self, index: Index, *, cache_size: int = 256) -> None:
        self.index = index
        self._ranked = functools.lru_cache(maxsize=cache_size)(self._rank)
        self._snippet = functools.lru_cache(maxsize=4 * cache_size)(self._make_snippet)

    def _make_snippet(self, doc_id: int, terms: frozenset[str], mark: tuple[str, str]) -> str:
        text = document_text(self.index, doc_id)
        return make_snippet(text, terms, mark=mark) if text else ""

    def _rank(self, query: str, scorer: Scorer, k: int, engine: Engine) -> tuple[int, tuple[tuple[int, float], ...]]:
        """(number of matching documents, top-k (doc_id, score) pairs)."""
        node = parse(query)
        matched = node.evaluate(self.index, engine)
        if not matched:
            return 0, ()
        matched_set = set(matched)
        scores: defaultdict[int, float] = defaultdict(float)
        for doc_id in matched:  # pure NOT queries still return documents, with score 0
            scores[doc_id] = 0.0
        for term in dict.fromkeys(node.terms()):  # each distinct positive term once
            for posting in self.index.get(term, ()):
                if posting.doc_id in matched_set:
                    scores[posting.doc_id] += scorer(term, posting, self.index)
        # top-k in O(n log k); ties broken by smaller doc_id
        top = heapq.nlargest(k, scores.items(), key=lambda kv: (kv[1], -kv[0]))
        return len(matched), tuple(top)

    @timed
    def search(
        self,
        query: str,
        scorer: Scorer | None = None,
        k: int = 10,
        *,
        engine: Engine = "merge",
        snippets: bool = True,
        mark: tuple[str, str] = ("**", "**"),
    ) -> list[SearchResult]:
        return self.search_page(query, scorer, k, 1, engine=engine, snippets=snippets, mark=mark)[1]

    def search_page(
        self,
        query: str,
        scorer: Scorer | None = None,
        k: int = 10,
        page: int = 1,
        *,
        engine: Engine = "merge",
        snippets: bool = True,
        mark: tuple[str, str] = ("**", "**"),
    ) -> tuple[int, list[SearchResult]]:
        """Page *page* (1-based) of *k* results, plus the total number of matching documents."""
        scorer = scorer if scorer is not None else SCORERS["bm25"]
        hits_before = self._ranked.cache_info().hits
        total, ranked = self._ranked(" ".join(query.split()), scorer, k * page, engine)
        if self._ranked.cache_info().hits > hits_before:
            log.debug("cache hit for %r", query)
        terms: frozenset[str] = frozenset(parse(query).terms()) if snippets else frozenset()
        results: list[SearchResult] = []
        for doc_id, score in ranked[k * (page - 1) :]:
            meta = self.index.meta(doc_id)
            snip = self._snippet(doc_id, terms, mark) if snippets else ""
            results.append(SearchResult(score, doc_id, meta.title, meta.path, snip))
        return total, results

    # functools has no public name for the CacheInfo named tuple type:
    def cache_info(self) -> functools._CacheInfo:  # pyright: ignore[reportPrivateUsage]
        return self._ranked.cache_info()


def search(index: Index, query: str, scorer: Scorer | None = None, k: int = 10) -> list[SearchResult]:
    """One-off convenience wrapper (no cache reuse across calls)."""
    return Searcher(index).search(query, scorer, k)
