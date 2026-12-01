"""Ranking: TF-IDF and BM25 scorers, top-k search with a query cache.

A *scorer* is anything callable as ``scorer(term, posting, index) -> float``
(Lab 3, one posting at a time) that can also score a whole postings list at
once with ``score_array(term, doc_ids, tfs, index) -> float64[n]`` (Lab 8,
NumPy). That contract is the :class:`Scorer` ``typing.Protocol``. ``TfIdf``
and ``BM25`` do not inherit from it: pyright checks them *structurally*.

Both paths compute bit-identical scores: the array expressions perform the same
IEEE operations in the same order as the scalar ones, and ``log(tf)`` uses
``math.log`` on the distinct tf values, so the rankings are identical (tested).
"""

from __future__ import annotations

import functools
import heapq
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from findex.documents import document_text
from findex.index import Index, IntArray
from findex.models import Posting
from findex.query import QuerySyntaxError, parse
from findex.search import SearchEngine
from findex.semantic import Embedder, Mode, SemanticIndex, chunk_of, rrf
from findex.snippets import make_snippet
from findex.timing import timed
from findex.tokenize import tokenize

log = logging.getLogger(__name__)

type FloatArray = npt.NDArray[np.float64]


class Scorer(Protocol):
    """Structural interface: any hashable object callable like this is a scorer.

    Hashable because scorers are part of the query-cache key.
    """

    def __call__(self, term: str, posting: Posting, index: Index, /) -> float: ...

    def score_array(self, term: str, doc_ids: IntArray, tfs: IntArray, index: Index, /) -> FloatArray: ...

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

    def score_array(self, term: str, doc_ids: IntArray, tfs: IntArray, index: Index, /) -> FloatArray:
        df = index.df(term)
        if not df:
            return np.zeros(len(tfs))
        return (1.0 + _log_table(tfs)) * math.log(index.num_docs / df)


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

    def score_array(self, term: str, doc_ids: IntArray, tfs: IntArray, index: Index, /) -> FloatArray:
        """All postings of *term* at once: the same formula as ``__call__``, as ufuncs."""
        dl = index.doc_len_array[doc_ids]  # fancy indexing: the length of every matching document
        norm = self.k1 * ((1.0 - self.b) + self.b * dl / index.avg_doc_length)
        tf = tfs.astype(np.float64)
        return self.idf(term, index) * (tf * (self.k1 + 1.0) / (tf + norm))


def _log_table(tfs: IntArray) -> FloatArray:
    """``log(tf)`` element-wise with ``math.log`` on the few distinct values (bit-identical to Lab 3)."""
    uniq, inverse = np.unique(tfs, return_inverse=True)
    return np.array([math.log(v) if v > 0 else 0.0 for v in uniq.tolist()], dtype=np.float64)[inverse]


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

    def __init__(
        self,
        index: Index,
        *,
        cache_size: int = 256,
        semantic: SemanticIndex | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.index = index
        self.semantic = semantic
        self.embedder = embedder
        self._ranked = functools.lru_cache(maxsize=cache_size)(self._rank)
        self._ranked_semantic = functools.lru_cache(maxsize=cache_size)(self._rank_semantic)
        self._snippet = functools.lru_cache(maxsize=4 * cache_size)(self._make_snippet)

    @property
    def semantic_available(self) -> bool:
        return self.semantic is not None and self.embedder is not None

    def _rank_semantic(self, query: str, n: int) -> tuple[tuple[int, float, int], ...]:
        if self.semantic is None or self.embedder is None:
            raise SemanticUnavailableError("no embeddings for this index: run `findex embed` first")
        return tuple(self.semantic.search(self.embedder.embed_query(query), n))

    def _rank_mode(
        self, query: str, scorer: Scorer, n: int, engine: SearchEngine, mode: Mode
    ) -> tuple[int, list[tuple[int, float, int]]]:
        """(total, [(doc_id, score, best chunk or -1)]) for the first *n* results in *mode*."""
        if mode == "keyword":
            total, ranked = self._ranked(query, scorer, n, engine)
            return total, [(d, s, -1) for d, s in ranked]
        pool = max(n, 100)
        sem = list(self._ranked_semantic(query, pool))
        if mode == "semantic":
            return len(sem), sem[:n]
        # hybrid: BM25 over ANY of the query's words (like a search box, not a Boolean AND),
        # fused with the semantic ranking by rank
        try:
            words = list(dict.fromkeys(parse(query).terms()))
        except QuerySyntaxError:
            words = list(dict.fromkeys(tokenize(query)))
        any_word = np.unique(np.concatenate([self.index.doc_id_array(w) for w in words] or [np.empty(0, np.int32)]))
        _, kw = rank_numpy(self.index, any_word.astype(np.int32), words, scorer, pool)
        best_chunk = {d: c for d, _, c in sem}
        fused = rrf([[d for d, _ in kw], [d for d, _, _ in sem]])
        return len(fused), [(d, s, best_chunk.get(d, -1)) for d, s in fused[:n]]

    def _make_snippet(self, doc_id: int, terms: frozenset[str], mark: tuple[str, str]) -> str:
        text = document_text(self.index, doc_id)
        return make_snippet(text, terms, mark=mark) if text else ""

    def _rank(
        self, query: str, scorer: Scorer, k: int, engine: SearchEngine
    ) -> tuple[int, tuple[tuple[int, float], ...]]:
        """(number of matching documents, top-k (doc_id, score) pairs)."""
        node = parse(query)
        if engine == "numpy":
            return rank_numpy(self.index, node.evaluate_array(self.index), list(dict.fromkeys(node.terms())), scorer, k)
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
        engine: SearchEngine = "numpy",
        snippets: bool = True,
        mark: tuple[str, str] = ("**", "**"),
        mode: Mode = "keyword",
    ) -> list[SearchResult]:
        return self.search_page(query, scorer, k, 1, engine=engine, snippets=snippets, mark=mark, mode=mode)[1]

    def search_page(
        self,
        query: str,
        scorer: Scorer | None = None,
        k: int = 10,
        page: int = 1,
        *,
        engine: SearchEngine = "numpy",
        snippets: bool = True,
        mark: tuple[str, str] = ("**", "**"),
        mode: Mode = "keyword",
    ) -> tuple[int, list[SearchResult]]:
        """Page *page* (1-based) of *k* results, plus the total number of matching documents.

        *mode*: ``keyword`` (Boolean match + BM25/TF-IDF), ``semantic`` (embeddings)
        or ``hybrid`` (both, fused with RRF).
        """
        scorer = scorer if scorer is not None else SCORERS["bm25"]
        hits_before = self._ranked.cache_info().hits
        total, ranked = self._rank_mode(" ".join(query.split()), scorer, k * page, engine, mode)
        if self._ranked.cache_info().hits > hits_before:
            log.debug("cache hit for %r", query)
        terms: frozenset[str] = frozenset()
        if snippets:
            try:
                terms = frozenset(parse(query).terms())
            except QuerySyntaxError:  # semantic queries are free text
                terms = frozenset(tokenize(query))
        results: list[SearchResult] = []
        for doc_id, score, chunk in ranked[k * (page - 1) :]:
            meta = self.index.meta(doc_id)
            snip = self._snippet(doc_id, terms, mark) if snippets else ""
            if snippets and not snip and chunk >= 0:  # semantic hit without the query's words: show its best chunk
                snip = _excerpt(chunk_of(self.index, doc_id, chunk))
            results.append(SearchResult(score, doc_id, meta.title, meta.path, snip))
        return total, results

    # functools has no public name for the CacheInfo named tuple type:
    def cache_info(self) -> functools._CacheInfo:  # pyright: ignore[reportPrivateUsage]
        return self._ranked.cache_info()


class SemanticUnavailableError(ValueError):
    """mode=semantic/hybrid without embeddings (or without the embedding model)."""


def _excerpt(chunk: str, width: int = 220) -> str:
    return chunk if len(chunk) <= width else chunk[:width].rsplit(" ", 1)[0] + "…"


def rank_numpy(
    index: Index, matched: IntArray, terms: list[str], scorer: Scorer, k: int
) -> tuple[int, tuple[tuple[int, float], ...]]:
    """Lab 8: score every matching document with array expressions, then top-k.

    ``scores[doc_ids] += ...`` is a scatter-add (doc_ids are unique within a term);
    ``np.partition`` finds the k-th best score in O(n), and only the candidates at
    or above it are sorted - by (score desc, doc_id asc), the same tie-break as Lab 3.
    """
    if not len(matched):
        return 0, ()
    scores = np.zeros(len(index.doc_len_array), dtype=np.float64)
    for term in terms:  # same order as Lab 3, so float sums are identical
        tp = index.arrays(term)
        if tp is not None:
            scores[tp.doc_ids] += scorer.score_array(term, tp.doc_ids, tp.tfs, index)
    cand_scores = scores[matched]
    if k < len(matched):
        kth = np.partition(-cand_scores, k - 1)[k - 1]  # O(n) selection
        keep = np.flatnonzero(-cand_scores <= kth)  # everything tied with the k-th as well
    else:
        keep = np.arange(len(matched))
    order = np.lexsort((matched[keep], -cand_scores[keep]))[:k]
    top = keep[order]
    return len(matched), tuple(zip(matched[top].tolist(), cand_scores[top].tolist(), strict=True))


def search(index: Index, query: str, scorer: Scorer | None = None, k: int = 10) -> list[SearchResult]:
    """One-off convenience wrapper (no cache reuse across calls)."""
    return Searcher(index).search(query, scorer, k)
