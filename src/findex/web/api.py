"""JSON API: /search, /docs/{doc_id}, /stats, /health."""

from __future__ import annotations

import math
import time
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request
from starlette.concurrency import run_in_threadpool

from findex import __version__
from findex.documents import document_text
from findex.query import PositionsRequiredError, QuerySyntaxError
from findex.ranking import SCORERS, Searcher, SemanticUnavailableError
from findex.web.deps import get_searcher, get_settings
from findex.web.highlight import MARK, plain, to_html
from findex.web.schemas import DocumentResponse, ErrorResponse, Health, SearchHit, SearchResponse, StatsResponse
from findex.web.settings import Settings

router = APIRouter(tags=["api"])

Q = Annotated[str, Query(min_length=1, max_length=200, description="query, e.g. `asyncio (task OR future) NOT thread`")]
K = Annotated[int, Query(ge=1, le=100, description="results per page")]
PAGE = Annotated[int, Query(ge=1, le=100, description="1-based page number")]
SCORER = Annotated[Literal["bm25", "tfidf"], Query(description="ranking function")]
SEARCHER = Annotated[Searcher, Depends(get_searcher)]
MODE = Annotated[Literal["keyword", "semantic", "hybrid"], Query(description="keyword (BM25), semantic, hybrid (RRF)")]


def run_search(
    searcher: Searcher,
    q: str,
    k: int,
    page: int,
    scorer: Literal["bm25", "tfidf"],
    mode: Literal["keyword", "semantic", "hybrid"] = "keyword",
) -> SearchResponse:
    """The CPU-bound part: parse, merge, score, snippets (~5-20 ms)."""
    t0 = time.perf_counter()
    try:
        total, results = searcher.search_page(q, SCORERS[scorer], k, page, mark=MARK, mode=mode)
    except (QuerySyntaxError, PositionsRequiredError) as e:
        raise HTTPException(status_code=400, detail=f"bad query: {e}") from None
    except SemanticUnavailableError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    hits = [
        SearchHit(
            doc_id=r.doc_id,
            title=r.title,
            path=r.path,
            score=round(r.score, 4),
            snippet=plain(r.snippet),
            snippet_html=str(to_html(r.snippet)),
        )
        for r in results
    ]
    return SearchResponse(
        query=q,
        scorer=scorer,
        page=page,
        k=k,
        total=total,
        pages=max(1, math.ceil(total / k)),
        took_ms=round((time.perf_counter() - t0) * 1000, 2),
        results=hits,
    )


ERRORS: dict[int | str, dict[str, object]] = {
    400: {"model": ErrorResponse, "description": "the query cannot be parsed"},
    503: {"model": ErrorResponse, "description": "the index is still loading"},
}


def search_router(*, async_route: bool) -> APIRouter:
    """``GET /search``. A plain ``def`` (the default): FastAPI runs it in its thread pool,
    so the CPU work never blocks the event loop. ``async_route=True`` exists only to
    benchmark the alternative (``SEARCH_ASYNC=1``)."""
    r = APIRouter(tags=["api"])

    if async_route:

        @r.get("/search", response_model=SearchResponse, responses=ERRORS)
        async def search_async(
            searcher: SEARCHER, q: Q, k: K = 10, page: PAGE = 1, scorer: SCORER = "bm25", mode: MODE = "keyword"
        ) -> SearchResponse:
            return run_search(searcher, q, k, page, scorer, mode)  # blocks the loop for the whole search

    else:

        @r.get("/search", response_model=SearchResponse, responses=ERRORS)
        def search(
            searcher: SEARCHER, q: Q, k: K = 10, page: PAGE = 1, scorer: SCORER = "bm25", mode: MODE = "keyword"
        ) -> SearchResponse:
            return run_search(searcher, q, k, page, scorer, mode)

    return r


@router.get("/docs/{doc_id}", response_model=DocumentResponse, responses={404: {"model": ErrorResponse}})
async def get_document(searcher: SEARCHER, doc_id: Annotated[int, Path(ge=0)]) -> DocumentResponse:
    index = searcher.index
    if doc_id not in index.doc_meta:
        raise HTTPException(status_code=404, detail=f"no document {doc_id}")
    meta = index.meta(doc_id)
    text = await run_in_threadpool(document_text, index, doc_id)  # file I/O: off the loop
    return DocumentResponse(doc_id=doc_id, title=meta.title, path=meta.path, length=index.doc_length(doc_id), text=text)


@router.get("/stats", response_model=StatsResponse)
def stats(request: Request, searcher: SEARCHER, settings: Annotated[Settings, Depends(get_settings)]) -> StatsResponse:
    index = searcher.index
    try:
        size = settings.index_path.stat().st_size / 2**20
    except OSError:
        size = 0.0
    return StatsResponse(
        version=__version__,
        semantic=searcher.semantic_available,
        documents=index.num_docs,
        terms=len(index),
        tokens=sum(index.doc_lengths.values()),
        avg_doc_length=round(index.avg_doc_length, 1),
        positions=index.has_positions,
        index_file_mib=round(size, 1),
        uptime_s=round(time.time() - request.app.state.started, 1),
    )


@router.get("/health", response_model=Health, responses={503: {"model": ErrorResponse}})
async def health(searcher: SEARCHER) -> Health:
    """200 only when the index is loaded and answers a lookup; 503 (from get_searcher) while loading."""
    return Health(status="ok", documents=searcher.index.num_docs)
