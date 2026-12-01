"""HTML pages: the search page and the document view (Jinja2, server-rendered; htmx optional)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from findex.documents import document_text
from findex.query import QuerySyntaxError, parse
from findex.ranking import Searcher
from findex.snippets import highlight
from findex.web.api import run_search
from findex.web.deps import get_searcher
from findex.web.highlight import MARK, to_html
from findex.web.schemas import SearchResponse

router = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

EXAMPLES = [
    'asyncio "event loop"',
    "dataframe groupby",
    "pytest fixture scope",
    "unicode normalization",
    "django queryset filter",
    "python (async OR await) NOT java",
]


@router.get("/", response_class=HTMLResponse)
def home(
    request: Request,
    searcher: Annotated[Searcher, Depends(get_searcher)],
    q: Annotated[str, Query(max_length=200)] = "",
    page: Annotated[int, Query(ge=1, le=100)] = 1,
    scorer: Literal["bm25", "tfidf"] = "bm25",
    mode: Literal["keyword", "semantic", "hybrid"] = "keyword",
) -> HTMLResponse:
    result: SearchResponse | None = None
    error = None
    if not searcher.semantic_available:
        mode = "keyword"
    if q.strip():
        try:
            result = run_search(searcher, q, 10, page, scorer, mode)
        except HTTPException as e:
            error = str(e.detail)
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "q": q,
            "scorer": scorer,
            "mode": mode,
            "semantic": searcher.semantic_available,
            "result": result,
            "error": error,
            "examples": EXAMPLES,
            "docs": searcher.index.num_docs,
            "terms": len(searcher.index),
        },
    )


@router.get("/doc/{doc_id}", response_class=HTMLResponse)
def document(
    request: Request,
    searcher: Annotated[Searcher, Depends(get_searcher)],
    doc_id: int,
    q: Annotated[str, Query(max_length=200)] = "",
) -> HTMLResponse:
    index = searcher.index
    if doc_id not in index.doc_meta:
        raise HTTPException(status_code=404, detail=f"no document {doc_id}")
    meta = index.meta(doc_id)
    text = document_text(index, doc_id) or "(the corpus text is not available on this server)"
    try:
        terms = frozenset(parse(q).terms()) if q.strip() else frozenset[str]()
    except QuerySyntaxError:
        terms = frozenset[str]()
    body = to_html(highlight(text, terms, MARK))
    return templates.TemplateResponse(
        request,
        "doc.html",
        {"q": q, "meta": meta, "doc_id": doc_id, "length": index.doc_length(doc_id), "body": body},
    )
