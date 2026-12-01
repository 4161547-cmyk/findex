"""Pydantic models at the HTTP boundary. Inside, findex keeps its Lab 2-3 dataclasses."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SearchHit(BaseModel):
    doc_id: int
    title: str
    path: str
    score: float
    snippet: str = Field(description="plain text")
    snippet_html: str = Field(description="HTML-escaped, query terms wrapped in <mark>")


class SearchResponse(BaseModel):
    query: str
    scorer: str
    mode: str = "keyword"
    page: int
    k: int
    total: int = Field(description="number of matching documents")
    pages: int
    took_ms: float
    results: list[SearchHit]


class DocumentResponse(BaseModel):
    doc_id: int
    title: str
    path: str
    length: int = Field(description="tokens")
    text: str | None = Field(description="full text; null if the corpus is not available to the server")


class StatsResponse(BaseModel):
    version: str
    semantic: bool = False
    documents: int
    terms: int
    tokens: int
    avg_doc_length: float
    positions: bool
    index_file_mib: float
    uptime_s: float


class Health(BaseModel):
    status: str
    documents: int | None = None


class ErrorResponse(BaseModel):
    detail: str
    request_id: str | None = None
