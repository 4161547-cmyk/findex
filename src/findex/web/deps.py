"""Dependencies: how routes get the index and the settings (and how tests swap them)."""

from __future__ import annotations

from fastapi import HTTPException, Request

from findex.ranking import Searcher
from findex.web.settings import Settings


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_searcher(request: Request) -> Searcher:
    """The Searcher over the loaded index; 503 while the index is still loading."""
    searcher: Searcher | None = request.app.state.searcher
    if searcher is None:
        raise HTTPException(status_code=503, detail="index is not loaded yet")
    return searcher
