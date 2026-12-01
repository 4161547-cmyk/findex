"""The ASGI application: ``create_app()`` is the factory uvicorn calls.

INDEX_PATH=index.bin uvicorn --factory findex.web.app:create_app
findex serve --index index.bin             # the same, through the CLI
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from findex import __version__, store
from findex.ranking import Searcher
from findex.semantic import Embedder, FastEmbedder, SemanticIndex
from findex.web import api, ui
from findex.web.logs import request_id
from findex.web.settings import Settings

log = logging.getLogger("findex.web")
HERE = Path(__file__).parent


def load_semantic(settings: Settings) -> tuple[SemanticIndex | None, Embedder | None]:
    """Embeddings + model, if `findex embed` was run for this index; otherwise keyword-only."""
    semantic = SemanticIndex.load(settings.index_path)
    if semantic is None:
        return None, None
    try:
        embedder = FastEmbedder(semantic.model, cache_dir=str(settings.model_cache) if settings.model_cache else None)
    except Exception as e:
        log.error("embedding model %s unavailable (%s): semantic search off", semantic.model, e)
        return None, None
    return semantic, embedder


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        """Startup/shutdown - Lab 3's context manager, async.

        The index loads in a worker thread *after* the server starts listening,
        so the platform sees the port open at once and /health answers 503
        ("loading") until the index is in memory, then 200.
        """
        app.state.settings = settings
        app.state.searcher = None
        app.state.started = time.time()

        async def load() -> None:
            t0 = time.perf_counter()
            try:
                index = await asyncio.to_thread(store.load, settings.index_path)
            except (OSError, ValueError, TypeError, EOFError) as e:
                log.error("cannot load index %s: %s", settings.index_path, e)
                return
            semantic, embedder = None, None
            if settings.semantic:
                semantic, embedder = await asyncio.to_thread(load_semantic, settings)
            app.state.searcher = Searcher(index, cache_size=settings.cache_size, semantic=semantic, embedder=embedder)
            log.info(
                "index %s loaded in %.1f s: %r; semantic search %s",
                settings.index_path,
                time.perf_counter() - t0,
                index,
                "on" if embedder else "off",
            )

        loader = asyncio.create_task(load())
        try:
            yield
        finally:
            loader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await loader
            searcher: Searcher | None = app.state.searcher
            if searcher is not None:
                searcher.index.close()
            log.info("shut down")

    app = FastAPI(
        title="findex",
        version=__version__,
        description="Full-text search over the documentation of the Python ecosystem (BM25, phrases, Boolean).",
        lifespan=lifespan,
    )
    # set here too, so tests that skip the lifespan still have them
    app.state.settings = settings
    app.state.searcher = None
    app.state.started = time.time()

    @app.middleware("http")
    async def request_ids(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Tag every request with an id (or the caller's X-Request-ID); turn crashes into a clean 500."""
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id.set(rid)
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error on %s %s", request.method, request.url.path)
            response = JSONResponse({"detail": "Internal Server Error", "request_id": rid}, status_code=500)
        finally:
            request_id.reset(token)
        response.headers["X-Request-ID"] = rid
        return response

    app.include_router(api.router)
    app.include_router(api.search_router(async_route=settings.search_async))
    app.include_router(ui.router)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    return app
