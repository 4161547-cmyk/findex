"""Lab 7: the API and pages through TestClient, with dependency_overrides (no index file)."""

from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from findex.index import Index
from findex.ranking import Searcher
from findex.web import create_app
from findex.web.deps import get_searcher
from findex.web.settings import Settings


@pytest.fixture
def app(small_index: Index, tmp_path: Path) -> FastAPI:
    application = create_app(Settings(index_path=tmp_path / "does-not-exist.bin"))
    searcher = Searcher(small_index)
    application.dependency_overrides[get_searcher] = lambda: searcher
    return application


def open_client(app: FastAPI, raise_server_exceptions: bool = True) -> httpx.Client:
    """TestClient *is* an httpx.Client; typing it as one keeps pyright strict happy
    (starlette's TestClient currently resolves to an unknown type)."""
    client: httpx.Client = TestClient(app, raise_server_exceptions=raise_server_exceptions)
    return client


@pytest.fixture
def client(app: FastAPI) -> Iterator[httpx.Client]:
    with open_client(app, raise_server_exceptions=False) as c:
        yield c


def test_search_ok(client: httpx.Client) -> None:
    r = client.get("/search", params={"q": '"event loop" OR gil', "k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 2 and body["pages"] == 1 and len(body["results"]) == 2
    hit = body["results"][0]
    assert hit["title"] == "asyncio basics"
    assert "<mark>event</mark>" in hit["snippet_html"] and "<mark>" not in hit["snippet"]
    assert r.headers["x-request-id"]


def test_pagination(client: httpx.Client) -> None:
    first = client.get("/search", params={"q": "NOT zzz", "k": 2, "page": 1}).json()
    second = client.get("/search", params={"q": "NOT zzz", "k": 2, "page": 2}).json()
    assert first["total"] == 6 and first["pages"] == 3
    ids = [h["doc_id"] for h in first["results"]] + [h["doc_id"] for h in second["results"]]
    assert len(set(ids)) == 4


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"q": ""},
        {"q": "x", "k": "abc"},
        {"q": "x", "k": 0},
        {"q": "x", "k": 101},
        {"q": "x", "scorer": "pagerank"},
        {"q": "x", "page": 0},
        {"q": "x" * 201},
    ],
)
def test_validation_422(client: httpx.Client, params: dict[str, str | int]) -> None:
    r = client.get("/search", params=params)
    assert r.status_code == 422 and "detail" in r.json()


def test_bad_query_400(client: httpx.Client) -> None:
    r = client.get("/search", params={"q": "a OR"})
    assert r.status_code == 400 and "bad query" in r.json()["detail"]


def test_document_and_404(client: httpx.Client) -> None:
    r = client.get("/docs/0")
    assert r.status_code == 200 and r.json()["title"] and r.json()["text"]
    assert client.get("/docs/999").status_code == 404
    assert client.get("/docs/-1").status_code == 422


def test_stats(client: httpx.Client) -> None:
    body = client.get("/stats").json()
    assert body["documents"] == 6 and body["terms"] > 50 and body["positions"] is True


def test_health_ok_with_index(client: httpx.Client) -> None:
    assert client.get("/health").json() == {"status": "ok", "documents": 6}


def test_health_503_when_index_not_loaded(tmp_path: Path) -> None:
    app = create_app(Settings(index_path=tmp_path / "missing.bin"))
    with open_client(app) as c:
        r = c.get("/health")
        assert r.status_code == 503 and r.json()["detail"] == "index is not loaded yet"
        assert c.get("/search", params={"q": "x"}).status_code == 503


def test_lifespan_loads_real_file(index_file: Path) -> None:
    import time

    with open_client(create_app(Settings(index_path=index_file))) as c:
        for _ in range(100):  # the index loads in a background thread
            if c.get("/health").status_code == 200:
                break
            time.sleep(0.02)
        assert c.get("/health").json()["documents"] == 6


def test_unexpected_error_is_clean_500(app: FastAPI, client: httpx.Client) -> None:
    def boom() -> Searcher:
        raise RuntimeError("secret internal detail")

    app.dependency_overrides[get_searcher] = boom
    r = client.get("/search", params={"q": "x"}, headers={"X-Request-ID": "abc123"})
    assert r.status_code == 500
    assert r.json() == {"detail": "Internal Server Error", "request_id": "abc123"}
    assert "secret" not in r.text and "Traceback" not in r.text


def test_openapi_docs(client: httpx.Client) -> None:
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert {"/search", "/docs/{doc_id}", "/stats", "/health"} <= set(schema["paths"])


def test_pages(client: httpx.Client) -> None:
    home = client.get("/")
    assert home.status_code == 200 and "Search the Python docs" in home.text
    page = client.get("/", params={"q": "event loop"})
    assert "<mark>event</mark>" in page.text and "asyncio basics" in page.text
    doc = client.get("/doc/0", params={"q": "event"})
    assert doc.status_code == 200
    assert client.get("/doc/999").status_code == 404
    assert client.get("/static/style.css").status_code == 200


def test_html_is_escaped(app: FastAPI, client: httpx.Client) -> None:
    r = client.get("/", params={"q": "<script>alert(1)</script>"})
    assert "<script>alert(1)</script>" not in r.text


def test_async_route_variant(small_index: Index, tmp_path: Path) -> None:
    app = create_app(Settings(index_path=tmp_path / "x", search_async=True))
    app.dependency_overrides[get_searcher] = lambda: Searcher(small_index)
    with open_client(app) as c:
        assert c.get("/search", params={"q": "event"}).json()["total"] == 2


def test_semantic_mode_without_embeddings_is_400(client: httpx.Client) -> None:
    r = client.get("/search", params={"q": "x", "mode": "semantic"})
    assert r.status_code == 400 and "findex embed" in r.json()["detail"]
    assert client.get("/search", params={"q": "x", "mode": "fuzzy"}).status_code == 422
