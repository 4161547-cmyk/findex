"""Lab 6: the crawler, tested with httpx.MockTransport - no live network."""

import asyncio
import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from findex.corpus import iter_documents
from findex.crawler import USER_AGENT, CrawlStats, Page, RobotsCache, canonicalize, crawl, fetch
from findex.crawler.crawl import parse_html
from findex.crawler.fetch import backoff_delay, retry_after_seconds
from findex.documents import document_text
from findex.index import build_index

Handler = Callable[[httpx.Request], httpx.Response]


def client_for(handler: Handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True, max_redirects=5)


class Sleeps:
    """A fake asyncio.sleep that records delays instead of waiting."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


# ---------------------------------------------------------------- urls


@pytest.mark.parametrize(
    ("url", "canonical"),
    [
        ("HTTPS://Docs.Python.org/3/Library/", "https://docs.python.org/3/Library"),
        ("https://example.com", "https://example.com/"),
        ("https://example.com:443/a#section", "https://example.com/a"),
        ("http://example.com:8080//a//b/", "http://example.com:8080/a/b"),
        ("https://example.com/dir/index.html", "https://example.com/dir"),
        ("https://example.com/s?b=2&a=1", "https://example.com/s?a=1&b=2"),
        ("mailto:me@example.com", None),
        ("ftp://example.com/file", None),
        ("http://[bad", None),
    ],
)
def test_canonicalize(url: str, canonical: str | None) -> None:
    assert canonicalize(url) == canonical


# ---------------------------------------------------------------- fetch


def test_fetch_retries_5xx_then_succeeds() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503)
        return httpx.Response(200, html="<p>ok</p>")

    sleeps = Sleeps()

    async def go() -> None:
        async with client_for(handler) as c:
            r = await fetch(c, "https://x.test/", sleep=sleeps, rng=lambda: 0.0)
        assert r.ok and r.status == 200 and r.attempts == 3
        assert sleeps.delays == [0.5, 1.0]  # base * 2**attempt, jitter 0

    asyncio.run(go())


def test_fetch_honors_retry_after_on_429() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("x-retried"):
            return httpx.Response(200, html="ok")
        return httpx.Response(429, headers={"Retry-After": "7"})

    sleeps = Sleeps()

    async def go() -> None:
        async with client_for(handler) as c:
            r = await fetch(c, "https://x.test/", sleep=sleeps, max_retries=2)
        assert r.status == 429 and r.attempts == 3 and r.error == "HTTP 429"
        assert sleeps.delays == [7.0, 7.0]

    asyncio.run(go())


def test_fetch_does_not_retry_404() -> None:
    sleeps = Sleeps()

    async def go() -> None:
        async with client_for(lambda r: httpx.Response(404)) as c:
            r = await fetch(c, "https://x.test/missing", sleep=sleeps)
        assert r.status == 404 and r.attempts == 1 and not r.ok and sleeps.delays == []

    asyncio.run(go())


def test_fetch_timeout_is_retried_and_reported() -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200)

    sleeps = Sleeps()

    async def go() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(slow)) as c:
            r = await fetch(c, "https://x.test/", timeout=0.01, max_retries=1, sleep=sleeps)
        assert r.status is None and r.attempts == 2 and r.error is not None and "timeout" in r.error

    asyncio.run(go())


def test_fetch_redirect_loop_is_final() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        nxt = "/b" if request.url.path == "/a" else "/a"
        return httpx.Response(302, headers={"Location": nxt})

    async def go() -> None:
        async with client_for(handler) as c:
            r = await fetch(c, "https://x.test/a")
        assert r.error == "redirect loop" and r.attempts == 1

    asyncio.run(go())


def test_backoff_and_retry_after_parsing() -> None:
    assert backoff_delay(0, 0.5, 10, lambda: 0.0) == 0.5
    assert backoff_delay(10, 0.5, 10, lambda: 1.0) == 10.5  # capped, plus jitter
    assert retry_after_seconds("120") == 60.0  # capped
    assert retry_after_seconds("Wed, 21 Oct 2015 07:28:00 GMT", now=1445412470.0) == 10.0
    assert retry_after_seconds("soon") is None and retry_after_seconds(None) is None


# ---------------------------------------------------------------- robots


def test_robots_cache_obeys_and_fetches_once() -> None:
    hits: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.path)
        return httpx.Response(200, text="User-agent: *\nDisallow: /private/\nCrawl-delay: 2\n")

    async def go() -> None:
        async with client_for(handler) as c:
            robots = RobotsCache(c, USER_AGENT)
            results = await asyncio.gather(*(robots.allowed(f"https://x.test/p{i}") for i in range(5)))
            assert all(results)
            assert not await robots.allowed("https://x.test/private/secret")
            assert await robots.crawl_delay("https://x.test/") == 2.0
        assert hits == ["/robots.txt"]

    asyncio.run(go())


@pytest.mark.parametrize(("status", "allowed"), [(404, True), (503, False)])
def test_robots_missing_vs_server_error(status: int, allowed: bool) -> None:
    async def go() -> None:
        async with client_for(lambda r: httpx.Response(status)) as c:
            assert await RobotsCache(c, USER_AGENT).allowed("https://x.test/a") is allowed

    asyncio.run(go())


# ---------------------------------------------------------------- crawl


def site(n_pages: int, requested: list[str]) -> Handler:
    """A fake site: page i links to i+1, i+2, the home page (dupes), a #fragment, an external host."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        requested.append(path)
        if path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private\n")
        if path == "/broken":
            return httpx.Response(500)
        i = int(path.strip("/p") or 0)
        links = "".join(f'<a href="/p{j}">p{j}</a>' for j in (i + 1, i + 2) if j < n_pages)
        links += '<a href="/">home</a><a href="/p1#top">frag</a><a href="https://other.test/x">ext</a>'
        links += '<a href="/private/x">secret</a><a href="/broken">broken</a>'
        body = (
            f"<html><head><title>Page {i}</title></head>"
            f"<body><nav>menu</nav><main>Text of page {i}. {links}</main></body></html>"
        )
        return httpx.Response(200, html=body)

    return handler


def run_crawl(n_pages: int, max_pages: int, concurrency: int = 4) -> tuple[list[Page], list[str], CrawlStats]:
    requested: list[str] = []
    stats = CrawlStats()

    async def go() -> list[Page]:
        client = client_for(site(n_pages, requested))
        pages = [
            p
            async for p in crawl(
                ["https://site.test/"],
                max_pages=max_pages,
                concurrency=concurrency,
                per_host=concurrency,
                min_delay=0,
                user_agent=USER_AGENT,
                client=client,
                stats=stats,
                backoff_base=0.001,
            )
        ]
        await client.aclose()
        return pages

    return asyncio.run(go()), requested, stats


def test_crawl_visits_each_page_once_and_stays_in_domain() -> None:
    pages, requested, stats = run_crawl(n_pages=30, max_pages=1000)
    assert len(pages) == 30 == stats.pages
    assert len({p.url for p in pages}) == 30
    page_requests = [r for r in requested if r.startswith("/p") or r == "/"]
    assert len(page_requests) == len(set(page_requests))  # never fetched twice
    assert "/private/x" not in requested  # robots.txt obeyed
    assert requested.count("/robots.txt") == 1
    assert stats.errors == 1  # /broken: 500, retried, then counted once
    assert pages[0].title == "Page 0" and "menu" not in pages[0].text  # nav stripped


def test_crawl_stops_at_max_pages() -> None:
    pages, _, stats = run_crawl(n_pages=500, max_pages=25, concurrency=8)
    assert len(pages) == 25 and stats.in_flight == 0


def test_breaking_out_early_cleans_up() -> None:
    async def go() -> int:
        n = 0
        async with client_for(site(100, [])) as client:
            agen = crawl(
                ["https://site.test/"], max_pages=100, concurrency=4, min_delay=0, user_agent="t", client=client
            )
            async for _ in agen:
                n += 1
                if n == 3:
                    break
            await agen.aclose()
        assert not [t for t in asyncio.all_tasks() if t.get_name().startswith("crawl")]
        return n

    assert asyncio.run(go()) == 3


def test_parse_html_extracts_title_text_links() -> None:
    title, text, links = parse_html(
        "<title> T </title><script>x=1</script><body><p>Hello <b>world</b></p><a href='a.html'>a</a></body>",
        "https://h.test/dir/",
    )
    assert (title, links) == ("T", ["https://h.test/dir/a.html"])
    assert "Hello" in text and "x=1" not in text


def test_crawled_jsonl_is_indexable_with_snippets(tmp_path: Path) -> None:
    pages, _, _ = run_crawl(n_pages=5, max_pages=5)
    out = tmp_path / "crawl.jsonl"
    out.write_text("".join(json.dumps(p.to_json()) + "\n" for p in pages), encoding="utf-8")
    index = build_index(iter_documents(out), positions=True, root=str(out))
    assert index.num_docs == 5
    assert {m.title for m in index.doc_meta.values()} == {f"Page {i}" for i in range(5)}
    meta = index.meta(3)
    assert meta.path.startswith("https://site.test/") and meta.offset > 0
    text = document_text(index, 3)
    assert text is not None and text.startswith("Text of page")
