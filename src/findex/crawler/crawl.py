"""``crawl()``: an async generator of pages over a Queue frontier and TaskGroup workers.

Shape::

    crawl() ──creates──> runner task ── TaskGroup ──> N worker tasks
       ^                                                │ fetch, parse, enqueue links
       └──── results queue (Page | None) <──────────────┘

* the **frontier** is an ``asyncio.Queue`` of canonical URLs; ``seen`` makes
  sure a URL is queued (and so fetched) at most once;
* a **global semaphore** bounds requests in flight; a **per-host semaphore** and
  a per-host minimum delay keep us polite to each server;
* at ``max_pages`` the workers are cancelled, the HTTP client is closed, and
  the generator ends. Breaking out of ``async for`` early cleans up the same way.

The workers only parse HTML (selectolax, C code, ~ms per page). Tokenizing and
indexing never happen here: they would block the event loop for every other
request in flight. The consumer writes pages to JSON lines; ``findex index``
runs later, outside the loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncGenerator, Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from urllib.parse import urljoin, urlsplit

import httpx
from selectolax.lexbor import LexborHTMLParser

from findex.crawler.fetch import FetchResult, fetch
from findex.crawler.robots import RobotsCache
from findex.crawler.urls import canonicalize, host_of

log = logging.getLogger(__name__)

_BOILERPLATE = "script, style, noscript, nav, header, footer, svg, form"
_MAIN = ("main", "[role=main]", "article", "div.body", "body")


@dataclass(frozen=True, slots=True)
class Page:
    url: str
    title: str
    text: str
    fetched_at: str  # ISO 8601, UTC

    def to_json(self) -> dict[str, str]:
        return {"url": self.url, "title": self.title, "text": self.text, "fetched_at": self.fetched_at}


@dataclass(slots=True)
class CrawlStats:
    """Live counters, read by the progress display while the crawl runs."""

    pages: int = 0
    requests: int = 0
    errors: int = 0
    skipped_robots: int = 0
    in_flight: int = 0
    queued: int = 0
    started: float = field(default_factory=time.perf_counter)

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    @property
    def pages_per_second(self) -> float:
        return self.pages / self.elapsed if self.elapsed > 0 else 0.0


def parse_html(html: str, base_url: str) -> tuple[str, str, list[str]]:
    """(title, visible main text, absolute links) of an HTML page."""
    tree = LexborHTMLParser(html)
    title_node = tree.css_first("title")
    title = title_node.text(strip=True) if title_node is not None else ""
    links: list[str] = []
    for a in tree.css("a[href]"):
        href = a.attributes.get("href")
        if href and not href.startswith(("mailto:", "javascript:", "tel:")):
            links.append(urljoin(base_url, href))
    for node in tree.css(_BOILERPLATE):
        node.decompose()
    main = None
    for selector in _MAIN:
        main = tree.css_first(selector)
        if main is not None:
            break
    text = main.text(separator=" ", strip=True) if main is not None else ""
    return title, " ".join(text.split()), links


async def crawl(
    seeds: Iterable[str],
    *,
    max_pages: int = 200,
    concurrency: int = 10,
    per_host: int = 2,
    min_delay: float = 0.5,
    allowed_domains: Iterable[str] | None = None,
    user_agent: str,
    client: httpx.AsyncClient | None = None,
    timeout: float = 10.0,
    stats: CrawlStats | None = None,
    on_fetch: Callable[[FetchResult], None] | None = None,
    obey_robots: bool = True,
    backoff_base: float = 0.5,
) -> AsyncGenerator[Page]:
    """Crawl from *seeds*, yielding at most *max_pages* HTML pages as they arrive."""
    seed_urls = [u for u in (canonicalize(s) for s in seeds) if u]
    domains = (
        {d.lower() for d in allowed_domains} if allowed_domains else {urlsplit(u).hostname or "" for u in seed_urls}
    )
    stats = stats if stats is not None else CrawlStats()
    results: asyncio.Queue[Page | None] = asyncio.Queue()
    runner = asyncio.create_task(
        _run(
            seed_urls,
            domains,
            results,
            stats,
            max_pages,
            concurrency,
            per_host,
            min_delay,
            user_agent,
            client,
            timeout,
            on_fetch,
            obey_robots,
            backoff_base,
        ),
        name="crawl-runner",
    )
    try:
        while (page := await results.get()) is not None:
            yield page
        await runner  # re-raises if a worker crashed
    finally:
        if not runner.done():
            runner.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await runner


async def _run(
    seeds: list[str],
    domains: set[str],
    results: asyncio.Queue[Page | None],
    stats: CrawlStats,
    max_pages: int,
    concurrency: int,
    per_host: int,
    min_delay: float,
    user_agent: str,
    client: httpx.AsyncClient | None,
    timeout: float,
    on_fetch: Callable[[FetchResult], None] | None,
    obey_robots: bool,
    backoff_base: float,
) -> None:
    frontier: asyncio.Queue[str] = asyncio.Queue()
    seen: set[str] = set()
    stop = asyncio.Event()
    global_sem = asyncio.Semaphore(concurrency)
    host_sems: dict[str, asyncio.Semaphore] = {}
    host_locks: dict[str, asyncio.Lock] = {}
    host_last: dict[str, float] = {}
    loop = asyncio.get_running_loop()

    def enqueue(url: str) -> None:
        if url not in seen and urlsplit(url).hostname in domains:
            seen.add(url)
            frontier.put_nowait(url)
            stats.queued = frontier.qsize()

    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(
            headers={"User-Agent": user_agent},
            follow_redirects=True,
            max_redirects=5,
            timeout=httpx.Timeout(timeout),
            limits=httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency),
        )
    robots = RobotsCache(client, user_agent, timeout=timeout)

    async def polite_wait(host: str, url: str) -> None:
        """At least ``min_delay`` (or the site's Crawl-delay) between two requests to *host*."""
        delay = min_delay
        if obey_robots:
            delay = max(delay, await robots.crawl_delay(url) or 0.0)
        async with host_locks.setdefault(host, asyncio.Lock()):
            wait = host_last.get(host, -1e9) + delay - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)  # the sleep that does not block the loop
            host_last[host] = loop.time()

    async def visit(url: str) -> None:
        if obey_robots and not await robots.allowed(url):
            stats.skipped_robots += 1
            log.info("robots.txt disallows %s", url)
            return
        host = host_of(url)
        async with host_sems.setdefault(host, asyncio.Semaphore(per_host)):
            await polite_wait(host, url)
            async with global_sem:
                stats.in_flight += 1
                stats.requests += 1
                try:
                    result = await fetch(client, url, timeout=timeout, backoff_base=backoff_base)
                finally:
                    stats.in_flight -= 1
        if on_fetch is not None:
            on_fetch(result)
        if not result.ok:
            stats.errors += 1
            return
        if not result.is_html:
            return
        title, text, links = parse_html(result.text, result.final_url)
        if stop.is_set():
            return
        for link in links:
            canon = canonicalize(link)
            if canon is not None:
                enqueue(canon)
        if text:
            stats.pages += 1
            results.put_nowait(Page(url, title, text, datetime.now(UTC).isoformat(timespec="seconds")))
            if stats.pages >= max_pages:
                stop.set()

    async def worker() -> None:
        while True:
            url = await frontier.get()
            stats.queued = frontier.qsize()
            try:
                if not stop.is_set():
                    await visit(url)
            finally:
                frontier.task_done()

    try:
        for seed in seeds:
            enqueue(seed)
        async with asyncio.TaskGroup() as tg:
            workers = [tg.create_task(worker(), name=f"crawl-worker-{i}") for i in range(concurrency)]
            drained = asyncio.create_task(frontier.join())
            stopped = asyncio.create_task(stop.wait())
            try:
                await asyncio.wait({drained, stopped}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                drained.cancel()
                stopped.cancel()
                for w in workers:  # cancelled children end the group normally
                    w.cancel()
    finally:
        if owns_client:
            await client.aclose()
        results.put_nowait(None)  # always wake the consumer, also after an error
