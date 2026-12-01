"""One polite HTTP GET: timeout, bounded retries with backoff + jitter, Retry-After."""

from __future__ import annotations

import asyncio
import email.utils
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx

log = logging.getLogger(__name__)

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_RETRY_AFTER = 60.0  # never sleep longer than this because a server asked us to


@dataclass(frozen=True, slots=True)
class FetchResult:
    url: str
    final_url: str
    status: int | None  # None: no HTTP response at all (timeout, connection error, redirect loop)
    bytes: int
    elapsed: float  # seconds, all attempts included
    attempts: int
    content_type: str = ""
    text: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 300 and self.error is None

    @property
    def is_html(self) -> bool:
        return "html" in self.content_type


def retry_after_seconds(value: str | None, now: float | None = None) -> float | None:
    """Parse a ``Retry-After`` header: delta-seconds or an HTTP date."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return min(float(value), MAX_RETRY_AFTER)
    try:
        when = email.utils.parsedate_to_datetime(value).timestamp()
    except (TypeError, ValueError):
        return None
    return min(max(0.0, when - (now if now is not None else time.time())), MAX_RETRY_AFTER)


def backoff_delay(attempt: int, base: float, cap: float, rng: Callable[[], float] = random.random) -> float:
    """Exponential backoff with jitter: min(cap, base * 2**attempt) + U(0, base)."""
    return min(cap, base * 2**attempt) + rng() * base


async def fetch(
    client: httpx.AsyncClient,
    url: str,
    *,
    timeout: float = 10.0,
    max_retries: int = 3,
    backoff_base: float = 0.5,
    backoff_cap: float = 10.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: Callable[[], float] = random.random,
) -> FetchResult:
    """GET *url*. Retries (at most ``max_retries`` times) only transient failures:
    429, 5xx, timeouts and connection errors. Other 4xx and redirect loops are final.
    """
    t0 = time.perf_counter()
    attempt = 0
    while True:
        attempt += 1
        retry_after: float | None = None
        try:
            async with asyncio.timeout(timeout):
                resp = await client.get(url)
                body = resp.content
        except TimeoutError:
            status, reason = None, f"timeout after {timeout:.0f} s"
        except httpx.TooManyRedirects:
            return FetchResult(url, url, None, 0, time.perf_counter() - t0, attempt, error="redirect loop")
        except httpx.TransportError as e:
            status, reason = None, f"{type(e).__name__}: {e}"
        else:
            status = resp.status_code
            if status not in RETRY_STATUSES:
                ctype = resp.headers.get("content-type", "")
                text = resp.text if "html" in ctype or "text" in ctype else ""
                error = None if resp.is_success else f"HTTP {status}"
                return FetchResult(
                    url, str(resp.url), status, len(body), time.perf_counter() - t0, attempt, ctype, text, error
                )
            reason = f"HTTP {status}"
            retry_after = retry_after_seconds(resp.headers.get("retry-after"))

        if attempt > max_retries:
            log.warning("giving up on %s after %d attempts: %s", url, attempt, reason)
            return FetchResult(url, url, status, 0, time.perf_counter() - t0, attempt, error=reason)
        delay = retry_after if retry_after is not None else backoff_delay(attempt - 1, backoff_base, backoff_cap, rng)
        log.info("retry %d/%d for %s in %.2f s (%s)", attempt, max_retries, url, delay, reason)
        await sleep(delay)
