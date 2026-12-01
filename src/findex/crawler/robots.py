"""robots.txt, fetched once per host and cached."""

from __future__ import annotations

import asyncio
import logging
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

log = logging.getLogger(__name__)

_DISALLOW_ALL = ["User-agent: *", "Disallow: /"]


class RobotsCache:
    """``await robots.allowed(url)`` - obeys robots.txt for our User-Agent.

    Rules for an unreadable robots.txt (as Google documents them): a 4xx
    means "no rules", so everything is allowed; a 5xx or a network error
    means "assume the whole site is off limits".
    """

    def __init__(self, client: httpx.AsyncClient, user_agent: str, *, timeout: float = 10.0) -> None:
        self.client = client
        self.user_agent = user_agent
        self.timeout = timeout
        self._parsers: dict[str, RobotFileParser] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def _parser(self, url: str) -> RobotFileParser:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin in self._parsers:
            return self._parsers[origin]
        lock = self._locks.setdefault(origin, asyncio.Lock())
        async with lock:  # many workers hit a new host at once: fetch robots.txt only once
            if origin in self._parsers:
                return self._parsers[origin]
            parser = RobotFileParser(f"{origin}/robots.txt")
            try:
                async with asyncio.timeout(self.timeout):
                    resp = await self.client.get(f"{origin}/robots.txt")
                if resp.status_code >= 500:
                    lines = _DISALLOW_ALL
                elif resp.status_code >= 400:
                    lines = []  # no robots.txt: no rules
                else:
                    lines = resp.text.splitlines()
            except (httpx.HTTPError, TimeoutError) as e:
                log.warning("robots.txt for %s unreadable (%s): treating the site as disallowed", origin, e)
                lines = _DISALLOW_ALL
            parser.parse(lines)
            parser.modified()  # can_fetch() answers False until a "last checked" time is set
            self._parsers[origin] = parser
            return parser

    async def allowed(self, url: str) -> bool:
        return (await self._parser(url)).can_fetch(self.user_agent, url)

    async def crawl_delay(self, url: str) -> float | None:
        delay = (await self._parser(url)).crawl_delay(self.user_agent)
        return float(delay) if delay is not None else None
