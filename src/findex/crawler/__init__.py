"""The async crawler (Lab 6): polite, concurrent, and streaming."""

from findex.crawler.crawl import CrawlStats, Page, crawl
from findex.crawler.fetch import FetchResult, fetch
from findex.crawler.robots import RobotsCache
from findex.crawler.urls import canonicalize

USER_AGENT = "findex-crawler/0.6 (student search-engine project; +https://github.com/4161547-cmyk/findex)"

__all__ = ["USER_AGENT", "CrawlStats", "FetchResult", "Page", "RobotsCache", "canonicalize", "crawl", "fetch"]
