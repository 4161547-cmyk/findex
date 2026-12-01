"""A small HTTP load generator: RPS and p50/p95/p99, like `oha -z 15s -c 50`.

    uv run python scripts/loadtest.py http://127.0.0.1:8000 -c 50 -z 15

Requests cycle through many different queries, so the server's query cache
cannot answer them all (run the server with CACHE_SIZE=0 to disable it). This
script exists so the numbers are reproducible without extra tools; `oha`
(see README) gives the same columns and is what to use on your own machine.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import statistics
import time
from urllib.parse import quote

import httpx

QUERIES = [
    "asyncio event loop",
    "dataframe groupby",
    "pytest fixture scope",
    "django queryset filter",
    "numpy broadcasting",
    "unicode normalization",
    "context manager",
    "generator yield",
    "dict hash",
    "thread lock",
    "subprocess pipe",
    "json decode",
    "regular expression",
    "decorator wraps",
    "dataclass field",
    "typing protocol",
    "pathlib glob",
    "logging handler",
    "csv reader",
    "http request",
    "socket timeout",
    "datetime timezone",
    "random seed",
    "string format",
    "list comprehension",
    "exception traceback",
    "import module",
    "virtual environment",
    "cross validation",
    "flask blueprint",
    "fastapi dependencies",
    "model fit predict",
    "array reshape",
    "index columns",
    "merge join",
    "template render",
    "middleware request",
    "test parametrize",
    "mock patch",
    '"event loop"',
    "python (async OR await) NOT java",
    "sqlite cursor",
    "pickle protocol",
    "memoryview buffer",
]


def percentile(sorted_values: list[float], p: float) -> float:
    k = (len(sorted_values) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


async def run(base: str, concurrency: int, duration: float, path: str) -> dict[str, float]:
    latencies: list[float] = []
    errors = 0
    queries = itertools.cycle([f"{path}?q={quote(q)}&k=10" for q in QUERIES])
    deadline = time.perf_counter() + duration
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=base, limits=limits, timeout=30, trust_env=False) as client:

        async def user() -> None:
            nonlocal errors
            while time.perf_counter() < deadline:
                url = next(queries)
                t0 = time.perf_counter()
                try:
                    r = await client.get(url)
                    ok = r.status_code == 200
                except httpx.HTTPError:
                    ok = False
                if ok:
                    latencies.append(time.perf_counter() - t0)
                else:
                    errors += 1

        t0 = time.perf_counter()
        async with asyncio.TaskGroup() as tg:
            for _ in range(concurrency):
                tg.create_task(user())
        wall = time.perf_counter() - t0
    latencies.sort()
    return {
        "requests": len(latencies),
        "errors": errors,
        "rps": len(latencies) / wall,
        "p50": percentile(latencies, 0.50) * 1000,
        "p95": percentile(latencies, 0.95) * 1000,
        "p99": percentile(latencies, 0.99) * 1000,
        "mean": statistics.fmean(latencies) * 1000,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("base", help="e.g. http://127.0.0.1:8000")
    p.add_argument("-c", "--concurrency", type=int, default=50)
    p.add_argument("-z", "--duration", type=float, default=15.0, help="seconds")
    p.add_argument("--path", default="/search")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    r = asyncio.run(run(args.base, args.concurrency, args.duration, args.path))
    if args.json:
        print(json.dumps(r))
    else:
        print(
            f"{r['requests']} ok, {r['errors']} errors, {r['rps']:.1f} req/s, "
            f"p50 {r['p50']:.1f} ms, p95 {r['p95']:.1f} ms, p99 {r['p99']:.1f} ms"
        )


if __name__ == "__main__":
    main()
