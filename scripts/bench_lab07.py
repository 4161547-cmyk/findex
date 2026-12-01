"""Lab 7: def vs async def for /search, and 1 vs 4 uvicorn workers.

    uv run python scripts/bench_lab07.py index.bin [--duration 15]

For each configuration a fresh `findex serve` is started (query cache off:
CACHE_SIZE=0), then:
  1. 20 different /search requests are fired at once, while one /health probe
     is sent in the middle - total time, and how long the probe waited;
  2. a 50-client load test (scripts/loadtest.py) - RPS, p50, p95, p99.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from loadtest import QUERIES, run


def wait_healthy(base: str, workers: int, timeout: float = 120) -> None:
    deadline = time.time() + timeout
    ok = 0
    while time.time() < deadline:
        try:
            if httpx.get(f"{base}/health", timeout=2, trust_env=False).status_code == 200:
                ok += 1
                if ok >= 10 * workers:  # every worker process has loaded the index
                    return
                continue
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    raise TimeoutError("server did not become healthy")


async def burst(base: str, n: int = 20) -> tuple[float, float]:
    """n simultaneous /search requests + one /health probe started 5 ms later."""
    async with httpx.AsyncClient(
        base_url=base, timeout=60, trust_env=False, limits=httpx.Limits(max_connections=n + 1)
    ) as c:
        t0 = time.perf_counter()
        searches = [asyncio.create_task(c.get(f"/search?q={quote(q)}&k=10")) for q in QUERIES[:n]]
        await asyncio.sleep(0.005)
        h0 = time.perf_counter()
        await c.get("/health")
        health_ms = (time.perf_counter() - h0) * 1000
        responses = await asyncio.gather(*searches)
        assert all(r.status_code == 200 for r in responses)
        return (time.perf_counter() - t0) * 1000, health_ms


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("--duration", type=float, default=15)
    p.add_argument("--concurrency", type=int, default=50)
    args = p.parse_args()

    configs = [("1 worker, `async def`", 1, True), ("1 worker, `def`", 1, False), ("4 workers, `def`", 4, False)]
    rows = []
    for i, (label, workers, use_async) in enumerate(configs):
        port = 8200 + i
        env = {**os.environ, "CACHE_SIZE": "0", "SEARCH_ASYNC": "1" if use_async else "0", "LOG_LEVEL": "warning"}
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "findex.cli",
                "serve",
                "--index",
                str(args.index),
                "--port",
                str(port),
                "--workers",
                str(workers),
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base = f"http://127.0.0.1:{port}"
        try:
            wait_healthy(base, workers)
            asyncio.run(burst(base))  # warm up
            burst_ms, health_ms = asyncio.run(burst(base))
            r = asyncio.run(run(base, args.concurrency, args.duration, "/search"))
            rows.append((label, burst_ms, health_ms, r))
            print(
                f"{label}: burst {burst_ms:.0f} ms, health {health_ms:.0f} ms, {r['rps']:.1f} rps, "
                f"p50 {r['p50']:.0f} p95 {r['p95']:.0f} p99 {r['p99']:.0f}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            server.terminate()
            server.wait(timeout=30)

    print("\n### 20 simultaneous /search requests\n")
    print("| Route | 20 requests done in (ms) | /health sent meanwhile waited (ms) |")
    print("|---|---|---|")
    for label, burst_ms, health_ms, _ in rows:
        print(f"| {label} | {burst_ms:.0f} | {health_ms:.0f} |")
    print(f"\n### Load test: {args.concurrency} clients, {args.duration:.0f} s, query cache off\n")
    print("| Target | Route | Concurrency | RPS | p50 (ms) | p95 | p99 |")
    print("|---|---|---|---|---|---|---|")
    for label, _, _, r in rows:
        print(
            f"| local, {label} | `/search` | {args.concurrency} | {r['rps']:.1f} | {r['p50']:.0f} | {r['p95']:.0f} "
            f"| {r['p99']:.0f} |"
        )


if __name__ == "__main__":
    main()
