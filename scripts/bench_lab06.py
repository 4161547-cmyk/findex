"""Lab 6 benchmark: the same crawl at concurrency 1, 5 and 20.

    uv run python scripts/bench_lab06.py data/ --max-pages 300 --latency 0.05

Starts the local mirror (scripts/mirror_site.py) in its own process, then runs
each configuration in a fresh child process (clean peak RSS), same seed, same
page budget. A real site would get per-host 2 and a delay; the last row shows
what that politeness costs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_lab05 import peak_rss_mib


def serve(root: str, port: int, latency: float, fail_rate: float) -> None:
    from mirror_site import make_server

    make_server(Path(root), port, latency, fail_rate).serve_forever()


def child(seed: str, max_pages: int, concurrency: int, per_host: int, delay: float) -> None:
    from findex.crawler import USER_AGENT, CrawlStats, crawl

    stats = CrawlStats()

    async def run() -> int:
        n = 0
        async for _ in crawl(
            [seed],
            max_pages=max_pages,
            concurrency=concurrency,
            per_host=per_host,
            min_delay=delay,
            user_agent=USER_AGENT,
            stats=stats,
            timeout=5,
        ):
            n += 1
        return n

    t0 = time.perf_counter()
    pages = asyncio.run(run())
    wall = time.perf_counter() - t0
    print(
        json.dumps(
            {"pages": pages, "wall": wall, "errors": stats.errors, "requests": stats.requests, "rss": peak_rss_mib()}
        )
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--max-pages", type=int, default=300)
    p.add_argument("--latency", type=float, default=0.05)
    p.add_argument("--fail-rate", type=float, default=0.02)
    p.add_argument("--port", type=int, default=8766)
    args = p.parse_args()

    ctx = multiprocessing.get_context("spawn")
    server = ctx.Process(target=serve, args=(args.root, args.port, args.latency, args.fail_rate), daemon=True)
    server.start()
    time.sleep(2)
    seed = f"http://127.0.0.1:{args.port}/"
    configs = [  # (concurrency, per_host, delay)
        (1, 1, 0.0),
        (5, 5, 0.0),
        (20, 20, 0.0),
        (20, 2, 0.0),
        (20, 2, 0.5),
    ]
    print(f"local mirror, {args.latency * 1000:.0f} ms latency per response, {args.fail_rate:.0%} transient 503s\n")
    print("| Concurrency | Per host | Delay (s) | Pages | Wall (s) | Pages/s | Errors | Peak RSS (MiB) |")
    print("|---|---|---|---|---|---|---|---|")
    try:
        for conc, per_host, delay in configs:
            out = subprocess.run(
                [sys.executable, __file__, "--child", seed, str(args.max_pages), str(conc), str(per_host), str(delay)],
                capture_output=True,
                text=True,
                check=True,
            )
            r = json.loads(out.stdout.strip().splitlines()[-1])
            print(
                f"| {conc} | {per_host} | {delay} | {r['pages']} | {r['wall']:.1f} | {r['pages'] / r['wall']:.1f} "
                f"| {r['errors']} | {r['rss']:.0f} |",
                flush=True,
            )
    finally:
        server.terminate()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        _, _, seed, mp, c, ph, d = sys.argv
        child(seed, int(mp), int(c), int(ph), float(d))
    else:
        main()
