"""Lab 6: what happens if you index *inside* the event loop.

    uv run python scripts/blocking_lab06.py data/

Same crawl of the local mirror (concurrency 20) twice, in asyncio debug mode
with ``slow_callback_duration = 0.1 s``:
1. the consumer only writes pages out (what ``findex crawl`` does);
2. the consumer also tokenizes every page inline (CPU work in a coroutine).
Prints wall time and how many times asyncio reported a blocked loop.
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_lab06 import serve

from findex.crawler import USER_AGENT, crawl
from findex.tokenize import tokenize


class CountSlow(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.slow: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "took" in msg and "seconds" in msg:
            self.slow.append(msg)


async def run(seed: str, inline_index: bool, repeat: int) -> int:
    asyncio.get_running_loop().slow_callback_duration = 0.1
    counts: Counter[str] = Counter()
    n = 0
    async for page in crawl([seed], max_pages=150, concurrency=20, per_host=20, min_delay=0, user_agent=USER_AGENT):
        n += 1
        if inline_index:
            for _ in range(repeat):  # a real index build: tokenize, positions, postings...
                counts.update(tokenize(page.text))
    return n


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "data"
    port = 8767
    ctx = multiprocessing.get_context("spawn")
    server = ctx.Process(target=serve, args=(root, port, 0.05, 0.0), daemon=True)
    server.start()
    time.sleep(2)
    handler = CountSlow()
    logging.getLogger("asyncio").addHandler(handler)
    try:
        for inline in (False, True):
            handler.slow.clear()
            t0 = time.perf_counter()
            pages = asyncio.run(run(f"http://127.0.0.1:{port}/", inline, repeat=5), debug=True)
            label = "tokenize inside the loop" if inline else "write pages only"
            print(
                f"{label:<26} {pages} pages in {time.perf_counter() - t0:5.1f} s, "
                f"loop blocked >100 ms: {len(handler.slow)} times"
            )
            for msg in handler.slow[:2]:
                print(f"    asyncio: ...{msg[-40:]}")
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
