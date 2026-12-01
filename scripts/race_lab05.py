"""Lab 5: the race that a shared Counter hides under the GIL.

    uv run python scripts/race_lab05.py            # normal build (GIL)
    .venv-ft/bin/python scripts/race_lab05.py      # free-threaded build

Several threads count tokens of the same documents into ONE shared Counter
with ``shared[tok] += 1`` (read, add, write back: three steps). Then the same
with a Lock, and the design findex actually uses: every worker fills its own
Counter (no shared state) and the parent merges them.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import Counter
from pathlib import Path

from findex.corpus import iter_documents
from findex.tokenize import tokenize

THREADS = 4
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/flask")


def main() -> None:
    texts = [d.text for d in iter_documents(ROOT)]
    tokens = [t for text in texts for t in tokenize(text)]
    expected = len(tokens) * THREADS
    print(f"python {sys.version.split()[0]}, GIL enabled: {getattr(sys, '_is_gil_enabled', lambda: True)()}")
    print(f"{THREADS} threads x {len(tokens):,} tokens -> expected total {expected:,}\n")

    def run(name: str, target_factory) -> None:  # type: ignore[no-untyped-def]
        shared: Counter[str] = Counter()
        lock = threading.Lock()
        partials: list[Counter[str]] = []
        target = target_factory(shared, lock, partials)
        threads = [threading.Thread(target=target) for _ in range(THREADS)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for p in partials:
            shared.update(p)
        total = shared.total()
        lost = expected - total
        print(f"{name:<34} total {total:>10,}  lost {lost:>8,}  {time.perf_counter() - t0:5.2f} s")

    def racy(shared, lock, partials):  # type: ignore[no-untyped-def]
        def work() -> None:
            for tok in tokens:
                shared[tok] += 1  # BINARY_SUBSCR, BINARY_OP(+=), STORE_SUBSCR: not atomic

        return work

    def locked(shared, lock, partials):  # type: ignore[no-untyped-def]
        def work() -> None:
            for tok in tokens:
                with lock:
                    shared[tok] += 1

        return work

    def private(shared, lock, partials):  # type: ignore[no-untyped-def]
        def work() -> None:
            mine: Counter[str] = Counter()
            for tok in tokens:
                mine[tok] += 1
            with lock:
                partials.append(mine)  # one hand-off per thread

        return work

    run("shared Counter, no lock (racy)", racy)
    run("shared Counter + Lock", locked)
    run("Counter per thread, merged at end", private)


if __name__ == "__main__":
    main()
