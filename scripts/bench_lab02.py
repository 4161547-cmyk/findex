"""Lab 2 measurements, printed as Markdown tables.

    uv run python scripts/bench_lab02.py data/ [--limit N]

1. Memory study: dataclass / slots / array('I') postings - build peak, file size, load time.
2. Positions on/off: build peak and file size.
3. Persistence formats: pickle / json / binary - file size, save, load.
4. Boolean engines: two-pointer merge vs set, on the most common and the rarest terms.

Every memory measurement runs in a fresh subprocess (clean tracemalloc).
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import statistics
import subprocess
import sys
import tempfile
import time
import timeit
import tracemalloc
from pathlib import Path

from findex import store
from findex.corpus import iter_documents
from findex.experiments import build_postings_variant
from findex.index import build_index
from findex.search import ENGINES

MiB = 2**20


def child_build(root: str, limit: int | None, kind: str, positions: bool, out: str) -> None:
    """Runs inside a subprocess: build one variant under tracemalloc, pickle it."""
    docs = itertools.islice(iter_documents(Path(root)), limit)
    tracemalloc.start()
    if positions:
        index: object = build_index(docs, positions=True)
    else:
        index = build_postings_variant(docs, kind)  # type: ignore[arg-type]
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    with open(out, "wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(json.dumps({"peak": peak}))


def child_load(path: str) -> None:
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        pickle.load(f)
    print(json.dumps({"load": time.perf_counter() - t0}))


def run_child(*args: str) -> dict[str, float]:
    out = subprocess.run([sys.executable, __file__, *args], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def best_of(fn, repeat: int = 3) -> float:  # type: ignore[no-untyped-def]
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    lim = "" if args.limit is None else str(args.limit)
    tmp = Path(tempfile.mkdtemp())

    print("### Memory study (no positions)\n")
    print("| Postings representation | Peak memory (build) | Index file size (pickle) | Load time |")
    print("|---|---|---|---|")
    labels = {
        "dataclass": "`list[Posting]` with plain `@dataclass`",
        "slots": "`list[Posting]` with `slots=True`",
        "array": "`array('I')` pairs (doc_ids, tfs) — no objects",
    }
    for kind, label in labels.items():
        f = tmp / f"{kind}.pkl"
        peak = run_child("--child-build", args.root, lim, kind, "0", str(f))["peak"]
        load = statistics.median(run_child("--child-load", str(f))["load"] for _ in range(3))
        size = f.stat().st_size
        print(f"| {label} | {peak / MiB:.1f} MiB | {size / MiB:.1f} MiB | {load:.2f} s |", flush=True)

    print("\n### Cost of positions (slots)\n")
    print("| Positions | Peak memory (build) | Index file size (pickle) | Load time |")
    print("|---|---|---|---|")
    for pos in ("0", "1"):
        f = tmp / f"pos{pos}.pkl"
        peak = run_child("--child-build", args.root, lim, "slots", pos, str(f))["peak"]
        load = statistics.median(run_child("--child-load", str(f))["load"] for _ in range(3))
        label = "with positions" if pos == "1" else "without"
        print(
            f"| {label} | {peak / MiB:.1f} MiB | {f.stat().st_size / MiB:.1f} MiB | {load:.2f} s |",
            flush=True,
        )

    # in-process from here: formats and engines (time only, no tracemalloc)
    docs = itertools.islice(iter_documents(Path(args.root)), args.limit)
    index = build_index(docs, positions=True)

    print("\n### Persistence formats (slots, with positions)\n")
    print("| Format | File size | Save | Load |")
    print("|---|---|---|---|")
    for fmt in store.FORMATS:
        f = tmp / f"index.{fmt}"
        t_save = best_of(lambda f=f, fmt=fmt: store.save(index, f, fmt), 1)
        t_load = best_of(lambda f=f: store.load(f), 3)
        print(f"| {fmt} | {f.stat().st_size / MiB:.1f} MiB | {t_save:.2f} s | {t_load:.2f} s |", flush=True)

    print("\n### Boolean engines: merge vs set\n")
    by_df = sorted(index, key=index.df)
    common = by_df[-2:][::-1]
    rare = by_df[:2]
    mid = [t for t in by_df if 500 <= index.df(t) <= 600][:2]
    print("| Terms (df) | Op | merge | set | faster |")
    print("|---|---|---|---|---|")
    skewed = [common[0], rare[0]]
    for pair in (common, mid, skewed, rare):
        if len(pair) < 2:
            continue
        a, b = (index.doc_ids(t) for t in pair)
        name = " / ".join(f"`{t}` ({index.df(t)})" for t in pair)
        for op in ("AND", "OR"):
            tm = min(timeit.repeat(lambda op=op, a=a, b=b: ENGINES["merge"][op](a, b), number=200, repeat=5)) / 200
            ts = min(timeit.repeat(lambda op=op, a=a, b=b: ENGINES["set"][op](a, b), number=200, repeat=5)) / 200
            faster = f"merge ×{ts / tm:.1f}" if tm < ts else f"set ×{tm / ts:.1f}"
            print(f"| {name} | {op} | {tm * 1e6:.1f} µs | {ts * 1e6:.1f} µs | {faster} |", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child-build":
        _, _, root, lim, kind, pos, out = sys.argv
        child_build(root, int(lim) if lim else None, kind, pos == "1", out)
    elif len(sys.argv) > 1 and sys.argv[1] == "--child-load":
        child_load(sys.argv[2])
    else:
        main()
