"""Lab 5 benchmark: serial vs threads vs processes, 1/2/4/8/all workers.

    uv run python scripts/bench_lab05.py data/ --runs 3 --out docs/lab05_gil.json
    # free-threaded rows (threads only), with a 3.13t environment (see README):
    uv run python scripts/bench_lab05.py data/ --runs 3 --python .venv-ft/bin/python \\
        --executors serial threads --suffix " (3.13t)" --baseline <GIL serial wall> --out docs/lab05_ft.json
    uv run python scripts/plot_lab05.py docs/lab05_gil.json docs/lab05_ft.json -o docs/lab05_speedup.png

Every run is a fresh child process, so the parent's peak RSS and CPU time are
those of that one build. Reported per configuration: the median of --runs runs.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path


def peak_rss_mib() -> float:
    """Peak resident set size of *this* process, in MiB (Linux/macOS/Windows)."""
    if sys.platform == "win32":
        try:
            import psutil

            return psutil.Process().memory_info().peak_wset / 2**20
        except ImportError:  # e.g. a free-threaded venv without a psutil wheel: ask Windows directly
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (n, ctypes.c_size_t)
                    for n in (
                        "PeakWorkingSetSize",
                        "WorkingSetSize",
                        "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage",
                        "QuotaPeakNonPagedPoolUsage",
                        "QuotaNonPagedPoolUsage",
                        "PagefileUsage",
                        "PeakPagefileUsage",
                    )
                ]

            c = Counters()
            c.cb = ctypes.sizeof(c)
            handle = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
            ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(c), c.cb)  # type: ignore[attr-defined]
            return c.PeakWorkingSetSize / 2**20
    import resource

    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb / 2**20 if sys.platform == "darwin" else kb / 2**10  # macOS reports bytes


def child(root: str, executor: str, workers: int) -> None:
    from findex.parallel import build_index_parallel

    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    cpu0 = time.process_time()
    t0 = time.perf_counter()
    index, stats = build_index_parallel(Path(root), workers=workers, executor=executor)  # type: ignore[arg-type]
    wall = time.perf_counter() - t0
    cpu = time.process_time() - cpu0 + stats.worker_cpu_seconds
    print(
        json.dumps(
            {
                "wall": wall,
                "cpu": cpu,
                "rss": peak_rss_mib(),
                "map": stats.map_seconds,
                "merge": stats.merge_seconds,
                "docs": len(index.doc_lengths),
                "gil": gil,
                "python": platform.python_version(),
            }
        )
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--python", default=sys.executable, help="interpreter for the child runs (e.g. a 3.13t venv)")
    p.add_argument("--executors", nargs="+", default=["serial", "threads", "processes"])
    p.add_argument("--workers", type=int, nargs="+", default=None, help="default: 1 2 4 8 cpu_count")
    p.add_argument("--suffix", default="", help='appended to the executor name, e.g. " (3.13t)"')
    p.add_argument("--baseline", type=float, default=None, help="serial wall time to compute speedup against")
    p.add_argument("--out", type=Path, default=None, help="also write the results as JSON")
    args = p.parse_args()

    cpus = os.cpu_count() or 1
    worker_counts = args.workers or sorted({1, 2, 4, 8, cpus})
    rows: list[dict[str, object]] = []
    baseline = args.baseline
    print(f"# {platform.processor() or platform.machine()}, os.cpu_count() = {cpus}, runs per cell = {args.runs}\n")
    print("| Executor | Workers | Wall (s, median) | CPU (s) | Peak RSS (MiB) | Merge (s) | Speedup |")
    print("|---|---|---|---|---|---|---|")
    for executor in args.executors:
        for workers in [1] if executor == "serial" else worker_counts:
            runs = []
            for _ in range(args.runs):
                out = subprocess.run(
                    [args.python, __file__, "--child", args.root, executor, str(workers)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                runs.append(json.loads(out.stdout.strip().splitlines()[-1]))
            med = {k: statistics.median(float(r[k]) for r in runs) for k in ("wall", "cpu", "rss", "merge", "map")}
            if baseline is None and executor == "serial":  # speedup is vs. the GIL serial build unless --baseline
                baseline = med["wall"]
            speedup = baseline / med["wall"] if baseline else float("nan")
            label = executor + args.suffix
            spread = max(float(r["wall"]) for r in runs) - min(float(r["wall"]) for r in runs)
            print(
                f"| {label} | {workers} | {med['wall']:.2f} ± {spread / 2:.2f} | {med['cpu']:.1f} | "
                f"{med['rss']:.0f} | {med['merge']:.2f} | {speedup:.2f}× |",
                flush=True,
            )
            rows.append(
                {
                    "executor": label,
                    "workers": workers,
                    **med,
                    "speedup": speedup,
                    "gil": runs[0]["gil"],
                    "python": runs[0]["python"],
                    "runs": runs,
                }
            )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {"cpu_count": cpus, "machine": platform.platform(), "baseline": baseline, "rows": rows}, indent=1
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main()
