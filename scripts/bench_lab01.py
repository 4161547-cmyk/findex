"""Lab 1 M4: eager vs lazy, same corpus slices, printed as a Markdown table.

    uv run python scripts/bench_lab01.py data/ --limits 500 0

``0`` means the full corpus. Every run happens in a fresh subprocess so the
tracemalloc peak of one run cannot leak into the next.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys


def run(root: str, limit: int, eager: bool) -> tuple[int, float, float]:
    cmd = [sys.executable, "-m", "findex.stats", root, "--top", "0"]
    if limit:
        cmd += ["--limit", str(limit)]
    if eager:
        cmd.append("--eager")
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout

    def grab(label: str) -> str:
        m = re.search(rf"{label}:\s+([\d.,]+)", out)
        assert m, out
        return m.group(1).replace(",", "")

    return int(grab("documents")), float(grab("peak memory")), float(grab("elapsed"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--limits", type=int, nargs="+", default=[500, 0])
    args = p.parse_args()
    print("| Version | Documents | Peak memory | Elapsed |")
    print("|---|---|---|---|")
    for limit in args.limits:
        for eager in (True, False):
            docs, peak, elapsed = run(args.root, limit, eager)
            name = "eager (lists)" if eager else "lazy (generators)"
            print(f"| {name} | {docs:,} | {peak:.1f} MiB | {elapsed:.2f} s |", flush=True)


if __name__ == "__main__":
    main()
