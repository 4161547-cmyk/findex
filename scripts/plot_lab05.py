"""Plot speedup vs workers from bench_lab05.py JSON files.

uv run python scripts/plot_lab05.py docs/lab05_gil.json [docs/lab05_ft.json] -o docs/lab05_speedup.png
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("-o", "--out", type=Path, default=Path("docs/lab05_speedup.png"))
    args = p.parse_args()

    series: dict[str, list[tuple[int, float]]] = defaultdict(list)
    cpu_count = 1
    machine = ""
    serial_fraction = None
    for f in args.files:
        data = json.loads(f.read_text(encoding="utf-8"))
        cpu_count = max(cpu_count, data["cpu_count"])
        machine = machine or data["machine"]
        for row in data["rows"]:
            if row["executor"] == "serial":
                serial_fraction = row["merge"] / row["wall"]  # the merge cannot be parallelized
            if not row["executor"].startswith("serial"):
                series[row["executor"]].append((row["workers"], row["speedup"]))

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
    max_w = max(w for pts in series.values() for w, _ in pts)
    xs = sorted({w for pts in series.values() for w, _ in pts} | {1})
    ax.plot(xs, xs, "--", color="#999999", linewidth=1, label="ideal (linear)")
    if serial_fraction is not None:
        f = serial_fraction
        ax.plot(
            xs,
            [1 / (f + (1 - f) / n) for n in xs],
            ":",
            color="#555555",
            linewidth=1.5,
            label=f"Amdahl bound (merge = {f:.0%} of serial)",
        )
    ax.axhline(1.0, color="#cccccc", linewidth=0.8)
    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]
    for color, (name, pts) in zip(colors, sorted(series.items()), strict=False):
        pts.sort()
        ax.plot([w for w, _ in pts], [s for _, s in pts], "o-", color=color, linewidth=2, label=name)
    ax.set_xlabel("workers")
    ax.set_ylabel("speedup vs serial (wall time)")
    ax.set_title(f"findex index — speedup vs workers ({cpu_count} logical CPUs)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({w for pts in series.values() for w, _ in pts}))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0, max(max_w, 2) * 1.05)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
