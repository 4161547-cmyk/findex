"""Download the findex corpus: documentation of popular Python projects.

Usage:
    uv run python scripts/fetch_corpus.py            # -> data/
    uv run python scripts/fetch_corpus.py --out other_dir

Every source is a GitHub repository plus the sub-directory holding its docs.
Only text files (.rst, .md, .txt) are kept; one file = one document.

Uses `git` (sparse checkout) when it is on PATH, otherwise downloads the
repository zip from GitHub and extracts only the docs directory. The zip is
streamed to a temporary file, so the script works the same on Windows,
macOS and Linux.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

# (short name, GitHub "owner/repo", docs sub-directory)
SOURCES: list[tuple[str, str, str]] = [
    ("cpython", "python/cpython", "Doc"),
    ("django", "django/django", "docs"),
    ("numpy", "numpy/numpy", "doc"),
    ("pandas", "pandas-dev/pandas", "doc/source"),
    ("scikit-learn", "scikit-learn/scikit-learn", "doc"),
    ("fastapi", "fastapi/fastapi", "docs/en/docs"),
    ("flask", "pallets/flask", "docs"),
    ("requests", "psf/requests", "docs"),
    ("pytest", "pytest-dev/pytest", "doc/en"),
]
SUFFIXES = {".rst", ".md", ".txt"}


def copy_text_files(src_root: Path, dest: Path) -> int:
    n = 0
    for path in src_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUFFIXES:
            target = dest / path.relative_to(src_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            n += 1
    return n


def fetch_with_git(repo: str, subdir: str, dest: Path) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        clone = Path(tmp) / "repo"
        url = f"https://github.com/{repo}.git"
        subprocess.run(
            ["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", url, str(clone)],
            check=True,
        )
        subprocess.run(["git", "-C", str(clone), "sparse-checkout", "set", subdir], check=True)
        return copy_text_files(clone / subdir, dest)


def fetch_with_zip(repo: str, subdir: str, dest: Path) -> int:
    url = f"https://codeload.github.com/{repo}/zip/HEAD"
    n = 0
    with tempfile.TemporaryFile() as tmp:
        with urllib.request.urlopen(url) as resp:
            shutil.copyfileobj(resp, tmp)
        tmp.seek(0)
        with zipfile.ZipFile(tmp) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                parts = PurePosixPath(info.filename).parts[1:]  # drop "repo-sha/"
                rel = PurePosixPath(*parts) if parts else None
                if rel is None or rel.suffix.lower() not in SUFFIXES:
                    continue
                try:
                    inner = rel.relative_to(subdir)
                except ValueError:
                    continue
                target = dest / Path(*inner.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as fin, target.open("wb") as fout:
                    shutil.copyfileobj(fin, fout)
                n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--zip", action="store_true", help="force zip download even if git exists")
    args = parser.parse_args()

    use_git = shutil.which("git") is not None and not args.zip
    total = 0
    for name, repo, subdir in SOURCES:
        dest = args.out / name
        if dest.exists():
            print(f"skip {name}: {dest} already exists", file=sys.stderr)
            continue
        print(f"fetching {name} ({repo}/{subdir}) via {'git' if use_git else 'zip'} ...", file=sys.stderr)
        n = fetch_with_git(repo, subdir, dest) if use_git else fetch_with_zip(repo, subdir, dest)
        print(f"  {n} files", file=sys.stderr)
        total += n
    print(f"done: {total} new files under {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
