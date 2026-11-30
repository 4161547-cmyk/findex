# findex — a search engine over the Python ecosystem's documentation

`findex` is a full-text search engine built step by step in the course
*Python — Build a Search Engine*. Each lab adds one language feature and one
piece of the engine; every lab is tagged in git (`lab-01`, `lab-02`, ...).

## Corpus

The documentation sources of nine popular Python projects: **CPython, Django,
NumPy, pandas, scikit-learn, FastAPI, Flask, Requests, pytest**.
One `.rst` / `.md` / `.txt` file is one document.

| | |
|---|---|
| Documents | 2,915 |
| Size on disk | ~44 MB |
| Tokens | ~5.0 M |
| Vocabulary | ~113 K terms |

Why this corpus: it is a corpus I actually search every day, it mixes prose
with code identifiers (`__init__`, `async_generator`), and it is big enough
for memory and speed to matter.

The corpus is **not** in git (`data/` is in `.gitignore`). To download it:

```bash
uv run python scripts/fetch_corpus.py        # -> data/cpython, data/django, ...
```

The script uses `git` (sparse checkout of the docs folder only) if it is
installed, otherwise downloads the repository zip from GitHub.

## Setup

```bash
uv sync                      # create .venv with the dev tools
uv run pytest                # run the tests
```

Works on Windows, macOS and Linux (all files are read with `encoding="utf-8"`).

---

## Lab 1 — Streams, not lists

**Goal:** stream the corpus into tokens and term statistics in constant memory.

### What is where

| Module | What it does |
|---|---|
| `src/findex/corpus.py` | `iter_documents(root) -> Iterator[Document]` — a generator; opens one file, yields it, moves on. Supports a directory tree (`rglob`) and a `.jsonl` file. Undecodable bytes are logged and replaced, the build never crashes on one bad file. |
| `src/findex/tokenize.py` | `tokenize(text) -> Iterator[str]` — NFC → `casefold` → `re.finditer`. Policy documented in the module docstring and below. |
| `src/findex/stats.py` | the pipeline + `python -m findex.stats data/ [--limit N] [--eager]` |
| `tests/test_tokenize.py` | 10 checks: case, `ß`, Cyrillic, combining accent, punctuation, empty input, apostrophes, hyphens, digits/underscores, laziness |

Pipeline (`stats.compute_stats`):

```python
counts = Counter()
for doc in iter_documents(root):          # one document alive at a time
    counts.update(tokenize(doc.text))     # tokens streamed straight into the sink
```

`--limit N` wraps the stream in `itertools.islice` — still lazy.

Proof that the readers are generators: `inspect.isgeneratorfunction(iter_documents)`
is checked in the tests, and `next(iter_documents(Path("data")))` returns the
first document in ~40 ms without reading the other 2,914 files.

### Tokenizer policy

| Case | Rule | Example |
|---|---|---|
| Letters | any script; `\w` is Unicode-aware; combining marks belong to the word | `Привіт` → `привіт` |
| Case | `casefold()`, not `lower()` | `Straße` → `strasse` |
| Unicode | NFC (before and after casefold) | `café` → `café` |
| Apostrophes | inside a word they keep it whole; `’` and `ʼ` → `'` | `don't`, `п’ять` → `п'ять` |
| Hyphens | split | `event-loop` → `event`, `loop` |
| Digits | tokens of their own | `3.13` → `3`, `13` |
| Underscores | word characters (Python identifiers); pure `____` is dropped | `__init__` |

### Output on the full corpus

```text
$ uv run python -m findex.stats data/ --top 10
version:     lazy (generators)
documents:   2,915
tokens:      4,983,746
vocabulary:  113,484
elapsed:     24.78 s
peak memory: 39.3 MiB

top 10 terms:
  1. the                     219,601
  2. a                       107,207
  3. to                       99,731
  4. in                       73,314
  5. of                       72,459
  6. and                      72,242
  7. is                       67,927
  8. for                      57,440
  9. numpy                    38,127
 10. class                    37,017
```

### Eager vs lazy (M4)

`uv run python scripts/bench_lab01.py data/ --limits 500 0` — each run in a fresh process.

| Version | Documents | Peak memory | Elapsed |
|---|---|---|---|
| eager (lists) | 500 | 83.6 MiB | 6.20 s |
| lazy (generators) | 500 | 7.4 MiB | 5.71 s |
| eager (lists) | 2,915 (full) | 310.7 MiB | 26.74 s |
| lazy (generators) | 2,915 (full) | 39.3 MiB | 26.08 s |

*Machine: Linux, Intel Xeon @ 2.10 GHz, 2 vCPU, 8 GB RAM, Python 3.13. Times
include the overhead of `tracemalloc`, which slows allocation-heavy code ~2×.*

**Where the memory went.** The eager version keeps three things alive at the
same moment: the text of all 2,915 documents (~44 MB of `str`), then a list
of ~5 M token strings — each a separate Python object of ~50–60 bytes plus an
8-byte pointer in its list — and finally the Counter. The token lists are the
bulk of the 310 MiB: ~5 M × ~60 B ≈ 300 MB. The lazy version never has more
than one document and its tokens in flight, so its memory is *one document +
the Counter*. It is not zero because the Counter is the answer itself (113 K
distinct strings + the hash table ≈ 10–16 MiB at the end), and because the
largest document (`pytest/reference/plugin_list.rst`, 1.5 M characters) is
copied several times while being normalized (decoded text, NFC, casefold,
NFC, apostrophe mapping). Tracing the peak document by document shows exactly
that: the peak jumps from 21 to 39 MiB on that one file. Time is the same in
both versions: the work (regex + normalization) is identical; laziness saves
memory, not CPU.
