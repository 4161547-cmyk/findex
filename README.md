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
for doc in iter_documents(root):  # one document alive at a time
    counts.update(tokenize(doc.text))  # tokens streamed straight into the sink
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

---

## Lab 2 — The inverted index

**Goal:** build, persist and measure the inverted index; answer Boolean queries.

### What is where

| Module | What it does |
|---|---|
| `src/findex/models.py` | `Posting(doc_id, tf, positions)` and `DocMeta(path, title)` — `@dataclass(frozen=True, slots=True)`, hashable. Plus `FatPosting` (no slots) and `ArrayPostings` (two `array('I')` columns) for the memory study. |
| `src/findex/index.py` | `build_index(docs, positions=False, kind="slots")` — one pass over the lazy Lab 1 stream; `defaultdict(list)` for postings; per document a `Counter` is flushed into the postings, so lists come out sorted by `doc_id` without sorting. Also `doc_lengths` and `doc_meta` (title = first rst/Markdown heading). |
| `src/findex/search.py` | two-pointer `merge_and` / `merge_or` / `merge_not` and their `set` equivalents; left-to-right query evaluation (`a b` = AND, `OR`, `NOT`). |
| `src/findex/store.py` | `save` / `load` in three formats: `pickle`, `json`, `binary` (JSON header + raw `array('I')` buffers). The format is detected from the file's first bytes. |
| `scripts/bench_lab02.py` | every table below |

```text
$ uv run python -m findex.index data/ --out index.bin --positions
documents:   2,915
terms:       113,484
postings:    1,088,283
build:       39.53 s (peak memory 303.5 MiB)
save:        6.47 s -> index.bin (33.6 MiB, pickle)

$ uv run python -m findex.search index.bin "async await NOT asyncio"
33 documents match 'async await NOT asyncio'
  [  177] ast --- Abstract syntax trees  (cpython/library/ast.rst)
  [  252] dis --- Disassembler for Python bytecode  (cpython/library/dis.rst)
  ...
```

### Why `pickle.load` is dangerous

A pickle is not data, it is a small program for the pickle VM. An object's
`__reduce__` can tell the loader "call `os.system('...')`", and `pickle.load`
will do it. So `findex` only ever loads pickles it wrote itself; for anything
that crosses a trust boundary, the `json` or `binary` formats are used — they
can only produce numbers and strings.

### Memory study (M4)

`uv run python scripts/bench_lab02.py data/` — full corpus, no positions,
1,088,283 postings, each build in a fresh process under `tracemalloc`.

| Postings representation | Peak memory (build) | Retained after build | Index file size (pickle) | Load time |
|---|---|---|---|---|
| `list[Posting]` with plain `@dataclass` | 144.8 MiB | 127.2 MiB | 24.7 MiB | 1.01 s |
| `list[Posting]` with `slots=True` | 107.4 MiB | 85.6 MiB | 18.4 MiB | 3.26 s |
| `array('I')` pairs (doc_ids, tfs) — no objects | 69.5 MiB | 43.8 MiB | 11.2 MiB | 0.18 s |

**Where the bytes went.** All three rows share the same base: 113 K term
strings, the term dict, `doc_lengths`, `doc_meta` (~40 MiB retained; the peak
adds the largest document being tokenized, as in Lab 1). The difference is the
1.09 M postings.
*Slots:* one `Posting` is a GC-tracked object with three pointer slots
(`sys.getsizeof` = 56 B) plus an 8-byte pointer in the list. The `doc_id` int
is shared — every posting of a document points to the same int object — and
small `tf` ints (< 257) are cached by CPython, so they cost nothing extra.
That is ~64 B/posting, ≈ 42 MiB over the base.
*Plain dataclass:* no `__slots__`, so each instance has room for an instance
dict. Python 3.11+ stores the attribute values "inline" and builds the real
`__dict__` (288 B!) only if someone asks for it, so the overhead is ~40 B per
posting, not the 100+ B of older Pythons — hence 1.5×, not 3×.
*Arrays:* a posting is two raw 4-byte unsigned ints in two `array('I')`
columns — 8 B instead of ~64 B (8×). What is left is per-*term* overhead: two
array objects and a small wrapper for each of the 113 K terms.

**Load time surprise:** the slotted class loads *3× slower* than the plain one.
A slotted object has no `__dict__` to restore, so `dataclasses` gives frozen
slotted classes Python-level `__getstate__`/`__setstate__`; unpickling calls
that Python function 1.09 M times. The plain dataclass restores its dict in C.
Arrays pickle as one byte buffer per column, so loading is a `memcpy`: 0.18 s.

### Cost of positions

| Positions | Peak memory (build) | Index file size (pickle) | Load time |
|---|---|---|---|
| without | 107.4 MiB | 18.4 MiB | 3.22 s |
| with positions | 303.5 MiB | 33.6 MiB | 4.31 s |

Positions are one int per *token* (5 M) instead of one per posting (1 M):
~3× memory, ~1.8× file. They are behind `--positions` because phrase search
(Lab 3) needs them.

### Persistence formats (slots, with positions)

| Format | File size | Save | Load |
|---|---|---|---|
| pickle | 33.6 MiB | 5.55 s | 7.68 s |
| json | 34.1 MiB | 9.38 s | 6.11 s |
| binary | 30.5 MiB | 1.25 s | 3.76 s |

The binary format writes each postings list as contiguous `array('I')` bytes
(`tobytes()`), so saving is fast; loading still has to create 1.09 M `Posting`
objects, which is the bulk of its 3.8 s. Lab 2's Stretch (mmap the file and
never create the objects) would make load time constant.

### Boolean engines: merge vs set

| Terms (df) | Op | merge | set | faster |
|---|---|---|---|---|
| `the` (2649) / `a` (2535) | AND | 346.8 µs | 121.5 µs | set ×2.9 |
| `the` (2649) / `a` (2535) | OR | 353.2 µs | 138.6 µs | set ×2.5 |
| `deprecated` (500) / `particular` (500) | AND | 98.3 µs | 25.6 µs | set ×3.8 |
| `deprecated` (500) / `particular` (500) | OR | 104.9 µs | 72.1 µs | set ×1.5 |
| `the` (2649) / `venvdir` (1) | AND | 0.2 µs | 30.0 µs | merge ×134 |
| `the` (2649) / `venvdir` (1) | OR | 16.8 µs | 70.6 µs | merge ×4.2 |
| `venvdir` (1) / `pylock` (1) | AND | 0.2 µs | 0.3 µs | merge ×1.8 |
| `venvdir` (1) / `pylock` (1) | OR | 0.3 µs | 0.3 µs | merge ×1.2 |

Both are O(n + m), but the constant differs: `set(a) & set(b)` runs entirely
in C, while the merge executes ~5 bytecode instructions per step. So for two
lists of similar size, **set wins 1.5–4×**. The merge wins when the lists are
very different: AND stops as soon as the short list is exhausted (here the
rare term's only document comes early, so the merge touches a handful of
elements), while `set` always pays for hashing the whole long list. In C, with
skip pointers or compressed postings, the merge wins everywhere — which is why
real engines use it.

*Machine for all Lab 2 numbers: same as Lab 1.*
