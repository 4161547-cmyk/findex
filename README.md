# findex — search the Python ecosystem's documentation

**A full-text and semantic search engine, written from scratch in Python: tokenizer, inverted index, BM25, query language, async crawler, web API, NumPy scoring, embeddings.**

[![CI](https://github.com/4161547-cmyk/findex/actions/workflows/ci.yml/badge.svg)](https://github.com/4161547-cmyk/findex/actions/workflows/ci.yml)

**Live:** https://YOUR-SERVICE.onrender.com · **API:** https://YOUR-SERVICE.onrender.com/docs · **Demo video (3 min):** YOUR-VIDEO-LINK

![searching findex](docs/demo.gif)

| 2,915 documents · 44 MB · 5.0 M tokens | p95 **47 ms** per search (single user, cache off) | **38×** faster scoring, **27×** faster index loading with NumPy |
|---|---|---|

```text
$ findex search index.bin 'python (async OR await) NOT java "event loop"'
$ findex search index.bin "run many downloads at once without threads" --mode hybrid
```

## How it works

```mermaid
flowchart LR
    W["websites<br/>(Lab 6: async crawler)"] -->|JSON lines| C
    D["docs of 9 projects<br/>(Lab 1: corpus)"] --> C["iter_documents<br/>lazy stream"]
    C --> T["tokenize<br/>NFC · casefold · regex<br/>(Lab 1)"]
    T --> I["inverted index<br/>build_partial ∥ merge<br/>(Labs 2, 5)"]
    I -->|binary file<br/>NumPy int32 arrays| X["Index<br/>(Labs 3, 8)"]
    X --> Q["query parser<br/>AND · OR · NOT · phrases<br/>(Lab 3)"]
    Q --> S["scorer<br/>BM25 / TF-IDF, vectorized<br/>(Labs 3, 8)"]
    X --> E["embeddings<br/>MiniLM chunks, E @ q<br/>(Lab 8)"]
    S --> H["hybrid: RRF<br/>(Lab 8)"]
    E --> H
    H --> A["FastAPI JSON API<br/>(Lab 7)"]
    H --> U["web page<br/>Jinja2 + htmx (Lab 7)"]
    H --> L["CLI: findex …<br/>(Lab 4)"]
```

## All measurements in one place

Machine for every number below unless noted: Intel Xeon @ 2.10 GHz, **2 vCPU**,
8 GB, Linux, CPython 3.13. Each lab's section further down has the method and the full table.

| Lab | Measurement | Result |
|---|---|---|
| 1 | statistics over the corpus: eager lists vs lazy generators (peak memory) | 310.7 MiB → **39.3 MiB** |
| 2 | postings storage: plain dataclass / `slots=True` / `array('I')` (retained) | 127 / 86 / **44 MiB** |
| 2 | Boolean AND, two common terms: Python merge vs `set` | 347 µs vs **122 µs** (sets win; merge wins on skewed lists) |
| 2 | index file formats: pickle / json / binary (save, load) | binary: **1.3 s / 3.8 s**, pickle 5.6 / 7.7 s |
| 3 | precision@5, 10 hand-labeled queries: TF-IDF vs BM25 | 0.48 vs 0.44 |
| 3 | repeated query with the LRU cache | 5.9 ms → **0.2 ms** |
| 4 | tests / coverage / pyright strict | 150 tests (Lab 8) · 83 % (Lab 4) · 0 errors |
| 5 | parallel indexing, 2 workers: threads / processes / threads on 3.13t | 0.80× / **1.11×** / 1.07× (Amdahl bound 1.55×) |
| 5 | shared `Counter`, 4 threads, free-threaded build | **1,671 lost updates** without a lock, 0 with |
| 5 | 100 I/O-bound HTTP requests: 1 vs 50 threads | 5.18 s → **0.13 s** (40×) |
| 6 | crawler, 300 pages: concurrency 1 / 5 / 20 | 8.4 / 43.5 / **175 pages/s** |
| 6 | politeness: per-host 2 + 0.5 s delay | 2.0 pages/s |
| 7 | `/health` latency during 20 concurrent searches: `async def` vs `def` route | 976 ms vs **24 ms** |
| 7 → 8 | load test, 50 clients, 1 worker (`def`): req/s · p50 | 19.4 · 2455 ms → **51.8 · 955 ms** |
| 7 → 8 | load test, 50 clients, 4 workers: req/s · p50 | 37.0 · 1007 ms → **93.4 · 383 ms** |
| 8 | BM25 scoring of the most common term: Lab 3 loop vs NumPy | 2.32 ms → **0.06 ms (38×)** |
| 8 | index load / server memory | 1.92 s → **0.07 s** · 455 MiB → **143 MiB** |
| 8 | search with snippets, 4 queries (median) | 18–53 ms → **6–19 ms** |
| 8 | precision@5, 15 queries: keyword / semantic / hybrid (paraphrases only) | 0.29 / 0.40 / **0.41** (0.00 / 0.20 / 0.20) |

## Limitations (honestly)

* **English-centric.** The tokenizer handles any script, but there is no stemming
  (`fixture` ≠ `fixtures`) and no stop-word list; the embedding model is English-only.
* **Static corpus.** Adding documents means rebuilding the index (no incremental
  indexing, no deletes); the crawler output is indexed separately.
* **One machine, in memory.** The index must fit in RAM (143 MiB for 44 MB of text);
  the embedding search is brute force — fine for 29 K chunks, not for 50 M.
* **Ranking quality is measured on 15 queries I labeled myself** — small and biased;
  BM25 parameters and title boosting are untuned.
* **The free deployment sleeps.** Render's free plan stops the service after 15 idle
  minutes; the first request then waits ~30–60 s for a cold start.
* **Snippets read the corpus from disk** on every (uncached) result.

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

## Install and use

```bash
uv tool install .                       # or: uv tool install findex-0.4.0-py3-none-any.whl
findex index data/ --out index.bin      # build (with a rich progress bar)
findex search index.bin 'python (async OR await) NOT java "event loop"'
findex search index.bin "dataframe groupby" --json | jq .title
findex stats index.bin
findex -vv search index.bin "query"     # DEBUG logs (timings, cache hits) on stderr
findex embed index.bin                  # semantic search: chunk + embed (downloads the model once)
findex search index.bin "share setup code between tests" --mode hybrid
findex crawl https://docs.python.org/3/ --max-pages 300 --out data/crawl.jsonl
findex serve --index index.bin          # http://127.0.0.1:8000  (or: docker build -t findex . && docker run -p 8000:8000 findex)
```

## Develop

```bash
uv sync                      # .venv with the dev tools from uv.lock
uv run pytest                # tests (add -m "not slow" while iterating)
uv run pyright               # strict type check
uv run ruff check . && uv run ruff format --check .
```

Works on Windows, macOS and Linux (all files are read with `encoding="utf-8"`).

---

# Lab notebook

One section per lab, in order; each ends at its git tag (`lab-01` … `lab-08`).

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

---

## Lab 3 — Ranking and the object model

**Goal:** turn the bag of dicts into an object that behaves like Python, and
turn Boolean matching into a ranked list.

### What is where

| Module | What it does |
|---|---|
| `src/findex/index.py` | `class Index(collections.abc.Mapping[str, list[Posting]])`: `len(ix)` (terms), `term in ix`, `ix[term]` (`KeyError` if absent), `for t in ix`, `repr(ix)`; `num_docs` (`@property`), `avg_doc_length` (`@cached_property`), `doc_length()`, `df()`, `close()`. `keys/items/get/==` come free from `Mapping`. |
| `src/findex/store.py` | `open_index(path)` — a `@contextmanager`: load, `yield`, and `index.close()` in `finally`, so the index is released even if the `with` body raises (tested). |
| `src/findex/ranking.py` | `TfIdf` and `BM25(k1=1.5, b=0.75)` — two independent callables `scorer(term, posting, index) -> float`, no common base class. `Searcher.search(query, scorer, k)` accumulates `score[doc_id] += ...` and takes the top-k with `heapq.nlargest` (O(n log k)). Results are `SearchResult` dataclasses with `order=True` (score first). |
| `src/findex/query.py` | recursive-descent parser → tree of `Term` / `Phrase` / `And` / `Or` / `Not` (frozen dataclasses); nodes overload `&`, `\|`, `~`; `node.evaluate(index, engine)` uses the Lab 2 merges. Phrases check positions: word *i* must be at `p + i`. |
| `src/findex/timing.py` | `@timed` with `functools.wraps`, logs `"<name> took X ms"` at DEBUG. Used on `build_index`, `load`, `save`, `Searcher.search`. |
| `src/findex/snippets.py` | ±80 characters around the place with the most distinct query terms (sliding window over the matches), terms wrapped in `**…**`. |
| `scripts/sanity_lab03.py`, `scripts/eval_lab03.py` | the sanity checks and the P@5 table below |

`lru_cache`: `Searcher` wraps its query → ranked-ids method in
`functools.lru_cache(maxsize=256)` *per instance* (the `Index` itself is a
`Mapping`, so it is unhashable by design: `Mapping` defines `__eq__`, which
sets `__hash__ = None`; an identity hash would break the hashing contract).
A second small LRU caches snippets per `(doc_id, terms)`.

### Demo: `with open_index` → parentheses + phrase → ranked snippets

```text
$ uv run python -m findex.search index.bin 'python AND (async OR await) NOT java "event loop"' 'unicode normalization' 'unicode normalization' --k 3 -v
DEBUG findex.timing: load took 2152.6 ms
DEBUG findex.timing: Searcher.search took 9.9 ms

'python AND (async OR await) NOT java "event loop"': top 3 (bm25, 10.1 ms)
   27.794  A conceptual overview of asyncio  (cpython/howto/a-conceptual-overview-of-asyncio.rst)
      …am coro_b(). I sure hope no one hogs the **event** **loop**...") **async** def main(): task_b = asyncio.create_task(coro_b()) …
   27.350  Developing with asyncio  (cpython/library/asyncio-dev.rst)
      …thread. While a Task is running in the **event** **loop**, no other Tasks can run in the same thread. When a Task executes an ``**await**`` expression…
   26.952  Using async and await  (flask/async-await.rst)
      …functions if Flask is installed with the ``**async**`` extra (``pip install flask[**async**]``). This allows views to be defined with ``**async** def`` and use ``**await**``…
DEBUG findex.timing: Searcher.search took 5.9 ms

'unicode normalization': top 3 (bm25, 6.0 ms)
   12.449  Django 4.2.29 release notes  (django/releases/4.2.29.txt)
      …denial-of-service vulnerability in ``URLField`` via **Unicode** **normalization** on Windows…
   ...
DEBUG findex.ranking: cache hit for 'unicode normalization'
DEBUG findex.timing: Searcher.search took 0.2 ms

cache: CacheInfo(hits=1, misses=2, maxsize=256, currsize=2)
```

The repeated query is answered from the cache: **5.9 ms → 0.2 ms**, and the
log line `cache hit` plus `CacheInfo(hits=1, …)` show it.

The parsed tree of the first query (`parse(...)`):

```python
And(And(And(Term("python"), Or(Term("async"), Term("await"))), Not(Term("java"))), Phrase(("event", "loop")))
```

### The three ranking sanity checks (`uv run python scripts/sanity_lab03.py index.bin`)

**1. A rare term outranks a common one.** `df("function") = 1154`,
`df("memoryview") = 58` (of 2,915 docs). BM25 idf: 0.93 vs 3.91. One
occurrence in an average-length document: `function` → 0.93,
`memoryview` → 3.91. For the query `function OR memoryview`, all of the top 3
contain `memoryview` (top: `cpython/c-api/memoryview.rst`, 11.61).

**2. The 20th repetition adds almost nothing** (term `generator`, document of
average length, 1,710 tokens):

| tf | BM25 | gain | TF-IDF | gain |
|---|---|---|---|---|
| 1 | 2.688 | +2.688 | 2.689 | +2.689 |
| 2 | 3.840 | +1.152 | 4.553 | +1.864 |
| 3 | 4.480 | +0.640 | 5.644 | +1.090 |
| 10 | 5.842 | | 8.882 | |
| 19 | 6.227 | | 10.608 | |
| 20 | 6.250 | **+0.023** | 10.746 | +0.138 |

The 20th occurrence adds 2% of what the 2nd added; BM25 can never exceed
`idf · (k1 + 1)` = 6.72 for this term, whereas TF-IDF keeps growing with `log tf`.

**3. A short document with one match outranks a very long one with one match**
(term `decorator`, tf = 1 in both):

| Document | Tokens | BM25 | TF-IDF |
|---|---|---|---|
| `pytest/yieldfixture.rst` | 51 | **4.734** | 2.669 |
| `cpython/reference/datamodel.rst` | 21,654 | 0.427 | 2.669 |

TF-IDF cannot tell them apart; BM25 with `b = 0.75` does. With `b = 0` both get 2.667.

### precision@5: TF-IDF vs BM25 (`uv run python scripts/eval_lab03.py index.bin`)

10 queries; for each I listed, *before* running them, the documents whose main
topic is the query (`eval/queries.json`). P@5 = relevant results in the top 5 / 5.

| Query | P@5 TF-IDF | P@5 BM25 |
|---|---|---|
| `asyncio event loop` | 0.8 | 0.6 |
| `dataframe groupby` | 0.2 | 0.4 |
| `pytest fixture scope` | 0.4 | 0.4 |
| `django queryset filter` | 0.6 | 0.2 |
| `numpy broadcasting` | 0.4 | 0.6 |
| `fastapi dependencies yield` | 0.4 | 0.4 |
| `unicode normalization NFC` | 0.4 | 0.4 |
| `global interpreter lock threads` | 0.8 | 0.8 |
| `cross validation` | 0.2 | 0.2 |
| `flask blueprint` | 0.6 | 0.4 |
| **mean** | **0.48** | **0.44** |

Small and noisy, as expected — and BM25 does **not** win here. Looking at the
misses explains why: TF-IDF's mistakes are long changelogs and release notes
(`pytest/changelog.rst`, `numpy/changelog/*`) that mention the terms many
times; BM25 fixes those (length normalization) but then over-rewards *short*
pages that mention the terms once or twice (`django/topics/db/examples/many_to_many.txt`,
`flask/patterns/urlprocessors.rst`), while the big reference pages I marked
relevant (`django/ref/models/querysets.txt`, 25 K tokens) get pushed down. On
a corpus where the best answer is often the longest page, `b = 0.75` is too
strong; tuning `b` (and weighting titles) is the obvious next experiment.
`unicode normalization NFC` returns only 2 documents because query terms are
ANDed, so P@5 ≤ 0.4.

---

## Lab 4 — Make it a real tool

**Goal:** an installable, typed, tested command-line tool with CI.

### Typing — pyright strict, 0 errors

`[tool.pyright] typeCheckingMode = "strict"` over `src/` **and** `tests/`
(`uv run pyright` → `0 errors, 0 warnings`). `scripts/` (benchmarks) is not
part of the package and is not type-checked.

* `Scorer` is a `typing.Protocol` (`__call__(term, posting, index, /) -> float`
  plus `__hash__`, because scorers are part of the cache key). `TfIdf` and
  `BM25` do not inherit from it; pyright checks them structurally where they
  are put into `SCORERS: dict[ScorerName, Scorer]`.
* Generators return `Iterator[...]` (`iter_documents`, `tokenize`, `Node.terms`);
  functions that only loop accept `Iterable[...]` (`build_index`, `compute_stats`).
* `Literal` for string options: `Engine = Literal["merge", "set"]`,
  `Format = Literal["pickle", "json", "binary"]`, `type ScorerName = Literal["bm25", "tfidf"]`.
* PEP 695 generics: `def timed[**P, R](fn: Callable[P, R]) -> Callable[P, R]`
  keeps the exact signature of every decorated function.
* Escape hatches, each commented: one `# pyright: ignore[reportPrivateUsage]`
  (`functools` has no public name for the `CacheInfo` type) and one in a test
  that passes a `list` to `lru_cache` *on purpose* to show the `TypeError`.

### Tests — 78 pytest tests, 6 Hypothesis properties

| File | What |
|---|---|
| `tests/conftest.py` | fixtures: the committed 6-document corpus (`tests/corpus/`), a **session-scoped** index (built once, read-only), a function-scoped `fresh_index` for tests that close it, a saved `index_file` |
| `test_tokenize.py` | the tokenizer policy as a 15-row `@pytest.mark.parametrize` table (case, `ß`, Cyrillic, CJK, combining accent, apostrophes, hyphens, digits, underscores) |
| `test_index.py` | build, postings sorted, titles, merges, both engines, round trip 3 formats × positions on/off, bad encoding logged, JSON-lines |
| `test_ranking.py` | `Index` as a Mapping, `open_index` releases on exception, parser **tree equality** (`parse("a OR b c") == Or(Term("a"), And(Term("b"), Term("c")))`), bad queries, phrases, the three BM25 sanity checks, cache hit, `@timed` + `wraps`, snippets |
| `test_cli.py` | `typer.testing.CliRunner`: help, version, index→search table, `--json` lines, stats, nonzero exit + one line on missing/corrupt index and bad query, `-vv` logs on stderr while stdout stays pure JSON |
| `test_properties.py` | **Hypothesis**: merge == set operations (oracle); postings always sorted and `Σtf = Σdoc_length` (invariant); `load(save(ix)) == ix` for every format (round trip, marked `slow` — it writes files for every example); no empty tokens; `tokenize` is idempotent; random query trees evaluate exactly like set algebra, under both engines |

`uv run pytest -m "not slow"` skips the disk-heavy property while iterating.

### Coverage: 83 % (`uv run pytest --cov=findex`)

| Module | Cover | Not covered, on purpose |
|---|---|---|
| `store.py`, `tokenize.py`, `query.py`, `ranking.py`, `cli.py`, `snippets.py` | 91–99 % | defensive branches |
| `index.py`, `search.py`, `stats.py` | 57–81 % | their old `python -m findex.…` argparse `main()`s from Labs 1–3 (kept so earlier lab instructions still work); everything they call is tested |
| `experiments.py` | 0 % | alternative postings layouts used only by `scripts/bench_lab02.py` |

### Packaging and CLI

* `pyproject.toml` (PEP 621): metadata, `dependencies = [typer, rich]`, a `dev`
  dependency group (pytest, hypothesis, pytest-cov, pyright, ruff), tool
  configs, and `[project.scripts] findex = "findex.cli:app"`. `uv.lock` is committed.
* `findex index | search | stats` (`src/findex/cli.py`, typer + rich): progress
  bar while indexing, a rich table with highlighted snippets, `--json` lines
  on stdout, `-v`/`-vv` → INFO/DEBUG.
* **stdout is data, stderr is diagnostics.** Expected errors (missing or
  corrupt index file, bad query, missing corpus) print one red line to stderr
  and exit with code 1 — never a traceback.
* **Logging** is configured once, in the CLI callback (`RichHandler` on
  stderr). Library modules only do `log = logging.getLogger(__name__)` and use
  lazy `%`-formatting.

Verified from a clean environment:

```text
$ uv build
Successfully built dist/findex-0.4.0.tar.gz
Successfully built dist/findex-0.4.0-py3-none-any.whl
$ uv tool install dist/findex-0.4.0-py3-none-any.whl     # fresh tool dir, no repo .venv
Installed 1 executable: findex
$ findex --version
findex 0.4.0
```

Full corpus (no `tracemalloc` this time): `findex index data/` → 2,915
documents, 113,484 terms in **9.5 s**, 30.5 MiB binary index; a query
with parentheses, NOT and a phrase takes ~9 ms.

```text
$ findex search index.bin 'python (async OR await) NOT java "event loop"' -k 3
          python (async OR await) NOT java "event loop"  ·  bm25  ·  8.7 ms
┏━━━┳━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ # ┃  score ┃ document                                                                 ┃
┡━━━╇━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ 1 │ 27.794 │ A conceptual overview of asyncio                                         │
│   │        │ cpython/howto/a-conceptual-overview-of-asyncio.rst                       │
│   │        │ …I sure hope no one hogs the event loop...") async def main(): …         │
├───┼────────┼──────────────────────────────────────────────────────────────────────────┤
│ 2 │ 27.350 │ Developing with asyncio                                                  │
│   │        │ cpython/library/asyncio-dev.rst                                          │
│   │        │ …While a Task is running in the event loop, no other Tasks can run…      │
├───┼────────┼──────────────────────────────────────────────────────────────────────────┤
│ 3 │ 26.952 │ Using async and await                                                    │
│   │        │ flask/async-await.rst                                                    │
│   │        │ …This allows views to be defined with ``async def`` and use ``await``…   │
└───┴────────┴──────────────────────────────────────────────────────────────────────────┘
```

### CI and release

`.github/workflows/ci.yml` runs on every push and PR, on **Ubuntu and
Windows × Python 3.12 and 3.13**: `uv sync --locked`, `ruff check`,
`ruff format --check`, `pyright`, `pytest --cov`; then builds the wheel and
runs `uvx --from dist/findex-*.whl findex --help` — installing from the wheel
in an isolated environment. The `v0.4.0` GitHub Release has the wheel attached:

```bash
uv tool install https://github.com/4161547-cmyk/findex/releases/download/v0.4.0/findex-0.4.0-py3-none-any.whl
findex --help
```

---

## Lab 5 — Concurrency and the GIL

**Goal:** use more than one core for `findex index`, and explain what happened.

### What is where

| Module | What it does |
|---|---|
| `src/findex/parallel.py` | `build_partial(root, paths, start_id)` — module-level (picklable), receives **paths**, returns a compact `PartialIndex` of `array('I')` columns. `merge(partials)` — concatenates postings in chunk order. `build_index_parallel(root, workers, executor)` — the same two functions under a plain loop, `ThreadPoolExecutor` or `ProcessPoolExecutor` (always `spawn`). |
| `findex index --workers N --executor {serial,threads,processes}` | default: `processes`, `os.cpu_count()` workers |
| `tests/test_parallel.py` | `merge([build_partial(all_paths)])` is **byte-identical** to the Lab 4 index; all three executors × 1 and 3 workers give byte-identical index files; a failing worker re-raises in the parent with the worker's traceback as `__cause__` |
| `scripts/bench_lab05.py`, `plot_lab05.py`, `race_lab05.py`, `io_lab05.py` | the measurements below |

Design decisions:

* **doc_ids are assigned up front:** chunk *i* starts at the number of files
  before it, so every partial's postings are already globally sorted and the
  merge is a concatenation.
* **More chunks than workers** (4 per worker): one chunk full of huge files
  (the 1.5 MB pytest plugin list) would otherwise leave the other workers idle.
* **Data in, data out are small:** arguments are 107 KiB of paths in total;
  the 8 partials come back as 39 MiB of pickled arrays (0.7 s to pickle, 0.3 s
  to unpickle) — not 44 MB of text going out *and* tokens coming back.
* **Failure is loud:** `as_completed` → `fut.result()` re-raises the worker's
  exception; remaining chunks are cancelled; typer prints the full traceback,
  including the remote one (`concurrent.futures.process._RemoteTraceback`).
* **spawn-safe:** worker processes are always started with `spawn` (the
  Windows default) and the only launch point is the CLI entry point, so no
  module-level code starts processes on import.

### Benchmark

`uv run python scripts/bench_lab05.py data/ --runs 3` — full corpus (2,915 docs,
positions on), every run in a fresh process, median of 3 (± half the spread).
CPU = parent CPU + CPU of the worker processes (measured with `psutil` just
before the pool shuts down). Peak RSS = of the parent process.

*Machine: Intel Xeon @ 2.10 GHz, **2 vCPU**, 8 GB RAM, Linux; CPython 3.13.18
and 3.13.14 free-threaded (`sys._is_gil_enabled() == False`).*

| Executor | Workers | Wall (s, median) | CPU (s) | Peak RSS (MiB) | Merge (s) | Speedup |
|---|---|---|---|---|---|---|
| serial | 1 | 6.60 ± 0.24 | 6.5 | 444 | 1.92 | 1.00× |
| threads | 1 | 7.09 ± 0.09 | 7.0 | 475 | 2.09 | 0.93× |
| threads | 2 | 8.28 ± 0.20 | 8.1 | 496 | 2.28 | 0.80× |
| threads | 4 | 7.92 ± 0.05 | 7.9 | 514 | 2.18 | 0.83× |
| threads | 8 | 8.80 ± 0.32 | 8.8 | 552 | 2.14 | 0.75× |
| processes | 1 | 7.51 ± 0.25 | 7.7 | 493 | 2.08 | 0.88× |
| processes | 2 | 5.95 ± 0.12 | 8.3 | 490 | 2.41 | 1.11× |
| processes | 4 | 6.72 ± 0.31 | 9.7 | 501 | 2.91 | 0.98× |
| processes | 8 | 6.63 ± 0.08 | 10.0 | 522 | 2.66 | 1.00× |
| serial (3.13t) | 1 | 7.73 ± 0.23 | 7.6 | 536 | 2.30 | 0.85× |
| threads (3.13t) | 1 | 7.78 ± 0.23 | 7.7 | 555 | 2.34 | 0.85× |
| threads (3.13t) | 2 | 6.14 ± 0.16 | 8.8 | 573 | 2.30 | 1.07× |
| threads (3.13t) | 4 | 6.12 ± 0.21 | 9.1 | 593 | 2.55 | 1.08× |
| threads (3.13t) | 8 | 6.22 ± 0.46 | 9.3 | 622 | 2.49 | 1.06× |

Speedup is always against the normal (GIL) serial build. `os.cpu_count()` is
2 here, so the "all CPUs" column coincides with 2.

![speedup vs workers](docs/lab05_speedup.png)

Free-threaded setup used for the 3.13t rows:

```bash
uv python install 3.13t
uv venv .venv-ft --python 3.13t
uv pip install -p .venv-ft --no-deps -e .      # the indexer itself needs only the stdlib
uv pip install -p .venv-ft psutil
.venv-ft/bin/python -c "import sys; print(sys._is_gil_enabled())"   # False
uv run python scripts/bench_lab05.py data/ --python .venv-ft/bin/python \
    --executors serial threads --suffix " (3.13t)" --baseline 6.60
```

(`--no-deps`, because `pydantic-core`, pulled in by `typer`, has no
free-threaded wheel yet and fails to build from source — a real-world
free-threading compatibility gap.)

### Why the numbers look like this

**Threads under the GIL made indexing slower** (0.75–0.93×). Indexing is
pure-Python CPU work: regex matching, `casefold`, dict and `Counter` updates.
To run a single bytecode a thread must hold the GIL, so with 8 threads there
is still exactly one thread working at any moment; the other seven are
waiting for the lock. Every 5 ms (`sys.getswitchinterval()`) the running thread
is asked to drop the GIL and a waiting one is woken — that hand-off, the
contention on the lock and the cold caches after each switch are pure
overhead, which is why CPU time *grows* with threads (6.5 → 8.8 s) while the
useful work is the same. Threads only help when the work releases the GIL:
the I/O counter-benchmark below shows them scaling 40× on 50 slow HTTP requests.

**Processes do run in parallel** — each worker is a separate interpreter with
its own GIL — but they pay for it. CPU time rises from 6.5 s to 8.3–10 s: each
`spawn`ed worker starts a fresh interpreter and re-imports `findex` (~0.3 s),
the partial indexes are pickled, sent over a pipe and unpickled (~1 s of CPU
for 39 MiB), and the parent's merge has to build 1.09 M `Posting` objects
from the arrays. Wall time can drop only because that extra CPU is spread
over two cores. Peak RSS of the parent barely changes, because the parent
holds the same final index; the workers' own memory (one chunk each) is in
other processes and is not in this column.

**Amdahl's law is the merge column.** The merge is sequential and takes 1.9 s
of the 6.6 s serial build — 29 %. With *p* = 0.71 parallelizable,
the best possible speedup is 1 / (0.29 + 0.71 / n): 1.55× on 2 cores and
**3.4× with infinite cores**. On this 2-vCPU machine we got 1.11×; on a
machine with more cores the plot will bend towards the dotted Amdahl bound,
not the dashed ideal line. To go further the merge itself must shrink (keep
postings as arrays instead of building `Posting` objects — Lab 8) or be
parallelized (merge disjoint term ranges in parallel).

**On 3.13t, the same threads did run in parallel**: 2 threads 6.14 s vs 7.78 s
with 1 (1.27× relative to its own serial run, close to processes' 1.26× over
their 1-worker run) — with no pickling and lower CPU than processes. Two
costs are visible: free-threaded single-thread code is ~17 % slower here
(7.73 s vs 6.60 s serial: per-object locking, no specializing optimizations
yet for some paths), and the build still cannot beat Amdahl. With 2 vCPUs,
4 and 8 threads add nothing.

### The race the GIL was hiding

`findex` has no shared mutable state between workers by design (each fills
its own `PartialIndex`), so no race was exposed in the indexer itself. To see
what *would* have happened with the obvious "shared `Counter`" design,
`scripts/race_lab05.py` runs 4 threads that each count 62,616 tokens into
one Counter with `shared[tok] += 1`:

```text
$ uv run python scripts/race_lab05.py                    # normal build
python 3.13.18, GIL enabled: True
shared Counter, no lock (racy)     total    250,464  lost        0   0.03 s
shared Counter + Lock              total    250,464  lost        0   0.08 s
Counter per thread, merged at end  total    250,464  lost        0   0.04 s

$ .venv-ft/bin/python scripts/race_lab05.py              # free-threaded
python 3.13.14, GIL enabled: False
shared Counter, no lock (racy)     total    248,793  lost    1,671   0.13 s
shared Counter + Lock              total    250,464  lost        0   0.23 s
Counter per thread, merged at end  total    250,464  lost        0   0.05 s
```

`shared[tok] += 1` is three steps — read the value (`BINARY_SUBSCR`), add 1
(`BINARY_OP +=`), write it back (`STORE_SUBSCR`). If two threads read the same
old value before either writes, one increment is lost. Under the GIL a switch
between those steps is merely *rare* (a switch can only happen every 5 ms), so
the code looked correct; it was never correct. Without the GIL, two cores
interleave the steps constantly: 1,671 increments lost. Two fixes: a `Lock`
around the update (correct, but 2× slower — the lock is now the bottleneck),
or **no shared state**: each thread fills its own Counter and the results are
merged once — correct *and* the fastest, and exactly the map-reduce shape of
`build_partial` / `merge`.

### Counter-benchmark: I/O-bound work, where threads do scale

`uv run python scripts/io_lab05.py` — 100 HTTP requests to a local server (in
its own process) that answers each after 50 ms:

| Threads | Wall (s, median) | Speedup |
|---|---|---|
| 1 | 5.18 | 1.0× |
| 5 | 1.04 | 5.0× |
| 20 | 0.27 | 19.1× |
| 50 | 0.13 | 40.8× |

While a thread waits in `socket.recv` it has released the GIL, so 50 waits
overlap. (A bug worth remembering: the first version capped out at 5× because
`ThreadingHTTPServer` listens with a backlog of 5 by default — the 6th
simultaneous connection was dropped and retried a second later. The client
was fine; the server was the bottleneck.)

**Default:** `--executor processes` wins on this machine, so it is the default
of `findex index`.

---

## Lab 6 — The async crawler

**Goal:** a polite, fast crawler that feeds new documents into the corpus —
one thread, many requests in flight.

### What is where

| Module | What it does |
|---|---|
| `crawler/fetch.py` | `fetch(client, url)` — `asyncio.timeout` per attempt; retries **only** 429, 5xx, timeouts and connection errors, at most 3 times, with exponential backoff + jitter (`min(cap, 0.5·2ⁿ) + U(0, 0.5)`); `Retry-After` (seconds or HTTP date, capped at 60 s) replaces the backoff; other 4xx and redirect loops are final. Returns `FetchResult(status, bytes, elapsed, attempts, error)`. |
| `crawler/robots.py` | `RobotsCache` — one `robots.txt` request per host (an `asyncio.Lock` per host so 20 workers arriving at once fetch it once), `allowed(url)`, `crawl_delay(url)`. 4xx → no rules; 5xx/network error → the whole site is off limits. |
| `crawler/urls.py` | `canonicalize`: lower-case scheme/host, default port dropped, `#fragment` dropped, `//` collapsed, `/index.html` and trailing `/` normalized, query parameters sorted. |
| `crawler/crawl.py` | `crawl(seeds, ...) -> AsyncGenerator[Page]`: `asyncio.Queue` frontier + `seen` set, `concurrency` workers in a `TaskGroup`, a global `Semaphore`, a `Semaphore` per host, a minimum delay per host (or the site's `Crawl-delay`, if larger), domain allowlist, selectolax for title/text/links. At `max_pages` the workers are cancelled and the client closed; leaving the `async for` early does the same. |
| `findex crawl SEED --max-pages 500 --concurrency 10 --per-host 2 --delay 0.5 --out data/crawl.jsonl` | streams one JSON line per page as it arrives, a `rich` live panel (pages, pages/s, in flight, queue, errors, robots skips), `crawl.log` with one line per URL |
| `tests/test_crawler.py` | 23 tests on `httpx.MockTransport`, no network: retries, `Retry-After`, no retry on 404, timeout, redirect loop, robots, canonicalization, no duplicate fetches, `max_pages`, clean early exit, crawl → index → snippets |
| `scripts/mirror_site.py` | a local mirror of the corpus as a website, with latency, transient 503s, a 429 and a redirect loop |

**User-Agent:** `findex-crawler/1.0 (student search-engine project; +https://github.com/4161547-cmyk/findex)`.

**Where I may crawl.** (1) The benchmark runs against `scripts/mirror_site.py`
— a mirror of this repository's own corpus that I run on `127.0.0.1`, so 20
concurrent requests hurt nobody. (2) The live demo crawls
`https://docs.python.org/3/` — public documentation of the Python Software
Foundation; the crawler fetches and obeys its `robots.txt` at runtime, sends
the User-Agent above, and keeps the polite defaults (2 requests in flight,
≥ 0.5 s between requests, at most 500 pages).

Crawled pages become an ordinary corpus: `iter_documents` reads the JSON-lines
file (one record per line; it now also keeps the page's `url`, `title` and the
line's byte offset, so snippets and the document view can re-read the text), and
indexing happens afterwards, **outside** the event loop:

```bash
findex crawl https://docs.python.org/3/ --max-pages 300 --out data/crawl.jsonl
findex index data/crawl.jsonl -o crawl.bin
findex search crawl.bin "event loop"
```

### Benchmark

`uv run python scripts/bench_lab06.py data/ --max-pages 300` — same seed, same
budget of 300 pages, mirror with 50 ms latency per response and 2 % transient
503s; each row in a fresh process. Machine as in Lab 5.

| Concurrency | Per host | Delay (s) | Pages | Wall (s) | Pages/s | Errors | Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|
| 1 (sequential) | 1 | 0 | 300 | 35.7 | 8.4 | 1 | 46 |
| 5 | 5 | 0 | 300 | 6.9 | 43.5 | 1 | 46 |
| 20 | 20 | 0 | 300 | 1.7 | **175.3** | 1 | 48 |
| 20 | 2 | 0 | 300 | 16.1 | 18.6 | 1 | 47 |
| 20 | 2 | 0.5 | 300 | 150.5 | 2.0 | 1 | 46 |

(The one error is the redirect loop; the 503s and the 429 were retried and
succeeded.)

### Why 20 coroutines in one thread beat Lab 5's approach here

Crawling is almost all **waiting**: ~50 ms for the server, then ~1–5 ms of
parsing. At concurrency 1 the CPU idles 90 % of the time. With 20 coroutines,
every time one `await`s a socket the event loop switches to another whose
response has arrived, so 20 waits overlap and throughput grows 21×, on one
core, with 2 MiB more memory. Lab 5's indexer was the opposite workload —
pure CPU, no waiting — so there was nothing to overlap and threads only added
GIL contention. Same lesson twice: concurrency helps when you wait; only
parallel cores help when you compute. Compared with threads, coroutines are
also cheap: 20 tasks cost a few KB each, not a thread stack each, and there is
no preemption, so `stats.pages += 1` between two `await`s cannot race.

### What the per-host limit costs, and why it stays

On one host, `--per-host 2` caps the crawl at 2 requests in flight no matter
how big `--concurrency` is: 175 → 18.6 pages/s. Adding the 0.5 s delay caps it
at 2 requests per second: 2.0 pages/s, a 300-page crawl takes 2.5 minutes. That
is the price of not being a denial-of-service attack on someone else's server.
`--concurrency` still matters with several hosts (each gets its own 2 slots);
for my own mirror, raising `--per-host` is legitimate.

### Where the loop would stop if I indexed inside a coroutine

`scripts/blocking_lab06.py` runs the same 150-page crawl in asyncio debug mode
(`slow_callback_duration = 0.1 s`) twice — once only writing pages out, once
also tokenizing each page inside the `async for` body:

```text
write pages only           150 pages in   1.1 s, loop blocked >100 ms: 0 times
tokenize inside the loop   150 pages in   1.7 s, loop blocked >100 ms: 1 times
    asyncio: Executing <Task pending name='Task-6' coro=<run() ...> ... took 0.141 seconds
```

While the consumer coroutine tokenizes, no other task runs: 20 responses sit
in their sockets unread, the per-host delays stretch, and the crawl is 55 %
slower (1.1 → 1.7 s; one step froze the loop for 141 ms). `findex crawl` therefore only writes JSON lines in the loop (and
`--debug-loop` reports nothing over 100 ms); `findex index` runs afterwards.
If indexing *had* to happen during the crawl, it would go to a
`ProcessPoolExecutor` via `loop.run_in_executor`, so the loop only awaits a future.

### One handled failure, from `crawl.log`

```text
INFO findex.crawler.fetch retry 1/3 for http://127.0.0.1:8765/doc/13 in 1.00 s (HTTP 429)
INFO findex.crawl.log status=200 bytes=35726 ms=1219 attempts=2 url=http://127.0.0.1:8765/doc/13
INFO findex.crawl.log status=- bytes=0 ms=339 attempts=1 url=http://127.0.0.1:8765/loop/a error='redirect loop'
INFO findex.crawler.crawl robots.txt disallows http://127.0.0.1:8765/private/admin
```

`/doc/13` answered `429 Retry-After: 1`; the crawler waited exactly the 1 s
the server asked for (instead of its own 0.5 s backoff) and the second
attempt succeeded. `/loop/a` → `/loop/b` → `/loop/a` … was stopped by httpx
after 5 redirects and recorded as a final error — never retried. `/private/`
is in the mirror's `robots.txt` and was never requested.

---

## Lab 7 — Search on the web

**Goal:** an HTTP API and a search page, in a container, at a public URL, load-tested.

### What is where

| Module | What it does |
|---|---|
| `web/app.py` | `create_app(settings)` — the ASGI app factory. `lifespan` loads the index **once**, in a worker thread after the server starts listening (`/health` is 503 until it is in memory). A middleware gives every request an id (or reuses `X-Request-ID`), logs unexpected exceptions with it, and returns a clean `500 {"detail", "request_id"}` — no stack trace leaves the server. |
| `web/settings.py` | `Settings(BaseSettings)`: `INDEX_PATH`, `LOG_LEVEL`, `HOST`, `PORT`, `CACHE_SIZE` from the environment / `.env` — no paths in code |
| `web/deps.py` | `get_searcher` (503 while loading), `get_settings` — the seams tests override |
| `web/schemas.py` | Pydantic models at the boundary only: `SearchResponse`, `SearchHit`, `DocumentResponse`, `StatsResponse`, `Health`, `ErrorResponse`. Inside, the Lab 2–3 dataclasses are unchanged. |
| `web/api.py` | `GET /search?q=&k=&page=&scorer=` (validated: `q` 1–200 chars, `k` 1–100, `page` 1–100, `scorer ∈ {bm25, tfidf}`; 422 otherwise; 400 for an unparsable query), `GET /docs/{doc_id}` (404), `GET /stats`, `GET /health` |
| `web/ui.py`, `templates/`, `static/style.css` | `GET /` search page (highlighted snippets, scores, BM25/TF-IDF switch, pagination, search-as-you-type with htmx), `GET /doc/{id}` full document with the query terms highlighted. Text is HTML-escaped *before* `<mark>` is inserted. |
| `findex serve [--index] [--port] [--workers]` | uvicorn with the app factory; one log format with `[req=<id>]` on stdout |
| `tests/test_web.py` | 21 `TestClient` tests with `app.dependency_overrides[get_searcher]` → the fixture index, no index file: search, pagination, 8 × 422, 400, 404, stats, health 200 / **503 when not loaded**, clean 500 with request id, OpenAPI, pages, HTML escaping |
| `Dockerfile`, `.dockerignore`, `render.yaml` | multi-stage uv build, non-root user, corpus + index built into the image; Render blueprint with `healthCheckPath: /health` |

OpenAPI: `/docs` (Swagger UI) and `/openapi.json` are generated by FastAPI
from the type hints — nobody wrote that page.

### `def` or `async def` for `/search`? Measured.

`/search` is CPU work (parse, merge, BM25, snippets: 5–150 ms). The same
handler body was served both ways (`SEARCH_ASYNC=1` registers the `async def`
variant; the code keeps `def`). `uv run python scripts/bench_lab07.py index.bin`
— fresh server per row, query cache off (`CACHE_SIZE=0`), machine as in Lab 5:

| Route | 20 simultaneous `/search` done in (ms) | a `/health` sent meanwhile waited (ms) |
|---|---|---|
| 1 worker, `async def` | 988 | **976** |
| 1 worker, `def` | 1079 | **24** |
| 4 workers, `def` | 1132 | 13 |

Total throughput is the same either way — the GIL lets only one search
compute at a time in one process. The difference is **who waits**: with
`async def`, each search runs *on the event loop* and blocks it, so the
health probe queued behind all 20 searches (976 ms; a platform health check
with a 1 s timeout would start killing the instance under load). With `def`,
FastAPI runs the handler in its thread pool; the loop stays free and answers
`/health` in 24 ms. **The code keeps `def`.**

### Load test

`scripts/loadtest.py` (50 clients, 15 s, 44 different queries in rotation, cache off).
On your own machine use [`oha`](https://github.com/hatoo/oha) — same columns:
`oha -z 15s -c 50 "http://127.0.0.1:8000/search?q=asyncio+event+loop"`.

| Target | Route | Concurrency | RPS | p50 (ms) | p95 | p99 |
|---|---|---|---|---|---|---|
| local, 1 worker, `async def` | `/search` | 50 | 19.7 | 2503 | 3080 | 3443 |
| local, 1 worker, `def` | `/search` | 50 | 19.4 | 2455 | 3334 | 3681 |
| local, 4 workers, `def` | `/search` | 50 | 37.0 | 1007 | 3320 | 4457 |
| deployed (Render free, 0.1 CPU) | `/search` | 20 | *fill in* | | | |

**Reading it with Labs 5–6.** One worker does ~20 searches/s whether the route
is `def` or `async def`: that is the GIL (Lab 5) — the thread pool moves the
work off the event loop (Lab 6: never block the loop) but cannot run two
searches at once, so 50 clients queue and p50 is 50 × ~50 ms ≈ 2.5 s. Four
uvicorn workers are four processes with four GILs: throughput nearly doubles
on this 2-vCPU machine (the load generator itself uses part of the CPU) and
p50 drops 2.4×. p99 stays high because of a few expensive queries (wide `OR`
queries whose snippets read long files) — the Lab 8 profile is where that gets fixed.

### Docker and deployment

```bash
docker build -t findex .                     # downloads the corpus, builds the index inside the image
docker run --rm -p 8000:8000 findex          # http://localhost:8000
docker run --rm -p 8000:8000 -e INDEX_PATH=/data/crawl.bin -v "$PWD:/data" findex   # another index
```

The image: builder stage `uv sync --locked --no-dev` (dependency layer cached
until `uv.lock` changes), then the corpus and the index; runtime stage
`python:3.13-slim` + the venv + data, `USER findex` (uid 10001), `HEALTHCHECK`
on `/health`, `exec findex serve` so uvicorn is PID 1 and gets `SIGTERM` for a
graceful shutdown. CI builds the image and curls `/health` on every push.

Deployment (Render, free plan): *New → Blueprint → this repository*. Render
reads `render.yaml`: Docker runtime, `healthCheckPath: /health` (Render only
routes traffic after a 200 and restarts the service when it stops answering),
`PORT` set by the platform, logs in the Render dashboard. The service holds
the positional index in **~455 MiB RSS** (measured: VmHWM of `findex serve`),
which fits the free plan's 512 MiB, but only just; `docker build --build-arg
INDEX_FLAGS=--no-positions` halves it (229 MiB, no phrase queries). Lab 8's
NumPy postings remove the problem.

---

## Lab 8 — Fast, then smart

**Goal:** measure where the time goes, move the hot path into NumPy, add
semantic and hybrid search, and make the project readable for a stranger.

### M1 — Profile first (before changing anything)

Tools: `cProfile` (`scripts/profile_lab08.py`: deterministic, which functions),
`py-spy` (sampling flame graphs, near-zero overhead, attaches to a running
process too) and Scalene (Python time vs native time per line). Flame graphs:
[`docs/profiles/index_flame_before.svg`](docs/profiles/index_flame_before.svg),
[`search_flame_before.svg`](docs/profiles/search_flame_before.svg),
[`search_flame_after.svg`](docs/profiles/search_flame_after.svg).

What `py-spy` showed for a search workload (load the index, then 4 queries × 40,
with snippets, cache off) — share of samples:

| # | Hotspot | Share | Python or native? | Hypothesis (written before changing anything) |
|---|---|---|---|---|
| 1 | `make_snippet` (of which `normalize` 27.5 %) | **64 %** | Scalene: mostly *native* time, spread over hundreds of thousands of tiny C calls (`unicodedata.normalize`, `casefold`, `translate`) made **once per word** from a Python loop | Normalize the whole document once (one C loop per operation) and let one regex find only the query terms, instead of normalizing every word |
| 2 | `store._load_binary` | **22 %** | Python: building 1.09 M `Posting` objects and 1.09 M position tuples | Keep postings as flat `int32` arrays and load them with `np.frombuffer` (zero copy) — no objects at all |
| 3 | `Searcher._rank` — one `scorer(term, posting, index)` call per posting, `idf` recomputed for every posting | 1.5 % (but grows with the number of matches: 3.7 ms for `the`) | Python: function-call and float-boxing overhead per posting | One array expression per term (BM25 as ufuncs) and `np.partition` for top-k |

For indexing (`findex index`, serial): `tokenize` + `normalize` 25 %, the
`merge` 18 % (the Lab 5 Amdahl term), `build_partial` bookkeeping 16 %.

`pytest-benchmark` (`tests/test_bench.py`) times `search` (with and without
snippets) and `build_index` on the fixture corpus; CI runs them with
`--benchmark-only` and fails if a budget is exceeded.

### M2 — NumPy postings and a vectorized scorer

* **Storage** (`index.py`): all postings in three flat arrays — `doc_ids`, `tfs`
  (`int32`), `positions` (`int32`) — plus `term_starts` (CSR layout);
  `ix.arrays(term)` returns zero-copy views. The Lab 3 interface is unchanged:
  `ix[term]` still gives `list[Posting]`, built on demand.
* **File format v2** (`store.py`): the same arrays written as raw little-endian
  sections; loading is `np.frombuffer` on the file's bytes. v1 files still load.
* **Scoring** (`ranking.rank_numpy`): per query term,
  `scores[doc_ids] += idf * tf*(k1+1) / (tf + k1*(1-b+b*doc_len[doc_ids]/avg))`
  — fancy indexing into the `doc_len` array, ufuncs, a scatter-add — then
  `np.partition` for the k-th best score and a `lexsort` of the few candidates.
  Boolean evaluation uses `np.intersect1d` / `union1d` / `setdiff1d`
  (`Node.evaluate_array`).
* **Same ranking as Lab 3, tested:** the array expressions do the same IEEE
  operations in the same order, `log(tf)` uses `math.log` on the distinct tf
  values, ties are broken by `doc_id` — so scores are bit-identical
  (`tests/test_numpy.py`: 12 queries × 2 scorers × 3 k on the fixture corpus, a
  Hypothesis property on random corpora; and 28 query/scorer pairs on the full corpus).
* **Snippets** (`snippets.find_hits`): normalize the text once; where that
  keeps the length (everywhere except lines with `ß`-like characters, which fall
  back line by line) a regex alternation of the query terms finds candidates in C,
  and each is accepted only if the tokenizer would produce exactly that token —
  a Hypothesis property checks it against the old word-by-word version.

`uv run python scripts/bench_lab08.py index.bin` (median of 50 runs):

| Query | Docs matched | Lab 3 scorer (ms) | NumPy scorer (ms) | Speedup |
|---|---|---|---|---|
| common term: `the` | 2,649 | 2.32 | 0.06 | **38.0×** |
| rare term: `memoryview` | 58 | 0.06 | 0.02 | 2.7× |
| 3-term query: `python async await` | 70 | 0.40 | 0.08 | 5.2× |
| 3-term OR query: `python OR async OR await` | 1,634 | 1.76 | 0.29 | 6.1× |
| phrase + NOT: `python (async OR await) NOT java "event loop"` | 36 | 0.84 | 0.87 | 1.0× |

**Where the speedup is small, and why.** NumPy wins by replacing *n* Python
iterations with one C loop; it pays a fixed cost per call instead (~1–5 µs
per ufunc, array allocation, the `np.unique` for the log table). With 2,649
postings the per-posting Python cost dominates → 38×. With 58 postings both
versions are in the tens of microseconds and the fixed costs dominate → 2.7×.
The phrase query is no faster at all: its time is the phrase check — a Python
loop over the 36 candidate documents, comparing position arrays document by
document; vectorizing that loop is the next step.

**End to end** (the profile's real targets):

| | Before (Lab 7) | After (Lab 8) |
|---|---|---|
| `search()` with snippets, cache off: `the` / `memoryview` / `python async await` / phrase query | 53.4 / 49.0 / 18.2 / 23.8 ms | **10.9 / 18.7 / 5.6 / 8.0 ms** |
| index load (`index.bin`) | 1.92 s | **0.07 s** |
| `findex serve` memory (VmHWM) | 455 MiB | **143 MiB** |
| merge step of `findex index` (serial) | 1.92 s | **0.86 s** |
| load test, 50 clients, 1 worker `def`: req/s · p50 · p99 | 19.4 · 2455 · 3681 ms | **51.8 · 955 · 1417 ms** |
| load test, 50 clients, 4 workers: req/s · p50 · p99 | 37.0 · 1007 · 4457 ms | **93.4 · 383 · 2099 ms** |
| one client: p50 · p95 · p99 | – | **13.7 · 47.0 · 71.6 ms** |

### M3 — Semantic and hybrid search

* `findex embed index.bin` (`semantic.py`): every document is cut into
  overlapping chunks of 200 words (40 overlap; the title is prepended to each),
  29 K chunks in all, embedded with **all-MiniLM-L6-v2** (384 dims) through
  `fastembed` (ONNX Runtime — no PyTorch, small enough for the free deployment),
  L2-normalized, and saved as `index.bin.emb.npy` (`float32[29k, 384]`, 44 MB)
  plus `index.bin.chunks.npy` (chunk → doc_id). The matrix is memory-mapped on load.
* `--mode semantic`: embed the query, `E @ q` = the cosine similarity of every
  chunk in one matrix-vector product, `np.argpartition` for the best chunks,
  then the **best chunk per document**. A result that does not contain the
  query's words shows its best chunk as the snippet.
* `--mode hybrid`: BM25 over *any* of the query's words (a search box, not a
  Boolean AND) and the semantic ranking, fused by **Reciprocal Rank Fusion**,
  `Σ 1 / (60 + rank)`. No score normalization needed: BM25 scores (0–30) and
  cosines (−1–1) never get added.
* The mode is in the CLI (`--mode`), the API (`/search?mode=`) and the page
  (a Keyword / Semantic / Hybrid selector, shown when embeddings are loaded).

**precision@5, 15 queries** — the 10 from Lab 3 plus 5 paraphrases that avoid
the words of the documents they are about (`eval/queries.json`,
`uv run python scripts/eval_lab08.py index.bin`):

| Query | keyword (BM25, AND) | semantic | hybrid |
|---|---|---|---|
| `asyncio event loop` | 0.6 | 0.8 | 0.8 |
| `dataframe groupby` | 0.4 | 0.2 | 0.4 |
| `pytest fixture scope` | 0.4 | 0.4 | 0.4 |
| `django queryset filter` | 0.2 | 0.4 | 0.4 |
| `numpy broadcasting` | 0.6 | 0.6 | 0.4 |
| `fastapi dependencies yield` | 0.4 | 0.8 | 0.6 |
| `unicode normalization NFC` | 0.4 | 0.4 | 0.6 |
| `global interpreter lock threads` | 0.8 | 0.4 | 0.8 |
| `cross validation` | 0.2 | 0.4 | 0.2 |
| `flask blueprint` | 0.4 | 0.6 | 0.6 |
| *run many network downloads at once without starting threads* | 0.0 | 0.0 | 0.0 |
| *split a table into categories and compute a total per category* | 0.0 | **0.6** | **0.6** |
| *share setup code between many tests* | 0.0 | 0.0 | 0.0 |
| *combine arrays of different shapes in arithmetic without copying data* | 0.0 | **0.4** | **0.4** |
| *estimate how well a model works on unseen data by holding out parts in turn* | 0.0 | 0.0 | 0.0 |
| **mean, 10 original** | **0.44** | **0.50** | **0.52** |
| **mean, 5 paraphrases** | **0.00** | **0.20** | **0.20** |
| **mean, all 15** | **0.29** | **0.40** | **0.41** |

*Computed by the `semantic-eval` job of `.github/workflows/publish.yml` (GitHub
Actions runner; embedding 28,972 chunks took 1,176 s on its CPU).*

**What the table shows.** On the paraphrases keyword search is helpless (0.00):
a Boolean AND of words the documents never use matches nothing or matches the
wrong pages. Semantic search rescues two of the five completely different
phrasings — *split a table into categories…* lands on pandas' group-by pages,
*combine arrays of different shapes…* on broadcasting — which is exactly what
embeddings are for. It misses three: *downloads at once without threads*
retrieves the `threading`/`socket` pages (the query's own vocabulary pulls the
vector there), and the two test/ML questions retrieve plausible neighbours
(`unittest`, `impute`) instead of the labeled pages. On the original keyword
queries semantic wins where words are ambiguous across projects (`fastapi
dependencies yield` 0.4 → 0.8) and loses where an exact identifier matters
(`global interpreter lock threads` 0.8 → 0.4, `dataframe groupby` 0.4 → 0.2:
it prefers changelogs that talk *about* group-by). **Hybrid** inherits the
strengths of both — at least as good as the better of the two on 12 of 15 queries, and
the best mean (0.41) — because RRF only needs a document to be ranked well by
*one* list. Fifteen self-labeled queries are a small sample; the direction is
clear, the decimals are not.

### M4 — Finish

This README's first screen (what it is, live URL, GIF, three numbers), the
architecture diagram, the consolidated measurements and the limitations above;
`v1.0.0` deployed; tags `lab-08` and `v1.0.0`.
