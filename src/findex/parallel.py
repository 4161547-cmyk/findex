"""Parallel index construction: map (``build_partial``) and reduce (``merge``).

* ``build_partial`` is a **module-level** function, so ``ProcessPoolExecutor``
  can pickle a reference to it. It receives *paths* (a few KB), never document
  texts, and returns a compact :class:`PartialIndex` made of ``array('I')``
  columns, which pickle as raw bytes.
* ``doc_id`` ranges are assigned to chunks up front (chunk *i* starts at the
  number of files before it), so ids are globally unique and every partial's
  postings are already sorted. ``merge`` only has to concatenate them in
  chunk order.
* ``merge([build_partial(root, all_paths, 0)])`` produces exactly the index of
  ``build_index(iter_documents(root))`` - tested.

The executors are spawn-safe: worker processes are started with the ``spawn``
method on every OS (the Windows/macOS default), so nothing relies on ``fork``
copying the parent's memory, and the only launch point is the CLI command.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import time
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

from findex.corpus import iter_paths, read_text
from findex.index import Index, title_of
from findex.models import DocMeta
from findex.tokenize import tokenize

log = logging.getLogger(__name__)

type ExecutorName = Literal["serial", "threads", "processes"]
EXECUTORS: tuple[ExecutorName, ...] = ("serial", "threads", "processes")


@dataclass(slots=True)
class PartialIndex:
    """The index of one chunk of documents, in a compact, picklable form."""

    start_id: int
    postings: dict[str, tuple[array[int], array[int], array[int]]]  # term -> doc_ids, tfs, flat positions
    doc_lengths: array[int]
    doc_meta: list[tuple[str, str]]  # (path, title) in doc_id order
    cpu_seconds: float = 0.0  # CPU time this chunk took in its worker thread/process


@dataclass(slots=True)
class BuildStats:
    workers: int
    executor: ExecutorName
    chunks: int
    documents: int = 0
    map_seconds: float = 0.0  # wall time until the last partial arrived
    merge_seconds: float = 0.0  # wall time of the sequential merge
    worker_cpu_seconds: float = 0.0  # CPU of the worker processes (processes executor only)


def build_partial(root: str, rel_paths: Sequence[str], start_id: int, positions: bool = True) -> PartialIndex:
    """Index the documents *rel_paths* (relative to *root*), numbering them from *start_id*."""
    cpu0 = time.thread_time()
    cols: defaultdict[str, tuple[array[int], array[int], array[int]]] = defaultdict(
        lambda: (array("I"), array("I"), array("I"))
    )
    lengths = array("I")
    meta: list[tuple[str, str]] = []
    base = Path(root)
    for offset, rel in enumerate(rel_paths):
        doc_id = start_id + offset
        text = read_text(base / rel)
        if positions:
            pos: defaultdict[str, list[int]] = defaultdict(list)
            n = 0
            for n, tok in enumerate(tokenize(text), start=1):
                pos[tok].append(n - 1)
            for term, plist in pos.items():
                ids, tfs, flat = cols[term]
                ids.append(doc_id)
                tfs.append(len(plist))
                flat.extend(plist)
        else:
            counts = Counter(tokenize(text))
            n = counts.total()
            for term, tf in counts.items():
                ids, tfs, _ = cols[term]
                ids.append(doc_id)
                tfs.append(tf)
        lengths.append(n)
        meta.append((rel, title_of(text, rel)))
    return PartialIndex(start_id, dict(cols), lengths, meta, time.thread_time() - cpu0)


def merge(partials: Iterable[PartialIndex], *, positions: bool = True, root: str | None = None) -> Index:
    """Reduce step: concatenate partial postings in doc_id order. Sequential by nature.

    Since Lab 8 this is a handful of ``np.concatenate`` calls over the partials'
    ``array('I')`` buffers (zero-copy views via the buffer protocol) instead of
    creating one ``Posting`` object per posting - the Amdahl term got much smaller.
    """
    parts = sorted(partials, key=lambda p: p.start_id)
    by_term: dict[str, list[tuple[array[int], array[int], array[int]]]] = {}
    for part in parts:
        for term, cols in part.postings.items():  # terms in order of first appearance, like build_index
            by_term.setdefault(term, []).append(cols)
    terms = list(by_term)
    counts = np.fromiter((sum(len(c[0]) for c in by_term[t]) for t in terms), np.int64, len(terms))
    starts = np.zeros(len(terms) + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])

    def flat(col: int) -> npt.NDArray[np.int32]:
        chunks = [np.frombuffer(c[col], dtype=np.uint32) for t in terms for c in by_term[t] if len(c[col])]
        if not chunks:
            return np.empty(0, dtype=np.int32)
        return np.concatenate(chunks).astype(np.int32)

    doc_lengths: dict[int, int] = {}
    doc_meta: dict[int, DocMeta] = {}
    for part in parts:
        for offset, (length, (path, title)) in enumerate(zip(part.doc_lengths, part.doc_meta, strict=True)):
            doc_lengths[part.start_id + offset] = length
            doc_meta[part.start_id + offset] = DocMeta(path, title)
    return Index(terms, starts, flat(0), flat(1), flat(2) if positions else None, doc_lengths, doc_meta, root=root)


def make_chunks(paths: Sequence[str], n_chunks: int) -> list[tuple[int, list[str]]]:
    """Split *paths* into at most *n_chunks* contiguous chunks: (start_id, paths)."""
    n_chunks = max(1, min(n_chunks, len(paths)))
    size, extra = divmod(len(paths), n_chunks)
    chunks: list[tuple[int, list[str]]] = []
    start = 0
    for i in range(n_chunks):
        end = start + size + (1 if i < extra else 0)
        chunks.append((start, list(paths[start:end])))
        start = end
    return [c for c in chunks if c[1]]


def _children_cpu() -> float:
    """CPU seconds used so far by live child processes (needs psutil; 0.0 without it)."""
    try:
        import psutil  # optional: only for measurements
    except ImportError:  # pragma: no cover
        return 0.0
    total = 0.0
    for child in psutil.Process().children(recursive=True):
        try:
            t = child.cpu_times()
            total += t.user + t.system
        except psutil.Error:  # pragma: no cover - child exited meanwhile
            pass
    return total


def build_index_parallel(
    root: Path,
    *,
    workers: int | None = None,
    executor: ExecutorName = "processes",
    positions: bool = True,
    limit: int | None = None,
    chunks_per_worker: int = 4,
    on_chunk_done: Callable[[int], None] | None = None,
) -> tuple[Index, BuildStats]:
    """Map-reduce indexing of the directory *root* with the chosen executor.

    Chunks are smaller than ``len(paths) / workers`` (``chunks_per_worker`` per
    worker) so that one chunk full of huge files does not leave the other
    workers idle at the end. A worker exception cancels the pending chunks and
    re-raises here, with the worker's traceback attached as ``__cause__``.
    """
    workers = workers or os.cpu_count() or 1
    paths = [p.relative_to(root).as_posix() for p in iter_paths(root)]
    if limit is not None:
        paths = paths[:limit]
    n_chunks = 1 if executor == "serial" and workers == 1 else workers * chunks_per_worker
    chunks = make_chunks(paths, n_chunks)
    stats = BuildStats(workers, executor, len(chunks), documents=len(paths))
    root_str = str(root.resolve())
    log.info("indexing %d documents in %d chunks, %s x %d", len(paths), len(chunks), executor, workers)

    t0 = time.perf_counter()
    partials: list[PartialIndex] = []
    if executor == "serial":
        for start, chunk in chunks:
            partials.append(build_partial(root_str, chunk, start, positions))
            if on_chunk_done:
                on_chunk_done(len(chunk))
    else:
        pool: Executor
        if executor == "threads":
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="findex")
        else:
            pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        with pool:
            futures: dict[Future[PartialIndex], int] = {
                pool.submit(build_partial, root_str, chunk, start, positions): len(chunk) for start, chunk in chunks
            }
            try:
                for fut in as_completed(futures):
                    partials.append(fut.result())  # re-raises a worker's exception here
                    if on_chunk_done:
                        on_chunk_done(futures[fut])
            except BaseException:
                for f in futures:
                    f.cancel()  # don't keep building after a failure (or Ctrl-C)
                raise
            if executor == "processes":
                stats.worker_cpu_seconds = _children_cpu()  # before shutdown: workers still alive
    stats.map_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    index = merge(partials, positions=positions, root=root_str)
    stats.merge_seconds = time.perf_counter() - t1
    return index, stats
