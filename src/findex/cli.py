"""The ``findex`` command line: ``findex index | search | stats``.

Logging is configured here and only here (library modules just call
``logging.getLogger(__name__)``). Diagnostics go to stderr; results go to
stdout, so ``findex search ix.bin "q" --json | jq`` works.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import struct
import time
from collections import Counter
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from findex import __version__, store
from findex.corpus import Document, iter_documents, iter_paths
from findex.index import Index, build_index
from findex.parallel import build_index_parallel
from findex.query import PositionsRequiredError, QuerySyntaxError
from findex.ranking import SCORERS, Searcher

log = logging.getLogger("findex.cli")

app = typer.Typer(
    name="findex",
    help="A full-text search engine over a corpus of text files.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
out = Console()  # stdout: data
err = Console(stderr=True)  # stderr: diagnostics

_OPEN, _CLOSE = "\x00", "\x01"  # snippet highlight sentinels, replaced after escaping


class ScorerChoice(StrEnum):
    bm25 = "bm25"
    tfidf = "tfidf"


class EngineChoice(StrEnum):
    numpy = "numpy"
    merge = "merge"
    set = "set"


class FormatChoice(StrEnum):
    binary = "binary"
    pickle = "pickle"
    json = "json"


def fail(message: str, code: int = 1) -> typer.Exit:
    """Print one clear line to stderr and return the exception to raise."""
    err.print(f"[bold red]error:[/] {escape(message)}")
    return typer.Exit(code)


def _version(value: bool) -> None:
    if value:
        out.print(f"findex {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    verbose: Annotated[int, typer.Option("--verbose", "-v", count=True, help="-v: INFO, -vv: DEBUG")] = 0,
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version and exit.")
    ] = False,
) -> None:
    """findex - index a corpus, then search it."""
    level = logging.WARNING if verbose == 0 else logging.INFO if verbose == 1 else logging.DEBUG
    logging.basicConfig(
        level=level,
        format="%(name)s: %(message)s",
        handlers=[RichHandler(console=err, show_time=False, show_path=False)],
        force=True,
    )


def _load(path: Path) -> Index:
    if not path.is_file():
        raise fail(f"index file not found: {path}")
    try:
        return store.load(path)
    except (OSError, ValueError, TypeError, EOFError, KeyError, struct.error, pickle.UnpicklingError) as e:
        raise fail(f"cannot read index {path}: {e}") from None


class ModeChoice(StrEnum):
    keyword = "keyword"
    semantic = "semantic"
    hybrid = "hybrid"


class ExecutorChoice(StrEnum):
    serial = "serial"
    threads = "threads"
    processes = "processes"


@app.command("index")
def index_cmd(
    corpus: Annotated[Path, typer.Argument(help="Corpus directory (or .jsonl file).")],
    out_path: Annotated[Path, typer.Option("--out", "-o", help="Where to write the index.")] = Path("index.bin"),
    positions: Annotated[bool, typer.Option(help="Store token positions (needed for phrases).")] = True,
    limit: Annotated[int | None, typer.Option(min=1, help="Only the first N documents.")] = None,
    fmt: Annotated[FormatChoice, typer.Option("--format", help="File format.")] = FormatChoice.binary,
    workers: Annotated[int, typer.Option("--workers", "-w", min=1, help="Parallel workers.")] = os.cpu_count() or 1,
    executor: Annotated[
        ExecutorChoice, typer.Option(help="How to run the workers (processes win for CPU-bound indexing).")
    ] = ExecutorChoice.processes,
) -> None:
    """Build the index of CORPUS and save it."""
    if not corpus.exists():
        raise fail(f"corpus not found: {corpus}")
    total = None if corpus.is_file() else sum(1 for _ in iter_paths(corpus))
    if limit is not None and total is not None:
        total = min(total, limit)

    t0 = time.perf_counter()
    with Progress(
        TextColumn("[bold]indexing"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=err,
        transient=True,
    ) as progress:
        task = progress.add_task("index", total=total)
        if corpus.is_dir():
            index, stats = build_index_parallel(
                corpus,
                workers=workers,
                executor=executor.value,
                positions=positions,
                limit=limit,
                on_chunk_done=lambda n: progress.advance(task, n),
            )
            log.info(
                "%s x %d: map %.2f s, merge %.2f s", executor.value, workers, stats.map_seconds, stats.merge_seconds
            )
        else:  # a .jsonl file is one stream: index it serially

            def docs_with_limit() -> Iterator[Document]:
                for n, doc in enumerate(iter_documents(corpus)):
                    if limit is not None and n >= limit:
                        return
                    progress.advance(task)
                    yield doc

            index = build_index(docs_with_limit(), positions=positions, root=str(corpus.resolve()))
    store.save(index, out_path, fmt.value)
    elapsed = time.perf_counter() - t0
    log.info("wrote %s (%s)", out_path, fmt.value)
    err.print(
        f"[green]indexed[/] {index.num_docs:,} documents, {len(index):,} terms "
        f"in {elapsed:.1f} s -> {out_path} ({out_path.stat().st_size / 2**20:.1f} MiB)"
    )


@app.command("crawl")
def crawl_cmd(
    seeds: Annotated[list[str], typer.Argument(help="Start URL(s).")],
    max_pages: Annotated[int, typer.Option(min=1, help="Stop after this many HTML pages.")] = 500,
    concurrency: Annotated[int, typer.Option(min=1, help="Requests in flight, all hosts together.")] = 10,
    per_host: Annotated[int, typer.Option(min=1, help="Requests in flight to one host.")] = 2,
    delay: Annotated[float, typer.Option(min=0, help="Minimum seconds between requests to one host.")] = 0.5,
    out: Annotated[Path, typer.Option("--out", "-o", help="JSON-lines output.")] = Path("data/crawl.jsonl"),
    log_file: Annotated[Path, typer.Option("--log", help="Per-URL status log.")] = Path("crawl.log"),
    allow_domain: Annotated[
        list[str] | None, typer.Option(help="Hosts to stay on (default: the seeds' hosts).")
    ] = None,
    timeout: Annotated[float, typer.Option(min=0.1, help="Seconds per request attempt.")] = 10.0,
    debug_loop: Annotated[bool, typer.Option(help="asyncio debug mode: report anything blocking >100 ms.")] = False,
) -> None:
    """Crawl politely from SEEDS and stream pages to a JSON-lines file for `findex index`."""
    import asyncio

    from rich.live import Live

    from findex.crawler import USER_AGENT, CrawlStats, FetchResult, crawl

    out.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    url_log = logging.getLogger("findex.crawl.log")
    for name in ("findex.crawl.log", "findex.crawler", "asyncio"):
        logging.getLogger(name).addHandler(file_handler)
    url_log.setLevel(logging.INFO)
    logging.getLogger("findex.crawler").setLevel(logging.INFO)
    url_log.propagate = False  # per-URL lines and retries go to the file only; the screen shows the live table
    logging.getLogger("findex.crawler").propagate = False

    def log_fetch(r: FetchResult) -> None:
        url_log.info(
            "status=%s bytes=%d ms=%.0f attempts=%d url=%s%s",
            r.status if r.status is not None else "-",
            r.bytes,
            r.elapsed * 1000,
            r.attempts,
            r.url,
            f" error={r.error!r}" if r.error else "",
        )

    stats = CrawlStats()

    def render() -> Table:
        t = Table(title=f"crawling {', '.join(seeds)}", show_header=False, min_width=48)
        t.add_row("pages", f"[bold]{stats.pages}[/] / {max_pages}")
        t.add_row("pages / s", f"{stats.pages_per_second:.1f}")
        t.add_row("in flight", str(stats.in_flight))
        t.add_row("queue", str(stats.queued))
        t.add_row("errors", f"[red]{stats.errors}[/]" if stats.errors else "0")
        t.add_row("robots.txt skips", str(stats.skipped_robots))
        t.add_row("elapsed", f"{stats.elapsed:.1f} s")
        return t

    async def run() -> None:
        if debug_loop:
            asyncio.get_running_loop().slow_callback_duration = 0.1
        stats.started = time.perf_counter()
        with out.open("w", encoding="utf-8") as f, Live(get_renderable=render, console=err, refresh_per_second=4):
            async for page in crawl(
                seeds,
                max_pages=max_pages,
                concurrency=concurrency,
                per_host=per_host,
                min_delay=delay,
                allowed_domains=allow_domain,
                user_agent=USER_AGENT,
                timeout=timeout,
                stats=stats,
                on_fetch=log_fetch,
            ):
                f.write(json.dumps(page.to_json(), ensure_ascii=False) + "\n")  # streamed, never all in RAM

    try:
        asyncio.run(run(), debug=debug_loop)
    except KeyboardInterrupt:
        err.print("[yellow]interrupted[/] - pages so far are in the output file")
    finally:
        file_handler.close()
    err.print(
        f"[green]crawled[/] {stats.pages} pages ({stats.requests} requests, {stats.errors} errors) "
        f"in {stats.elapsed:.1f} s -> {out}; log: {log_file}"
    )


@app.command("embed")
def embed_cmd(
    index_path: Annotated[Path, typer.Argument(metavar="INDEX", help="Index file built by `findex index`.")],
    model: Annotated[str, typer.Option(help="fastembed model name.")] = "sentence-transformers/all-MiniLM-L6-v2",
    cache_dir: Annotated[Path | None, typer.Option(help="Where to keep the downloaded model.")] = None,
) -> None:
    """Chunk every document of INDEX, embed the chunks, save INDEX.emb.npy / .chunks.npy."""
    from findex.semantic import FastEmbedder, build_embeddings, iter_chunks

    index = _load(index_path)
    if index.root is None:
        raise fail("this index does not know where its corpus is (root), so the text cannot be embedded")
    err.print(f"loading model {model} (downloaded once, ~90 MB) ...")
    embedder = FastEmbedder(model, cache_dir=str(cache_dir) if cache_dir else None)
    n_chunks = sum(1 for _ in iter_chunks(index))
    t0 = time.perf_counter()
    with Progress(
        TextColumn("[bold]embedding"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(), console=err
    ) as progress:
        task = progress.add_task("embed", total=n_chunks)
        n, dims = build_embeddings(index, index_path, embedder, on_progress=lambda k: progress.advance(task, k))
    err.print(f"[green]embedded[/] {n:,} chunks x {dims} dims in {time.perf_counter() - t0:.0f} s")


@app.command("serve")
def serve_cmd(
    index_path: Annotated[
        Path | None, typer.Option("--index", "-i", help="Index file (default: $INDEX_PATH, else index.bin).")
    ] = None,
    host: Annotated[str | None, typer.Option(help="Bind address (default: $HOST, else 127.0.0.1).")] = None,
    port: Annotated[int | None, typer.Option(help="Port (default: $PORT, else 8000).")] = None,
    workers: Annotated[int, typer.Option(min=1, help="uvicorn worker processes.")] = 1,
) -> None:
    """Serve the search API and web page with uvicorn."""
    import uvicorn

    from findex.web.logs import log_config
    from findex.web.settings import Settings

    if index_path is not None:
        os.environ["INDEX_PATH"] = str(index_path)  # worker processes read their settings from the environment
    settings = Settings()
    if not settings.index_path.is_file():
        raise fail(f"index file not found: {settings.index_path} (build one with `findex index`)")
    uvicorn.run(
        "findex.web.app:create_app",
        factory=True,
        host=host or settings.host,
        port=port or settings.port,
        workers=workers,
        log_config=log_config(settings.log_level),
        proxy_headers=True,
        forwarded_allow_ips="*",
        timeout_graceful_shutdown=10,
    )


@app.command("search")
def search_cmd(
    index_path: Annotated[Path, typer.Argument(metavar="INDEX", help="Index file built by `findex index`.")],
    query: Annotated[str, typer.Argument(help="Query, e.g. 'python (async OR await) NOT java \"event loop\"'.")],
    k: Annotated[int, typer.Option("--k", "-k", min=1, help="Number of results.")] = 10,
    scorer: Annotated[ScorerChoice, typer.Option(help="Ranking function.")] = ScorerChoice.bm25,
    engine: Annotated[
        EngineChoice, typer.Option(help="numpy (vectorized) or the Lab 2-3 Python merge/set engines.")
    ] = EngineChoice.numpy,
    as_json: Annotated[bool, typer.Option("--json", help="JSON lines on stdout instead of a table.")] = False,
    mode: Annotated[
        ModeChoice, typer.Option(help="keyword (BM25), semantic (embeddings) or hybrid (both, RRF).")
    ] = ModeChoice.keyword,
) -> None:
    """Search INDEX and print ranked results."""
    index = _load(index_path)
    semantic, embedder = None, None
    if mode is not ModeChoice.keyword:
        from findex.semantic import FastEmbedder, SemanticIndex

        semantic = SemanticIndex.load(index_path)
        if semantic is None:
            raise fail(f"no embeddings next to {index_path}: run `findex embed {index_path}` first")
        embedder = FastEmbedder(semantic.model)
    searcher = Searcher(index, semantic=semantic, embedder=embedder)
    t0 = time.perf_counter()
    try:
        mark = ("", "") if as_json else (_OPEN, _CLOSE)
        results = searcher.search(query, SCORERS[scorer.value], k, engine=engine.value, mark=mark, mode=mode.value)
    except (QuerySyntaxError, PositionsRequiredError) as e:
        raise fail(f"bad query {query!r}: {e}") from None
    elapsed = time.perf_counter() - t0
    log.info("%d results in %.1f ms", len(results), elapsed * 1000)

    if as_json:
        for rank, r in enumerate(results, start=1):
            record = {"rank": rank, "score": round(r.score, 4), "doc_id": r.doc_id, "title": r.title}
            record |= {"path": r.path, "snippet": r.snippet}
            print(json.dumps(record, ensure_ascii=False))  # plain print: exact JSON, no rich markup
        return

    if not results:
        err.print(f"no documents match {query!r}")
        return
    ranking = scorer.value if mode is ModeChoice.keyword else mode.value
    table = Table(title=f"{query}  ·  {ranking}  ·  {elapsed * 1000:.1f} ms", show_lines=True)
    table.add_column("#", justify="right", style="dim")
    table.add_column("score", justify="right")
    table.add_column("document", overflow="fold")
    for rank, r in enumerate(results, start=1):
        snippet = escape(r.snippet).replace(_OPEN, "[bold yellow]").replace(_CLOSE, "[/]")
        body = f"[bold]{escape(r.title)}[/]\n[dim]{escape(r.path)}[/]"
        if snippet:
            body += f"\n{snippet}"
        table.add_row(str(rank), f"{r.score:.3f}", body)
    out.print(table)


@app.command("stats")
def stats_cmd(
    index_path: Annotated[Path, typer.Argument(metavar="INDEX", help="Index file built by `findex index`.")],
    top: Annotated[int, typer.Option(min=0, help="How many top terms to show.")] = 20,
) -> None:
    """Corpus statistics from INDEX (documents, tokens, vocabulary, top terms)."""
    index = _load(index_path)
    collection_freq: Counter[str] = Counter({term: sum(p.tf for p in plist) for term, plist in index.items()})

    summary = Table(show_header=False, title="corpus")
    summary.add_row("documents", f"{index.num_docs:,}")
    summary.add_row("tokens", f"{sum(index.doc_lengths.values()):,}")
    summary.add_row("vocabulary", f"{len(index):,}")
    summary.add_row("avg doc length", f"{index.avg_doc_length:,.0f} tokens")
    summary.add_row("positions", str(index.has_positions))
    out.print(summary)
    if top:
        terms = Table(title=f"top {top} terms")
        terms.add_column("#", justify="right", style="dim")
        terms.add_column("term")
        terms.add_column("count", justify="right")
        terms.add_column("df", justify="right")
        for rank, (term, count) in enumerate(collection_freq.most_common(top), start=1):
            terms.add_row(str(rank), escape(term), f"{count:,}", f"{index.df(term):,}")
        out.print(terms)


if __name__ == "__main__":
    app()
