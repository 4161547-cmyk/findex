"""The `findex` command line, through typer's CliRunner (no subprocess)."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from findex import __version__
from findex.cli import app

runner = CliRunner()


@pytest.fixture
def built(tmp_path: Path, corpus_dir: Path) -> Path:
    out = tmp_path / "ix.bin"
    result = runner.invoke(app, ["index", str(corpus_dir), "--out", str(out)])
    assert result.exit_code == 0, result.output
    return out


def test_help_lists_subcommands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("index", "search", "stats"):
        assert cmd in result.output


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0 and __version__ in result.output


def test_index_then_search_table(built: Path) -> None:
    result = runner.invoke(app, ["search", str(built), '"event loop" OR gil', "--k", "3"])
    assert result.exit_code == 0, result.output
    assert "asyncio basics" in result.output and "Threads and the GIL" in result.output


def test_search_json_lines(built: Path) -> None:
    result = runner.invoke(app, ["search", str(built), "café", "--json", "--scorer", "tfidf"])
    assert result.exit_code == 0
    records = [json.loads(line) for line in result.stdout.splitlines()]
    assert records[0]["path"] == "notes/cafe.txt" and records[0]["rank"] == 1
    assert "**" not in records[0]["snippet"]


def test_stats(built: Path) -> None:
    result = runner.invoke(app, ["stats", str(built), "--top", "3"])
    assert result.exit_code == 0
    assert "documents" in result.output and "the" in result.output


def test_missing_index_is_one_line_and_nonzero(tmp_path: Path) -> None:
    result = runner.invoke(app, ["search", str(tmp_path / "nope.bin"), "x"])
    assert result.exit_code == 1
    assert "index file not found" in result.stderr
    assert "Traceback" not in result.output


def test_corrupt_index_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"\x80\x05garbage")
    result = runner.invoke(app, ["stats", str(bad)])
    assert result.exit_code == 1 and "cannot read index" in result.stderr


@pytest.mark.parametrize("query", ["a OR", "(a", '"open'])
def test_bad_query_is_one_line_and_nonzero(built: Path, query: str) -> None:
    result = runner.invoke(app, ["search", str(built), query])
    assert result.exit_code == 1
    assert "bad query" in result.stderr


def test_missing_corpus(tmp_path: Path) -> None:
    result = runner.invoke(app, ["index", str(tmp_path / "missing")])
    assert result.exit_code == 1 and "corpus not found" in result.stderr


def test_verbose_logs_go_to_stderr(built: Path) -> None:
    result = runner.invoke(app, ["-vv", "search", str(built), "event", "--json"])
    assert result.exit_code == 0
    assert "took" in result.stderr  # @timed at DEBUG
    for line in result.stdout.splitlines():  # stdout stays pure JSON
        json.loads(line)
