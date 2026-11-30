"""Shared fixtures: a tiny committed corpus and indexes built from it."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from findex import store
from findex.corpus import iter_documents
from findex.index import Index, build_index

CORPUS = Path(__file__).parent / "corpus"


@pytest.fixture(scope="session")
def corpus_dir() -> Path:
    return CORPUS


@pytest.fixture(scope="session")
def small_index() -> Index:
    """Built once per test run. Read-only: tests must not mutate it (it is shared)."""
    return build_index(iter_documents(CORPUS), positions=True, root=str(CORPUS))


@pytest.fixture(scope="session")
def small_index_no_positions() -> Index:
    return build_index(iter_documents(CORPUS), positions=False, root=str(CORPUS))


@pytest.fixture
def fresh_index() -> Index:
    """A private copy for tests that close or change the index."""
    return build_index(iter_documents(CORPUS), positions=True, root=str(CORPUS))


@pytest.fixture(scope="session")
def index_file(tmp_path_factory: pytest.TempPathFactory, small_index: Index) -> Iterator[Path]:
    path = tmp_path_factory.mktemp("index") / "small.bin"
    store.save(small_index, path, "binary")
    yield path
