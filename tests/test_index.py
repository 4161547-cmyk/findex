"""Index build, Boolean merges, persistence, corpus reader."""

import logging
from pathlib import Path

import pytest

from findex import store
from findex.corpus import Document, iter_documents
from findex.index import Index, build_index, title_of
from findex.models import DocMeta, Posting
from findex.search import ENGINES, boolean_search, merge_and, merge_not, merge_or


def test_postings_sorted_unique_and_tf(small_index: Index) -> None:
    for plist in small_index.values():
        ids = [p.doc_id for p in plist]
        assert ids == sorted(set(ids))
    # "event" appears in asyncio.md (2x) and dict.rst (1x)
    assert sorted(p.tf for p in small_index["event"]) == [1, 2]
    assert all(p.tf == len(p.positions) for plist in small_index.values() for p in plist)


def test_doc_lengths_and_titles(small_index: Index) -> None:
    assert len(small_index.doc_lengths) == len(small_index.doc_meta) == small_index.num_docs == 6
    titles = {m.title for m in small_index.doc_meta.values()}
    assert {"asyncio basics", "Generators", "Dictionaries", "Нотатки українською"} <= titles


def test_records_are_hashable() -> None:
    assert len({Posting(1, 2), Posting(1, 2), Posting(2, 1)}) == 2
    assert len({DocMeta("a", "b"), DocMeta("a", "b")}) == 1


def test_merges() -> None:
    a, b = [1, 3, 5, 7], [3, 4, 5, 8]
    assert merge_and(a, b) == [3, 5]
    assert merge_or(a, b) == [1, 3, 4, 5, 7, 8]
    assert merge_not(a, b) == [1, 7]
    assert merge_and([], b) == []
    assert merge_or([], b) == b
    assert merge_not(a, []) == a


@pytest.mark.parametrize("query", ["event loop", "event OR gil", "event NOT asyncio", "python OR generator NOT yield"])
def test_lab2_engines_agree(small_index: Index, query: str) -> None:
    assert boolean_search(small_index, query, "merge") == boolean_search(small_index, query, "set")
    assert set(ENGINES) == {"merge", "set"}


def test_unicode_queries(small_index: Index) -> None:
    assert len(boolean_search(small_index, "café")) == 1
    assert boolean_search(small_index, "п’ять") == boolean_search(small_index, "п'ять") != []
    assert boolean_search(small_index, "strasse") == boolean_search(small_index, "Straße")


@pytest.mark.parametrize("fmt", store.FORMATS)
@pytest.mark.parametrize("positions", [True, False])
def test_round_trip(tmp_path: Path, corpus_dir: Path, fmt: store.Format, positions: bool) -> None:
    index = build_index(iter_documents(corpus_dir), positions=positions, root=str(corpus_dir))
    path = tmp_path / f"index.{fmt}"
    store.save(index, path, fmt)
    loaded = store.load(path)
    assert loaded == index  # Mapping equality: same terms, same postings
    assert loaded.doc_lengths == index.doc_lengths
    assert loaded.doc_meta == index.doc_meta
    assert (loaded.has_positions, loaded.root) == (positions, str(corpus_dir))


def test_load_rejects_foreign_pickle(tmp_path: Path) -> None:
    import pickle

    path = tmp_path / "x.pkl"
    path.write_bytes(pickle.dumps({"not": "an index"}))
    with pytest.raises(TypeError):
        store.load(path)


def test_title_of() -> None:
    assert title_of(":mod:`!ast` --- Trees\n=========\n", "x") == "ast --- Trees"
    assert title_of("# Editor { #anchor }\n", "x") == "Editor"
    assert title_of("..  comment\n\nplain first line\n", "x") == "plain first line"
    assert title_of("", "fallback") == "fallback"


def test_iter_documents_is_lazy_and_stable(corpus_dir: Path) -> None:
    gen = iter_documents(corpus_dir)
    first = next(gen)
    assert isinstance(first, Document) and first.doc_id == 0
    assert [d.path for d in iter_documents(corpus_dir)] == sorted(d.path for d in iter_documents(corpus_dir))


def test_bad_encoding_is_logged_not_fatal(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    (tmp_path / "bad.txt").write_bytes(b"caf\xe9 latin-1 bytes")
    with caplog.at_level(logging.WARNING):
        docs = list(iter_documents(tmp_path))
    assert docs[0].text.startswith("caf�")
    assert "undecodable" in caplog.text


def test_jsonl_corpus(tmp_path: Path) -> None:
    f = tmp_path / "c.jsonl"
    f.write_text('{"text": "one"}\n\nnot json\n{"text": "two"}\n', encoding="utf-8")
    assert [d.text for d in iter_documents(f)] == ["one", "two"]
