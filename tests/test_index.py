"""Lab 2 checks: index build, Boolean merges, persistence round trip."""

from pathlib import Path

from findex import store
from findex.corpus import iter_documents
from findex.index import build_index, title_of
from findex.models import DocMeta, Posting
from findex.search import ENGINES, boolean_search, merge_and, merge_not, merge_or

CORPUS = Path(__file__).parent / "corpus"


def small_index(positions: bool = False):
    return build_index(iter_documents(CORPUS), positions=positions)


def test_postings_sorted_and_tf():
    index = small_index()
    for plist in index.values():
        ids = [p.doc_id for p in plist]
        assert ids == sorted(ids)
        assert len(ids) == len(set(ids))
    # "event" appears in asyncio.md (2x) and dict.rst (1x)
    assert sorted(p.tf for p in index["event"]) == [1, 2]


def test_doc_lengths_and_meta():
    index = small_index()
    assert len(index.doc_lengths) == len(index.doc_meta) == 6
    titles = {m.title for m in index.doc_meta.values()}
    assert {"asyncio basics", "Generators", "Dictionaries", "Нотатки українською"} <= titles


def test_records_are_hashable():
    assert len({Posting(1, 2), Posting(1, 2), Posting(2, 1)}) == 2
    assert len({DocMeta("a", "b"), DocMeta("a", "b")}) == 1


def test_merges():
    a, b = [1, 3, 5, 7], [3, 4, 5, 8]
    assert merge_and(a, b) == [3, 5]
    assert merge_or(a, b) == [1, 3, 4, 5, 7, 8]
    assert merge_not(a, b) == [1, 7]
    assert merge_and([], b) == [] and merge_or([], b) == b and merge_not(a, []) == a


def test_engines_agree():
    index = small_index()
    for q in ["event loop", "event OR gil", "event NOT asyncio", "python OR generator NOT yield"]:
        assert boolean_search(index, q, "merge") == boolean_search(index, q, "set"), q
    assert set(ENGINES) == {"merge", "set"}


def test_unicode_queries():
    index = small_index()
    assert len(boolean_search(index, "café")) == 1
    assert boolean_search(index, "п’ять") == boolean_search(index, "п'ять") != []
    assert boolean_search(index, "strasse") == boolean_search(index, "Straße")


def test_round_trip_all_formats(tmp_path):
    index = small_index(positions=True)
    for fmt in store.FORMATS:
        path = tmp_path / f"index.{fmt}"
        store.save(index, path, fmt)
        loaded = store.load(path)
        assert loaded == index, fmt  # Mapping equality: same terms, same postings
        assert loaded.doc_lengths == index.doc_lengths
        assert loaded.doc_meta == index.doc_meta


def test_title_of():
    assert title_of(":mod:`!ast` --- Trees\n=========\n", "x") == "ast --- Trees"
    assert title_of("# Editor { #anchor }\n", "x") == "Editor"
    assert title_of("", "fallback") == "fallback"
