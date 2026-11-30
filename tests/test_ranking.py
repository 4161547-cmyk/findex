"""Lab 3 checks: Index protocol, open_index, query parser, scorers, decorators, snippets."""

import functools
from pathlib import Path

import pytest

from findex import store
from findex.index import Index
from findex.models import Posting
from findex.query import And, Not, Or, Phrase, PositionsRequiredError, QuerySyntaxError, Term, parse
from findex.ranking import BM25, Scorer, Searcher, SearchResult, TfIdf
from findex.snippets import make_snippet
from findex.timing import timed


def test_index_behaves_like_a_mapping(small_index: Index) -> None:
    ix = small_index
    assert len(ix) == len(list(ix)) > 0
    assert "event" in ix and "zzz" not in ix
    assert ix["event"] == ix.get("event")
    with pytest.raises(KeyError):
        ix["zzz"]
    assert repr(ix).startswith("Index(terms=")
    assert ix.num_docs == 6 and ix.df("event") == 2 and ix.df("zzz") == 0
    assert ix.avg_doc_length == sum(ix.doc_lengths.values()) / 6


def test_open_index_releases_on_exception(index_file: Path) -> None:
    held: list[Index] = []
    with pytest.raises(RuntimeError), store.open_index(index_file) as ix:
        held.append(ix)
        assert len(ix) > 0
        raise RuntimeError("boom")
    assert len(held[0]) == 0  # close() ran in __exit__


def test_parser_builds_trees() -> None:
    assert parse("a OR b c") == Or(Term("a"), And(Term("b"), Term("c")))
    assert parse("a AND b") == parse("a b") == And(Term("a"), Term("b"))
    assert parse("NOT a") == Not(Term("a"))
    assert parse('"event loop"') == Phrase(("event", "loop"))
    assert parse("(a OR b) NOT c") == And(Or(Term("a"), Term("b")), Not(Term("c")))
    assert parse("Python") == Term("python")  # query words are normalized like documents
    assert parse("event-loop") == Phrase(("event", "loop"))


def test_operator_overloading_builds_the_same_tree() -> None:
    built = Term("python") & (Term("async") | Term("await")) & ~Term("java")
    assert built == parse("python (async OR await) NOT java")


@pytest.mark.parametrize("bad", ["", "a OR", "(a b", "a )", '"open quote', "AND"])
def test_parser_rejects_bad_queries(bad: str) -> None:
    with pytest.raises(QuerySyntaxError):
        parse(bad)


def test_phrase_needs_and_uses_positions(small_index: Index, small_index_no_positions: Index) -> None:
    ix = small_index
    assert parse('"event loop"').evaluate(ix) != []
    assert parse('"loop event"').evaluate(ix) == []
    with pytest.raises(PositionsRequiredError):
        parse('"event loop"').evaluate(small_index_no_positions)


def test_engines_give_same_results(small_index: Index) -> None:
    ix = small_index
    for q in ["event OR gil", "(event OR hash) NOT asyncio", "NOT python"]:
        assert parse(q).evaluate(ix, "merge") == parse(q).evaluate(ix, "set")


def test_rare_term_scores_higher(small_index: Index) -> None:
    ix = small_index
    p = Posting(0, 1)
    scorers: tuple[Scorer, ...] = (BM25(), TfIdf())
    for scorer in scorers:
        assert scorer("asyncio", p, ix) > scorer("the", p, ix)


def test_bm25_saturates_and_normalizes_length(small_index: Index) -> None:
    ix = small_index
    bm = BM25()
    gain_2 = bm("event", Posting(0, 2), ix) - bm("event", Posting(0, 1), ix)
    gain_20 = bm("event", Posting(0, 20), ix) - bm("event", Posting(0, 19), ix)
    assert gain_20 < gain_2 / 10
    short = min(ix.doc_lengths, key=ix.doc_length)
    long_ = max(ix.doc_lengths, key=ix.doc_length)
    assert bm("event", Posting(short, 1), ix) > bm("event", Posting(long_, 1), ix)
    assert BM25(b=0)("event", Posting(short, 1), ix) == BM25(b=0)("event", Posting(long_, 1), ix)


def test_search_ranks_and_caches(small_index: Index) -> None:
    s = Searcher(small_index)
    first = s.search("event loop", k=3)
    assert first and first[0].path == "python/asyncio.md"
    assert first == sorted(first, reverse=True)  # SearchResult(order=True): by score
    assert s.search("event   loop", k=3) == first
    assert s.cache_info().hits == 1


def test_search_result_ordering() -> None:
    a = SearchResult(1.0, 5, "a", "a")
    b = SearchResult(2.0, 1, "b", "b")
    assert sorted([b, a]) == [a, b]


def test_timed_keeps_metadata(caplog: pytest.LogCaptureFixture) -> None:
    @timed
    def f() -> int:
        """Docstring."""
        return 42

    with caplog.at_level("DEBUG", logger="findex.timing"):
        assert f() == 42
    assert f.__name__ == "f" and f.__doc__ == "Docstring."
    assert "took" in caplog.text


def test_lru_cache_needs_hashable_args() -> None:
    @functools.lru_cache
    def g(x: object) -> object:
        return x

    with pytest.raises(TypeError):
        g(["list"])  # pyright: ignore[reportArgumentType]  # the point of the test: lists are unhashable
    assert g(("tuple",)) == ("tuple",)


def test_snippet_highlights_terms() -> None:
    text = "Intro. " * 30 + "The asyncio event loop runs tasks. " + "Outro. " * 30
    snip = make_snippet(text, {"event", "loop"}, width=40)
    assert "**event** **loop**" in snip
    assert snip.startswith("…") and snip.endswith("…")
    assert make_snippet("Straße", {"strasse"}) == "**Straße**"
    assert make_snippet("no match here", {"zzz"}) == ""


def test_index_close(fresh_index: Index) -> None:
    fresh_index.close()
    assert len(fresh_index) == 0 and fresh_index.num_docs == 0


def test_pure_not_query_and_no_match(small_index: Index) -> None:
    s = Searcher(small_index)
    assert all(r.score == 0.0 for r in s.search("NOT python", k=50))
    assert s.search("zzzz") == []
