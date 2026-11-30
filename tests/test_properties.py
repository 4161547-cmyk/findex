"""Property-based tests (Hypothesis): invariants that must hold for *any* input."""

import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from findex import store
from findex.corpus import Document
from findex.index import build_index
from findex.query import And, Node, Not, Or, Term
from findex.search import merge_and, merge_not, merge_or, set_and
from findex.tokenize import tokenize

sorted_ids = st.lists(st.integers(min_value=0, max_value=200), max_size=60).map(lambda xs: sorted(set(xs)))
words = st.sampled_from(["alpha", "beta", "gamma", "delta", "Café", "п'ять", "the", "a", "x1"])
doc_texts = st.lists(st.lists(words, max_size=30).map(" ".join), min_size=1, max_size=12)


def docs_from(texts: list[str]) -> list[Document]:
    return [Document(i, f"doc{i}.txt", t) for i, t in enumerate(texts)]


# ---- oracle: the fast merge agrees with the obviously-correct set version -----
@given(sorted_ids, sorted_ids)
def test_merges_match_set_operations(a: list[int], b: list[int]) -> None:
    assert merge_and(a, b) == sorted(set(a) & set(b)) == set_and(a, b)
    assert merge_or(a, b) == sorted(set(a) | set(b))
    assert merge_not(a, b) == sorted(set(a) - set(b))


# ---- invariant: postings are always sorted, unique, and consistent -----------
@given(doc_texts, st.booleans())
def test_postings_always_sorted(texts: list[str], positions: bool) -> None:
    index = build_index(docs_from(texts), positions=positions)
    for term, plist in index.items():
        ids = [p.doc_id for p in plist]
        assert ids == sorted(set(ids)), term
        assert all(p.tf > 0 for p in plist)
    assert sum(p.tf for plist in index.values() for p in plist) == sum(index.doc_lengths.values())


# ---- round trip: load(save(index)) == index, in every format -------------------
@pytest.mark.slow
@settings(max_examples=40, deadline=None)
@given(doc_texts, st.booleans(), st.sampled_from(store.FORMATS))
def test_save_load_round_trip(texts: list[str], positions: bool, fmt: store.Format) -> None:
    index = build_index(docs_from(texts), positions=positions)
    with tempfile.TemporaryDirectory() as tmp:  # not tmp_path: Hypothesis reruns the body many times
        path = Path(tmp) / "ix"
        store.save(index, path, fmt)
        loaded = store.load(path)
    assert loaded == index
    assert loaded.doc_lengths == index.doc_lengths and loaded.doc_meta == index.doc_meta


# ---- tokenizer: no empty tokens, and tokenizing its own output changes nothing -
@given(st.text())
def test_no_empty_tokens(text: str) -> None:
    assert all(tok and tok.strip("_") for tok in tokenize(text))


@given(st.text())
def test_tokenize_is_idempotent(text: str) -> None:
    once = list(tokenize(text))
    assert list(tokenize(" ".join(once))) == once


# ---- query trees: evaluation obeys Boolean algebra ---------------------------
term_names = st.sampled_from(["alpha", "beta", "gamma", "delta", "zzz"])
queries: st.SearchStrategy[Node] = st.recursive(
    term_names.map(Term),
    lambda inner: st.one_of(
        st.tuples(inner, inner).map(lambda t: And(*t)),
        st.tuples(inner, inner).map(lambda t: Or(*t)),
        inner.map(Not),
    ),
    max_leaves=6,
)


@given(doc_texts, queries)
def test_query_evaluation_matches_set_semantics(texts: list[str], node: Node) -> None:
    index = build_index(docs_from(texts))
    universe = set(index.all_doc_ids())

    def expected(n: Node) -> set[int]:
        match n:
            case Term(term=t):
                return set(index.doc_ids(t))
            case And(left=lhs, right=rhs):
                return expected(lhs) & expected(rhs)
            case Or(left=lhs, right=rhs):
                return expected(lhs) | expected(rhs)
            case Not(child=c):
                return universe - expected(c)
            case _:
                raise AssertionError(n)

    assert node.evaluate(index, "merge") == sorted(expected(node)) == node.evaluate(index, "set")
