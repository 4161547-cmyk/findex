"""Lab 8: the NumPy engine ranks exactly like the Lab 3 Python scorer."""

from hypothesis import given, settings
from hypothesis import strategies as st

from findex.corpus import Document
from findex.index import Index, build_index
from findex.query import parse
from findex.ranking import SCORERS, ScorerName, Searcher
from findex.search import SearchEngine

QUERIES = [
    "event",
    "the",
    "event loop",
    '"event loop"',
    "event OR gil",
    "(event OR hash) NOT asyncio",
    "NOT python",
    "python OR generator NOT yield",
    "café",
    "п'ять",
    "zzz",
    "a OR the OR is",
]


def ranked(index: Index, q: str, scorer: ScorerName, engine: SearchEngine, k: int = 10) -> list[tuple[int, float]]:
    s = Searcher(index, cache_size=0)
    return [(r.doc_id, r.score) for r in s.search(q, SCORERS[scorer], k, engine=engine, snippets=False)]


def test_numpy_ranking_identical_to_lab3(small_index: Index) -> None:
    for q in QUERIES:
        for scorer in ("bm25", "tfidf"):
            for k in (1, 3, 10):
                assert ranked(small_index, q, scorer, "numpy", k) == ranked(small_index, q, scorer, "merge", k), (q, k)


def test_numpy_evaluation_matches_merge(small_index: Index) -> None:
    for q in QUERIES:
        node = parse(q)
        assert node.evaluate_array(small_index).tolist() == node.evaluate(small_index, "merge"), q


def test_arrays_are_views_with_consistent_positions(small_index: Index) -> None:
    tp = small_index.arrays("event")
    assert tp is not None and tp.doc_ids.dtype.name == "int32"
    assert tp.positions is not None and len(tp.positions) == int(tp.tfs.sum())
    assert tp.to_postings() == small_index["event"]
    assert small_index.arrays("zzz") is None


words = st.sampled_from(["alpha", "beta", "gamma", "delta", "the", "a"])
corpora = st.lists(st.lists(words, max_size=25).map(" ".join), min_size=1, max_size=10)
queries = st.sampled_from(["alpha", "alpha beta", "alpha OR gamma", "the NOT delta", '"alpha beta"', "NOT the"])


@settings(max_examples=60, deadline=None)
@given(corpora, queries, st.sampled_from(["bm25", "tfidf"]), st.integers(1, 12))
def test_property_same_ranking(texts: list[str], q: str, scorer: ScorerName, k: int) -> None:
    index = build_index([Document(i, f"d{i}", t) for i, t in enumerate(texts)], positions=True)
    assert ranked(index, q, scorer, "numpy", k) == ranked(index, q, scorer, "merge", k)


def _slow_hits(text: str, terms: frozenset[str]) -> list[tuple[int, int, str]]:
    """The Lab 3 reference: normalize every word separately."""
    import unicodedata

    from findex.tokenize import WORD_RE, normalize

    text = unicodedata.normalize("NFC", text)
    apos = str.maketrans({"’": "'", "ʼ": "'"})
    return [
        (m.start(), m.end(), normalize(m.group()))
        for m in WORD_RE.finditer(text.translate(apos))
        if normalize(m.group()) in terms
    ]


snippet_text = st.lists(
    st.sampled_from(
        [
            "Event",
            "loop",
            "event-loop",
            "don't",
            "don",
            "п’ять",
            "eventual",
            "_event",
            "Loop.",
            " ",
            "\n",
            "ÉVENT",
            "évent",
            "x",
        ]
    ),
    max_size=40,
).map("".join)


@given(
    snippet_text, st.sets(st.sampled_from(["event", "loop", "don", "don't", "п'ять", "évent", "strasse"]), min_size=1)
)
def test_fast_snippet_matching_equals_reference(text: str, terms: set[str]) -> None:
    import unicodedata

    from findex.snippets import find_hits

    nfc = unicodedata.normalize("NFC", text)
    assert find_hits(nfc, terms, None) == _slow_hits(text, frozenset(terms))


def test_find_hits_many_lines_with_sharp_s() -> None:
    from findex.snippets import find_hits

    text = "\n".join(["plain event line"] * 100 + ["Straße event"] + ["event"] * 100)
    hits = find_hits(text, {"event", "strasse"}, None)
    assert len(hits) == 202 and ("strasse" in {h[2] for h in hits})
    assert all(text[s:e].casefold().replace("ß", "ss") == t for s, e, t in hits)
    assert len(find_hits(text, {"event"}, 5)) == 5
