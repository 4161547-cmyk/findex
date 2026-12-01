"""Lab 8: chunking, embeddings matrix, best-chunk-per-document search, RRF, modes."""

from pathlib import Path

import numpy as np
import pytest

from findex.index import Index
from findex.ranking import Searcher, SemanticUnavailableError
from findex.semantic import HashingEmbedder, SemanticIndex, build_embeddings, chunk_text, iter_chunks, rrf


def test_chunk_text_overlaps() -> None:
    words = " ".join(f"w{i}" for i in range(450))
    chunks = chunk_text(words, words=200, overlap=40)
    assert [c.split()[0] for c in chunks] == ["w0", "w160", "w320"]
    assert chunks[0].split()[-1] == "w199" and chunks[-1].split()[-1] == "w449"
    assert chunk_text("") == [] and chunk_text("one two") == ["one two"]


def test_rrf() -> None:
    fused = rrf([[1, 2, 3], [3, 1]], k=60)
    assert [d for d, _ in fused] == [1, 3, 2]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


@pytest.fixture
def semantic_searcher(small_index: Index, tmp_path: Path) -> Searcher:
    index_path = tmp_path / "ix.bin"
    n, dims = build_embeddings(small_index, index_path, HashingEmbedder(64))
    assert n == sum(1 for _ in iter_chunks(small_index)) and dims == 64
    sem = SemanticIndex.load(index_path)
    assert sem is not None
    assert np.allclose(np.linalg.norm(sem.embeddings, axis=1), 1.0, atol=1e-5)  # unit rows: dot = cosine
    return Searcher(small_index, semantic=sem, embedder=HashingEmbedder(64))


def test_semantic_best_chunk_per_document(semantic_searcher: Searcher) -> None:
    results = semantic_searcher.search("coroutines and the event loop", mode="semantic", k=6)
    assert results[0].path == "python/asyncio.md"
    assert len({r.doc_id for r in results}) == len(results)  # one entry per document
    assert all(-1.0 <= r.score <= 1.0 for r in results)


def test_hybrid_fuses_both(semantic_searcher: Searcher) -> None:
    hybrid = semantic_searcher.search("hash table", mode="hybrid", k=3)
    assert hybrid[0].path == "python/dict.rst"
    # free text that is not a valid Boolean query still works in hybrid mode
    assert semantic_searcher.search("a OR", mode="hybrid", k=3)


def test_semantic_snippet_falls_back_to_best_chunk(semantic_searcher: Searcher) -> None:
    hit = semantic_searcher.search("zzzz event", mode="semantic", k=1)[0]
    assert hit.snippet


def test_semantic_unavailable(small_index: Index) -> None:
    with pytest.raises(SemanticUnavailableError):
        Searcher(small_index).search("x", mode="semantic")
    assert not Searcher(small_index).semantic_available


def test_load_without_embeddings(tmp_path: Path) -> None:
    assert SemanticIndex.load(tmp_path / "nothing.bin") is None
