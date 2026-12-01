"""Semantic search (Lab 8): chunk embeddings, brute-force cosine search, RRF fusion.

* Documents are split into overlapping **chunks** of ~``CHUNK_WORDS`` words: a
  40-page document's single vector would be "mush"; a chunk's is about one thing.
* Every chunk is embedded (``all-MiniLM-L6-v2``, 384 dims, via fastembed/ONNX -
  no PyTorch), **L2-normalized**, and stored as one ``float32[n_chunks, 384]``
  matrix ``E`` (``<index>.emb.npy``) plus ``chunk -> doc_id`` (``<index>.chunks.npy``).
* A query vector ``q`` (normalized too) scores every chunk at once: ``E @ q`` is
  the cosine similarity of all chunks - one matrix-vector product, a few ms.
* A document's score is its **best chunk**'s score.
* Hybrid search fuses the BM25 ranking and the semantic ranking with
  **Reciprocal Rank Fusion**: ``score(d) = Σ 1 / (60 + rank_i(d))``.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from findex.documents import document_text
from findex.index import Index, IntArray

log = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_WORDS = 200
CHUNK_OVERLAP = 40
RRF_K = 60
type Mode = Literal["keyword", "semantic", "hybrid"]
MODES: tuple[Mode, ...] = ("keyword", "semantic", "hybrid")
type FloatMatrix = npt.NDArray[np.float32]

_WORDS = re.compile(r"\S+")


def chunk_text(text: str, words: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Overlapping windows of *words* whitespace-separated words (deterministic)."""
    tokens = _WORDS.findall(text)
    if not tokens:
        return []
    step = max(1, words - overlap)
    return [" ".join(tokens[i : i + words]) for i in range(0, max(1, len(tokens) - overlap), step)]


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> FloatMatrix: ...

    def embed_query(self, text: str) -> npt.NDArray[np.float32]: ...


def normalize_rows(m: npt.NDArray[np.floating]) -> FloatMatrix:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return (m / np.maximum(norms, 1e-12)).astype(np.float32)


class FastEmbedder:
    """``fastembed`` (ONNX Runtime) - runs on CPU, no PyTorch; the model (~90 MB) is
    downloaded from Hugging Face on first use and cached in *cache_dir*."""

    def __init__(self, name: str = DEFAULT_MODEL, cache_dir: str | None = None, threads: int | None = None) -> None:
        from fastembed import TextEmbedding

        self.name = name
        self._model = TextEmbedding(model_name=name, cache_dir=cache_dir, threads=threads)

    def embed(self, texts: Sequence[str]) -> FloatMatrix:
        vectors = list(self._model.embed(list(texts), batch_size=64))
        return normalize_rows(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, text: str) -> npt.NDArray[np.float32]:
        return normalize_rows(np.asarray(next(iter(self._model.query_embed(text))), dtype=np.float32))


class HashingEmbedder:
    """A deterministic bag-of-words stand-in (tests, no model download). Not semantic."""

    def __init__(self, dims: int = 64) -> None:
        self.name = f"hashing-{dims}"
        self.dims = dims

    def _vec(self, text: str) -> npt.NDArray[np.float32]:
        import zlib

        from findex.tokenize import tokenize

        v = np.zeros(self.dims, dtype=np.float32)
        for tok in tokenize(text):
            v[zlib.crc32(tok.encode()) % self.dims] += 1.0
        return v

    def embed(self, texts: Sequence[str]) -> FloatMatrix:
        return (
            normalize_rows(np.stack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dims), np.float32)
        )

    def embed_query(self, text: str) -> npt.NDArray[np.float32]:
        return normalize_rows(self._vec(text))


def paths_for(index_path: Path) -> tuple[Path, Path, Path]:
    return (
        index_path.with_name(index_path.name + ".emb.npy"),
        index_path.with_name(index_path.name + ".chunks.npy"),
        index_path.with_name(index_path.name + ".emb.json"),
    )


def iter_chunks(index: Index) -> Iterator[tuple[int, str]]:
    """(doc_id, chunk text) for every document, in doc_id order. The title is
    prepended to each chunk: it is the most informative sentence of a doc page."""
    for doc_id in index.all_doc_ids():
        text = document_text(index, doc_id) or ""
        title = index.meta(doc_id).title
        for chunk in chunk_text(text):
            yield doc_id, f"{title}. {chunk}"


def build_embeddings(
    index: Index,
    index_path: Path,
    embedder: Embedder,
    *,
    batch: int = 256,
    on_progress: Callable[[int], None] | None = None,
) -> tuple[int, int]:
    """Embed all chunks of *index*; save ``E`` and the chunk->doc map next to *index_path*."""
    vectors: list[FloatMatrix] = []
    owners: list[int] = []
    pending_ids: list[int] = []
    pending: list[str] = []

    def flush() -> None:
        if pending:
            vectors.append(embedder.embed(pending))
            owners.extend(pending_ids)
            if on_progress:
                on_progress(len(pending))
            pending.clear()
            pending_ids.clear()

    for doc_id, chunk in iter_chunks(index):
        pending_ids.append(doc_id)
        pending.append(chunk)
        if len(pending) >= batch:
            flush()
    flush()
    emb = np.concatenate(vectors) if vectors else np.zeros((0, 1), np.float32)
    emb_path, chunks_path, meta_path = paths_for(index_path)
    np.save(emb_path, emb.astype(np.float32))
    np.save(chunks_path, np.asarray(owners, dtype=np.int32))
    meta = {"model": embedder.name, "chunk_words": CHUNK_WORDS, "chunk_overlap": CHUNK_OVERLAP, "dims": emb.shape[1]}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return emb.shape[0], emb.shape[1]


@dataclass(slots=True)
class SemanticIndex:
    embeddings: FloatMatrix  # (n_chunks, d), rows L2-normalized
    chunk_doc: IntArray  # (n_chunks,) doc_id of each chunk
    chunk_no: IntArray  # (n_chunks,) position of the chunk inside its document
    model: str

    @classmethod
    def load(cls, index_path: Path, *, mmap: bool = True) -> SemanticIndex | None:
        emb_path, chunks_path, meta_path = paths_for(index_path)
        if not emb_path.exists():
            return None
        emb = np.load(emb_path, mmap_mode="r" if mmap else None)  # memory-mapped: pages load on demand
        chunk_doc = np.load(chunks_path).astype(np.int32)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        # chunk number within its document: 0, 1, 2, ... restarting at every new doc_id
        starts = np.flatnonzero(np.r_[True, chunk_doc[1:] != chunk_doc[:-1]])
        chunk_no = (np.arange(len(chunk_doc)) - np.repeat(starts, np.diff(np.r_[starts, len(chunk_doc)]))).astype(
            np.int32
        )
        return cls(emb, chunk_doc, chunk_no, meta["model"])

    def search(self, query_vec: npt.NDArray[np.float32], k: int) -> list[tuple[int, float, int]]:
        """Top-*k* documents as (doc_id, cosine of the best chunk, that chunk's number)."""
        if not len(self.chunk_doc):
            return []
        sims = self.embeddings @ query_vec  # cosine similarity of every chunk (rows and q are unit length)
        n = min(len(sims), max(k * 20, 200))  # enough top chunks to find k distinct documents
        top = np.argpartition(-sims, n - 1)[:n]
        top = top[np.argsort(-sims[top], kind="stable")]
        out: list[tuple[int, float, int]] = []
        seen: set[int] = set()
        for c in top.tolist():
            d = int(self.chunk_doc[c])
            if d not in seen:  # best chunk per document
                seen.add(d)
                out.append((d, float(sims[c]), int(self.chunk_no[c])))
                if len(out) == k:
                    break
        return out


def rrf(rankings: Iterable[Sequence[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: ``Σ 1 / (k + rank)`` over the lists a document appears in."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


def chunk_of(index: Index, doc_id: int, chunk_no: int) -> str:
    chunks = chunk_text(document_text(index, doc_id) or "")
    return chunks[chunk_no] if 0 <= chunk_no < len(chunks) else ""
