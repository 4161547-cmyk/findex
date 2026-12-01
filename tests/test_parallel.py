"""Lab 5: parallel indexing gives exactly the serial (Lab 4) index."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from findex import store
from findex.corpus import iter_documents, iter_paths
from findex.index import Index, build_index
from findex.parallel import EXECUTORS, ExecutorName, build_index_parallel, build_partial, make_chunks, merge


def lab4_index(root: Path) -> Index:
    return build_index(iter_documents(root), positions=True, root=str(root.resolve()))


def file_bytes(index: Index, tmp_path: Path, name: str) -> bytes:
    path = tmp_path / name
    store.save(index, path, "binary")
    return path.read_bytes()


def test_serial_merge_of_one_partial_equals_lab4(corpus_dir: Path, tmp_path: Path) -> None:
    root = str(corpus_dir.resolve())
    paths = [p.relative_to(corpus_dir).as_posix() for p in iter_paths(corpus_dir)]
    merged = merge([build_partial(root, paths, 0)], root=root)
    expected = lab4_index(corpus_dir)
    assert merged == expected
    assert merged.doc_meta == expected.doc_meta and merged.doc_lengths == expected.doc_lengths
    assert file_bytes(merged, tmp_path, "a") == file_bytes(expected, tmp_path, "b")  # byte-identical


@pytest.mark.slow
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("workers", [1, 3])
def test_every_executor_is_byte_identical(
    corpus_dir: Path, tmp_path: Path, executor: ExecutorName, workers: int
) -> None:
    index, stats = build_index_parallel(corpus_dir, workers=workers, executor=executor, chunks_per_worker=2)
    assert file_bytes(index, tmp_path, "p") == file_bytes(lab4_index(corpus_dir), tmp_path, "s")
    assert stats.documents == 6 and stats.merge_seconds >= 0


def test_without_positions(corpus_dir: Path) -> None:
    index, _ = build_index_parallel(corpus_dir, workers=2, executor="threads", positions=False)
    expected = build_index(iter_documents(corpus_dir), positions=False)
    assert index == expected


def test_chunks_cover_everything_with_contiguous_ids() -> None:
    paths = [f"f{i}" for i in range(10)]
    chunks = make_chunks(paths, 4)
    assert [start for start, _ in chunks] == [0, 3, 6, 8]
    assert [p for _, c in chunks for p in c] == paths
    assert make_chunks(paths[:2], 8) == [(0, ["f0"]), (1, ["f1"])]
    assert make_chunks([], 3) == []


def test_build_partial_fails_on_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_partial(str(tmp_path), ["missing.txt"], 0)


@pytest.mark.slow
def test_process_worker_failure_surfaces_with_remote_traceback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta", encoding="utf-8")
    from findex import parallel

    real = parallel.iter_paths

    def with_ghost(root: Path) -> Iterator[Path]:
        yield from real(root)
        yield root / "ghost.txt"  # listed, but does not exist -> FileNotFoundError in a worker

    monkeypatch.setattr(parallel, "iter_paths", with_ghost)
    with pytest.raises(FileNotFoundError) as info:
        build_index_parallel(tmp_path, workers=2, executor="processes", chunks_per_worker=1)
    assert "build_partial" in str(info.value.__cause__)  # the worker's own traceback
