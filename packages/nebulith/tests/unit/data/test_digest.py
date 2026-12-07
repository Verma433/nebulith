import hashlib
from pathlib import Path

import pytest

from nebulith.data import digest as digests
from nebulith.data.digest import DatasetChangedError, dataset_digest, directory_fingerprint, verify


def _write(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_a_file_hashes_to_its_sha256(tmp_path: Path) -> None:
    file = _write(tmp_path / "train.jsonl", b'{"text": "a"}\n')

    result = dataset_digest(str(file))

    assert result is not None
    assert result.sha256 == hashlib.sha256(b'{"text": "a"}\n').hexdigest()
    assert (result.bytes, result.files) == (14, 1)


def test_a_directory_hashes_a_sorted_manifest_and_skips_hidden_files(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _write(root / "b.jsonl", b"b")
    _write(root / "nested" / "a.jsonl", b"a")
    manifest = (
        f"{hashlib.sha256(b'b').hexdigest()}  b.jsonl\n"
        f"{hashlib.sha256(b'a').hexdigest()}  nested/a.jsonl\n"
    )

    before = dataset_digest(str(root))
    _write(root / ".cache" / "state", b"ignored")
    after = dataset_digest(str(root))

    assert before is not None
    assert before.sha256 == hashlib.sha256(manifest.encode()).hexdigest()
    assert after == before


def test_a_glob_hashes_the_matching_files(tmp_path: Path) -> None:
    _write(tmp_path / "part-1.jsonl", b"1")
    _write(tmp_path / "part-2.jsonl", b"2")
    _write(tmp_path / "notes.txt", b"x")

    result = dataset_digest(str(tmp_path / "part-*.jsonl"))

    assert result is not None
    assert result.files == 2
    assert dataset_digest(str(tmp_path / "missing-*.jsonl")) is None


def test_verify_rejects_changed_or_missing_data(tmp_path: Path) -> None:
    file = _write(tmp_path / "train.jsonl", b"original")
    pinned = hashlib.sha256(b"original").hexdigest()

    assert verify(str(file), pinned).sha256 == pinned
    file.write_bytes(b"edited")
    with pytest.raises(DatasetChangedError, match="changed"):
        verify(str(file), pinned)
    with pytest.raises(DatasetChangedError, match="no files"):
        verify(str(tmp_path / "gone.jsonl"), pinned)


def test_model_fingerprint_reads_small_files_and_sizes_large_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(digests, "FINGERPRINT_CONTENT_LIMIT", 4)
    _write(tmp_path / "config.json", b"{}")
    weights = _write(tmp_path / "model.safetensors", b"12345678")
    first = directory_fingerprint(tmp_path)

    weights.write_bytes(b"87654321")
    same_size = directory_fingerprint(tmp_path)
    (tmp_path / "config.json").write_bytes(b"{ }")
    edited = directory_fingerprint(tmp_path)

    assert same_size == first
    assert edited.sha256 != first.sha256
    assert (first.files, first.bytes) == (2, 10)
