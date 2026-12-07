import gzip
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nebulith.data import DataError
from nebulith.inspection.files import BrowseError, list_directory
from nebulith.inspection.readers import read_sample
from nebulith.spec.data import DataFormat, DatasetSource


def _source(path: Path | str, format: DataFormat) -> DatasetSource:
    return DatasetSource(path=str(path), format=format)


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_jsonl_problems_name_their_lines(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_bytes(b'{"text": "a"}\n{broken\n\n[1, 2]\n{"text": "\xff"}\n{"text": "b"}\n')

    sample = read_sample(_source(path, DataFormat.JSONL), 100)

    assert sample.rows == [{"text": "a"}, {"text": "b"}]
    assert (sample.complete, sample.total_rows) == (True, 2)
    problems = {problem.code: problem.message for problem in sample.problems}
    assert "data.jsonl:2" in problems["invalid_json"]
    assert "data.jsonl:4" in problems["not_object"]
    assert "data.jsonl:5" in problems["encoding"]


def test_sampling_stops_at_the_limit_and_estimates_the_total(tmp_path: Path) -> None:
    path = _jsonl(tmp_path / "data.jsonl", [{"text": f"row {i:04}"} for i in range(1000)])

    sample = read_sample(_source(path, DataFormat.JSONL), 100)

    assert len(sample.rows) == 100
    assert (sample.complete, sample.total_rows) == (False, None)
    assert sample.estimated_rows == pytest.approx(1000, rel=0.05)


def test_json_document_and_gzip_jsonl(tmp_path: Path) -> None:
    document = tmp_path / "data.json"
    document.write_text(json.dumps({"text": ["a", "b"]}), encoding="utf-8")
    compressed = tmp_path / "data.jsonl.gz"
    compressed.write_bytes(gzip.compress(b'{"text": "c"}\n'))

    assert read_sample(_source(document, DataFormat.JSON), 10).rows == [
        {"text": "a"},
        {"text": "b"},
    ]
    assert read_sample(_source(compressed, DataFormat.JSONL), 10).rows == [{"text": "c"}]


def test_delimited_files_report_ragged_rows(tmp_path: Path) -> None:
    path = tmp_path / "data.tsv"
    path.write_text("prompt\tcompletion\nhi\tthere\nonly one\n", encoding="utf-8")

    sample = read_sample(_source(path, DataFormat.TSV), 10)

    assert sample.rows == [{"prompt": "hi", "completion": "there"}]
    assert sample.problems[0].code == "column_count"


def test_parquet_reports_the_exact_total(tmp_path: Path) -> None:
    pq.write_table(pa.table({"text": [f"row {i}" for i in range(50)]}), tmp_path / "a.parquet")
    pq.write_table(pa.table({"text": ["last"]}), tmp_path / "b.parquet")

    sample = read_sample(_source(tmp_path / "*.parquet", DataFormat.PARQUET), 10)

    assert len(sample.rows) == 10
    assert (sample.complete, sample.total_rows, len(sample.files)) == (False, 51, 2)


def test_directories_select_files_by_extension(tmp_path: Path) -> None:
    _jsonl(tmp_path / "a.jsonl", [{"text": "a"}])
    (tmp_path / "notes.md").write_text("ignored", encoding="utf-8")

    sample = read_sample(_source(tmp_path, DataFormat.JSONL), 10)

    assert sample.files == [str(tmp_path / "a.jsonl")]


@pytest.mark.parametrize(
    ("path", "message"), [("relative.jsonl", "absolute"), ("{tmp}/missing.jsonl", "does not exist")]
)
def test_unreadable_sources_are_data_errors(tmp_path: Path, path: str, message: str) -> None:
    with pytest.raises(DataError, match=message):
        read_sample(_source(path.format(tmp=tmp_path), DataFormat.JSONL), 10)


def test_directory_listing_puts_folders_first(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("x", encoding="utf-8")
    (tmp_path / "a").mkdir()

    listing = list_directory(str(tmp_path))

    assert [(entry.name, entry.kind) for entry in listing.entries] == [
        ("a", "directory"),
        ("b.txt", "file"),
    ]
    assert listing.entries[1].size_bytes == 1
    assert listing.parent == str(tmp_path.parent)
    assert listing.roots


def test_directory_listing_rejects_files(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x", encoding="utf-8")

    with pytest.raises(BrowseError):
        list_directory(str(tmp_path / "file"))
