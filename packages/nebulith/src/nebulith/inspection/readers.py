import csv
import gzip
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, cast

from nebulith.data import DOCUMENT_SUFFIXES, DataError, Row, document_files, extract_text
from nebulith.data.sources import builder_arguments
from nebulith.protocol.inspection import Finding, Severity
from nebulith.spec.data import DataFormat, DatasetSource

if TYPE_CHECKING:
    import pyarrow as pa

EXTENSIONS: dict[DataFormat, tuple[str, ...]] = {
    DataFormat.JSONL: (".jsonl", ".json", ".jsonl.gz", ".json.gz"),
    DataFormat.JSON: (".json", ".json.gz"),
    DataFormat.CSV: (".csv", ".csv.gz"),
    DataFormat.TSV: (".tsv", ".tsv.gz", ".txt"),
    DataFormat.PARQUET: (".parquet",),
    DataFormat.ARROW: (".arrow",),
    DataFormat.TEXT: (".txt", ".text", ".md", ".txt.gz"),
    DataFormat.DOCUMENTS: DOCUMENT_SUFFIXES,
}
MAX_JSON_DOCUMENT_BYTES = 256 * 1024 * 1024
EXAMPLE_LOCATIONS = 3


@dataclass(frozen=True, slots=True)
class Sample:
    files: list[str]
    rows: list[Row]
    complete: bool
    size_bytes: int | None
    total_rows: int | None
    estimated_rows: int | None
    problems: list[Finding]


@dataclass(slots=True)
class _Collector:
    limit: int
    rows: list[Row] = field(default_factory=list)
    bytes_read: int = 0
    estimable: bool = True
    problems: dict[str, Finding] = field(default_factory=dict)
    locations: dict[str, list[str]] = field(default_factory=dict)

    @property
    def full(self) -> bool:
        return len(self.rows) >= self.limit

    def add(self, row: Row) -> bool:
        self.rows.append(row)
        return not self.full

    def problem(self, code: str, message: str, location: str) -> None:
        found = self.problems.get(code)
        if found is None:
            self.problems[code] = Finding(severity=Severity.ERROR, code=code, message=message)
            self.locations[code] = [location]
            return
        found.count += 1
        if len(self.locations[code]) < EXAMPLE_LOCATIONS:
            self.locations[code].append(location)

    def findings(self) -> list[Finding]:
        result = []
        for code, finding in self.problems.items():
            where = ", ".join(self.locations[code])
            more = (
                f" and {finding.count - len(self.locations[code])} more"
                if finding.count > 3
                else ""
            )
            message = f"{finding.message} ({where}{more}). Training fails on these records."
            result.append(finding.model_copy(update={"message": message}))
        return result


def read_sample(source: DatasetSource, limit: int) -> Sample:
    if not source.on_target:
        return _streamed_sample(source, limit)
    files = resolve_files(source.path, source.format)
    collector = _Collector(limit)
    reader = _READERS[source.format]
    complete = True
    for path in files:
        if collector.full:
            complete = False
            break
        complete = reader(path, collector, source.format)
    size = sum(path.stat().st_size for path in files)
    rows = len(collector.rows)
    total = (
        rows if complete else _parquet_rows(files) if source.format is DataFormat.PARQUET else None
    )
    estimated = None
    if total is None and collector.estimable and collector.bytes_read:
        estimated = round(rows * size / collector.bytes_read)
    return Sample(
        files=[str(path) for path in files],
        rows=collector.rows,
        complete=complete,
        size_bytes=size,
        total_rows=total,
        estimated_rows=estimated,
        problems=collector.findings(),
    )


def resolve_files(path: str, format: DataFormat) -> list[Path]:
    expanded = Path(path).expanduser()
    if not expanded.is_absolute():
        raise DataError(f"{path} must be an absolute path on the compute target")
    text = str(expanded)
    if any(char in text for char in "*?["):
        anchor = Path(expanded.anchor)
        matches = sorted(anchor.glob(str(expanded.relative_to(anchor))))
        files = [item for item in matches if item.is_file()]
    elif expanded.is_dir() and format is DataFormat.DOCUMENTS:
        files = document_files(expanded)
    elif expanded.is_dir():
        suffixes = EXTENSIONS[format]
        files = sorted(
            item
            for item in expanded.iterdir()
            if item.is_file() and item.name.lower().endswith(suffixes)
        )
    elif expanded.is_file():
        files = [expanded]
    else:
        raise DataError(f"{path} does not exist on the compute target")
    if not files:
        raise DataError(f"no {format} files match {path}")
    return files


def _open_binary(path: Path) -> IO[bytes]:
    return cast(IO[bytes], gzip.open(path, "rb")) if path.suffix == ".gz" else path.open("rb")


def _lines(path: Path, collector: _Collector) -> Iterator[tuple[int, str | None]]:
    if path.suffix == ".gz":
        collector.estimable = False
    with _open_binary(path) as handle:
        for number, raw in enumerate(handle, start=1):
            collector.bytes_read += len(raw)
            try:
                text = raw.decode("utf-8-sig" if number == 1 else "utf-8")
            except UnicodeDecodeError as exc:
                collector.problem(
                    "encoding",
                    f"Text that is not valid UTF-8 ({exc.reason})",
                    f"{path.name}:{number}",
                )
                yield number, None
                continue
            yield number, text.rstrip("\r\n")


def _read_jsonl(path: Path, collector: _Collector, _format: DataFormat) -> bool:
    for number, line in _lines(path, collector):
        if line is None or not line.strip():
            continue
        try:
            value: object = json.loads(line)
        except json.JSONDecodeError as exc:
            collector.problem("invalid_json", f"Invalid JSON ({exc.msg})", f"{path.name}:{number}")
            continue
        if not isinstance(value, dict):
            collector.problem(
                "not_object", "Records that are not JSON objects", f"{path.name}:{number}"
            )
            continue
        if not collector.add(cast(Row, value)):
            return False
    return True


def _read_json(path: Path, collector: _Collector, format: DataFormat) -> bool:
    if path.stat().st_size > MAX_JSON_DOCUMENT_BYTES:
        return _read_jsonl(path, collector, format)
    with _open_binary(path) as handle:
        raw = handle.read()
    try:
        document: object = json.loads(raw.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        collector.problem("encoding", f"Text that is not valid UTF-8 ({exc.reason})", path.name)
        return True
    except json.JSONDecodeError as exc:
        if exc.msg == "Extra data":
            return _read_jsonl(path, collector, format)
        collector.problem("invalid_json", f"Invalid JSON ({exc.msg})", f"{path.name}:{exc.lineno}")
        return True
    records = _records(document)
    if records is None:
        collector.problem("json_layout", "The top level must be a list of objects", path.name)
        return True
    collector.estimable = False
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            collector.problem(
                "not_object", "Records that are not JSON objects", f"{path.name}[{index}]"
            )
            continue
        if not collector.add(cast(Row, record)):
            return False
    return True


def _records(document: object) -> list[Any] | None:
    if isinstance(document, list):
        return cast(list[Any], document)
    if isinstance(document, dict):
        columns = cast(dict[str, Any], document)
        if columns and all(isinstance(value, list) for value in columns.values()):
            lengths = {len(value) for value in columns.values()}
            if len(lengths) == 1:
                return [
                    dict(zip(columns, values, strict=True))
                    for values in zip(*columns.values(), strict=True)
                ]
    return None


def _read_delimited(path: Path, collector: _Collector, format: DataFormat) -> bool:
    delimiter = "\t" if format is DataFormat.TSV else ","
    lines = (line for _, line in _lines(path, collector) if line is not None)
    reader = csv.reader(lines, delimiter=delimiter)
    header = next(reader, None)
    if header is None:
        return True
    for number, values in enumerate(reader, start=2):
        if not values:
            continue
        if len(values) != len(header):
            collector.problem(
                "column_count",
                f"Rows with {len(values)} fields where the header has {len(header)}",
                f"{path.name}:{number}",
            )
            continue
        if not collector.add(dict(zip(header, values, strict=True))):
            return False
    return True


def _read_text(path: Path, collector: _Collector, _format: DataFormat) -> bool:
    for _, line in _lines(path, collector):
        if line is not None and not collector.add({"text": line}):
            return False
    return True


def _read_document(path: Path, collector: _Collector, _format: DataFormat) -> bool:
    collector.estimable = False
    try:
        text = extract_text(path)
    except DataError as exc:
        collector.problem("unreadable", str(exc), path.name)
        return True
    return not text or collector.add({"text": text})


def _read_parquet(path: Path, collector: _Collector, _format: DataFormat) -> bool:
    import pyarrow as pa  # noqa: PLC0415 - optional dependency
    import pyarrow.parquet as pq  # noqa: PLC0415

    try:
        parquet = pq.ParquetFile(path)
    except (pa.ArrowException, OSError) as exc:
        collector.problem("unreadable", f"Unreadable Parquet file ({exc})", path.name)
        return True
    collector.estimable = False
    for batch in parquet.iter_batches(batch_size=min(1024, collector.limit)):
        for row in batch.to_pylist():
            if not collector.add(row):
                return False
    return True


def _parquet_rows(files: list[Path]) -> int | None:
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    try:
        return sum(pq.ParquetFile(path).metadata.num_rows for path in files)
    except (pa.ArrowException, OSError):
        return None


def _read_arrow(path: Path, collector: _Collector, _format: DataFormat) -> bool:
    import pyarrow as pa  # noqa: PLC0415

    collector.estimable = False
    try:
        with path.open("rb") as handle:
            for batch in _arrow_batches(handle):
                for row in batch.to_pylist():
                    if not collector.add(row):
                        return False
    except (pa.ArrowException, OSError) as exc:
        collector.problem("unreadable", f"Unreadable Arrow file ({exc})", path.name)
    return True


def _arrow_batches(handle: IO[bytes]) -> Iterator["pa.RecordBatch"]:
    import pyarrow as pa  # noqa: PLC0415

    try:
        reader = pa.ipc.open_stream(handle)
    except pa.ArrowInvalid:
        handle.seek(0)
        file = pa.ipc.open_file(handle)
        yield from (file.get_batch(index) for index in range(file.num_record_batches))
        return
    yield from reader


def _streamed_sample(source: DatasetSource, limit: int) -> Sample:
    from datasets import IterableDataset, load_dataset  # noqa: PLC0415

    try:
        if source.format is DataFormat.HF:
            dataset = load_dataset(source.path, source.subset, split=source.split, streaming=True)
        else:
            builder, arguments = builder_arguments(source)
            dataset = load_dataset(builder, split="train", streaming=True, **arguments)
    except Exception as exc:
        raise DataError(f"cannot open {source.path}: {exc}") from exc
    if not isinstance(dataset, IterableDataset):
        raise DataError(f"{source.path} did not load as a single split")
    try:
        rows: list[Row] = [dict(row) for row in dataset.take(limit + 1)]
    except Exception as exc:
        raise DataError(f"cannot read {source.path}: {exc}") from exc
    complete = len(rows) <= limit
    split = (dataset.info.splits or {}).get(source.split)
    return Sample(
        files=[source.path],
        rows=rows[:limit],
        complete=complete,
        size_bytes=getattr(split, "num_bytes", None) or None,
        total_rows=len(rows) if complete else getattr(split, "num_examples", None) or None,
        estimated_rows=None,
        problems=[],
    )


_READERS: dict[DataFormat, Callable[[Path, _Collector, DataFormat], bool]] = {
    DataFormat.JSONL: _read_jsonl,
    DataFormat.JSON: _read_json,
    DataFormat.CSV: _read_delimited,
    DataFormat.TSV: _read_delimited,
    DataFormat.TEXT: _read_text,
    DataFormat.DOCUMENTS: _read_document,
    DataFormat.PARQUET: _read_parquet,
    DataFormat.ARROW: _read_arrow,
}
