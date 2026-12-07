import re
from collections.abc import Iterable, Mapping
from typing import Any

from nebulith.data.errors import DataError
from nebulith.spec.data import DataFormat, DatasetSource

FILE_BUILDERS = {
    DataFormat.JSONL: "json",
    DataFormat.JSON: "json",
    DataFormat.CSV: "csv",
    DataFormat.TSV: "csv",
    DataFormat.PARQUET: "parquet",
    DataFormat.ARROW: "arrow",
    DataFormat.TEXT: "text",
}
MAX_SHARDS = 100_000
_RANGE = re.compile(r"\{(\d+)\.\.(\d+)\}")


def expand_shards(path: str) -> list[str]:
    """Expands one {first..last} range, keeping the width of zero-padded numbers."""
    match = _RANGE.search(path)
    if match is None:
        return [path]
    first, last = match[1], match[2]
    start, stop = int(first), int(last)
    if stop < start:
        raise DataError(f"{path}: the shard range ends before it starts")
    if stop - start + 1 > MAX_SHARDS:
        raise DataError(f"{path}: more than {MAX_SHARDS:,} shards")
    width = len(first) if first.startswith("0") and len(first) == len(last) else 0
    head, tail = path[: match.start()], path[match.end() :]
    if _RANGE.search(tail):
        raise DataError(f"{path}: only one shard range is allowed")
    return [f"{head}{number:0{width}d}{tail}" for number in range(start, stop + 1)]


def builder_arguments(source: DatasetSource) -> tuple[str, dict[str, Any]]:
    """The datasets builder and its arguments for a file, folder, glob or URL source."""
    files = expand_shards(source.path)
    arguments: dict[str, Any] = {"data_files": files if len(files) > 1 else files[0]}
    if source.format is DataFormat.TSV:
        arguments["delimiter"] = "\t"
    return FILE_BUILDERS[source.format], arguments


def row_text(row: Mapping[str, Any]) -> str:
    """All the text in a sample, whatever its schema: strings, and message contents."""
    return "\n".join(_texts(row.values()))


def _texts(values: Iterable[Any]) -> Iterable[str]:
    for value in values:
        if isinstance(value, str):
            yield value
        elif isinstance(value, Mapping):
            mapping: Mapping[str, Any] = value  # pyright: ignore[reportUnknownVariableType]
            content = mapping.get("content", mapping.get("value"))
            if isinstance(content, str):
                yield content
        elif isinstance(value, list):
            yield from _texts(value)  # pyright: ignore[reportUnknownArgumentType]
