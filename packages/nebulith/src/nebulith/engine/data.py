import hashlib
import json
from collections.abc import Callable, Sequence
from typing import Any

from datasets import Dataset, Value, interleave_datasets, load_dataset

from nebulith.engine.errors import DataError
from nebulith.spec.data import SCHEMA_FIELDS, DataFormat, DataSchema, DatasetSource
from nebulith.spec.job import TrainingJob

Row = dict[str, Any]

FILE_BUILDERS = {
    DataFormat.JSONL: "json",
    DataFormat.JSON: "json",
    DataFormat.CSV: "csv",
    DataFormat.TSV: "csv",
    DataFormat.PARQUET: "parquet",
    DataFormat.ARROW: "arrow",
    DataFormat.TEXT: "text",
}
OPTIONAL_FIELDS = frozenset({"input"})


def load_splits(job: TrainingJob, *, conversational: bool) -> tuple[Dataset, Dataset | None]:
    data, preprocessing = job.data, job.data.preprocessing
    seed = preprocessing.shuffle_seed

    def prepare(sources: Sequence[DatasetSource]) -> Dataset:
        parts = [
            to_trainer_format(
                read_source(source, data.dataset_schema),
                data.dataset_schema,
                conversational=conversational,
                completion_only=preprocessing.completion_only_loss,
            )
            for source in sources
        ]
        return _mix(parts, [source.weight for source in sources], seed)

    train = prepare(data.train)
    if preprocessing.deduplicate:
        train = deduplicate(train)
    train = train.shuffle(seed=seed)

    evaluation: Dataset | None = None
    if data.validation.sources:
        evaluation = prepare(data.validation.sources)
    elif data.validation.split_ratio is not None:
        split = train.train_test_split(test_size=data.validation.split_ratio, seed=seed)
        train, evaluation = split["train"], split["test"]

    if len(train) == 0:
        raise DataError("the training set is empty")
    return train, evaluation


def read_source(source: DatasetSource, schema: DataSchema) -> Dataset:
    try:
        if source.format is DataFormat.HF:
            loaded = load_dataset(source.path, source.subset, split=source.split)
        elif source.format is DataFormat.TSV:
            loaded = load_dataset("csv", data_files=source.path, split="train", delimiter="\t")
        else:
            loaded = load_dataset(
                FILE_BUILDERS[source.format], data_files=source.path, split="train"
            )
    except (FileNotFoundError, ValueError) as exc:
        raise DataError(f"cannot read {source.path}: {exc}") from exc
    if not isinstance(loaded, Dataset):
        raise DataError(f"{source.path} did not load as a single split")
    return _apply_mapping(loaded, source, schema)


def to_trainer_format(
    dataset: Dataset, schema: DataSchema, *, conversational: bool, completion_only: bool
) -> Dataset:
    columns = dataset.column_names
    match schema:
        case DataSchema.INSTRUCTION:
            return dataset.map(
                _instruction_row(conversational=conversational), remove_columns=columns
            )
        case DataSchema.CHAT if completion_only:
            return dataset.map(_split_last_turn, remove_columns=columns)
        case DataSchema.UNPAIRED_PREFERENCE:
            return dataset.cast_column("label", Value("bool"))
        case _:
            return dataset


def deduplicate(dataset: Dataset) -> Dataset:
    seen: set[str] = set()

    def first_occurrence(row: Row) -> bool:
        key = hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()
        if key in seen:
            return False
        seen.add(key)
        return True

    return dataset.filter(first_occurrence)


def _apply_mapping(dataset: Dataset, source: DatasetSource, schema: DataSchema) -> Dataset:
    available = set(dataset.column_names)
    renames = {column: field for field, column in source.columns.items() if column != field}
    unknown = sorted(set(renames) - available)
    if unknown:
        raise DataError(
            f"{source.path}: mapped columns {unknown} do not exist; "
            f"available columns: {sorted(available)}"
        )
    dataset = dataset.rename_columns(renames)
    present = set(dataset.column_names)
    missing = sorted(SCHEMA_FIELDS[schema] - OPTIONAL_FIELDS - present)
    if missing:
        raise DataError(
            f"{source.path}: the {schema} schema needs {missing}; "
            f"available columns: {sorted(present)}. Map them under columns:"
        )
    return dataset.select_columns([c for c in dataset.column_names if c in SCHEMA_FIELDS[schema]])


def _instruction_row(*, conversational: bool) -> Callable[[Row], Row]:
    def convert(row: Row) -> Row:
        prompt = str(row["instruction"])
        if row.get("input"):
            prompt = f"{prompt}\n\n{row['input']}"
        output = str(row["output"])
        if conversational:
            return {
                "prompt": [{"role": "user", "content": prompt}],
                "completion": [{"role": "assistant", "content": output}],
            }
        return {"prompt": prompt, "completion": output}

    return convert


def _split_last_turn(row: Row) -> Row:
    messages: list[dict[str, Any]] = row["messages"]
    if not messages or messages[-1].get("role") != "assistant":
        raise DataError(
            "completion_only_loss needs each conversation to end with an assistant turn"
        )
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def _mix(parts: list[Dataset], weights: list[float], seed: int) -> Dataset:
    if len(parts) == 1:
        return parts[0]
    total = sum(weights)
    return interleave_datasets(
        parts,
        probabilities=[weight / total for weight in weights],
        seed=seed,
        stopping_strategy="all_exhausted",
    )
