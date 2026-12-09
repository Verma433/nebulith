import hashlib
import itertools
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, cast, overload

from datasets import (
    Audio,
    Dataset,
    Image,
    IterableDataset,
    Value,
    Video,
    interleave_datasets,
    load_dataset,
)
from datasets import List as FeatureList

from nebulith.data import (
    DataError,
    Row,
    document_rows,
    instruction_row,
    is_sharegpt,
    normalize_messages,
    plan_columns,
    prompt_row,
    split_last_turn,
)
from nebulith.data.pii import count_pii, redact_value
from nebulith.data.sources import builder_arguments
from nebulith.plugins import DataLoader, Group
from nebulith.plugins import load as load_plugin
from nebulith.spec.data import (
    MEDIA_FIELDS,
    SCHEMA_FIELDS,
    DataFormat,
    DataSchema,
    DatasetSource,
    PiiAction,
    PiiFilter,
)
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import ModelArchitecture

SHUFFLE_BUFFER = 10_000
PII_SCAN_ROWS = 10_000
IMAGES = "images"
MEDIA_COLUMNS: dict[ModelArchitecture, frozenset[str]] = {
    ModelArchitecture.VISION: frozenset({"images", "videos"}),
    ModelArchitecture.MULTIMODAL: MEDIA_FIELDS,
    ModelArchitecture.SPEECH: frozenset({"audio"}),
}

AnyDataset = Dataset | IterableDataset


def load_splits(job: TrainingJob, *, conversational: bool) -> tuple[AnyDataset, AnyDataset | None]:
    """Training and validation data; media columns are kept for models that take them."""
    data, preprocessing = job.data, job.data.preprocessing
    architecture = job.model.architecture
    media = MEDIA_COLUMNS.get(architecture, frozenset())
    seed = preprocessing.shuffle_seed

    pii = (
        preprocessing.pii
        if preprocessing.pii and preprocessing.pii.action is PiiAction.REDACT
        else None
    )

    def read(source: DatasetSource) -> Any:
        dataset: Any = read_source(source, data.dataset_schema, streaming=data.streaming)
        if pii:
            dataset = redact_pii(dataset, pii)
        return attach_media(dataset, source, media, architecture)

    def prepare(sources: Sequence[DatasetSource]) -> AnyDataset:
        parts: list[AnyDataset] = [
            to_trainer_format(
                read(source),
                data.dataset_schema,
                conversational=conversational,
                completion_only=preprocessing.completion_only_loss and not media,
            )
            for source in sources
        ]
        return _mix(parts, [source.weight for source in sources], seed)

    train = prepare(data.train)
    if isinstance(train, IterableDataset):
        train = train.shuffle(seed=seed, buffer_size=SHUFFLE_BUFFER)
        streamed = prepare(data.validation.sources) if data.validation.sources else None
        return train, streamed
    if preprocessing.deduplicate:
        train = deduplicate(train)
    train = train.shuffle(seed=seed)

    evaluation: AnyDataset | None = None
    if data.validation.sources:
        evaluation = prepare(data.validation.sources)
    elif data.validation.split_ratio is not None:
        split = train.train_test_split(test_size=data.validation.split_ratio, seed=seed)
        train, evaluation = split["train"], split["test"]

    if len(train) == 0:
        raise DataError("the training set is empty")
    return train, evaluation


@overload
def read_source(
    source: DatasetSource, schema: DataSchema, *, streaming: Literal[False] = False
) -> Dataset: ...
@overload
def read_source(source: DatasetSource, schema: DataSchema, *, streaming: bool) -> AnyDataset: ...
def read_source(
    source: DatasetSource, schema: DataSchema, *, streaming: bool = False
) -> AnyDataset:
    try:
        if source.format is DataFormat.HF:
            loaded = load_dataset(
                source.path,
                source.subset,
                split=source.split,
                revision=source.revision,
                streaming=streaming,
            )
        elif source.format is DataFormat.PLUGIN:
            loaded = _plugin_source(source, streaming=streaming)
        elif source.format is DataFormat.DOCUMENTS:
            rows = [{"text": row["text"]} for row in document_rows(Path(source.path))]
            loaded = Dataset.from_list(rows or [{"text": ""}]).filter(lambda row: bool(row["text"]))
        else:
            builder, arguments = builder_arguments(source)
            loaded = load_dataset(builder, split="train", streaming=streaming, **arguments)
    except (FileNotFoundError, ValueError) as exc:
        raise DataError(f"cannot read {source.path}: {exc}") from exc
    if not isinstance(loaded, Dataset | IterableDataset):
        raise DataError(f"{source.path} did not load as a single split")
    return _apply_mapping(loaded, source, schema)


def to_trainer_format[D: (Dataset, IterableDataset)](
    dataset: D, schema: DataSchema, *, conversational: bool, completion_only: bool
) -> D:
    columns = column_names(dataset)
    first = _first_row(dataset)
    if schema is DataSchema.CHAT and first is not None and is_sharegpt(first["messages"]):
        dataset = dataset.map(lambda row: {"messages": normalize_messages(row["messages"])})
    match schema:
        case DataSchema.INSTRUCTION:
            return dataset.map(
                instruction_row,
                fn_kwargs={"conversational": conversational},
                remove_columns=columns,
            )
        case DataSchema.CHAT if completion_only:
            kept = [column for column in columns if column not in MEDIA_FIELDS]
            return dataset.map(split_last_turn, remove_columns=kept)
        case DataSchema.UNPAIRED_PREFERENCE:
            return dataset.cast_column("label", Value("bool"))
        case DataSchema.PROMPT if conversational:
            return dataset.map(prompt_row)
        case _:
            return dataset


def attach_media[D: (Dataset, IterableDataset)](
    dataset: D, source: DatasetSource, accepted: frozenset[str], architecture: ModelArchitecture
) -> D:
    """Resolve the media a model takes; drop media columns for text-only models."""
    for column in [name for name in column_names(dataset) if name in MEDIA_FIELDS]:
        if not accepted:
            dataset = dataset.remove_columns(column)
        elif column not in accepted:
            advice = (
                ""
                if architecture is ModelArchitecture.SPEECH
                else "; set model.architecture to multimodal"
            )
            raise DataError(f"{source.path}: {architecture} models do not take {column}{advice}")
        elif column == IMAGES:
            dataset = attach_images(dataset, source)
        else:
            single = architecture is ModelArchitecture.SPEECH
            dataset = attach_files(dataset, source, column, single=single)
    return dataset


def attach_images[D: (Dataset, IterableDataset)](dataset: D, source: DatasetSource) -> D:
    """Load the images a row names, by path on the target, relative to the dataset's folder."""
    feature = (dataset.features or {}).get(IMAGES)
    if feature is not None and "Image" in repr(feature):
        return dataset
    base = _media_folder(source)

    def resolve(row: Row) -> Row:
        value = row[IMAGES]
        names = [value] if isinstance(value, str) else list(value or [])
        return {IMAGES: [_media_path(str(name), base, source.path, IMAGES) for name in names]}

    return dataset.map(resolve).cast_column(IMAGES, FeatureList(Image()))


def attach_files[D: (Dataset, IterableDataset)](
    dataset: D, source: DatasetSource, column: str, *, single: bool = False
) -> D:
    """Resolve audio or video paths, decoded later by the collator; Hub media stay undecoded.

    Chat rows get a list of paths; with `single`, each row holds one recording.
    """
    feature = (dataset.features or {}).get(column)
    if isinstance(feature, Audio | Video):
        return dataset.cast_column(column, type(feature)(decode=False))
    inner = getattr(feature, "feature", None)
    if isinstance(feature, FeatureList) and isinstance(inner, Audio | Video):
        return dataset.cast_column(column, FeatureList(type(inner)(decode=False)))
    base = _media_folder(source)

    def path(value: object) -> str:
        name = value.get("path") if isinstance(value, dict) else value
        if not isinstance(name, str) or not name:
            raise DataError(f"{source.path}: {column} must hold file paths, not {value!r}")
        return _media_path(name, base, source.path, column)

    def resolve(row: Row) -> Row:
        value = row[column]
        if single:
            if isinstance(value, list):
                raise DataError(f"{source.path}: each row needs one {column} recording, not a list")
            return {column: path(value)}
        values = [value] if isinstance(value, str | dict) else list(value or [])
        return {column: [path(item) for item in values]}

    return dataset.map(resolve)


def redact_pii[D: (Dataset, IterableDataset)](dataset: D, settings: PiiFilter) -> D:
    kinds, placeholder = tuple(settings.kinds), settings.placeholder

    def redact(row: Row) -> Row:
        redacted, _found = redact_value(dict(row), kinds, placeholder)
        return cast(Row, redacted)

    return dataset.map(redact)


def pii_summary(job: TrainingJob, settings: PiiFilter) -> dict[str, Any]:
    """Personal data found in the first rows of the training data, before any redaction."""
    rows = list(itertools.islice(training_rows(job), PII_SCAN_ROWS))
    affected, totals = count_pii(rows, settings.kinds)
    return {"rows_scanned": len(rows), "rows_affected": affected, "matches": dict(Counter(totals))}


def training_rows(job: TrainingJob) -> Iterator[Row]:
    """Raw training samples, read as a stream, for learning a tokenizer."""
    for source in job.data.train:
        for row in read_source(source, job.data.dataset_schema, streaming=True):
            yield dict(row)


def raw_rows(source: DatasetSource) -> Iterator[Row]:
    """Samples of a file, glob or URL source as stored, read as a stream."""
    builder, arguments = builder_arguments(source)
    for row in load_dataset(builder, split="train", streaming=True, **arguments):
        yield dict(row)


def deduplicate(dataset: Dataset) -> Dataset:
    """Drop repeated rows; media compare by their file path or bytes, not as decoded objects."""
    seen: set[str] = set()
    kept: list[int] = []
    for index, row in enumerate(_undecoded(dataset)):
        text = json.dumps(row, sort_keys=True, default=_comparable)
        key = hashlib.sha256(text.encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            kept.append(index)
    return dataset if len(kept) == len(dataset) else dataset.select(kept)


def _undecoded(dataset: Dataset) -> Dataset:
    for name, feature in (dataset.features or {}).items():
        inner = getattr(feature, "feature", None)
        if isinstance(feature, Image | Audio | Video):
            dataset = dataset.cast_column(name, type(feature)(decode=False))
        elif isinstance(feature, FeatureList) and isinstance(inner, Image | Audio | Video):
            dataset = dataset.cast_column(name, FeatureList(type(inner)(decode=False)))
    return dataset


def _comparable(value: object) -> str:
    if isinstance(value, bytes):
        return hashlib.sha256(value).hexdigest()
    return str(value)


def column_names(dataset: AnyDataset) -> list[str]:
    if dataset.column_names is not None:
        return list(dataset.column_names)
    first = _first_row(dataset)
    return list(first) if first is not None else []


def _first_row(dataset: AnyDataset) -> Row | None:
    if isinstance(dataset, Dataset):
        return dict(dataset[0]) if len(dataset) else None
    return next((dict(row) for row in dataset.take(1)), None)


def _plugin_source(source: DatasetSource, *, streaming: bool) -> AnyDataset:
    loader = load_plugin(Group.DATA_LOADERS, source.loader or "")
    if not isinstance(loader, DataLoader):
        raise DataError(f"{source.loader} is not a data loader plugin")
    return loader.load(source, loader.parse_options(source.options), streaming=streaming)


def _apply_mapping(dataset: AnyDataset, source: DatasetSource, schema: DataSchema) -> AnyDataset:
    available = column_names(dataset)
    plan = plan_columns(available, source.columns, schema)
    if plan.unknown:
        raise DataError(
            f"{source.path}: mapped columns {plan.unknown} do not exist; "
            f"available columns: {sorted(available)}"
        )
    dataset = dataset.rename_columns(plan.renames)
    renamed = [plan.renames.get(column, column) for column in available]
    if plan.missing:
        raise DataError(
            f"{source.path}: the {schema} schema needs {plan.missing}; "
            f"available columns: {sorted(renamed)}. Map them under columns:"
        )
    if schema is DataSchema.PROMPT:
        return dataset
    return dataset.select_columns([c for c in renamed if c in SCHEMA_FIELDS[schema]])


def _media_folder(source: DatasetSource) -> Path | None:
    if not source.on_target:
        return None
    path = Path(source.path).expanduser()
    return path if path.is_dir() else path.parent


def _media_path(name: str, base: Path | None, dataset: str, column: str) -> str:
    if "://" in name:
        raise DataError(f"{dataset}: {column} must be files on the compute target, not {name}")
    path = Path(name).expanduser()
    if not path.is_absolute():
        if base is None:
            raise DataError(f"{dataset}: {column} paths must be absolute, not {name}")
        path = base / path
    if not path.is_file():
        raise DataError(f"{dataset}: {column} file {path} does not exist")
    return str(path)


def _mix(parts: list[AnyDataset], weights: list[float], seed: int) -> AnyDataset:
    if len(parts) == 1:
        return parts[0]
    total = sum(weights)
    return interleave_datasets(
        cast("list[Any]", parts),
        probabilities=[weight / total for weight in weights],
        seed=seed,
        stopping_strategy="all_exhausted",
    )
