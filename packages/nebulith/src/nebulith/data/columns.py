from collections.abc import Collection, Mapping
from dataclasses import dataclass

from nebulith.spec.data import MEDIA_FIELDS, SCHEMA_FIELDS, DataSchema

OPTIONAL_FIELDS: dict[DataSchema, frozenset[str]] = {
    DataSchema.INSTRUCTION: frozenset({"input"}),
    DataSchema.CHAT: MEDIA_FIELDS,
}

SYNONYMS: dict[str, tuple[str, ...]] = {
    "text": ("text", "content", "document", "body", "raw_text", "sentence", "transcript"),
    "prompt": ("prompt", "question", "query", "instruction", "input"),
    "completion": ("completion", "response", "answer", "output", "target", "reply"),
    "instruction": ("instruction", "prompt", "question", "task"),
    "input": ("input", "context", "inputs"),
    "output": ("output", "response", "answer", "completion", "target"),
    "messages": ("messages", "conversations", "conversation", "chat", "dialog", "dialogue"),
    "chosen": ("chosen", "preferred", "accepted", "positive"),
    "rejected": ("rejected", "dispreferred", "negative"),
    "label": ("label", "desirable", "is_good", "kto_label"),
    "images": ("images", "image", "image_path", "pictures"),
    "audio": ("audio", "audio_path", "audio_file", "recording", "recordings", "speech"),
    "videos": ("videos", "video", "video_path", "clip", "clips"),
}

SPECIFICITY = (
    DataSchema.PREFERENCE,
    DataSchema.UNPAIRED_PREFERENCE,
    DataSchema.CHAT,
    DataSchema.TRANSCRIPTION,
    DataSchema.PROMPT_COMPLETION,
    DataSchema.INSTRUCTION,
    DataSchema.TEXT,
    DataSchema.PROMPT,
)


def optional_fields(schema: DataSchema) -> frozenset[str]:
    return OPTIONAL_FIELDS.get(schema, frozenset())


def required_fields(schema: DataSchema) -> frozenset[str]:
    return SCHEMA_FIELDS[schema] - optional_fields(schema)


@dataclass(frozen=True, slots=True)
class ColumnPlan:
    renames: dict[str, str]
    missing: list[str]
    unknown: list[str]

    @property
    def ok(self) -> bool:
        return not self.missing and not self.unknown


def plan_columns(
    available: Collection[str], mapping: Mapping[str, str], schema: DataSchema
) -> ColumnPlan:
    renames = {column: field for field, column in mapping.items() if column != field}
    unknown = sorted(set(renames) - set(available))
    resolved = {field for column, field in renames.items() if column in available}
    present = (set(available) - set(renames)) | resolved
    missing = sorted(required_fields(schema) - present)
    return ColumnPlan(renames=renames, missing=missing, unknown=unknown)


def suggest_columns(schema: DataSchema, available: Collection[str]) -> dict[str, str]:
    by_name = {column.lower(): column for column in available}
    taken: set[str] = set()
    mapping: dict[str, str] = {}
    optional = optional_fields(schema)
    fields = sorted(SCHEMA_FIELDS[schema], key=lambda field: field in optional)
    for field in fields:
        for candidate in (field, *SYNONYMS.get(field, ())):
            column = by_name.get(candidate)
            if column is not None and column not in taken:
                mapping[field] = column
                taken.add(column)
                break
    return mapping


def detect_schema(available: Collection[str]) -> DataSchema | None:
    names = {column.lower() for column in available}
    best: tuple[int, int, DataSchema] | None = None
    for rank, schema in enumerate(SPECIFICITY):
        mapping = suggest_columns(schema, available)
        required = required_fields(schema)
        if not required <= set(mapping):
            continue
        exact = sum(1 for field in required if field in names)
        score = (exact, -rank, schema)
        if best is None or score[:2] > best[:2]:
            best = score
    return best[2] if best else None
