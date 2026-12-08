from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from nebulith.spec._base import (
    HF_ASR_DOCS,
    HF_DATASETS_DOCS,
    HF_STREAMING_DOCS,
    PLUGIN_NAME_PATTERN,
    TRL_DOCS,
    SpecModel,
    param,
)


class DataSchema(StrEnum):
    TEXT = "text"
    PROMPT_COMPLETION = "prompt_completion"
    INSTRUCTION = "instruction"
    CHAT = "chat"
    PREFERENCE = "preference"
    UNPAIRED_PREFERENCE = "unpaired_preference"
    PROMPT = "prompt"
    TRANSCRIPTION = "transcription"


MEDIA_FIELDS = frozenset({"images", "audio", "videos"})

SCHEMA_FIELDS: dict[DataSchema, frozenset[str]] = {
    DataSchema.TEXT: frozenset({"text"}),
    DataSchema.PROMPT_COMPLETION: frozenset({"prompt", "completion"}),
    DataSchema.INSTRUCTION: frozenset({"instruction", "input", "output"}),
    DataSchema.CHAT: frozenset({"messages", "images", "audio", "videos"}),
    DataSchema.PREFERENCE: frozenset({"prompt", "chosen", "rejected"}),
    DataSchema.UNPAIRED_PREFERENCE: frozenset({"prompt", "completion", "label"}),
    DataSchema.PROMPT: frozenset({"prompt"}),
    DataSchema.TRANSCRIPTION: frozenset({"audio", "text"}),
}


REMOTE_SCHEMES = ("https://", "hf://")


def is_remote(path: str) -> bool:
    return path.startswith(REMOTE_SCHEMES)


class DataFormat(StrEnum):
    JSONL = "jsonl"
    JSON = "json"
    CSV = "csv"
    TSV = "tsv"
    PARQUET = "parquet"
    ARROW = "arrow"
    TEXT = "text"
    DOCUMENTS = "documents"
    HF = "hf"
    PLUGIN = "plugin"


_OPAQUE_FORMATS = frozenset({DataFormat.HF, DataFormat.PLUGIN})


class DatasetSource(SpecModel):
    path: str = param(
        description="File, directory or glob on the compute target; an https:// or hf:// URL; "
        "a Hub ID when format is hf. {00000..00099} in a path expands to numbered shards.",
        browse="file",
        min_length=1,
    )
    format: DataFormat = param(description="File format of the dataset.", docs=HF_DATASETS_DOCS)
    subset: str | None = param(None, description="Dataset configuration name (Hub datasets).")
    split: str = param("train", description="Split to read from the source.", min_length=1)
    revision: str | None = param(
        None,
        description="Branch, tag or commit of a Hub dataset. Defaults to the main branch.",
        min_length=1,
    )
    sha256: str | None = param(
        None,
        description="Expected SHA-256 of a local dataset. The run fails if the content differs.",
        pattern=r"^[0-9a-f]{64}$",
    )
    weight: float = param(
        1.0, description="Relative sampling weight when mixing multiple datasets.", gt=0
    )
    columns: dict[str, str] = param(
        default_factory=dict,
        description="Maps schema fields to source column names, e.g. messages: conversation.",
    )
    loader: str | None = param(
        None,
        description="Data loader plugin that reads this source; needs format plugin.",
        pattern=PLUGIN_NAME_PATTERN,
    )
    options: dict[str, Any] = param(
        default_factory=dict, description="Settings of the data loader plugin."
    )

    @property
    def remote(self) -> bool:
        return self.format not in _OPAQUE_FORMATS and is_remote(self.path)

    @property
    def on_target(self) -> bool:
        """Whether the path names a file or folder on the compute target."""
        return self.format not in _OPAQUE_FORMATS and not is_remote(self.path)


class ValidationSplit(SpecModel):
    split_ratio: float | None = param(
        None, description="Fraction of training data held out for validation.", gt=0, lt=1
    )
    sources: list[DatasetSource] = param(
        default_factory=list, description="Separate validation datasets."
    )

    @model_validator(mode="after")
    def _single_strategy(self) -> Self:
        if self.split_ratio is not None and self.sources:
            raise ValueError("set either split_ratio or sources, not both")
        return self

    @property
    def enabled(self) -> bool:
        return self.split_ratio is not None or bool(self.sources)


class PiiKind(StrEnum):
    EMAIL = "email"
    PHONE = "phone"
    IP_ADDRESS = "ip_address"
    CREDIT_CARD = "credit_card"
    IBAN = "iban"
    US_SSN = "us_ssn"


class PiiAction(StrEnum):
    REPORT = "report"
    REDACT = "redact"


class PiiFilter(SpecModel):
    action: PiiAction = param(
        PiiAction.REDACT,
        description="redact replaces what is found with a placeholder; report only counts it.",
    )
    kinds: list[PiiKind] = param(
        default_factory=lambda: list(PiiKind),
        description="Kinds of personal data to look for.",
        min_length=1,
    )
    placeholder: str = param(
        "[{kind}]",
        description="Replacement text; {kind} becomes the kind in capitals, e.g. [EMAIL].",
        min_length=1,
        max_length=64,
    )


class Preprocessing(SpecModel):
    max_seq_length: int = param(
        2048, description="Maximum tokens per training sequence.", ge=16, le=10_000_000
    )
    truncation_side: Literal["left", "right"] = param(
        "right", description="Which end of an over-long sequence is cut."
    )
    packing: bool = param(
        default=False,
        description="Concatenate short samples into full-length sequences for throughput.",
        docs=f"{TRL_DOCS}/sft_trainer#packing",
    )
    deduplicate: bool = param(default=False, description="Remove exact duplicate samples.")
    shuffle_seed: int = param(42, description="Seed for shuffling the training data.", ge=0)
    completion_only_loss: bool = param(
        default=False,
        description="Compute loss only on completions or assistant turns, not on prompts.",
    )
    num_proc: int | None = param(
        None, description="Worker processes for preprocessing. Defaults to CPU count.", ge=1
    )
    pii: PiiFilter | None = param(
        None,
        description="Find e-mail addresses, phone numbers, card numbers and similar personal data "
        "in the samples, and redact or report them before training.",
    )


class MediaSettings(SpecModel):
    video_frames: int = param(
        8,
        description="Frames taken at even intervals from each video. Every frame adds image "
        "tokens, so few frames keep memory low.",
        ge=1,
        le=512,
    )


class TranscriptionTask(StrEnum):
    TRANSCRIBE = "transcribe"
    TRANSLATE = "translate"


class TranscriptionSettings(SpecModel):
    language: str | None = param(
        None,
        description="Language spoken in the recordings, such as en or hindi, for multilingual "
        "speech models such as Whisper. Leave empty for models with one language.",
        min_length=1,
        max_length=32,
        docs=HF_ASR_DOCS,
    )
    task: TranscriptionTask = param(
        TranscriptionTask.TRANSCRIBE,
        description="transcribe writes what is said; translate writes it in English, for "
        "models trained to translate, such as Whisper.",
    )


class DataConfig(SpecModel):
    dataset_schema: DataSchema = Field(
        alias="schema",
        description="Structure of each sample.",
        json_schema_extra={"docs": f"{TRL_DOCS}/dataset_formats"},
    )
    train: list[DatasetSource] = param(description="Training datasets.", min_length=1)
    validation: ValidationSplit = param(
        default_factory=ValidationSplit, description="Validation data."
    )
    preprocessing: Preprocessing = param(
        default_factory=Preprocessing, description="Tokenization and sample preparation."
    )
    media: MediaSettings = param(
        default_factory=MediaSettings,
        description="How videos in the videos column are turned into frames.",
    )
    transcription: TranscriptionSettings = param(
        default_factory=TranscriptionSettings,
        description="Language and task of transcripts, for speech models.",
    )
    streaming: bool = param(
        default=False,
        description="Read the data as a stream instead of loading it first, for datasets larger "
        "than memory or disk. Needs max_steps.",
        docs=HF_STREAMING_DOCS,
    )
