from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from nebulith.spec._base import HF_DATASETS_DOCS, TRL_DOCS, SpecModel, param


class DataSchema(StrEnum):
    TEXT = "text"
    PROMPT_COMPLETION = "prompt_completion"
    INSTRUCTION = "instruction"
    CHAT = "chat"
    PREFERENCE = "preference"
    UNPAIRED_PREFERENCE = "unpaired_preference"


SCHEMA_FIELDS: dict[DataSchema, frozenset[str]] = {
    DataSchema.TEXT: frozenset({"text"}),
    DataSchema.PROMPT_COMPLETION: frozenset({"prompt", "completion"}),
    DataSchema.INSTRUCTION: frozenset({"instruction", "input", "output"}),
    DataSchema.CHAT: frozenset({"messages"}),
    DataSchema.PREFERENCE: frozenset({"prompt", "chosen", "rejected"}),
    DataSchema.UNPAIRED_PREFERENCE: frozenset({"prompt", "completion", "label"}),
}


class DataFormat(StrEnum):
    JSONL = "jsonl"
    JSON = "json"
    CSV = "csv"
    TSV = "tsv"
    PARQUET = "parquet"
    ARROW = "arrow"
    TEXT = "text"
    HF = "hf"


class DatasetSource(SpecModel):
    path: str = param(
        description="File, directory or glob on the compute target; a Hub ID when format is hf.",
        min_length=1,
    )
    format: DataFormat = param(description="File format of the dataset.", docs=HF_DATASETS_DOCS)
    subset: str | None = param(None, description="Dataset configuration name (Hub datasets).")
    split: str = param("train", description="Split to read from the source.", min_length=1)
    weight: float = param(
        1.0, description="Relative sampling weight when mixing multiple datasets.", gt=0
    )
    columns: dict[str, str] = param(
        default_factory=dict,
        description="Maps schema fields to source column names, e.g. messages: conversation.",
    )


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
