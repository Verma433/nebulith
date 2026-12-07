from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from nebulith.spec.data import DataFormat, DataSchema, DatasetSource, Preprocessing
from nebulith.spec.model import ModelSpec, Tokenizer

MAX_SAMPLE_ROWS = 20_000
MAX_PREVIEW_ROWS = 100


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class Finding(BaseModel):
    severity: Severity
    code: str
    message: str
    count: int = 1
    rows: list[int] = Field(default_factory=list[int], description="Example row numbers, from 1.")


class DirectoryEntry(BaseModel):
    name: str
    path: str
    kind: Literal["file", "directory"]
    size_bytes: int | None = None
    modified: datetime | None = None


class DirectoryListing(BaseModel):
    path: str
    parent: str | None
    entries: list[DirectoryEntry]
    truncated: bool
    roots: list[str]
    home: str


class ColumnProfile(BaseModel):
    name: str
    types: list[str]
    empty: int
    examples: list[str]


class HistogramBin(BaseModel):
    start: int
    end: int
    count: int


class TokenStats(BaseModel):
    tokenizer: str
    max_seq_length: int
    count: int
    total: int
    min: int
    max: int
    mean: float
    p50: int
    p90: int
    p99: int
    truncated: int
    histogram: list[HistogramBin]


class Segment(BaseModel):
    text: str
    trained: bool


class SampleView(BaseModel):
    label: str
    segments: list[Segment]
    tokens: int | None = None
    truncated: bool = False
    clipped: bool = False


class DatasetSample(BaseModel):
    row: int
    raw: dict[str, Any]
    views: list[SampleView]


class DatasetInspection(BaseModel):
    source: DatasetSource
    dataset_schema: DataSchema | None = Field(None, alias="schema")
    model: ModelSpec | None = None
    tokenizer: Tokenizer = Field(default_factory=Tokenizer)
    preprocessing: Preprocessing = Field(default_factory=Preprocessing)
    sample_rows: int = Field(1000, ge=1, le=MAX_SAMPLE_ROWS)
    preview_rows: int = Field(20, ge=0, le=MAX_PREVIEW_ROWS)

    model_config = {"populate_by_name": True}


class DatasetReport(BaseModel):
    path: str
    format: DataFormat
    files: list[str]
    size_bytes: int | None
    rows_scanned: int
    complete: bool
    total_rows: int | None
    estimated_rows: int | None
    columns: list[ColumnProfile]
    dataset_schema: DataSchema | None = Field(alias="schema")
    schema_detected: bool
    columns_used: dict[str, str]
    suggested_columns: dict[str, str]
    conversational: bool | None
    tokens: TokenStats | None
    tokenizer_error: str | None
    special_tokens: list[str]
    samples: list[DatasetSample]
    findings: list[Finding]

    model_config = {"populate_by_name": True, "serialize_by_alias": True}


class ModelInspection(BaseModel):
    model: ModelSpec
    tokenizer: Tokenizer = Field(default_factory=Tokenizer)


class WeightsFormat(StrEnum):
    SAFETENSORS = "safetensors"
    PYTORCH = "pytorch"
    GGUF = "gguf"
    NONE = "none"


class ModelReport(BaseModel):
    name: str
    source: Literal["hf", "local", "config"]
    model_type: str | None
    architectures: list[str]
    parameters: int | None
    parameters_exact: bool
    context_length: int | None
    vocab_size: int | None
    hidden_size: int | None
    num_layers: int | None
    dtype: str | None
    license: str | None
    chat_template: bool | None
    weights: WeightsFormat
    size_bytes: int | None
    quantization: str | None
    remote_code: bool
    causal_lm: bool | None
    gated: bool | None
    trainable: bool
    findings: list[Finding]
