from collections.abc import Callable, Iterator

from nebulith.spec.data import SCHEMA_FIELDS, DataSchema
from nebulith.spec.issues import Severity, SpecIssue
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import ConfigModel, DType
from nebulith.spec.output import AdapterExport, MergedExport
from nebulith.spec.resources import Distribution
from nebulith.spec.training import (
    PAIRED_PREFERENCE_OBJECTIVES,
    RAW_TEXT_OBJECTIVES,
    AdapterType,
    Precision,
)

Rule = Callable[[TrainingJob], Iterator[SpecIssue]]


def _objective_matches_schema(job: TrainingJob) -> Iterator[SpecIssue]:
    objective = job.training.objective.type
    schema = job.data.dataset_schema
    if objective in RAW_TEXT_OBJECTIVES and schema is not DataSchema.TEXT:
        yield SpecIssue("data.schema", f"{objective} requires the text schema", "schema_mismatch")
    if objective in PAIRED_PREFERENCE_OBJECTIVES and schema is not DataSchema.PREFERENCE:
        yield SpecIssue(
            "data.schema", f"{objective} requires the preference schema", "schema_mismatch"
        )
    if objective == "kto" and schema is not DataSchema.UNPAIRED_PREFERENCE:
        yield SpecIssue(
            "data.schema", "kto requires the unpaired_preference schema", "schema_mismatch"
        )
    if objective == "sft" and schema in {DataSchema.PREFERENCE, DataSchema.UNPAIRED_PREFERENCE}:
        yield SpecIssue(
            "data.schema", "preference data needs a preference objective", "schema_mismatch"
        )


def _column_mapping_uses_schema_fields(job: TrainingJob) -> Iterator[SpecIssue]:
    allowed = SCHEMA_FIELDS[job.data.dataset_schema]
    for index, source in enumerate(job.data.train):
        for field in sorted(source.columns.keys() - allowed):
            yield SpecIssue(
                f"data.train[{index}].columns.{field}",
                f"not a field of the {job.data.dataset_schema} schema; "
                f"expected one of {', '.join(sorted(allowed))}",
                "unknown_column_mapping",
            )


def _completion_loss_needs_prompts(job: TrainingJob) -> Iterator[SpecIssue]:
    if job.data.preprocessing.completion_only_loss and job.data.dataset_schema is DataSchema.TEXT:
        yield SpecIssue(
            "data.preprocessing.completion_only_loss",
            "raw text has no completion to isolate",
            "invalid_option",
        )


def _pretraining_starts_from_config(job: TrainingJob) -> Iterator[SpecIssue]:
    from_config = isinstance(job.model, ConfigModel)
    pretraining = job.training.objective.type == "pretrain"
    if pretraining and not from_config:
        yield SpecIssue(
            "model.source", "pretrain initializes new weights and needs source: config", "conflict"
        )
    if from_config and not pretraining:
        yield SpecIssue(
            "training.objective",
            "a model built from config has random weights; use the pretrain objective",
            "conflict",
        )
    if from_config and job.training.adapter.enabled:
        yield SpecIssue(
            "training.adapter.type", "pretraining trains all weights; use none", "conflict"
        )
    if from_config and job.tokenizer.path is None:
        yield SpecIssue(
            "tokenizer.path",
            "a model built from config has no tokenizer of its own; set tokenizer.path",
            "missing_dependency",
        )


def _quantization_needs_adapter(job: TrainingJob) -> Iterator[SpecIssue]:
    if job.model.quantization.enabled and not job.training.adapter.enabled:
        yield SpecIssue(
            "model.quantization.method",
            "quantized weights cannot be trained directly; enable an adapter (QLoRA)",
            "conflict",
        )


def _precision_matches_dtype(job: TrainingJob) -> Iterator[SpecIssue]:
    if job.training.precision is Precision.FP16 and job.model.dtype is DType.BFLOAT16:
        yield SpecIssue(
            "training.precision",
            "fp16 mixed precision with bfloat16 weights is unsupported; use bf16 or float16",
            "conflict",
        )
    if job.training.precision is Precision.BF16 and job.model.dtype is DType.FLOAT16:
        yield SpecIssue(
            "training.precision",
            "bf16 mixed precision with float16 weights is unsupported; use fp16 or bfloat16",
            "conflict",
        )


def _distribution_matches_resources(job: TrainingJob) -> Iterator[SpecIssue]:
    resources = job.resources
    strategy = resources.distribution
    if strategy is Distribution.NONE and resources.world_size > 1:
        yield SpecIssue(
            "resources.distribution",
            f"{resources.world_size} GPUs requested but distribution is none",
            "conflict",
        )
    if resources.gpus_per_node == 0 and strategy in {Distribution.FSDP, Distribution.DEEPSPEED}:
        yield SpecIssue("resources.distribution", f"{strategy} requires GPUs", "conflict")
    if resources.fsdp is not None and strategy is not Distribution.FSDP:
        yield SpecIssue("resources.fsdp", "set only when distribution is fsdp", "unused_section")
    if resources.deepspeed is not None and strategy is not Distribution.DEEPSPEED:
        yield SpecIssue(
            "resources.deepspeed", "set only when distribution is deepspeed", "unused_section"
        )
    deepspeed = resources.deepspeed
    if deepspeed is not None and deepspeed.offload_parameters and deepspeed.stage != 3:
        yield SpecIssue(
            "resources.deepspeed.offload_parameters", "requires ZeRO stage 3", "conflict"
        )
    if resources.nodes > 1 and resources.target == "local":
        yield SpecIssue("resources.nodes", "the local target has a single node", "conflict")


def _evaluation_needs_validation_data(job: TrainingJob) -> Iterator[SpecIssue]:
    has_validation = job.data.validation.enabled
    if job.evaluation.enabled and not has_validation:
        yield SpecIssue(
            "evaluation.strategy",
            "evaluation needs data.validation.split_ratio or data.validation.sources",
            "missing_dependency",
        )
    monitored = [
        ("checkpointing.keep_best.metric", job.checkpointing.keep_best),
        ("early_stopping.metric", job.early_stopping),
    ]
    for path, section in monitored:
        if (
            section is not None
            and section.metric.startswith("eval_")
            and not job.evaluation.enabled
        ):
            yield SpecIssue(path, f"{section.metric} requires evaluation", "missing_dependency")


def _exports_match_adapter(job: TrainingJob) -> Iterator[SpecIssue]:
    for index, export in enumerate(job.output.exports):
        needs_adapter = isinstance(export, AdapterExport | MergedExport)
        if needs_adapter and job.training.adapter.type is AdapterType.NONE:
            yield SpecIssue(
                f"output.exports[{index}].type",
                f"{export.type} export requires an adapter; full fine-tuning saves full weights",
                "conflict",
            )


def _remote_code_warning(job: TrainingJob) -> Iterator[SpecIssue]:
    if job.model.trust_remote_code:
        yield SpecIssue(
            "model.trust_remote_code",
            "the model's own Python code will run on the compute target",
            "remote_code",
            Severity.WARNING,
        )
    if job.model.hub_kernels:
        yield SpecIssue(
            "model.hub_kernels",
            "compiled kernels downloaded from the Hub will run on the compute target",
            "remote_code",
            Severity.WARNING,
        )


RULES: tuple[Rule, ...] = (
    _objective_matches_schema,
    _column_mapping_uses_schema_fields,
    _completion_loss_needs_prompts,
    _pretraining_starts_from_config,
    _quantization_needs_adapter,
    _precision_matches_dtype,
    _distribution_matches_resources,
    _evaluation_needs_validation_data,
    _exports_match_adapter,
    _remote_code_warning,
)


def check(job: TrainingJob) -> list[SpecIssue]:
    return [issue for rule in RULES for issue in rule(job)]
