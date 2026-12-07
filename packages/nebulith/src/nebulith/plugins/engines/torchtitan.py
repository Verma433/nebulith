import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from nebulith.plugins.api import TrainingContext
from nebulith.plugins.engines._external import (
    ExternalEngine,
    Parsed,
    common_issues,
    data_parallel_size,
)
from nebulith.spec.checkpointing import CheckpointStrategy
from nebulith.spec.issues import Severity, SpecIssue
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import LocalModel
from nebulith.spec.resources import Distribution
from nebulith.spec.training import Precision

ENGINE = "torchtitan"
CONFIG_FILE = "torchtitan.toml"
_STEP_FOLDER = re.compile(r"^step-(\d+)$")
_FIELD = re.compile(r"(\w+):\s*(-?[\d.,]+(?:[eE][-+]?\d+)?)")
_METRICS = {
    "loss": "loss",
    "grad_norm": "grad_norm",
    "memory": "gpu_memory_gib",
    "tps": "tokens_per_second",
    "tflops": "tflops",
    "mfu": "mfu_percent",
}
_PRECISIONS = {Precision.BF16: "bfloat16", Precision.FP32: "float32"}


class TorchTitanOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(
        default="llama3", description="torchtitan model name, such as llama3 or qwen3."
    )
    flavor: str = Field(description="Model size from torchtitan's registry, such as 8B.")
    dataset: str = Field(default="c4", description="torchtitan dataset loader, such as c4.")
    hf_assets_path: str | None = Field(
        default=None, description="Tokenizer folder; tokenizer.path when empty."
    )
    data_parallel_shard_degree: int = Field(
        default=-1, description="FSDP degree; -1 uses the rest."
    )
    tensor_parallel_degree: int = Field(default=1, ge=1)
    pipeline_parallel_degree: int = Field(default=1, ge=1)
    context_parallel_degree: int = Field(default=1, ge=1)
    activation_checkpoint: Literal["none", "selective", "full"] = "selective"
    compile: bool = False
    module: str = Field(default="torchtitan.train", description="Module that starts training.")
    config: dict[str, dict[str, Any]] = Field(
        default_factory=dict[str, dict[str, Any]],
        description="Further TOML sections, merged over the generated ones.",
    )


class TorchTitanEngine(ExternalEngine):
    description = (
        "PyTorch-native pretraining at scale: FSDP2, tensor, pipeline and context parallel."
    )
    Options: ClassVar[type[BaseModel] | None] = TorchTitanOptions
    artifact_kind: ClassVar[str] = ENGINE

    def check(self, job: TrainingJob, options: Any) -> Iterable[SpecIssue]:
        settings: TorchTitanOptions = options
        issues = common_issues(job, ENGINE, frozenset({"pretrain", "continued_pretrain"}))
        if len(job.data.train) != 1 or job.data.validation.enabled:
            issues.append(
                SpecIssue(
                    "data.train",
                    "torchtitan reads one training dataset, through its dataset loader",
                    "conflict",
                )
            )
        if job.training.precision not in _PRECISIONS:
            issues.append(
                SpecIssue("training.precision", "torchtitan trains in bf16 or fp32", "conflict")
            )
        if job.resources.effective_distribution is Distribution.DEEPSPEED:
            issues.append(
                SpecIssue("resources.distribution", "torchtitan shards with FSDP2", "conflict")
            )
        if settings.hf_assets_path is None and job.tokenizer.path is None:
            issues.append(
                SpecIssue(
                    "tokenizer.path",
                    "torchtitan needs a tokenizer folder: tokenizer.path or hf_assets_path",
                    "missing_dependency",
                )
            )
        if job.training.objective.type == "pretrain":
            issues.append(
                SpecIssue(
                    "model",
                    "torchtitan builds the model from engine_options model and flavor; the "
                    "model section is not used for pretraining",
                    "unused_section",
                    Severity.WARNING,
                )
            )
        if job.training.objective.type == "continued_pretrain" and not isinstance(
            job.model, LocalModel
        ):
            issues.append(
                SpecIssue(
                    "model.source",
                    "continued pretraining with torchtitan loads local Hugging Face weights",
                    "conflict",
                )
            )
        return issues

    def command(self, context: TrainingContext) -> tuple[list[str], str | None, Path | None]:
        settings: TorchTitanOptions = context.options
        config = context.checkpoints.parent / CONFIG_FILE
        if context.primary:
            config.write_text(toml_document(torchtitan_config(context, settings)), encoding="utf-8")
        return ["--job.config_file", str(config)], settings.module, None

    def parse_line(self, line: str) -> Parsed:
        return parse_torchtitan_line(line)

    def checkpoints(self, context: TrainingContext) -> dict[int, Path]:
        if not context.checkpoints.is_dir():
            return {}
        found: dict[int, Path] = {}
        for folder in context.checkpoints.iterdir():
            match = _STEP_FOLDER.match(folder.name)
            if match and folder.is_dir():
                found[int(match.group(1))] = folder
        return found


def torchtitan_config(
    context: TrainingContext, settings: TorchTitanOptions
) -> dict[str, dict[str, Any]]:
    job = context.job
    hp, checkpointing = job.training.hyperparameters, job.checkpointing
    steps = hp.max_steps or 1
    warmup = hp.warmup_steps if hp.warmup_steps is not None else round(hp.warmup_ratio * steps)
    model_parallel = (
        settings.tensor_parallel_degree
        * settings.pipeline_parallel_degree
        * settings.context_parallel_degree
    )
    replicas = data_parallel_size(job, model_parallel)
    interval = checkpointing.every if checkpointing.strategy is CheckpointStrategy.STEPS else steps
    sections: dict[str, dict[str, Any]] = {
        "job": {"dump_folder": str(context.checkpoints.parent), "description": job.metadata.name},
        "model": {
            "name": settings.model,
            "flavor": settings.flavor,
            "hf_assets_path": settings.hf_assets_path or job.tokenizer.path or "",
        },
        "optimizer": {"name": "AdamW", "lr": hp.learning_rate, "weight_decay": hp.weight_decay},
        "lr_scheduler": {"warmup_steps": warmup},
        "training": {
            "local_batch_size": hp.per_device_batch_size,
            "global_batch_size": hp.per_device_batch_size
            * hp.gradient_accumulation_steps
            * replicas,
            "seq_len": job.data.preprocessing.max_seq_length,
            "max_norm": hp.max_grad_norm,
            "steps": steps,
            "dataset": settings.dataset,
            "dataset_path": job.data.train[0].path,
            "mixed_precision_param": _PRECISIONS.get(job.training.precision, "bfloat16"),
            "seed": hp.seed,
        },
        "parallelism": {
            "data_parallel_shard_degree": settings.data_parallel_shard_degree,
            "tensor_parallel_degree": settings.tensor_parallel_degree,
            "pipeline_parallel_degree": settings.pipeline_parallel_degree,
            "context_parallel_degree": settings.context_parallel_degree,
        },
        "checkpoint": {
            "enable": True,
            "folder": context.checkpoints.name,
            "interval": interval,
            "keep_latest_k": checkpointing.keep_last or 0,
            "last_save_model_only": True,
        },
        "activation_checkpoint": {"mode": settings.activation_checkpoint},
        "compile": {"enable": settings.compile},
        "metrics": {"log_freq": job.tracking.log_every},
    }
    if isinstance(job.model, LocalModel) and job.training.objective.type == "continued_pretrain":
        sections["checkpoint"] |= {"initial_load_path": job.model.path, "initial_load_in_hf": True}
    for name, values in settings.config.items():
        sections[name] = sections.get(name, {}) | values
    return sections


def parse_torchtitan_line(line: str) -> Parsed:
    """The step and metrics of a torchtitan training log line, such as `step: 10  loss: 7.2`."""
    fields = dict(_FIELD.findall(line))
    if "step" not in fields or "loss" not in fields:
        return None
    values = {
        name: float(fields[key].replace(",", "")) for key, name in _METRICS.items() if key in fields
    }
    return int(fields["step"].replace(",", "")), values


def toml_document(sections: Mapping[str, Mapping[str, Any]]) -> str:
    lines: list[str] = []
    for name, values in sections.items():
        lines.append(f"[{name}]")
        lines.extend(f"{key} = {_toml_value(value)}" for key, value in values.items())
        lines.append("")
    return "\n".join(lines)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"  # pyright: ignore[reportUnknownVariableType]
    text = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'
