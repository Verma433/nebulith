import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from nebulith.plugins.api import TrainingContext
from nebulith.plugins.engines._external import (
    ExternalEngine,
    Parsed,
    common_issues,
    data_parallel_size,
)
from nebulith.spec.checkpointing import CheckpointStrategy
from nebulith.spec.issues import SpecIssue
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import ConfigModel
from nebulith.spec.training import LrScheduler, Precision

ENGINE = "megatron"
_ITERATION_FOLDER = re.compile(r"^iter_(\d+)$")
_ITERATION = re.compile(r"iteration\s+(\d+)\s*/\s*\d+")
_METRICS = {
    "lm loss": "loss",
    "learning rate": "learning_rate",
    "grad norm": "grad_norm",
    "elapsed time per iteration (ms)": "step_time_ms",
    "throughput per GPU (TFLOP/s/GPU)": "tflops_per_gpu",
}
_DECAY = {
    LrScheduler.LINEAR: "linear",
    LrScheduler.COSINE: "cosine",
    LrScheduler.CONSTANT: "constant",
    LrScheduler.CONSTANT_WITH_WARMUP: "constant",
    LrScheduler.WARMUP_STABLE_DECAY: "WSD",
}
_PRECISION_FLAGS = {Precision.BF16: ["--bf16"], Precision.FP16: ["--fp16"], Precision.FP32: []}


class MegatronOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    megatron_path: str = Field(description="Megatron-LM checkout on the target.")
    script: str = Field(default="pretrain_gpt.py", description="Training script in the checkout.")
    data_path: list[str] = Field(
        default_factory=list[str],
        description="Prefixes of preprocessed .bin and .idx files; data.train paths when empty.",
    )
    tokenizer_type: str = "HuggingFaceTokenizer"
    tensor_model_parallel_size: int = Field(default=1, ge=1)
    pipeline_model_parallel_size: int = Field(default=1, ge=1)
    sequence_parallel: bool = False
    use_distributed_optimizer: bool = True
    arguments: list[str] = Field(
        default_factory=list[str], description="Further command-line arguments, appended last."
    )


class MegatronEngine(ExternalEngine):
    description = "NVIDIA Megatron-LM pretraining with tensor, pipeline and data parallelism."
    Options: ClassVar[type[BaseModel] | None] = MegatronOptions
    artifact_kind: ClassVar[str] = ENGINE

    def check(self, job: TrainingJob, options: Any) -> Iterable[SpecIssue]:
        del options
        issues = common_issues(job, ENGINE, frozenset({"pretrain"}))
        if job.resources.gpus_per_node == 0:
            issues.append(
                SpecIssue("resources.gpus_per_node", "Megatron-LM needs GPUs", "conflict")
            )
        if job.training.precision not in _PRECISION_FLAGS:
            issues.append(
                SpecIssue(
                    "training.precision", "Megatron-LM trains in bf16, fp16 or fp32", "conflict"
                )
            )
        if job.training.hyperparameters.lr_scheduler not in _DECAY:
            issues.append(
                SpecIssue(
                    "training.hyperparameters.lr_scheduler",
                    f"Megatron-LM decays with {', '.join(sorted(str(s) for s in _DECAY))}",
                    "conflict",
                )
            )
        if job.tokenizer.path is None:
            issues.append(
                SpecIssue("tokenizer.path", "Megatron-LM needs a tokenizer", "missing_dependency")
            )
        if job.data.validation.enabled:
            issues.append(
                SpecIssue(
                    "data.validation",
                    "Megatron-LM splits its preprocessed data itself; use arguments --split",
                    "conflict",
                )
            )
        return issues

    def command(self, context: TrainingContext) -> tuple[list[str], str | None, Path | None]:
        settings: MegatronOptions = context.options
        script = Path(settings.megatron_path).expanduser() / settings.script
        return megatron_arguments(context, settings), None, script

    def parse_line(self, line: str) -> Parsed:
        return parse_megatron_line(line)

    def checkpoints(self, context: TrainingContext) -> dict[int, Path]:
        if not context.checkpoints.is_dir():
            return {}
        found: dict[int, Path] = {}
        for folder in context.checkpoints.iterdir():
            match = _ITERATION_FOLDER.match(folder.name)
            if match and folder.is_dir():
                found[int(match.group(1))] = folder
        return found


def model_arguments(config: Mapping[str, Any]) -> list[str]:
    """Megatron-LM's model flags for a Hugging Face Llama-style configuration."""
    heads = int(config["num_attention_heads"])
    groups = int(config.get("num_key_value_heads", heads))
    arguments = [
        "--num-layers", str(config["num_hidden_layers"]),
        "--hidden-size", str(config["hidden_size"]),
        "--ffn-hidden-size", str(config["intermediate_size"]),
        "--num-attention-heads", str(heads),
        "--max-position-embeddings", str(config["max_position_embeddings"]),
        "--normalization", "RMSNorm",
        "--norm-epsilon", str(config.get("rms_norm_eps", 1e-5)),
        "--position-embedding-type", "rope",
        "--rotary-base", str(int(config.get("rope_theta", 10000))),
        "--swiglu",
        "--disable-bias-linear",
    ]  # fmt: skip
    if groups != heads:
        arguments += ["--group-query-attention", "--num-query-groups", str(groups)]
    if not config.get("tie_word_embeddings", False):
        arguments.append("--untie-embeddings-and-output-weights")
    return arguments


def megatron_arguments(context: TrainingContext, settings: MegatronOptions) -> list[str]:
    job = context.job
    hp, checkpointing = job.training.hyperparameters, job.checkpointing
    steps = hp.max_steps or 1
    warmup = hp.warmup_steps if hp.warmup_steps is not None else round(hp.warmup_ratio * steps)
    model_parallel = settings.tensor_model_parallel_size * settings.pipeline_model_parallel_size
    replicas = data_parallel_size(job, model_parallel)
    interval = checkpointing.every if checkpointing.strategy is CheckpointStrategy.STEPS else steps
    folder = str(context.checkpoints)
    arguments = [
        *model_arguments(_model_config(job)),
        "--seq-length", str(job.data.preprocessing.max_seq_length),
        "--micro-batch-size", str(hp.per_device_batch_size),
        "--global-batch-size",
        str(hp.per_device_batch_size * hp.gradient_accumulation_steps * replicas),
        "--train-iters", str(steps),
        "--lr", str(hp.learning_rate),
        "--min-lr", "0.0",
        "--lr-decay-style", _DECAY.get(hp.lr_scheduler, "cosine"),
        "--lr-warmup-iters", str(warmup),
        "--weight-decay", str(hp.weight_decay),
        "--clip-grad", str(hp.max_grad_norm),
        "--seed", str(hp.seed),
        "--tensor-model-parallel-size", str(settings.tensor_model_parallel_size),
        "--pipeline-model-parallel-size", str(settings.pipeline_model_parallel_size),
        "--tokenizer-type", settings.tokenizer_type,
        "--tokenizer-model", job.tokenizer.path or "",
        "--data-path", *(settings.data_path or [source.path for source in job.data.train]),
        "--split", "100,0,0",
        "--save", folder,
        "--load", folder,
        "--save-interval", str(interval),
        "--log-interval", str(job.tracking.log_every),
        "--eval-iters", "0",
        "--eval-interval", str(steps + 1),
        *_PRECISION_FLAGS.get(job.training.precision, []),
    ]  # fmt: skip
    if job.training.memory.gradient_checkpointing:
        arguments += ["--recompute-granularity", "selective"]
    if settings.sequence_parallel:
        arguments.append("--sequence-parallel")
    if settings.use_distributed_optimizer:
        arguments.append("--use-distributed-optimizer")
    return [*arguments, *settings.arguments]


def parse_megatron_line(line: str) -> Parsed:
    """The iteration and metrics of a Megatron-LM training log line."""
    iteration = _ITERATION.search(line)
    if iteration is None or "lm loss" not in line:
        return None
    values: dict[str, float] = {}
    for part in line.split("|"):
        name, _, value = part.partition(":")
        metric = _METRICS.get(name.strip())
        if metric is None:
            continue
        try:
            values[metric] = float(value.strip())
        except ValueError:
            continue
    return int(iteration.group(1)), values


def _model_config(job: TrainingJob) -> dict[str, Any]:
    model = job.model
    if not isinstance(model, ConfigModel):
        return {}
    config: Any = model.config
    if isinstance(config, str):
        config = json.loads(Path(config).expanduser().read_text(encoding="utf-8"))
    return dict(config) | dict(model.overrides)
