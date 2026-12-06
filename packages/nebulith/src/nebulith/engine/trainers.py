# pyright: reportPrivateImportUsage=false
import inspect
from pathlib import Path
from typing import Any

from datasets import Dataset
from transformers import PreTrainedTokenizerBase, Trainer, TrainerCallback
from trl import DPOConfig, DPOTrainer, KTOConfig, KTOTrainer, SFTConfig, SFTTrainer

from nebulith.engine.errors import UnsupportedFeatureError
from nebulith.engine.models import TrainableModel
from nebulith.spec.checkpointing import CheckpointStrategy
from nebulith.spec.data import DataSchema
from nebulith.spec.job import TrainingJob
from nebulith.spec.resources import DeepSpeed, Distribution, Fsdp
from nebulith.spec.training import (
    ContinuedPretrain,
    Dpo,
    Kto,
    Orpo,
    Precision,
    Pretrain,
    Sft,
    Simpo,
)


def build_trainer(
    job: TrainingJob,
    model: TrainableModel,
    tokenizer: PreTrainedTokenizerBase,
    train: Dataset,
    evaluation: Dataset | None,
    *,
    output_dir: Path,
    callbacks: list[TrainerCallback],
) -> Trainer:
    config_cls, trainer_cls, specific = _objective(job)
    arguments = training_arguments(job, output_dir) | specific
    config = config_cls(**_accepted(config_cls, arguments))
    return trainer_cls(
        model=model,
        args=config,
        train_dataset=train,
        eval_dataset=evaluation,
        processing_class=tokenizer,
        callbacks=callbacks,
    )


def training_arguments(job: TrainingJob, output_dir: Path) -> dict[str, Any]:
    hp, training = job.training.hyperparameters, job.training
    evaluation, checkpointing = job.evaluation, job.checkpointing
    if training.precision is Precision.FP8:
        raise UnsupportedFeatureError("fp8 training is not supported yet; use bf16")

    save_strategy = (
        "steps" if checkpointing.strategy is CheckpointStrategy.MINUTES else checkpointing.strategy
    )
    arguments: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": hp.epochs,
        "max_steps": hp.max_steps or -1,
        "learning_rate": hp.learning_rate,
        "lr_scheduler_type": hp.lr_scheduler.value,
        "warmup_steps": hp.warmup_steps if hp.warmup_steps is not None else hp.warmup_ratio,
        "optim": hp.optimizer.value,
        "weight_decay": hp.weight_decay,
        "per_device_train_batch_size": hp.per_device_batch_size,
        "per_device_eval_batch_size": hp.per_device_batch_size,
        "gradient_accumulation_steps": hp.gradient_accumulation_steps,
        "max_grad_norm": hp.max_grad_norm,
        "seed": hp.seed,
        "data_seed": job.data.preprocessing.shuffle_seed,
        "bf16": training.precision is Precision.BF16,
        "fp16": training.precision is Precision.FP16,
        "activation_checkpointing": training.memory.gradient_checkpointing,
        "activation_checkpointing_kwargs": {"use_reentrant": False},
        "eval_strategy": evaluation.strategy.value,
        "eval_steps": evaluation.every,
        "save_strategy": str(save_strategy),
        "save_steps": checkpointing.every
        if checkpointing.strategy is CheckpointStrategy.STEPS
        else 10**12,
        "save_total_limit": checkpointing.keep_last,
        "logging_steps": job.tracking.log_every,
        "logging_first_step": True,
        "report_to": _reporters(job),
        "include_num_input_tokens_seen": True,
        "disable_tqdm": True,
        "dataloader_num_workers": 0,
        "use_cpu": job.resources.gpus_per_node == 0,
        "ddp_find_unused_parameters": False if training.adapter.enabled else None,
    }
    if checkpointing.keep_best is not None:
        arguments["metric_for_best_model"] = checkpointing.keep_best.metric
        arguments["greater_is_better"] = checkpointing.keep_best.mode == "max"
    return arguments | _distribution(job)


def _objective(job: TrainingJob) -> tuple[type[Any], type[Trainer], dict[str, Any]]:
    preprocessing = job.data.preprocessing
    max_length = preprocessing.max_seq_length
    match job.training.objective:
        case Pretrain() | ContinuedPretrain() | Sft():
            return (
                SFTConfig,
                SFTTrainer,
                {
                    "max_length": max_length,
                    "packing": preprocessing.packing,
                    "completion_only_loss": preprocessing.completion_only_loss
                    and job.data.dataset_schema is not DataSchema.TEXT,
                    "dataset_text_field": "text",
                    "dataset_num_proc": preprocessing.num_proc,
                },
            )
        case Dpo(beta=beta, loss_type=loss_type):
            return (
                DPOConfig,
                DPOTrainer,
                {"beta": beta, "loss_type": [loss_type], "max_length": max_length},
            )
        case Kto(beta=beta, desirable_weight=desirable, undesirable_weight=undesirable):
            return (
                KTOConfig,
                KTOTrainer,
                {
                    "beta": beta,
                    "desirable_weight": desirable,
                    "undesirable_weight": undesirable,
                    "max_length": max_length,
                },
            )
        case Orpo(beta=beta):
            from trl.experimental.orpo import ORPOConfig, ORPOTrainer  # noqa: PLC0415

            return ORPOConfig, ORPOTrainer, {"beta": beta, "max_length": max_length}
        case Simpo(beta=beta, gamma_beta_ratio=ratio):
            from trl.experimental.cpo import CPOConfig, CPOTrainer  # noqa: PLC0415

            return (
                CPOConfig,
                CPOTrainer,
                {
                    "loss_type": "simpo",
                    "cpo_alpha": 0.0,
                    "beta": beta,
                    "simpo_gamma": ratio * beta,
                    "max_length": max_length,
                },
            )


def _distribution(job: TrainingJob) -> dict[str, Any]:
    resources = job.resources
    match resources.effective_distribution:
        case Distribution.FSDP:
            fsdp = resources.fsdp or Fsdp()
            options = [fsdp.sharding.value, "auto_wrap", *(["offload"] if fsdp.cpu_offload else [])]
            config = (
                {"min_num_params": 100_000_000}
                if fsdp.auto_wrap == "size"
                else {"auto_wrap_policy": "TRANSFORMER_BASED_WRAP"}
            )
            return {"fsdp": " ".join(options), "fsdp_config": config}
        case Distribution.DEEPSPEED:
            return {"deepspeed": _deepspeed_config(resources.deepspeed or DeepSpeed())}
        case Distribution.NONE | Distribution.DDP | Distribution.AUTO:
            if job.training.memory.cpu_offload:
                return {"deepspeed": _deepspeed_config(DeepSpeed(stage=2, offload_optimizer=True))}
            return {}


def _deepspeed_config(settings: DeepSpeed) -> dict[str, Any]:
    zero: dict[str, Any] = {"stage": settings.stage}
    if settings.offload_optimizer:
        zero["offload_optimizer"] = {"device": "cpu", "pin_memory": True}
    if settings.offload_parameters:
        zero["offload_param"] = {"device": "cpu", "pin_memory": True}
    return {
        "zero_optimization": zero,
        "bf16": {"enabled": "auto"},
        "fp16": {"enabled": "auto"},
        "train_micro_batch_size_per_gpu": "auto",
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": "auto",
    }


def _reporters(job: TrainingJob) -> list[str]:
    tracking = job.tracking
    reporters = ["tensorboard"] if tracking.tensorboard else []
    if tracking.mlflow is not None:
        reporters.append("mlflow")
    if tracking.wandb is not None:
        reporters.append("wandb")
    return reporters or ["none"]


def _accepted(config_cls: type[Any], arguments: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(config_cls.__init__).parameters
    return {key: value for key, value in arguments.items() if key in parameters}
