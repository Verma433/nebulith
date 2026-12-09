# pyright: reportPrivateImportUsage=false
import inspect
from pathlib import Path
from typing import Any, cast

from transformers import (
    DataCollatorForSeq2Seq,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from trl import (
    DPOConfig,
    DPOTrainer,
    GRPOConfig,
    GRPOTrainer,
    KTOConfig,
    KTOTrainer,
    RewardConfig,
    RewardTrainer,
    RLOOConfig,
    RLOOTrainer,
    SFTConfig,
    SFTTrainer,
)

from nebulith.engine.data import AnyDataset, column_names
from nebulith.engine.errors import UnsupportedFeatureError
from nebulith.engine.media import (
    MediaChatCollator,
    SpeechCollator,
    check_media_support,
    transcript_limit,
)
from nebulith.engine.models import TrainableModel, load_reward_model
from nebulith.engine.rewards import reward_functions, reward_weights
from nebulith.engine.trackers import reporters
from nebulith.spec.checkpointing import CheckpointStrategy
from nebulith.spec.data import DataSchema
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import ModelArchitecture
from nebulith.spec.resources import DeepSpeed, Distribution, Fsdp
from nebulith.spec.training import (
    ContinuedPretrain,
    Dpo,
    Grpo,
    Kto,
    Orpo,
    Precision,
    Pretrain,
    RewardModeling,
    Rloo,
    Sft,
    Simpo,
)

MEDIA_CHAT_ARCHITECTURES = frozenset({ModelArchitecture.VISION, ModelArchitecture.MULTIMODAL})


def build_trainer(
    job: TrainingJob,
    model: TrainableModel,
    tokenizer: PreTrainedTokenizerBase,
    train: AnyDataset,
    evaluation: AnyDataset | None,
    *,
    output_dir: Path,
    callbacks: list[TrainerCallback],
    processor: ProcessorMixin | None = None,
) -> Trainer:
    architecture = job.model.architecture
    if architecture is ModelArchitecture.SEQ2SEQ:
        return _seq2seq_trainer(
            job, model, tokenizer, train, evaluation, output_dir=output_dir, callbacks=callbacks
        )
    if processor is not None and architecture in MEDIA_CHAT_ARCHITECTURES:
        return _media_chat_trainer(
            job, model, processor, train, evaluation, output_dir=output_dir, callbacks=callbacks
        )
    if processor is not None and architecture is ModelArchitecture.SPEECH:
        return _speech_trainer(
            job, model, processor, train, evaluation, output_dir=output_dir, callbacks=callbacks
        )
    config_cls, trainer_cls, specific = _objective(job)
    arguments = training_arguments(job, output_dir) | specific
    config = config_cls(**_accepted(config_cls, arguments))
    extra: dict[str, Any] = {}
    if isinstance(job.training.objective, Grpo | Rloo):
        extra = _rewards(job, job.training.objective)
    return trainer_cls(
        model=model,
        args=config,
        train_dataset=cast("Any", train),
        eval_dataset=cast("Any", evaluation),
        processing_class=processor or tokenizer,
        callbacks=callbacks,
        **extra,
    )


def tokenize_pairs(
    dataset: AnyDataset, tokenizer: PreTrainedTokenizerBase, max_length: int
) -> AnyDataset:
    """Prompt as the encoder input and completion as the decoder labels."""

    def encode(row: dict[str, Any]) -> dict[str, Any]:
        inputs = tokenizer(str(row["prompt"]), max_length=max_length, truncation=True)
        labels = tokenizer(
            text_target=str(row["completion"]), max_length=max_length, truncation=True
        )
        return {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "labels": labels["input_ids"],
        }

    return dataset.map(encode, remove_columns=column_names(dataset))


def _seq2seq_trainer(
    job: TrainingJob,
    model: TrainableModel,
    tokenizer: PreTrainedTokenizerBase,
    train: AnyDataset,
    evaluation: AnyDataset | None,
    *,
    output_dir: Path,
    callbacks: list[TrainerCallback],
) -> Trainer:
    max_length = job.data.preprocessing.max_seq_length
    arguments = training_arguments(job, output_dir) | {"predict_with_generate": False}
    return Seq2SeqTrainer(
        model=cast("Any", model),
        args=Seq2SeqTrainingArguments(**_accepted(Seq2SeqTrainingArguments, arguments)),
        train_dataset=cast("Any", tokenize_pairs(train, tokenizer, max_length)),
        eval_dataset=cast(
            "Any",
            None if evaluation is None else tokenize_pairs(evaluation, tokenizer, max_length),
        ),
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=cast("Any", model)),
        callbacks=callbacks,
    )


def _media_chat_trainer(
    job: TrainingJob,
    model: TrainableModel,
    processor: ProcessorMixin,
    train: AnyDataset,
    evaluation: AnyDataset | None,
    *,
    output_dir: Path,
    callbacks: list[TrainerCallback],
) -> Trainer:
    """Chats with images, audio or videos, batched by Nebulith and scored by the model's loss."""
    preprocessing = job.data.preprocessing
    check_media_support(processor, column_names(train))
    collator = MediaChatCollator(
        processor,
        max_length=preprocessing.max_seq_length,
        video_frames=job.data.media.video_frames,
        completion_only=preprocessing.completion_only_loss,
    )
    arguments = training_arguments(job, output_dir) | {"remove_unused_columns": False}
    return Trainer(
        model=cast("Any", model),
        args=TrainingArguments(**_accepted(TrainingArguments, arguments)),
        train_dataset=cast("Any", train),
        eval_dataset=cast("Any", evaluation),
        processing_class=processor,
        data_collator=collator,
        callbacks=callbacks,
    )


def _speech_trainer(
    job: TrainingJob,
    model: TrainableModel,
    processor: ProcessorMixin,
    train: AnyDataset,
    evaluation: AnyDataset | None,
    *,
    output_dir: Path,
    callbacks: list[TrainerCallback],
) -> Trainer:
    """Recordings and transcripts for speech recognizers such as Whisper."""
    start = getattr(model.config, "decoder_start_token_id", None)
    collator = SpeechCollator(
        processor,
        max_length=transcript_limit(model.config, job.data.preprocessing.max_seq_length),
        decoder_start_token_id=start if isinstance(start, int) else None,
    )
    arguments = training_arguments(job, output_dir) | {
        "predict_with_generate": False,
        "remove_unused_columns": False,
        "include_num_input_tokens_seen": False,
    }
    return Seq2SeqTrainer(
        model=cast("Any", model),
        args=Seq2SeqTrainingArguments(**_accepted(Seq2SeqTrainingArguments, arguments)),
        train_dataset=cast("Any", train),
        eval_dataset=cast("Any", evaluation),
        processing_class=processor,
        data_collator=collator,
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
        "full_determinism": hp.full_determinism,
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
        "report_to": reporters(job),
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
        case RewardModeling(center_rewards_coefficient=coefficient):
            return (
                RewardConfig,
                RewardTrainer,
                {"max_length": max_length, "center_rewards_coefficient": coefficient},
            )
        case Grpo() | Rloo() as objective:
            return _reinforcement(job, objective)


def _rewards(job: TrainingJob, objective: Grpo | Rloo) -> dict[str, Any]:
    functions: list[Any] = []
    processing: list[PreTrainedTokenizerBase | None] = []
    for index, reward in enumerate(reward_functions(objective.rewards)):
        if isinstance(reward, str):
            model, tokenizer = load_reward_model(job, reward, f"{index}_model")
            functions.append(model)
            processing.append(tokenizer)
        else:
            functions.append(reward)
            processing.append(None)
    return {"reward_funcs": functions, "reward_processing_classes": processing}


def _reinforcement(
    job: TrainingJob, objective: Grpo | Rloo
) -> tuple[type[Any], type[Trainer], dict[str, Any]]:
    hp = job.training.hyperparameters
    specific: dict[str, Any] = {
        "num_generations": objective.num_generations,
        "max_completion_length": objective.max_completion_length,
        "temperature": objective.temperature,
        "top_p": objective.top_p,
        "beta": objective.beta,
        "epsilon": objective.epsilon,
        "num_iterations": objective.num_iterations,
        "reward_weights": reward_weights(objective.rewards),
        "per_device_eval_batch_size": hp.per_device_batch_size * hp.gradient_accumulation_steps,
    }
    if isinstance(objective, Grpo):
        specific |= {"loss_type": objective.loss_type, "scale_rewards": objective.scale_rewards}
        return GRPOConfig, GRPOTrainer, specific
    return RLOOConfig, RLOOTrainer, specific


def _distribution(job: TrainingJob) -> dict[str, Any]:
    resources = job.resources
    match resources.effective_distribution:
        case Distribution.FSDP:
            fsdp = resources.fsdp or Fsdp()
            options = [fsdp.sharding.value, "auto_wrap", *(["offload"] if fsdp.cpu_offload else [])]
            config: dict[str, Any] = (
                {"min_num_params": 100_000_000}
                if fsdp.auto_wrap == "size"
                else {"auto_wrap_policy": "TRANSFORMER_BASED_WRAP"}
            )
            sharded = job.checkpointing.sharded is not False
            config["state_dict_type"] = "SHARDED_STATE_DICT" if sharded else "FULL_STATE_DICT"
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


def _accepted(config_cls: type[Any], arguments: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(config_cls.__init__).parameters
    return {key: value for key, value in arguments.items() if key in parameters}
