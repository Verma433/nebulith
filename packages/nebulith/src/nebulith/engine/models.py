import json
import os
from pathlib import Path
from typing import Any

import torch
from peft import (
    IA3Config,
    LoraConfig,
    PeftConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
)

from nebulith.data.tokenizer import configure_tokenizer, model_source, resolve_chat_template
from nebulith.data.tokenizer import load_tokenizer as shared_load_tokenizer
from nebulith.data.weights import quantization_config, torch_dtype
from nebulith.engine.errors import EngineError
from nebulith.engine.media import apply_transcription
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import ConfigModel, ModelArchitecture
from nebulith.spec.training import Adapter, AdapterType

TrainableModel = PreTrainedModel | PeftModel


def model_class(job: TrainingJob) -> Any:
    if is_reward_model(job):
        return AutoModelForSequenceClassification
    match job.model.architecture:
        case ModelArchitecture.SEQ2SEQ:
            return AutoModelForSeq2SeqLM
        case ModelArchitecture.VISION:
            return AutoModelForImageTextToText
        case ModelArchitecture.MULTIMODAL:
            return AutoModelForMultimodalLM
        case ModelArchitecture.SPEECH:
            return AutoModelForSpeechSeq2Seq
        case ModelArchitecture.CAUSAL:
            return AutoModelForCausalLM


def is_reward_model(job: TrainingJob) -> bool:
    return job.training.objective.type == "reward"


def head_arguments(job: TrainingJob) -> dict[str, Any]:
    """A reward model scores a sequence with a single output."""
    return {"num_labels": 1} if is_reward_model(job) else {}


def load_reward_model(
    job: TrainingJob, path: str, name: str
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """A reward model and its tokenizer, named for its logged reward metrics."""
    trust = job.model.trust_remote_code
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=1, dtype=torch_dtype(job.model.dtype), trust_remote_code=trust
    )
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=trust)
    model.config.name_or_path = name
    return model, tokenizer


def pretrained_source(job: TrainingJob) -> tuple[str, dict[str, Any]]:
    resolved = model_source(job.model)
    if resolved is None:
        raise EngineError("a model built from config has no pretrained weights")
    return resolved


def load_tokenizer(job: TrainingJob) -> PreTrainedTokenizerBase:
    return shared_load_tokenizer(
        job.model, job.tokenizer, truncation_side=job.data.preprocessing.truncation_side
    )


PROCESSOR_ARCHITECTURES = frozenset(
    {ModelArchitecture.VISION, ModelArchitecture.MULTIMODAL, ModelArchitecture.SPEECH}
)


def load_processor(job: TrainingJob) -> ProcessorMixin | None:
    """The processor of a vision, multimodal or speech model; None for text-only models."""
    architecture = job.model.architecture
    if architecture not in PROCESSOR_ARCHITECTURES:
        return None
    source, kwargs = pretrained_source(job)
    if job.tokenizer.path:
        source, kwargs = job.tokenizer.path, {"trust_remote_code": job.model.trust_remote_code}
    processor = AutoProcessor.from_pretrained(source, **kwargs)
    if not isinstance(processor, ProcessorMixin):
        raise EngineError(f"{source} has no processor; is it a {architecture} model?")
    if architecture is ModelArchitecture.SPEECH and not hasattr(processor, "feature_extractor"):
        raise EngineError(f"the processor of {source} has no feature extractor for audio")
    tokenizer = getattr(processor, "tokenizer", None)
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise EngineError(f"the processor of {source} has no tokenizer")
    configure_tokenizer(
        tokenizer, job.tokenizer, truncation_side=job.data.preprocessing.truncation_side
    )
    if job.tokenizer.chat_template:
        processor.chat_template = resolve_chat_template(job.tokenizer.chat_template)
    if architecture is ModelArchitecture.SPEECH:
        apply_transcription(job.data.transcription, tokenizer, None)
    return processor


def load_model(job: TrainingJob, tokenizer: PreTrainedTokenizerBase) -> TrainableModel:
    spec = job.model
    kwargs: dict[str, Any] = {
        "dtype": torch_dtype(spec.dtype),
        "attn_implementation": spec.attn_implementation.value,
        "trust_remote_code": spec.trust_remote_code,
    }
    if isinstance(spec, ConfigModel):
        config = _model_config(spec)
        _match_tokenizer(spec, config, tokenizer)
        if config.vocab_size < len(tokenizer):
            raise EngineError(
                f"config vocab_size {config.vocab_size} is smaller than the tokenizer "
                f"vocabulary ({len(tokenizer)})"
            )
        model = model_class(job).from_config(config, **kwargs)
    else:
        source, source_kwargs = pretrained_source(job)
        kwargs |= source_kwargs | head_arguments(job) | {"use_kernels": spec.hub_kernels}
        if spec.quantization.enabled:
            kwargs["quantization_config"] = quantization_config(spec.quantization)
            kwargs["device_map"] = {"": _local_device()}
        model = model_class(job).from_pretrained(source, **kwargs)

    text_config = model.config.get_text_config()
    if getattr(text_config, "pad_token_id", None) is None:
        text_config.pad_token_id = tokenizer.pad_token_id
    if spec.architecture is ModelArchitecture.SPEECH:
        apply_transcription(job.data.transcription, tokenizer, model.generation_config)
    return _attach_adapter(job, model)


def peft_config(
    adapter: Adapter, architecture: ModelArchitecture, *, reward: bool = False
) -> PeftConfig:
    targets = adapter.target_modules
    task: str | None
    if reward:
        task = "SEQ_CLS"
    elif architecture is ModelArchitecture.SEQ2SEQ:
        task = "SEQ_2_SEQ_LM"
    elif architecture is ModelArchitecture.SPEECH:
        task = None
    else:
        task = "CAUSAL_LM"
    if adapter.type is AdapterType.IA3:
        return IA3Config(
            task_type=task, target_modules=None if targets == "all-linear" else targets
        )
    return LoraConfig(
        task_type=task,
        r=adapter.r,
        lora_alpha=adapter.alpha,
        lora_dropout=adapter.dropout,
        target_modules=targets,
        use_rslora=adapter.use_rslora,
        use_dora=adapter.type is AdapterType.DORA,
        bias="none",
    )


def parameter_counts(model: torch.nn.Module) -> tuple[int, int]:
    if isinstance(model, PeftModel):
        trainable, total = model.get_nb_trainable_parameters()
        return total, trainable
    total = trainable = 0
    for parameter in model.parameters():
        total += parameter.numel()
        if parameter.requires_grad:
            trainable += parameter.numel()
    return total, trainable


def _attach_adapter(job: TrainingJob, model: PreTrainedModel) -> TrainableModel:
    adapter = job.training.adapter
    if not adapter.enabled:
        return model
    if job.model.quantization.enabled:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=job.training.memory.gradient_checkpointing,
            activation_checkpointing_kwargs={"use_reentrant": False},
        )
    config = peft_config(adapter, job.model.architecture, reward=is_reward_model(job))
    return get_peft_model(model, config)


def _match_tokenizer(
    spec: ConfigModel, config: PretrainedConfig, tokenizer: PreTrainedTokenizerBase
) -> None:
    """A new model takes its vocabulary size and special token IDs from its tokenizer."""
    declared = _raw_config(spec)
    if "vocab_size" not in declared:
        config.vocab_size = len(tokenizer)
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        value = getattr(tokenizer, name, None)
        if value is not None and name not in declared:
            setattr(config, name, value)


def _raw_config(spec: ConfigModel) -> dict[str, Any]:
    raw: dict[str, Any] = (
        dict(spec.config)
        if isinstance(spec.config, dict)
        else json.loads(Path(spec.config).read_text(encoding="utf-8"))
    )
    return raw | spec.overrides


def _model_config(spec: ConfigModel) -> PretrainedConfig:
    raw = _raw_config(spec)
    model_type = raw.pop("model_type", None)
    if not model_type:
        raise EngineError("model config must contain model_type")
    return AutoConfig.for_model(model_type, **raw)


def _local_device() -> int | str:
    return int(os.environ.get("LOCAL_RANK", "0")) if torch.cuda.is_available() else "cpu"
