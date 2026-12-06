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
    AutoTokenizer,
    BitsAndBytesConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from nebulith.engine.errors import EngineError
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import ConfigModel, DType, HubModel, LocalModel, Quantization
from nebulith.spec.secrets import secret_env_var
from nebulith.spec.training import Adapter, AdapterType

TrainableModel = PreTrainedModel | PeftModel

TORCH_DTYPES = {
    DType.FLOAT32: torch.float32,
    DType.FLOAT16: torch.float16,
    DType.BFLOAT16: torch.bfloat16,
}


def pretrained_source(job: TrainingJob) -> tuple[str, dict[str, Any]]:
    model = job.model
    common: dict[str, Any] = {"trust_remote_code": model.trust_remote_code}
    match model:
        case HubModel(id=repo_id, revision=revision, token=token):
            secret = os.environ.get(secret_env_var(token)) if token else None
            return repo_id, common | {"revision": revision, "token": secret}
        case LocalModel(path=path):
            return path, common
        case ConfigModel():
            raise EngineError("a model built from config has no pretrained weights")


def load_tokenizer(job: TrainingJob) -> PreTrainedTokenizerBase:
    settings = job.tokenizer
    if settings.path:
        source, kwargs = settings.path, {"trust_remote_code": job.model.trust_remote_code}
    else:
        source, kwargs = pretrained_source(job)
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    tokenizer.truncation_side = job.data.preprocessing.truncation_side
    if settings.chat_template:
        tokenizer.chat_template = _read_template(settings.chat_template)
    if settings.pad_token:
        tokenizer.pad_token = settings.pad_token
    elif tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(job: TrainingJob, tokenizer: PreTrainedTokenizerBase) -> TrainableModel:
    spec = job.model
    kwargs: dict[str, Any] = {
        "dtype": TORCH_DTYPES[spec.dtype],
        "attn_implementation": spec.attn_implementation.value,
        "trust_remote_code": spec.trust_remote_code,
    }
    if isinstance(spec, ConfigModel):
        config = _model_config(spec)
        if config.vocab_size < len(tokenizer):
            raise EngineError(
                f"config vocab_size {config.vocab_size} is smaller than the tokenizer "
                f"vocabulary ({len(tokenizer)})"
            )
        model = AutoModelForCausalLM.from_config(config, **kwargs)
    else:
        source, source_kwargs = pretrained_source(job)
        kwargs |= source_kwargs | {"use_kernels": spec.hub_kernels}
        if spec.quantization.enabled:
            kwargs["quantization_config"] = _bitsandbytes(spec.quantization)
            kwargs["device_map"] = {"": _local_device()}
        model = AutoModelForCausalLM.from_pretrained(source, **kwargs)

    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    return _attach_adapter(job, model)


def peft_config(adapter: Adapter) -> PeftConfig:
    targets = adapter.target_modules
    if adapter.type is AdapterType.IA3:
        return IA3Config(
            task_type="CAUSAL_LM", target_modules=None if targets == "all-linear" else targets
        )
    return LoraConfig(
        task_type="CAUSAL_LM",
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
    return get_peft_model(model, peft_config(adapter))


def _model_config(spec: ConfigModel) -> PretrainedConfig:
    raw: dict[str, Any] = (
        dict(spec.config)
        if isinstance(spec.config, dict)
        else json.loads(Path(spec.config).read_text(encoding="utf-8"))
    )
    model_type = raw.pop("model_type", None)
    if not model_type:
        raise EngineError("model config must contain model_type")
    return AutoConfig.for_model(model_type, **raw)


def _bitsandbytes(quantization: Quantization) -> BitsAndBytesConfig:
    if quantization.bits == 8:
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quantization.quant_type,
        bnb_4bit_use_double_quant=quantization.double_quant,
        bnb_4bit_compute_dtype=TORCH_DTYPES[quantization.compute_dtype],
    )


def _local_device() -> int | str:
    return int(os.environ.get("LOCAL_RANK", "0")) if torch.cuda.is_available() else "cpu"


def _read_template(value: str) -> str:
    candidate = Path(value)
    looks_like_file = "{%" not in value and "{{" not in value
    if looks_like_file and candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    return value
