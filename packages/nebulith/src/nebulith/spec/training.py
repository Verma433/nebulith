from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator

from nebulith.spec._base import (
    HF_TRAINING_ARGS_DOCS,
    PEFT_LORA_DOCS,
    TRL_DOCS,
    SpecModel,
    param,
)


class Pretrain(SpecModel):
    type: Literal["pretrain"] = param(description="Train a randomly initialized model.")


class ContinuedPretrain(SpecModel):
    type: Literal["continued_pretrain"] = param(
        description="Continue next-token training of a pretrained model on raw text."
    )


class Sft(SpecModel):
    type: Literal["sft"] = param(
        description="Supervised fine-tuning.", docs=f"{TRL_DOCS}/sft_trainer"
    )


class Dpo(SpecModel):
    type: Literal["dpo"] = param(
        description="Direct Preference Optimization.", docs=f"{TRL_DOCS}/dpo_trainer"
    )
    beta: float = param(0.1, description="Strength of the KL penalty to the reference.", gt=0)
    loss_type: Literal["sigmoid", "hinge", "ipo", "robust"] = param(
        "sigmoid", description="DPO loss variant."
    )


class Orpo(SpecModel):
    type: Literal["orpo"] = param(
        description="Odds Ratio Preference Optimization; no reference model.",
        docs=f"{TRL_DOCS}/orpo_trainer",
    )
    beta: float = param(0.1, description="Weight of the odds-ratio loss.", gt=0)


class Kto(SpecModel):
    type: Literal["kto"] = param(
        description="Kahneman-Tversky Optimization on unpaired feedback.",
        docs=f"{TRL_DOCS}/kto_trainer",
    )
    beta: float = param(0.1, description="Strength of the KL penalty to the reference.", gt=0)
    desirable_weight: float = param(1.0, description="Loss weight for desirable samples.", gt=0)
    undesirable_weight: float = param(1.0, description="Loss weight for undesirable samples.", gt=0)


class Simpo(SpecModel):
    type: Literal["simpo"] = param(
        description="Simple Preference Optimization; reference-free.",
        docs=f"{TRL_DOCS}/cpo_trainer",
    )
    beta: float = param(2.0, description="Reward scaling factor.", gt=0)
    gamma_beta_ratio: float = param(0.5, description="Target reward margin over beta.", ge=0)


ObjectiveSpec = Annotated[
    Pretrain | ContinuedPretrain | Sft | Dpo | Orpo | Kto | Simpo,
    Field(discriminator="type"),
]

PAIRED_PREFERENCE_OBJECTIVES = frozenset({"dpo", "orpo", "simpo"})
REFERENCE_MODEL_OBJECTIVES = frozenset({"dpo", "kto"})
RAW_TEXT_OBJECTIVES = frozenset({"pretrain", "continued_pretrain"})


class AdapterType(StrEnum):
    NONE = "none"
    LORA = "lora"
    DORA = "dora"
    IA3 = "ia3"


class Adapter(SpecModel):
    type: AdapterType = param(
        AdapterType.LORA,
        description="Parameter-efficient adapter. none trains all weights.",
        docs=PEFT_LORA_DOCS,
    )
    r: int = param(16, description="LoRA rank.", ge=1, le=4096, docs=PEFT_LORA_DOCS)
    alpha: int = param(32, description="LoRA scaling factor.", ge=1, docs=PEFT_LORA_DOCS)
    dropout: float = param(0.05, description="Dropout on adapter inputs.", ge=0, lt=1)
    target_modules: Literal["all-linear"] | list[str] = param(
        "all-linear",
        description="Modules that receive adapters: all-linear or a list of module names.",
        docs=PEFT_LORA_DOCS,
    )
    use_rslora: bool = param(default=False, description="Rank-stabilized scaling alpha/sqrt(r).")

    @property
    def enabled(self) -> bool:
        return self.type is not AdapterType.NONE


class LrScheduler(StrEnum):
    LINEAR = "linear"
    COSINE = "cosine"
    COSINE_WITH_RESTARTS = "cosine_with_restarts"
    POLYNOMIAL = "polynomial"
    CONSTANT = "constant"
    CONSTANT_WITH_WARMUP = "constant_with_warmup"
    WARMUP_STABLE_DECAY = "warmup_stable_decay"


class Optimizer(StrEnum):
    ADAMW_TORCH = "adamw_torch"
    ADAMW_TORCH_FUSED = "adamw_torch_fused"
    ADAMW_BNB_8BIT = "adamw_bnb_8bit"
    PAGED_ADAMW_8BIT = "paged_adamw_8bit"
    PAGED_ADAMW_32BIT = "paged_adamw_32bit"
    ADAFACTOR = "adafactor"
    LION_32BIT = "lion_32bit"
    LION_8BIT = "lion_8bit"
    SGD = "sgd"


class Hyperparameters(SpecModel):
    epochs: float = param(
        3.0, description="Passes over the training data.", gt=0, docs=HF_TRAINING_ARGS_DOCS
    )
    max_steps: int | None = param(
        None, description="Total optimizer steps. Overrides epochs when set.", ge=1
    )
    learning_rate: float = param(
        2e-4, description="Peak learning rate after warmup.", gt=0, le=1, docs=HF_TRAINING_ARGS_DOCS
    )
    lr_scheduler: LrScheduler = param(
        LrScheduler.COSINE, description="Learning rate schedule.", docs=HF_TRAINING_ARGS_DOCS
    )
    warmup_ratio: float = param(
        0.03, description="Fraction of total steps spent warming up.", ge=0, lt=1
    )
    warmup_steps: int | None = param(
        None, description="Warmup length in steps. Overrides warmup_ratio when set.", ge=0
    )
    optimizer: Optimizer = param(
        Optimizer.ADAMW_TORCH_FUSED, description="Optimizer.", docs=HF_TRAINING_ARGS_DOCS
    )
    weight_decay: float = param(0.0, description="Decoupled weight decay.", ge=0)
    per_device_batch_size: int = param(1, description="Samples per GPU per forward pass.", ge=1)
    gradient_accumulation_steps: int = param(
        1, description="Forward passes accumulated before each optimizer step.", ge=1
    )
    max_grad_norm: float = param(1.0, description="Gradient clipping threshold. 0 disables.", ge=0)
    seed: int = param(42, description="Random seed for weights init, dropout and sampling.", ge=0)


class Precision(StrEnum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    FP8 = "fp8"


class Memory(SpecModel):
    gradient_checkpointing: bool = param(
        default=True,
        description="Recompute activations in the backward pass to save memory (~20% slower).",
        docs=HF_TRAINING_ARGS_DOCS,
    )
    cpu_offload: bool = param(
        default=False, description="Keep optimizer states in CPU RAM. Saves VRAM, costs speed."
    )


class Training(SpecModel):
    objective: ObjectiveSpec = param(
        default_factory=lambda: Sft(type="sft"), description="Training objective."
    )
    adapter: Adapter = param(default_factory=Adapter, description="Adapter configuration.")
    hyperparameters: Hyperparameters = param(
        default_factory=Hyperparameters, description="Optimization hyperparameters."
    )
    precision: Precision = param(
        Precision.BF16, description="Mixed-precision mode.", docs=HF_TRAINING_ARGS_DOCS
    )
    memory: Memory = param(default_factory=Memory, description="Memory-saving techniques.")

    @field_validator("objective", mode="before")
    @classmethod
    def _expand_shorthand(cls, value: Any) -> Any:
        return {"type": value} if isinstance(value, str) else value
