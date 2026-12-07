import re
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator

from nebulith.spec._base import (
    HF_TRAINING_ARGS_DOCS,
    PEFT_LORA_DOCS,
    PLUGIN_NAME_PATTERN,
    TRL_DOCS,
    SpecModel,
    param,
)

BUILTIN_ENGINE = "transformers"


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


class RewardModeling(SpecModel):
    type: Literal["reward"] = param(
        description="Train a reward model that scores responses, from preference pairs. Its "
        "model export can then reward grpo or rloo runs.",
        docs=f"{TRL_DOCS}/reward_trainer",
    )
    center_rewards_coefficient: float | None = param(
        None, description="Penalty that keeps rewards centred on zero, e.g. 0.01.", ge=0
    )


class _Reward(SpecModel):
    weight: float = param(1.0, description="Weight of this reward in the total.")


class LengthReward(_Reward):
    type: Literal["length"] = param(
        description="Rewards completions near a target length: 0 on target, down to -1."
    )
    target: int = param(description="Target length in words.", ge=1, le=100_000)


class FormatReward(_Reward):
    type: Literal["format"] = param(
        description="1 when the completion matches a regular expression, otherwise 0."
    )
    pattern: str = param(
        description="Python regular expression searched in the completion, e.g. "
        "<answer>.+</answer>.",
        min_length=1,
    )

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"not a valid regular expression: {exc}") from exc
        return value


class MatchReward(_Reward):
    type: Literal["match"] = param(
        description="1 when the completion matches the reference in a dataset column, "
        "otherwise 0. Case and surrounding spaces are ignored."
    )
    column: str = param("answer", description="Column holding the reference.", min_length=1)
    mode: Literal["contains", "exact"] = param(
        "contains", description="contains looks for the reference anywhere in the completion."
    )


class ModelReward(_Reward):
    type: Literal["model"] = param(description="Scores from a reward model.")
    path: str = param(
        description="Reward model folder on the target, e.g. the model export of a reward run, "
        "or a Hub ID.",
        browse="directory",
        min_length=1,
    )


class PythonReward(_Reward):
    type: Literal["python"] = param(
        description="Your own function, called with the prompts, the completions and every "
        "other dataset column as keyword arguments; it returns one float per completion."
    )
    path: str = param(description="Python file on the target.", browse="file", min_length=1)
    function: str = param(
        description="Name of the function in the file.", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$"
    )


RewardSpec = Annotated[
    LengthReward | FormatReward | MatchReward | ModelReward | PythonReward,
    Field(discriminator="type"),
]


class _Reinforcement(SpecModel):
    rewards: list[RewardSpec] = param(
        description="Reward functions; each completion's reward is their weighted sum.",
        min_length=1,
    )
    num_generations: int = param(
        8,
        description="Completions sampled per prompt and compared with each other. The batch "
        "size times gradient accumulation times GPUs must be a multiple of it.",
        ge=2,
        le=1024,
    )
    max_completion_length: int = param(
        256, description="Most tokens generated per completion.", ge=1, le=1_000_000
    )
    temperature: float = param(1.0, description="Sampling temperature.", gt=0, le=10)
    top_p: float = param(1.0, description="Nucleus sampling probability mass.", gt=0, le=1)
    beta: float = param(
        0.0,
        description="KL penalty to the starting model. 0 needs no reference model and saves "
        "memory.",
        ge=0,
    )
    epsilon: float = param(0.2, description="Clipping range of the policy ratio.", gt=0, lt=1)
    num_iterations: int = param(
        1, description="Optimization passes over each batch of generations.", ge=1, le=100
    )


class Grpo(_Reinforcement):
    type: Literal["grpo"] = param(
        description="Group Relative Policy Optimization: online RL with rewards compared within "
        "each prompt's group of completions.",
        docs=f"{TRL_DOCS}/grpo_trainer",
    )
    loss_type: Literal["dapo", "grpo", "dr_grpo", "bnpo"] = param(
        "dapo", description="How token losses are aggregated. dapo avoids grpo's length bias."
    )
    scale_rewards: Literal["group", "batch", "none"] = param(
        "group", description="Divide rewards by their standard deviation in the group or batch."
    )


class Rloo(_Reinforcement):
    type: Literal["rloo"] = param(
        description="REINFORCE Leave-One-Out: online RL with each completion's baseline taken "
        "from the other completions of its prompt.",
        docs=f"{TRL_DOCS}/rloo_trainer",
    )


ObjectiveSpec = Annotated[
    Pretrain | ContinuedPretrain | Sft | Dpo | Orpo | Kto | Simpo | RewardModeling | Grpo | Rloo,
    Field(discriminator="type"),
]

PAIRED_PREFERENCE_OBJECTIVES = frozenset({"dpo", "orpo", "simpo", "reward"})
REINFORCEMENT_OBJECTIVES = frozenset({"grpo", "rloo"})
REFERENCE_MODEL_OBJECTIVES = frozenset({"dpo", "kto"})
RAW_TEXT_OBJECTIVES = frozenset({"pretrain", "continued_pretrain"})


def uses_reference_model(objective: ObjectiveSpec) -> bool:
    """Whether training keeps a frozen copy of the starting model next to the trained one."""
    if isinstance(objective, Grpo | Rloo):
        return objective.beta > 0
    return objective.type in REFERENCE_MODEL_OBJECTIVES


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
    full_determinism: bool = param(
        default=False,
        description="Use deterministic GPU kernels for bit-identical reruns on the same hardware. "
        "Slower, and some operations refuse to run.",
        docs=HF_TRAINING_ARGS_DOCS,
    )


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
    engine: str = param(
        BUILTIN_ENGINE,
        description="Training engine: transformers (built in, Hugging Face Transformers and "
        "TRL), torchtitan, megatron, or an installed engine plugin.",
        pattern=PLUGIN_NAME_PATTERN,
    )
    engine_options: dict[str, Any] = param(
        default_factory=dict, description="Settings of the engine, other than transformers."
    )

    @property
    def builtin_engine(self) -> bool:
        return self.engine == BUILTIN_ENGINE

    @field_validator("objective", mode="before")
    @classmethod
    def _expand_shorthand(cls, value: Any) -> Any:
        return {"type": value} if isinstance(value, str) else value
