from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field

from nebulith.spec._base import (
    HF_ATTENTION_DOCS,
    HF_CHAT_TEMPLATE_DOCS,
    HF_QUANTIZATION_DOCS,
    SpecModel,
    param,
)
from nebulith.spec.secrets import SecretRef


class DType(StrEnum):
    FLOAT32 = "float32"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"

    @property
    def bytes(self) -> int:
        return 4 if self is DType.FLOAT32 else 2


class AttentionImplementation(StrEnum):
    EAGER = "eager"
    SDPA = "sdpa"
    FLASH_ATTENTION_2 = "flash_attention_2"


class QuantizationMethod(StrEnum):
    NONE = "none"
    BITSANDBYTES = "bitsandbytes"


class Quantization(SpecModel):
    method: QuantizationMethod = param(
        QuantizationMethod.NONE,
        description="Backend used to quantize base weights at load time. QLoRA uses bitsandbytes.",
        docs=HF_QUANTIZATION_DOCS,
    )
    bits: Literal[4, 8] = param(4, description="Bit width of quantized weights.")
    quant_type: Literal["nf4", "fp4"] = param(
        "nf4", description="4-bit data type. NF4 is recommended for normally distributed weights."
    )
    double_quant: bool = param(
        default=True, description="Quantize the quantization constants to save more memory."
    )
    compute_dtype: DType = param(
        DType.BFLOAT16,
        description="Data type used for matrix multiplications on quantized weights.",
    )

    @property
    def enabled(self) -> bool:
        return self.method is not QuantizationMethod.NONE


class _ModelBase(SpecModel):
    trust_remote_code: bool = param(
        default=False,
        description="Execute Python code shipped with the model. Enable only for trusted sources.",
    )
    hub_kernels: bool = param(
        default=False,
        description="Download and run optimized compute kernels from the Hugging Face Hub. "
        "Executes third-party compiled code; enable only for trusted environments.",
    )
    dtype: DType = param(DType.BFLOAT16, description="Data type for non-quantized weights.")
    attn_implementation: AttentionImplementation = param(
        AttentionImplementation.SDPA,
        description="Attention kernel. flash_attention_2 needs a supported GPU and package.",
        docs=HF_ATTENTION_DOCS,
    )
    quantization: Quantization = param(
        default_factory=Quantization, description="Weight quantization applied when loading."
    )


class HubModel(_ModelBase):
    source: Literal["hf"] = param(description="Load from the Hugging Face Hub.")
    id: str = param(
        description="Repository ID, for example Qwen/Qwen3-8B.",
        pattern=r"^[\w.-]+(/[\w.-]+)?$",
    )
    revision: str = param("main", description="Branch, tag or commit hash to load.", min_length=1)
    token: SecretRef | None = param(
        None, description="Secret reference for gated or private repos."
    )


class LocalModel(_ModelBase):
    source: Literal["local"] = param(description="Load from a directory on the compute target.")
    path: str = param(description="Directory containing config.json and weights.", min_length=1)


class ConfigModel(_ModelBase):
    source: Literal["config"] = param(description="Initialize random weights from a configuration.")
    config: str | dict[str, Any] = param(
        description="Path to a config.json on the compute target, or the configuration inline."
    )


ModelSpec = Annotated[HubModel | LocalModel | ConfigModel, Field(discriminator="source")]


class Tokenizer(SpecModel):
    path: str | None = param(
        None, description="Tokenizer location. Defaults to the model's own tokenizer."
    )
    chat_template: str | None = param(
        None,
        description="Jinja chat template, inline or as a file path. Defaults to the model's.",
        docs=HF_CHAT_TEMPLATE_DOCS,
    )
    pad_token: str | None = param(
        None, description="Padding token. Defaults to the tokenizer's, or EOS if it has none."
    )
