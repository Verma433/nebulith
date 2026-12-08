from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field

from nebulith.spec._base import (
    HF_ATTENTION_DOCS,
    HF_CHAT_TEMPLATE_DOCS,
    HF_CONFIG_DOCS,
    HF_QUANTIZATION_DOCS,
    HF_SEQ2SEQ_DOCS,
    HF_TOKENIZERS_DOCS,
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


class ModelArchitecture(StrEnum):
    CAUSAL = "causal"
    SEQ2SEQ = "seq2seq"
    VISION = "vision"
    MULTIMODAL = "multimodal"
    SPEECH = "speech"


class TokenizerAlgorithm(StrEnum):
    BPE = "bpe"
    UNIGRAM = "unigram"
    WORDPIECE = "wordpiece"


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
    architecture: ModelArchitecture = param(
        ModelArchitecture.CAUSAL,
        description="causal for decoder-only language models; seq2seq for encoder-decoder "
        "models such as T5 or BART; vision for image-text-to-text models such as Qwen2.5-VL, "
        "Gemma 3, SmolVLM or LLaVA, trained on chats with images or videos; multimodal for "
        "models that also hear, such as Qwen2-Audio, Qwen2.5-Omni or Voxtral, trained on chats "
        "with audio, images or videos; speech for speech recognizers such as Whisper, trained on "
        "transcribed recordings.",
        docs=HF_SEQ2SEQ_DOCS,
    )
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
    path: str = param(
        description="Directory containing config.json and weights.",
        browse="directory",
        min_length=1,
    )


class ConfigModel(_ModelBase):
    source: Literal["config"] = param(description="Initialize random weights from a configuration.")
    config: str | dict[str, Any] = param(
        description="Path to a config.json on the compute target, or the configuration inline. "
        "It needs model_type, e.g. llama, and the architecture's sizes.",
        docs=HF_CONFIG_DOCS,
    )
    overrides: dict[str, Any] = param(
        default_factory=dict,
        description="Values that replace those of the configuration, e.g. num_hidden_layers: 4.",
    )


ModelSpec = Annotated[HubModel | LocalModel | ConfigModel, Field(discriminator="source")]


class TokenizerTraining(SpecModel):
    algorithm: TokenizerAlgorithm = param(
        TokenizerAlgorithm.BPE,
        description="bpe is byte-level, as in GPT-2 and Llama 3; unigram as in T5; wordpiece as "
        "in BERT.",
        docs=HF_TOKENIZERS_DOCS,
    )
    vocab_size: int = param(32_000, description="Vocabulary size to learn.", ge=256, le=1_048_576)
    min_frequency: int = param(
        2, description="Fewest occurrences for a merge or piece to be learned.", ge=1
    )
    max_samples: int | None = param(
        None, description="Read at most this many training samples. Defaults to all.", ge=1
    )
    bos_token: str = param("<s>", description="Beginning-of-sequence token.", min_length=1)
    eos_token: str = param("</s>", description="End-of-sequence token.", min_length=1)
    pad_token: str = param("<pad>", description="Padding token.", min_length=1)
    unk_token: str = param("<unk>", description="Unknown-character token.", min_length=1)
    special_tokens: list[Annotated[str, Field(min_length=1)]] = param(
        default_factory=list, description="More tokens that are never split."
    )


class Tokenizer(SpecModel):
    path: str | None = param(
        None,
        description="Tokenizer location. Defaults to the model's own tokenizer.",
        browse="directory",
    )
    chat_template: str | None = param(
        None,
        description="Jinja chat template, inline or as a file path. Defaults to the model's.",
        docs=HF_CHAT_TEMPLATE_DOCS,
        browse="file",
    )
    pad_token: str | None = param(
        None, description="Padding token. Defaults to the tokenizer's, or EOS if it has none."
    )
    train: TokenizerTraining | None = param(
        None,
        description="Train a new tokenizer on the training data before the model is built. "
        "For models built from a configuration.",
    )
