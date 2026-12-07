from typing import TYPE_CHECKING

from nebulith.spec.model import DType, Quantization

if TYPE_CHECKING:
    import torch
    from transformers import BitsAndBytesConfig


def torch_dtype(dtype: DType) -> "torch.dtype":
    import torch  # noqa: PLC0415 - heavy, needed only here

    return {
        DType.FLOAT32: torch.float32,
        DType.FLOAT16: torch.float16,
        DType.BFLOAT16: torch.bfloat16,
    }[dtype]


def quantization_config(quantization: Quantization) -> "BitsAndBytesConfig":
    from transformers import BitsAndBytesConfig  # noqa: PLC0415 - heavy, needed only here

    if quantization.bits == 8:
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quantization.quant_type,
        bnb_4bit_use_double_quant=quantization.double_quant,
        bnb_4bit_compute_dtype=torch_dtype(quantization.compute_dtype),
    )
