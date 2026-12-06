from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic.config import JsonDict
from pydantic_core import PydanticUndefined

HF_TRAINER_DOCS = "https://huggingface.co/docs/transformers/main_classes/trainer"
HF_TRAINING_ARGS_DOCS = f"{HF_TRAINER_DOCS}#transformers.TrainingArguments"
HF_QUANTIZATION_DOCS = "https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes"
HF_ATTENTION_DOCS = "https://huggingface.co/docs/transformers/main/en/attention_interface"
HF_CHAT_TEMPLATE_DOCS = "https://huggingface.co/docs/transformers/main/en/chat_templating"
HF_DATASETS_DOCS = "https://huggingface.co/docs/datasets/main/en/loading"
PEFT_LORA_DOCS = "https://huggingface.co/docs/peft/main/en/package_reference/lora"
TRL_DOCS = "https://huggingface.co/docs/trl/main/en"
ACCELERATE_FSDP_DOCS = "https://huggingface.co/docs/accelerate/main/en/usage_guides/fsdp"
ACCELERATE_DEEPSPEED_DOCS = "https://huggingface.co/docs/accelerate/main/en/usage_guides/deepspeed"
SLURM_SBATCH_DOCS = "https://slurm.schedmd.com/sbatch.html"
LLAMA_CPP_QUANTIZE_DOCS = (
    "https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md"
)


class SpecModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        str_strip_whitespace=True,
        validate_default=True,
    )


def param(
    default: Any = PydanticUndefined,
    *,
    description: str,
    docs: str | None = None,
    **constraints: Any,
) -> Any:
    extra: JsonDict | None = {"docs": docs} if docs else None
    return Field(default, description=description, json_schema_extra=extra, **constraints)
