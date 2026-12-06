from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field

from nebulith.spec._base import LLAMA_CPP_QUANTIZE_DOCS, SpecModel, param
from nebulith.spec.model import DType
from nebulith.spec.secrets import SecretRef


class GgufQuantization(StrEnum):
    F16 = "f16"
    BF16 = "bf16"
    Q8_0 = "q8_0"
    Q6_K = "q6_k"
    Q5_K_M = "q5_k_m"
    Q4_K_M = "q4_k_m"
    Q3_K_M = "q3_k_m"
    Q2_K = "q2_k"


class AdapterExport(SpecModel):
    type: Literal["adapter"] = param(description="Save adapter weights only.")


class MergedExport(SpecModel):
    type: Literal["merged"] = param(description="Merge adapters into the base weights.")
    dtype: DType = param(DType.BFLOAT16, description="Data type of the merged weights.")


class GgufExport(SpecModel):
    type: Literal["gguf"] = param(description="Convert to GGUF for llama.cpp-based runtimes.")
    quantization: GgufQuantization = param(
        GgufQuantization.Q4_K_M, description="GGUF quantization type.", docs=LLAMA_CPP_QUANTIZE_DOCS
    )


ExportSpec = Annotated[AdapterExport | MergedExport | GgufExport, Field(discriminator="type")]


class Output(SpecModel):
    dir: str | None = param(
        None, description="Output directory on the target. Defaults to the run directory."
    )
    exports: list[ExportSpec] = param(
        default_factory=list, description="Artifacts produced after training."
    )


class MlflowTracking(SpecModel):
    tracking_uri: str = param(description="MLflow tracking server or file URI.", min_length=1)
    experiment: str | None = param(None, description="Experiment name.")


class WandbTracking(SpecModel):
    project: str = param(description="Weights & Biases project.", min_length=1)
    entity: str | None = param(None, description="Team or user.")
    api_key: SecretRef | None = param(None, description="Secret reference for the API key.")


class Tracking(SpecModel):
    log_every: int = param(10, description="Optimizer steps between metric logs.", ge=1)
    tensorboard: bool = param(default=False, description="Write TensorBoard logs.")
    mlflow: MlflowTracking | None = param(None, description="Log to MLflow.")
    wandb: WandbTracking | None = param(None, description="Log to Weights & Biases.")
