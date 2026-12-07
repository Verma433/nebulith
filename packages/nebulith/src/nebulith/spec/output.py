from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field

from nebulith.spec._base import LLAMA_CPP_QUANTIZE_DOCS, PLUGIN_NAME_PATTERN, SpecModel, param
from nebulith.spec.model import DType
from nebulith.spec.secrets import SecretRef

HUB_REPO_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"
OLLAMA_NAME_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}(:[A-Za-z0-9._-]{1,64})?$"
LICENSE_PATTERN = r"^[A-Za-z0-9.+-]{1,64}$"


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
    llama_cpp: str | None = param(
        None,
        description="llama.cpp folder on the target; LLAMA_CPP_DIR or PATH when empty.",
        browse="directory",
    )


class OllamaExport(SpecModel):
    type: Literal["ollama"] = param(
        description="Write an Ollama Modelfile for the GGUF export (needs a gguf export)."
    )
    name: str | None = param(
        None,
        description="Model name for `ollama create`; metadata.name when empty.",
        pattern=OLLAMA_NAME_PATTERN,
    )


class VllmExport(SpecModel):
    type: Literal["vllm"] = param(description="Write a script that serves the model with vLLM.")


class HubArtifact(StrEnum):
    AUTO = "auto"
    ADAPTER = "adapter"
    MODEL = "model"
    MERGED = "merged"
    GGUF = "gguf"


class HubExport(SpecModel):
    type: Literal["hub"] = param(
        description="Upload to a Hugging Face Hub repository. Sends the weights off the target."
    )
    repo: str = param(
        description="Repository id, such as my-org/my-model.", pattern=HUB_REPO_PATTERN
    )
    private: bool = param(default=True, description="Create the repository as private.")
    artifact: HubArtifact = param(
        HubArtifact.AUTO,
        description="Folder to upload; auto picks the merged weights, else the trained weights.",
    )
    token: SecretRef | None = param(
        None, description="Secret reference for a write token; HF_TOKEN when empty."
    )


class PluginExport(SpecModel):
    type: Literal["plugin"] = param(description="Export through an installed exporter plugin.")
    plugin: str = param(description="Name of the exporter plugin.", pattern=PLUGIN_NAME_PATTERN)
    options: dict[str, Any] = param(
        default_factory=dict, description="Settings of the exporter plugin."
    )


ExportSpec = Annotated[
    AdapterExport
    | MergedExport
    | GgufExport
    | OllamaExport
    | VllmExport
    | HubExport
    | PluginExport,
    Field(discriminator="type"),
]


class Output(SpecModel):
    dir: str | None = param(
        None,
        description="Output directory on the target. Defaults to the run directory.",
        browse="directory",
    )
    exports: list[ExportSpec] = param(
        default_factory=list, description="Artifacts produced after training."
    )
    model_card: bool = param(
        default=True, description="Write a README.md model card next to the weights."
    )
    license: str | None = param(
        None,
        description="License identifier for the model card, such as apache-2.0.",
        pattern=LICENSE_PATTERN,
    )


class MlflowTracking(SpecModel):
    tracking_uri: str = param(description="MLflow tracking server or file URI.", min_length=1)
    experiment: str | None = param(None, description="Experiment name.")


class WandbTracking(SpecModel):
    project: str = param(description="Weights & Biases project.", min_length=1)
    entity: str | None = param(None, description="Team or user.")
    api_key: SecretRef | None = param(None, description="Secret reference for the API key.")


class TrackerPlugin(SpecModel):
    plugin: str = param(description="Name of the tracker plugin.", pattern=PLUGIN_NAME_PATTERN)
    options: dict[str, Any] = param(
        default_factory=dict, description="Settings of the tracker plugin."
    )


class Tracking(SpecModel):
    log_every: int = param(10, description="Optimizer steps between metric logs.", ge=1)
    system_metrics_every: int = param(
        10,
        description="Seconds between GPU, CPU and memory samples. 0 turns sampling off.",
        ge=0,
        le=3600,
    )
    hash_datasets: bool = param(
        default=True,
        description="Record a SHA-256 of every local dataset. Turn off for corpora too large "
        "to read twice; datasets with a pinned sha256 are always hashed.",
    )
    tensorboard: bool = param(
        default=False, description="Write TensorBoard logs. Needs the tracking extra."
    )
    mlflow: MlflowTracking | None = param(
        None, description="Log to MLflow. Needs the tracking extra."
    )
    wandb: WandbTracking | None = param(
        None, description="Log to Weights & Biases. Needs the tracking extra."
    )
    plugins: list[TrackerPlugin] = param(
        default_factory=list, description="Tracker plugins that receive every metric."
    )
