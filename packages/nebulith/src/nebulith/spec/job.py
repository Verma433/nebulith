from typing import Literal

from pydantic import Field

from nebulith.spec._base import SpecModel, param
from nebulith.spec.checkpointing import Checkpointing
from nebulith.spec.data import DataConfig
from nebulith.spec.evaluation import EarlyStopping, Evaluation
from nebulith.spec.model import ModelSpec, Tokenizer
from nebulith.spec.notifications import Notifications
from nebulith.spec.output import Output, Tracking
from nebulith.spec.resources import Resources
from nebulith.spec.training import Training

API_VERSION = "nebulith/v1"
NAME_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,127}$"


class Metadata(SpecModel):
    name: str = param(
        description="Run name: lowercase letters, digits, dots, dashes and underscores.",
        pattern=NAME_PATTERN,
    )
    project: str | None = param(
        None,
        description="Project this run belongs to. Submitting creates the project if needed.",
        pattern=NAME_PATTERN,
    )
    tags: list[str] = param(default_factory=list, description="Free-form labels.")
    description: str = param("", description="Human-readable notes.")


class TrainingJob(SpecModel):
    api_version: Literal["nebulith/v1"] = Field(
        alias="apiVersion", description="Job spec format version."
    )
    kind: Literal["TrainingJob"] = Field(description="Document type.")
    metadata: Metadata = param(description="Identification and labels.")
    model: ModelSpec = param(description="Base model to train.")
    tokenizer: Tokenizer = param(default_factory=Tokenizer, description="Tokenizer overrides.")
    data: DataConfig = param(description="Training and validation data.")
    training: Training = param(default_factory=Training, description="How the model is trained.")
    evaluation: Evaluation = param(default_factory=Evaluation, description="Evaluation schedule.")
    checkpointing: Checkpointing = param(
        default_factory=Checkpointing, description="Checkpoint schedule and retention."
    )
    early_stopping: EarlyStopping | None = param(
        None, description="Stop when a metric stops improving."
    )
    resources: Resources = param(default_factory=Resources, description="Where and how it runs.")
    output: Output = param(default_factory=Output, description="Output location and exports.")
    tracking: Tracking = param(default_factory=Tracking, description="Experiment tracking.")
    notifications: Notifications = param(
        default_factory=Notifications, description="Who is told when the run ends."
    )
