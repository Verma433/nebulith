from importlib.util import find_spec

from nebulith.spec import TrainingJob

TRACKING_EXTRA = "nebulith[tracking]"
_MODULES: dict[str, tuple[str, ...]] = {
    "tensorboard": ("tensorboard", "tensorboardX"),
    "mlflow": ("mlflow",),
    "wandb": ("wandb",),
}


class MissingTrackerError(ImportError):
    def __init__(self, tracker: str) -> None:
        super().__init__(f"{tracker} is enabled in tracking but not installed", name=tracker)
        self.tracker = tracker


def reporters(job: TrainingJob) -> list[str]:
    tracking = job.tracking
    enabled = ["tensorboard"] if tracking.tensorboard else []
    if tracking.mlflow is not None:
        enabled.append("mlflow")
    if tracking.wandb is not None:
        enabled.append("wandb")
    return enabled or ["none"]


def require_trackers(job: TrainingJob) -> None:
    """Fail before the model loads when an enabled tracker's package is missing."""
    for tracker in reporters(job):
        modules = _MODULES.get(tracker)
        if modules and not any(find_spec(module) for module in modules):
            raise MissingTrackerError(tracker)
