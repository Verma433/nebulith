import pytest

from nebulith.engine import trackers
from nebulith.engine.diagnosis import diagnose
from nebulith.engine.trackers import MissingTrackerError, reporters, require_trackers
from nebulith.spec import TrainingJob, with_changes


def test_reporters_follow_the_tracking_section(job: TrainingJob) -> None:
    every = with_changes(
        job,
        {
            "tracking.tensorboard": True,
            "tracking.mlflow": {"tracking_uri": "http://mlflow:5000"},
            "tracking.wandb": {"project": "llm"},
        },
    )
    quiet = with_changes(job, {"tracking.tensorboard": False})

    assert reporters(every) == ["tensorboard", "mlflow", "wandb"]
    assert reporters(quiet) == ["none"]


def test_a_missing_tracker_fails_early_with_the_package_to_install(
    job: TrainingJob, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trackers, "find_spec", lambda module: None)
    with_wandb = with_changes(job, {"tracking.wandb": {"project": "llm"}})

    with pytest.raises(MissingTrackerError) as missing:
        require_trackers(with_wandb)
    diagnosis = diagnose(missing.value)

    assert missing.value.tracker == "wandb"
    assert diagnosis is not None
    assert diagnosis.code == "missing_package"
    assert "nebulith[tracking]" in diagnosis.suggestion


def test_installed_or_disabled_trackers_pass(
    job: TrainingJob, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trackers, "find_spec", lambda module: module == "tensorboardX")
    require_trackers(with_changes(job, {"tracking.tensorboard": True}))
    require_trackers(with_changes(job, {"tracking.tensorboard": False}))
