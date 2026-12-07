import argparse
import faulthandler
import os
import platform
import signal
import sys
import time
import traceback
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from types import FrameType
from typing import Any, cast

import torch
import transformers
import trl
from transformers import PreTrainedModel, Trainer, set_seed
from transformers.trainer_utils import get_last_checkpoint

from nebulith.common.runs import LATEST_CHECKPOINT, SCHEDULER_ENV, RunDirectory
from nebulith.engine.benchmarks import require_harness, run_benchmarks
from nebulith.engine.callbacks import PauseCallback, training_callbacks
from nebulith.engine.card import CardFacts, final_metrics
from nebulith.engine.data import load_splits, pii_summary, training_rows
from nebulith.engine.diagnosis import diagnose
from nebulith.engine.errors import EngineError, UnsupportedFeatureError
from nebulith.engine.evaluation import run_evaluation_sets
from nebulith.engine.export import export_artifacts, run_plugin_exports
from nebulith.engine.models import (
    load_model,
    load_processor,
    load_tokenizer,
    processor_tokenizer,
)
from nebulith.engine.monitor import SystemMonitor
from nebulith.engine.provenance import build_provenance, hash_datasets, record_provenance
from nebulith.engine.tokenizer_training import trained_tokenizer
from nebulith.engine.trackers import require_trackers
from nebulith.engine.trainers import build_trainer
from nebulith.events import (
    EventSink,
    EventType,
    EventWriter,
    NullSink,
    RunState,
    RunStatus,
    read_events,
)
from nebulith.plugins import (
    RUNTIME_GROUPS,
    Group,
    TrackerSink,
    TrainingContext,
    TrainingEngine,
)
from nebulith.plugins import check as check_plugins
from nebulith.plugins import load as load_plugin
from nebulith.protocol import Provenance
from nebulith.spec import TrainingJob, load_spec, with_changes
from nebulith.spec.checkpointing import ResumeMode
from nebulith.spec.data import PiiAction
from nebulith.spec.issues import Severity
from nebulith.spec.model import ModelArchitecture
from nebulith.spec.resources import Distribution
from nebulith.spec.secrets import secret_env_var

EXIT_FAILED = 1
EXIT_RESTART = 75
EXIT_CANCELLED = 130
LATEST = LATEST_CHECKPOINT


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nebulith-runner")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--resume-from", help="checkpoint to continue from, or latest after a restart"
    )
    arguments = parser.parse_args(argv)
    return run(RunDirectory(arguments.run_dir), resume_from=arguments.resume_from)


def run(directory: RunDirectory, *, resume_from: str | None = None) -> int:
    faulthandler.enable()
    signal.signal(signal.SIGTERM, _interrupt)
    primary = int(os.environ.get("RANK", "0")) == 0
    state = RunState().apply_all(read_events(directory.events))
    if state.terminal:
        return 0
    events: EventSink = EventWriter(directory.events) if primary else NullSink()
    job: TrainingJob | None = None
    try:
        job = load_spec(directory.spec)
        _require_plugins(job)
        if job.tracking.plugins and primary:
            events = TrackerSink(events, job, directory.root.name)
        begun = _begin(directory, job, events, state, resume_from=resume_from, primary=primary)
        if begun is None:
            return EXIT_FAILED
        state = begun
        attempt = _attempt if job.training.builtin_engine else _attempt_with_plugin
        return attempt(directory, job, events, state, resume_from=resume_from, primary=primary)
    except KeyboardInterrupt:
        if job is not None and _preempted(directory, job, state):
            _restarting(events, directory, state, reason="the scheduler stopped the job")
            return EXIT_RESTART
        events.emit(EventType.RUN_CANCELLED, {})
        return EXIT_CANCELLED
    except Exception as error:
        diagnosis = diagnose(error)
        if diagnosis is not None:
            events.emit(EventType.DIAGNOSIS, asdict(diagnosis))
        traceback.print_exc()
        transient = diagnosis is not None and diagnosis.transient
        if job is not None and transient and job.checkpointing.may_restart(state.restarts):
            _restarting(events, directory, state, reason=str(error))
            return EXIT_RESTART
        events.emit(EventType.RUN_FAILED, {"error": type(error).__name__, "message": str(error)})
        return EXIT_FAILED
    finally:
        events.close()


def _begin(
    directory: RunDirectory,
    job: TrainingJob,
    events: EventSink,
    state: RunState,
    *,
    resume_from: str | None,
    primary: bool,
) -> RunState | None:
    """Clears the markers of an earlier attempt and records a restart the agent did not see."""
    if primary:
        directory.preempt_request.unlink(missing_ok=True)
        directory.restart_marker.unlink(missing_ok=True)
    if resume_from == LATEST and _interrupted(state):
        if not job.checkpointing.may_restart(state.restarts):
            events.emit(EventType.RUN_FAILED, _exhausted(state))
            return None
        events.emit(
            EventType.RUN_RESTARTING,
            {"attempt": state.restarts + 1, "reason": "the previous attempt stopped early"},
        )
        state = state.model_copy(update={"restarts": state.restarts + 1})
    events.emit(EventType.RUN_STARTED, _environment())
    return state


def _attempt(
    directory: RunDirectory,
    job: TrainingJob,
    events: EventSink,
    state: RunState,
    *,
    resume_from: str | None,
    primary: bool,
) -> int:
    started = time.monotonic()
    interval = job.tracking.system_metrics_every if primary else 0
    with SystemMonitor(events, interval):
        set_seed(job.training.hyperparameters.seed)
        _export_tracking_settings(job)
        require_trackers(job)
        require_harness(job)
        datasets = hash_datasets(job) if primary else []

        if job.tokenizer.train is not None:
            job = _with_trained_tokenizer(job, directory, primary=primary)
        processor = load_processor(job)
        tokenizer = processor_tokenizer(processor) if processor else load_tokenizer(job)
        model = load_model(job, tokenizer)
        causal = job.model.architecture is ModelArchitecture.CAUSAL
        vision = processor is not None
        train, evaluation = load_splits(
            job, conversational=vision or (causal and bool(tokenizer.chat_template)), vision=vision
        )
        if primary and state.started_at is None:
            record_provenance(events, directory, build_provenance(job, directory, datasets))
            _report_pii(job, events)
        output = directory.output_root(job.output.dir)
        checkpoints = output / "checkpoints"
        pause = PauseCallback(directory.pause_request, directory.preempt_request)
        trainer = build_trainer(
            job,
            model,
            tokenizer,
            train,
            evaluation,
            output_dir=checkpoints,
            callbacks=training_callbacks(job, events, pause),
            processor=processor,
        )
        _train(trainer, job, checkpoints, resume_from)
        paused = pause.requested and trainer.state.global_step < trainer.state.max_steps
        if not paused:
            artifacts = output / "artifacts"
            scores = (
                run_evaluation_sets(
                    job,
                    cast("PreTrainedModel", trainer.model),
                    tokenizer,
                    artifacts / "evaluations",
                    events,
                    step=trainer.state.global_step,
                )
                if primary
                else {}
            )
            if primary:
                scores |= run_benchmarks(
                    job,
                    cast("PreTrainedModel", trainer.model),
                    tokenizer,
                    artifacts / "benchmarks",
                    events,
                    step=trainer.state.global_step,
                )
            facts = CardFacts(
                kind="model",
                provenance=_recorded_provenance(directory),
                metrics=final_metrics(trainer.state.log_history) | scores,
                train_rows=_rows(train),
            )
            export_artifacts(
                job, trainer, tokenizer, artifacts, events, facts=facts, processor=processor
            )
    if paused and pause.preempted:
        _restarting(
            events,
            directory,
            state,
            reason="the scheduler's time limit is near",
            checkpoint=get_last_checkpoint(str(checkpoints)),
        )
        return EXIT_RESTART
    if paused:
        _paused(events, directory, trainer, checkpoints, primary=primary)
        return 0
    directory.pause_request.unlink(missing_ok=True)
    events.emit(
        EventType.RUN_FINISHED,
        {
            "global_step": trainer.state.global_step,
            "runtime_seconds": round(time.monotonic() - started, 1),
        },
    )
    return 0


class PluginCheckError(EngineError):
    pass


def _require_plugins(job: TrainingJob) -> None:
    errors = [
        f"{issue.path}: {issue.message}"
        for issue in check_plugins(job, require=RUNTIME_GROUPS)
        if issue.severity is Severity.ERROR
    ]
    if errors:
        raise PluginCheckError("; ".join(errors))


def _attempt_with_plugin(
    directory: RunDirectory,
    job: TrainingJob,
    events: EventSink,
    state: RunState,
    *,
    resume_from: str | None,
    primary: bool,
) -> int:
    """Trains through an engine plugin, which writes its own checkpoints and weights."""
    started = time.monotonic()
    interval = job.tracking.system_metrics_every if primary else 0
    engine = load_plugin(Group.ENGINES, job.training.engine)
    if not isinstance(engine, TrainingEngine):
        raise PluginCheckError(f"{job.training.engine} is not a training engine")
    with SystemMonitor(events, interval):
        set_seed(job.training.hyperparameters.seed)
        datasets = hash_datasets(job) if primary else []
        if primary and state.started_at is None:
            record_provenance(events, directory, build_provenance(job, directory, datasets))
        output = directory.output_root(job.output.dir)
        context = TrainingContext(
            job=job,
            options=engine.parse_options(job.training.engine_options),
            run_directory=directory.root,
            checkpoints=output / "checkpoints",
            artifacts=output / "artifacts",
            resume_from=resume_from,
            events=events,
            primary=primary,
        )
        result = engine.train(context)
        if primary:
            run_plugin_exports(job, events, context.artifacts, weights=result.weights, merged=None)
    directory.pause_request.unlink(missing_ok=True)
    events.emit(
        EventType.RUN_FINISHED,
        {
            "global_step": result.global_step,
            "runtime_seconds": round(time.monotonic() - started, 1),
        },
    )
    return 0


def _train(trainer: Trainer, job: TrainingJob, checkpoints: Path, paused_at: str | None) -> None:
    if paused_at == LATEST:
        latest = get_last_checkpoint(str(checkpoints)) if checkpoints.is_dir() else None
        trainer.train(resume_from_checkpoint=latest)
        return
    if paused_at is not None:
        trainer.train(resume_from_checkpoint=paused_at)
        return
    target = _resume_target(job, checkpoints)
    if target is None or job.checkpointing.resume_mode is ResumeMode.FULL:
        trainer.train(resume_from_checkpoint=target)
        return
    if job.resources.effective_distribution in {Distribution.FSDP, Distribution.DEEPSPEED}:
        raise UnsupportedFeatureError("resume_mode weights is not supported with FSDP or DeepSpeed")
    trainer._load_from_checkpoint(target)
    trainer.train()


def _paused(
    events: EventSink,
    directory: RunDirectory,
    trainer: Trainer,
    checkpoints: Path,
    *,
    primary: bool,
) -> None:
    if not primary:
        return
    directory.pause_request.unlink(missing_ok=True)
    events.emit(
        EventType.RUN_PAUSED,
        {"checkpoint": get_last_checkpoint(str(checkpoints))},
        step=trainer.state.global_step,
    )


def _interrupted(state: RunState) -> bool:
    """Whether an earlier attempt started and ended without asking for this restart."""
    restart_pending = state.restarts > 0 and state.status is RunStatus.QUEUED
    return state.started_at is not None and not restart_pending


def _report_pii(job: TrainingJob, events: EventSink) -> None:
    settings = job.data.preprocessing.pii
    if settings is None:
        return
    summary = pii_summary(job, settings)
    if not summary["rows_affected"]:
        return
    found = ", ".join(f"{count} {kind}" for kind, count in sorted(summary["matches"].items()))
    share = f"{summary['rows_affected']} of the first {summary['rows_scanned']} training samples"
    redacting = settings.action is PiiAction.REDACT
    events.emit(
        EventType.DIAGNOSIS,
        {
            "code": "pii_redacted" if redacting else "pii_found",
            "message": f"{share} contain personal data ({found})"
            + ("; it is replaced before training." if redacting else "."),
            "suggestion": "Check the placeholders in the dataset preview."
            if redacting
            else "Set data.preprocessing.pii.action to redact to remove it before training.",
            **summary,
        },
    )


def _preempted(directory: RunDirectory, job: TrainingJob, state: RunState) -> bool:
    scheduled = bool(os.environ.get("SLURM_JOB_ID") or os.environ.get(SCHEDULER_ENV))
    cancelled = directory.cancel_request.exists()
    return scheduled and not cancelled and job.checkpointing.may_restart(state.restarts)


def _restarting(
    events: EventSink,
    directory: RunDirectory,
    state: RunState,
    *,
    reason: str,
    checkpoint: str | None = None,
) -> None:
    events.emit(
        EventType.RUN_RESTARTING,
        {"attempt": state.restarts + 1, "reason": reason, "checkpoint": checkpoint},
    )
    if int(os.environ.get("RANK", "0")) == 0:
        directory.restart_marker.touch()


def _exhausted(state: RunState) -> dict[str, Any]:
    return {
        "error": "RestartsExhausted",
        "message": f"the run stopped early again after {state.restarts} automatic restarts",
    }


def _resume_target(job: TrainingJob, checkpoints: Path) -> str | None:
    target = job.checkpointing.resume_from
    if target is None:
        return None
    if target == "latest":
        return get_last_checkpoint(str(checkpoints)) if checkpoints.is_dir() else None
    candidate = checkpoints / target
    return str(candidate) if candidate.is_dir() else target


def _recorded_provenance(directory: RunDirectory) -> Provenance | None:
    try:
        return Provenance.model_validate_json(directory.provenance.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _with_trained_tokenizer(
    job: TrainingJob, directory: RunDirectory, *, primary: bool
) -> TrainingJob:
    settings = job.tokenizer.train
    assert settings is not None  # noqa: S101
    destination = directory.output_root(job.output.dir) / "tokenizer"
    destination.parent.mkdir(parents=True, exist_ok=True)
    path = trained_tokenizer(training_rows(job), settings, destination, primary=primary)
    return with_changes(job, {"tokenizer.path": str(path), "tokenizer.train": None})


def _rows(dataset: object) -> int | None:
    try:
        return len(dataset)  # pyright: ignore[reportArgumentType]
    except TypeError:
        return None


def _export_tracking_settings(job: TrainingJob) -> None:
    tracking = job.tracking
    if tracking.mlflow is not None:
        os.environ["MLFLOW_TRACKING_URI"] = tracking.mlflow.tracking_uri
        if tracking.mlflow.experiment:
            os.environ["MLFLOW_EXPERIMENT_NAME"] = tracking.mlflow.experiment
    if tracking.wandb is not None:
        os.environ["WANDB_PROJECT"] = tracking.wandb.project
        if tracking.wandb.entity:
            os.environ["WANDB_ENTITY"] = tracking.wandb.entity
        api_key = tracking.wandb.api_key
        if api_key and (value := os.environ.get(secret_env_var(api_key))):
            os.environ["WANDB_API_KEY"] = value


def _environment() -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    return {
        "pid": os.getpid(),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "trl": trl.__version__,
        "cuda": torch.version.cuda if cuda else None,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
    }


def _interrupt(_signum: int, _frame: FrameType | None) -> None:
    raise KeyboardInterrupt


if __name__ == "__main__":
    sys.exit(main())
