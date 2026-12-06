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
from typing import Any

import torch
import transformers
import trl
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint

from nebulith.common.runs import RunDirectory
from nebulith.engine.callbacks import training_callbacks
from nebulith.engine.data import load_splits
from nebulith.engine.diagnosis import diagnose
from nebulith.engine.export import export_artifacts
from nebulith.engine.models import load_model, load_tokenizer
from nebulith.engine.trainers import build_trainer
from nebulith.events import EventSink, EventType, EventWriter, NullSink
from nebulith.spec import TrainingJob, load_spec
from nebulith.spec.secrets import secret_env_var

EXIT_FAILED = 1
EXIT_CANCELLED = 130


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nebulith-runner")
    parser.add_argument("--run-dir", type=Path, required=True)
    arguments = parser.parse_args(argv)
    return run(RunDirectory(arguments.run_dir))


def run(directory: RunDirectory) -> int:
    faulthandler.enable()
    signal.signal(signal.SIGTERM, _interrupt)
    primary = int(os.environ.get("RANK", "0")) == 0
    events: EventSink = EventWriter(directory.events) if primary else NullSink()
    started = time.monotonic()
    try:
        job = load_spec(directory.spec)
        events.emit(EventType.RUN_STARTED, _environment())
        set_seed(job.training.hyperparameters.seed)
        _export_tracking_settings(job)

        tokenizer = load_tokenizer(job)
        model = load_model(job, tokenizer)
        train, evaluation = load_splits(job, conversational=bool(tokenizer.chat_template))
        output = directory.output_root(job.output.dir)
        checkpoints = output / "checkpoints"
        trainer = build_trainer(
            job,
            model,
            tokenizer,
            train,
            evaluation,
            output_dir=checkpoints,
            callbacks=training_callbacks(job, events),
        )
        trainer.train(resume_from_checkpoint=_resume_target(job, checkpoints))
        export_artifacts(job, trainer, tokenizer, output / "artifacts", events)
        events.emit(
            EventType.RUN_FINISHED,
            {
                "global_step": trainer.state.global_step,
                "runtime_seconds": round(time.monotonic() - started, 1),
            },
        )
        return 0
    except KeyboardInterrupt:
        events.emit(EventType.RUN_CANCELLED, {})
        return EXIT_CANCELLED
    except Exception as error:
        diagnosis = diagnose(error)
        if diagnosis is not None:
            events.emit(EventType.DIAGNOSIS, asdict(diagnosis))
        events.emit(EventType.RUN_FAILED, {"error": type(error).__name__, "message": str(error)})
        traceback.print_exc()
        return EXIT_FAILED
    finally:
        events.close()


def _resume_target(job: TrainingJob, checkpoints: Path) -> str | None:
    target = job.checkpointing.resume_from
    if target is None:
        return None
    if target == "latest":
        return get_last_checkpoint(str(checkpoints)) if checkpoints.is_dir() else None
    candidate = checkpoints / target
    return str(candidate) if candidate.is_dir() else target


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
