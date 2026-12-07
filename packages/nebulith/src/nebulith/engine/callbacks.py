import math
import time
from pathlib import Path
from typing import Any, override

import torch
import torch.distributed as dist
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from nebulith.engine.models import parameter_counts
from nebulith.events import EventSink, EventType
from nebulith.spec.checkpointing import CheckpointStrategy
from nebulith.spec.evaluation import EarlyStopping
from nebulith.spec.job import TrainingJob


class EventCallback(TrainerCallback):
    def __init__(self, events: EventSink, *, perplexity: bool) -> None:
        self._events = events
        self._perplexity = perplexity
        self._last_tokens = 0
        self._last_time = time.perf_counter()

    @override
    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if not state.is_world_process_zero:
            return
        total, trainable = parameter_counts(kwargs["model"])
        self._events.emit(
            EventType.TRAIN_STARTED,
            {
                "max_steps": state.max_steps,
                "epochs": args.num_train_epochs,
                "total_parameters": total,
                "trainable_parameters": trainable,
                "world_size": args.world_size,
            },
        )
        self._last_tokens = int(getattr(state, "num_input_tokens_seen", 0) or 0)
        self._last_time = time.perf_counter()

    @override
    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        if not state.is_world_process_zero or not logs:
            return
        metrics: dict[str, float | int | None] = {
            key: _finite(value) for key, value in logs.items() if isinstance(value, int | float)
        }
        metrics["epoch"] = state.epoch
        if self._perplexity and "eval_loss" in logs:
            metrics["eval_perplexity"] = _finite(math.exp(min(logs["eval_loss"], 50)))
        metrics |= self._throughput(state) | _gpu_memory()
        self._events.emit(EventType.METRIC, metrics, step=state.global_step)

        loss = logs.get("loss")
        if loss is not None and not math.isfinite(loss):
            self._events.emit(
                EventType.DIAGNOSIS,
                {
                    "code": "nan_loss",
                    "message": f"Training loss became {loss} at step {state.global_step}.",
                    "suggestion": "Lower the learning rate, enable max_grad_norm, or use bf16.",
                },
                step=state.global_step,
            )
            control.should_training_stop = True

    @override
    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if state.is_world_process_zero:
            path = f"{args.output_dir}/checkpoint-{state.global_step}"
            self._events.emit(EventType.CHECKPOINT_SAVED, {"path": path}, step=state.global_step)

    def _throughput(self, state: TrainerState) -> dict[str, float]:
        tokens = int(getattr(state, "num_input_tokens_seen", 0) or 0)
        now = time.perf_counter()
        elapsed = now - self._last_time
        if tokens <= self._last_tokens or elapsed <= 0:
            return {}
        rate = (tokens - self._last_tokens) / elapsed
        self._last_tokens, self._last_time = tokens, now
        return {"tokens_seen": tokens, "tokens_per_second": rate}


class TimedCheckpointCallback(TrainerCallback):
    def __init__(self, minutes: int) -> None:
        self._interval = minutes * 60
        self._last = time.monotonic()

    @override
    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if time.monotonic() - self._last >= self._interval:
            control.should_save = True
            self._last = time.monotonic()


class EarlyStoppingCallback(TrainerCallback):
    def __init__(self, settings: EarlyStopping, events: EventSink) -> None:
        self._settings = settings
        self._events = events
        self._best: float | None = None
        self._stale = 0

    @override
    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        value = (metrics or {}).get(self._settings.metric)
        if value is None:
            return
        if self._improved(value):
            self._best, self._stale = value, 0
            return
        self._stale += 1
        if self._stale >= self._settings.patience:
            control.should_training_stop = True
            self._events.emit(
                EventType.DIAGNOSIS,
                {
                    "code": "early_stopped",
                    "message": f"{self._settings.metric} did not improve for "
                    f"{self._stale} evaluations; stopping.",
                    "suggestion": "",
                },
                step=state.global_step,
            )

    def _improved(self, value: float) -> bool:
        if self._best is None:
            return True
        delta = self._settings.min_delta
        if self._settings.mode == "min":
            return value < self._best - delta
        return value > self._best + delta


class PauseCallback(TrainerCallback):
    """Saves a checkpoint and stops when the agent asks for a pause or the scheduler for room."""

    def __init__(self, request: Path, preempt: Path | None = None) -> None:
        self._request = request
        self._preempt = preempt
        self.requested = False
        self.preempted = False

    @override
    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        preempted = self._preempt is not None and self._preempt.exists()
        if self.requested or not _agreed(self._request.exists() or preempted, args.device):
            return
        self.requested = True
        self.preempted = preempted
        control.should_save = True
        control.should_training_stop = True


def training_callbacks(
    job: TrainingJob, events: EventSink, pause: PauseCallback
) -> list[TrainerCallback]:
    callbacks: list[TrainerCallback] = [
        EventCallback(events, perplexity="perplexity" in job.evaluation.metrics),
        pause,
    ]
    if job.checkpointing.strategy is CheckpointStrategy.MINUTES:
        callbacks.append(TimedCheckpointCallback(job.checkpointing.every))
    if job.early_stopping is not None:
        callbacks.append(EarlyStoppingCallback(job.early_stopping, events))
    return callbacks


def _agreed(flag: bool, device: torch.device) -> bool:
    if not (dist.is_available() and dist.is_initialized()):
        return flag
    vote = torch.tensor([int(flag)], device=device)
    dist.all_reduce(vote, op=dist.ReduceOp.MAX)
    return bool(vote.item())


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _gpu_memory() -> dict[str, int]:
    if not torch.cuda.is_available():
        return {}
    return {
        "gpu_memory_allocated_peak": torch.cuda.max_memory_allocated(),
        "gpu_memory_reserved_peak": torch.cuda.max_memory_reserved(),
    }
