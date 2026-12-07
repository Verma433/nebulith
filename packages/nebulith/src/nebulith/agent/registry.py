import asyncio
import bisect
import contextlib
import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import psutil

from nebulith.agent.checkpoints import list_checkpoints
from nebulith.agent.launchers import (
    Launcher,
    LaunchError,
    RunProcess,
    interpreter,
    record_exit,
)
from nebulith.agent.launchers.local import CANCEL_GRACE_SECONDS
from nebulith.agent.storage import delete_files, run_usage
from nebulith.common.runs import LATEST_CHECKPOINT, RunDirectory
from nebulith.events import Event, EventTail, EventType, EventWriter, RunState, RunStatus
from nebulith.protocol import AgentRun, CheckpointInfo, EventPage, FileScope, LogTail, RunUsage
from nebulith.spec import SpecValidationError, TrainingJob, load_spec

UNKNOWN_EXIT_CODE = -1
START_GRACE_SECONDS = 60.0
_CREATE_TIME_TOLERANCE = 1.0


class UnknownRunError(KeyError):
    pass


class RunExistsError(ValueError):
    pass


class RunStateError(ValueError):
    pass


class AdoptedProcess:
    def __init__(self, process: psutil.Process) -> None:
        self._process = process

    @property
    def pid(self) -> int:
        return self._process.pid

    def poll(self) -> int | None:
        try:
            code = cast("int | None", self._process.wait(timeout=0))  # pyright: ignore[reportUnknownMemberType]
        except psutil.TimeoutExpired:
            return None
        return UNKNOWN_EXIT_CODE if code is None else code

    def terminate(self) -> None:
        with contextlib.suppress(psutil.NoSuchProcess):
            self._process.terminate()

    def kill(self) -> None:
        with contextlib.suppress(psutil.NoSuchProcess):
            self._process.kill()


@dataclass
class _TrackedRun:
    directory: RunDirectory
    name: str
    created_at: datetime
    process: RunProcess | None
    launcher: Launcher
    state: RunState = field(default_factory=RunState)
    events: list[Event] = field(default_factory=list[Event])
    cancel_requested: bool = False
    tail: EventTail = field(init=False)

    def __post_init__(self) -> None:
        self.tail = EventTail(self.directory.events)

    def refresh(self) -> None:
        self._consume()
        if self.idle:
            if self.process is not None and self.process.poll() is not None:
                self.process = None
            if self.process is None and self.cancel_requested and not self.state.terminal:
                self.write(EventType.RUN_CANCELLED, {"message": "cancelled while paused"})
            return
        if self.process is None:
            self.process = self.launcher.adopt(self.directory) or _adopt(self.directory)
            if self.process is None:
                if _abandoned(self.directory):
                    self._exited(None)
                return
        returncode = self.process.poll()
        if returncode is not None:
            self.process = None
            self._exited(returncode)

    @property
    def idle(self) -> bool:
        return self.state.terminal or self.state.status is RunStatus.PAUSED

    def write(self, event_type: EventType, data: dict[str, object]) -> None:
        with EventWriter(self.directory.events) as writer:
            writer.write(event_type, data)
        self._consume()

    def _exited(self, returncode: int | None) -> None:
        self._consume()
        if self.idle:
            return
        job = _load_job(self.directory)
        if job is not None and not self.cancel_requested and self._restartable(job):
            if not self._restart_requested:
                reason = f"the runner exited with code {returncode}" if returncode else None
                self.write(
                    EventType.RUN_RESTARTING,
                    {
                        "attempt": self.state.restarts + 1,
                        "reason": reason or "the runner stopped while no agent was watching it",
                    },
                )
            try:
                self.process = self.launcher.start(
                    job, self.directory, resume_from=LATEST_CHECKPOINT
                )
            except LaunchError as exc:
                self.write(EventType.RUN_FAILED, {"error": "LaunchError", "message": str(exc)})
            return
        record_exit(self.directory, cancelled=self.cancel_requested, returncode=returncode)
        self._consume()

    @property
    def _restart_requested(self) -> bool:
        return self.state.status is RunStatus.QUEUED and self.state.restarts > 0

    def _restartable(self, job: TrainingJob) -> bool:
        if self._restart_requested:
            return True
        started = self.state.started_at is not None
        return started and job.checkpointing.may_restart(self.state.restarts)

    def summary(self) -> AgentRun:
        return AgentRun(
            id=self.directory.run_id,
            name=self.name,
            created_at=self.created_at,
            directory=str(self.directory.root),
            state=self.state,
            pid=self.process.pid if self.process else None,
            cancel_requested=self.cancel_requested,
            pause_requested=self.state.status is RunStatus.RUNNING
            and self.directory.pause_request.exists(),
        )

    def page(self, after_seq: int, limit: int) -> EventPage:
        start = bisect.bisect_right(self.events, after_seq, key=lambda event: event.seq)
        return EventPage(events=self.events[start : start + limit], state=self.state)

    def _consume(self) -> None:
        new = self.tail.poll()
        self.events.extend(new)
        self.state = self.state.apply_all(new)


class RunRegistry:
    def __init__(self, launcher: Launcher, *, grace_seconds: float = CANCEL_GRACE_SECONDS) -> None:
        self._launcher = launcher
        self._grace_seconds = grace_seconds
        self._runs: dict[str, _TrackedRun] = {}
        self._discover()

    @property
    def runs_root(self) -> Path:
        return self._launcher.runs_root

    def submit(self, run_id: str, job: TrainingJob) -> AgentRun:
        if run_id in self._runs or (self._launcher.runs_root / run_id).exists():
            raise RunExistsError(f"run {run_id} already exists")
        directory = self._launcher.prepare(job, run_id)
        process = self._launcher.start(job, directory)
        tracked = _TrackedRun(
            directory, job.metadata.name, datetime.now(UTC), process, self._launcher
        )
        self._runs[run_id] = tracked
        return tracked.summary()

    def list_runs(self) -> list[AgentRun]:
        self._discover()
        for tracked in self._runs.values():
            tracked.refresh()
        return sorted(
            (tracked.summary() for tracked in self._runs.values()),
            key=lambda run: run.created_at,
            reverse=True,
        )

    def get(self, run_id: str) -> AgentRun:
        return self._refreshed(run_id).summary()

    def events(self, run_id: str, after_seq: int = 0, limit: int = 1000) -> EventPage:
        return self._refreshed(run_id).page(after_seq, limit)

    def logs(self, run_id: str, tail_bytes: int) -> LogTail:
        path = self._tracked(run_id).directory.log_file
        if not path.is_file():
            return LogTail(text="", size=0)
        size = path.stat().st_size
        with path.open("rb") as file:
            file.seek(max(size - tail_bytes, 0))
            data = file.read()
        return LogTail(text=data.decode("utf-8", errors="replace"), size=size)

    def cancel(self, run_id: str) -> AgentRun:
        tracked = self._refreshed(run_id)
        if tracked.state.terminal:
            return tracked.summary()
        tracked.cancel_requested = True
        tracked.directory.pause_request.unlink(missing_ok=True)
        process = tracked.process
        if process is not None:
            process.terminate()
            asyncio.get_running_loop().call_later(self._grace_seconds, _kill_if_alive, process)
        tracked.refresh()
        return tracked.summary()

    def pause(self, run_id: str) -> AgentRun:
        tracked = self._refreshed(run_id)
        if tracked.state.status is not RunStatus.RUNNING:
            raise RunStateError(f"run {run_id} is {tracked.state.status}; only running runs pause")
        tracked.directory.pause_request.touch()
        return tracked.summary()

    def resume(self, run_id: str) -> AgentRun:
        tracked = self._refreshed(run_id)
        if tracked.state.status is not RunStatus.PAUSED:
            raise RunStateError(f"run {run_id} is {tracked.state.status}; only paused runs resume")
        if tracked.process is not None:
            raise RunStateError(f"run {run_id} is still saving its checkpoint; try again shortly")
        checkpoint = _paused_checkpoint(tracked.events)
        if checkpoint is None or not Path(checkpoint).is_dir():
            raise RunStateError(f"the checkpoint saved when run {run_id} paused no longer exists")
        job = load_spec(tracked.directory.spec)
        interpreter(job)
        tracked.directory.pause_request.unlink(missing_ok=True)
        tracked.write(EventType.RUN_RESUMED, {"checkpoint": checkpoint})
        tracked.process = self._launcher.start(job, tracked.directory, resume_from=checkpoint)
        tracked.cancel_requested = False
        return tracked.summary()

    def checkpoints(self, run_id: str) -> list[CheckpointInfo]:
        directory = self._tracked(run_id).directory
        try:
            job = load_spec(directory.spec)
        except (OSError, SpecValidationError):
            return []
        return list_checkpoints(directory, job)

    def usage(self, run_id: str) -> RunUsage:
        directory = self._tracked(run_id).directory
        return run_usage(directory, _job(directory))

    def delete_files(self, run_id: str, scope: FileScope) -> RunUsage:
        tracked = self._refreshed(run_id)
        if not tracked.state.terminal:
            raise RunStateError(
                f"run {run_id} is {tracked.state.status}; only finished runs free their space"
            )
        return delete_files(tracked.directory, _job(tracked.directory), scope)

    def directory(self, run_id: str) -> RunDirectory:
        return self._tracked(run_id).directory

    def _tracked(self, run_id: str) -> _TrackedRun:
        try:
            return self._runs[run_id]
        except KeyError:
            raise UnknownRunError(run_id) from None

    def _refreshed(self, run_id: str) -> _TrackedRun:
        tracked = self._tracked(run_id)
        tracked.refresh()
        return tracked

    def _discover(self) -> None:
        root = self._launcher.runs_root
        if not root.is_dir():
            return
        for path in root.iterdir():
            if path.name in self._runs or not (path / "spec.yaml").is_file():
                continue
            directory = RunDirectory(path)
            tracked = _TrackedRun(
                directory,
                _run_name(directory),
                datetime.fromtimestamp(directory.spec.stat().st_mtime, UTC),
                None,
                self._launcher,
            )
            tracked.refresh()
            self._runs[path.name] = tracked


def _load_job(directory: RunDirectory) -> TrainingJob | None:
    try:
        return load_spec(directory.spec)
    except (OSError, SpecValidationError):
        return None


def _run_name(directory: RunDirectory) -> str:
    try:
        return load_spec(directory.spec).metadata.name
    except (OSError, SpecValidationError):
        return directory.run_id


def _paused_checkpoint(events: list[Event]) -> str | None:
    for event in reversed(events):
        if event.type is EventType.RUN_PAUSED:
            checkpoint = event.data.get("checkpoint")
            return checkpoint if isinstance(checkpoint, str) else None
    return None


def _adopt(directory: RunDirectory) -> RunProcess | None:
    try:
        record = json.loads(directory.process.read_text(encoding="utf-8"))
        process = psutil.Process(int(record["pid"]))
        same = abs(process.create_time() - float(record["create_time"])) < _CREATE_TIME_TOLERANCE
    except (OSError, ValueError, KeyError, psutil.Error):
        return None
    return AdoptedProcess(process) if same else None


def _abandoned(directory: RunDirectory) -> bool:
    if directory.process.is_file():
        return True
    try:
        age = time.time() - directory.spec.stat().st_mtime
    except OSError:
        return True
    return age > START_GRACE_SECONDS


def _kill_if_alive(process: RunProcess) -> None:
    if process.poll() is None:
        process.kill()


def _job(directory: RunDirectory) -> TrainingJob | None:
    try:
        return load_spec(directory.spec)
    except (OSError, SpecValidationError):
        return None
