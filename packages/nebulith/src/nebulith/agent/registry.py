import asyncio
import bisect
import contextlib
import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, cast

import psutil

from nebulith.agent.launchers import LocalLauncher, record_exit
from nebulith.agent.launchers.local import CANCEL_GRACE_SECONDS
from nebulith.common.runs import RunDirectory
from nebulith.events import Event, EventTail, RunState
from nebulith.protocol import AgentRun, EventPage, LogTail
from nebulith.spec import SpecValidationError, TrainingJob, load_spec

UNKNOWN_EXIT_CODE = -1
START_GRACE_SECONDS = 60.0
_CREATE_TIME_TOLERANCE = 1.0


class UnknownRunError(KeyError):
    pass


class RunExistsError(ValueError):
    pass


class RunProcess(Protocol):
    @property
    def pid(self) -> int: ...

    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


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
    state: RunState = field(default_factory=RunState)
    events: list[Event] = field(default_factory=list[Event])
    cancel_requested: bool = False
    tail: EventTail = field(init=False)

    def __post_init__(self) -> None:
        self.tail = EventTail(self.directory.events)

    def refresh(self) -> None:
        self._consume()
        if self.state.terminal:
            if self.process is not None and self.process.poll() is not None:
                self.process = None
            return
        if self.process is None:
            self.process = _adopt(self.directory)
            if self.process is None:
                if _abandoned(self.directory):
                    self._record_exit(None)
                return
        returncode = self.process.poll()
        if returncode is not None:
            self.process = None
            self._record_exit(returncode)

    def _record_exit(self, returncode: int | None) -> None:
        record_exit(self.directory, cancelled=self.cancel_requested, returncode=returncode)
        self._consume()

    def summary(self) -> AgentRun:
        return AgentRun(
            id=self.directory.run_id,
            name=self.name,
            created_at=self.created_at,
            directory=str(self.directory.root),
            state=self.state,
            pid=self.process.pid if self.process else None,
            cancel_requested=self.cancel_requested,
        )

    def page(self, after_seq: int, limit: int) -> EventPage:
        start = bisect.bisect_right(self.events, after_seq, key=lambda event: event.seq)
        return EventPage(events=self.events[start : start + limit], state=self.state)

    def _consume(self) -> None:
        new = self.tail.poll()
        self.events.extend(new)
        self.state = self.state.apply_all(new)


class RunRegistry:
    def __init__(
        self, launcher: LocalLauncher, *, grace_seconds: float = CANCEL_GRACE_SECONDS
    ) -> None:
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
        started = self._launcher.start(job, directory)
        tracked = _TrackedRun(
            directory, job.metadata.name, datetime.now(UTC), process=started.process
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
        process = tracked.process
        if process is not None:
            process.terminate()
            asyncio.get_running_loop().call_later(self._grace_seconds, _kill_if_alive, process)
        tracked.refresh()
        return tracked.summary()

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
                process=None,
            )
            tracked.refresh()
            self._runs[path.name] = tracked


def _run_name(directory: RunDirectory) -> str:
    try:
        return load_spec(directory.spec).metadata.name
    except (OSError, SpecValidationError):
        return directory.run_id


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
