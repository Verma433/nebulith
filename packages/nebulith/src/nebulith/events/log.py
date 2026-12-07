import os
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class EventType(StrEnum):
    RUN_STARTED = "run.started"
    RUN_PROVENANCE = "run.provenance"
    TRAIN_STARTED = "train.started"
    METRIC = "metric"
    SYSTEM = "system"
    CHECKPOINT_SAVED = "checkpoint.saved"
    ARTIFACT_CREATED = "artifact.created"
    DIAGNOSIS = "diagnosis"
    RUN_PAUSED = "run.paused"
    RUN_RESUMED = "run.resumed"
    RUN_RESTARTING = "run.restarting"
    RUN_FINISHED = "run.finished"
    RUN_FAILED = "run.failed"
    RUN_CANCELLED = "run.cancelled"


TERMINAL_EVENTS = frozenset({EventType.RUN_FINISHED, EventType.RUN_FAILED, EventType.RUN_CANCELLED})


class Event(BaseModel):
    model_config = ConfigDict(frozen=True)

    seq: int
    ts: datetime
    type: EventType
    step: int | None = None
    data: dict[str, Any] = Field(default_factory=dict[str, Any])

    @property
    def terminal(self) -> bool:
        return self.type in TERMINAL_EVENTS


class EventSink(Protocol):
    def emit(
        self,
        event_type: EventType,
        data: Mapping[str, Any] | None = None,
        *,
        step: int | None = None,
    ) -> None: ...

    def close(self) -> None: ...


class NullSink:
    def emit(
        self,
        event_type: EventType,
        data: Mapping[str, Any] | None = None,
        *,
        step: int | None = None,
    ) -> None:
        pass

    def close(self) -> None:
        pass


class EventWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = max((event.seq for event in read_events(path)), default=0)
        self._file = path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def emit(
        self,
        event_type: EventType,
        data: Mapping[str, Any] | None = None,
        *,
        step: int | None = None,
    ) -> None:
        self.write(event_type, data, step=step)

    def write(
        self,
        event_type: EventType,
        data: Mapping[str, Any] | None = None,
        *,
        step: int | None = None,
    ) -> Event:
        with self._lock:
            self._seq += 1
            event = Event(
                seq=self._seq,
                ts=datetime.now(UTC),
                type=event_type,
                step=step,
                data=dict(data or {}),
            )
            self._file.write(event.model_dump_json() + "\n")
            self._file.flush()
            if event.terminal or event.type is EventType.RUN_PAUSED:
                os.fsync(self._file.fileno())
            return event

    def close(self) -> None:
        with self._lock:
            self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class EventTail:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._offset = 0
        self._pending = b""

    def poll(self) -> list[Event]:
        if not self._path.exists():
            return []
        with self._path.open("rb") as file:
            file.seek(self._offset)
            chunk = file.read()
        self._offset += len(chunk)
        *lines, self._pending = (self._pending + chunk).split(b"\n")
        return [event for line in lines if (event := _parse(line)) is not None]


def read_events(path: Path, after_seq: int = 0) -> list[Event]:
    return [event for event in EventTail(path).poll() if event.seq > after_seq]


def _parse(line: bytes) -> Event | None:
    if not line.strip():
        return None
    try:
        return Event.model_validate_json(line)
    except ValidationError:
        return None
