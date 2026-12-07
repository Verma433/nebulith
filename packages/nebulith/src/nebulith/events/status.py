from collections.abc import Iterable
from datetime import datetime
from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict

from nebulith.events.log import Event, EventType


class RunStatus(StrEnum):
    QUEUED = "queued"
    PROVISIONING = "provisioning"
    RUNNING = "running"
    PAUSED = "paused"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}


_OUTCOMES = {
    EventType.RUN_FINISHED: RunStatus.SUCCEEDED,
    EventType.RUN_FAILED: RunStatus.FAILED,
    EventType.RUN_CANCELLED: RunStatus.CANCELLED,
}


class RunState(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: RunStatus = RunStatus.PROVISIONING
    last_seq: int = 0
    started_at: datetime | None = None
    finished_at: datetime | None = None
    step: int | None = None
    max_steps: int | None = None
    error: str | None = None
    restarts: int = 0

    @property
    def terminal(self) -> bool:
        return self.status.terminal

    def apply(self, event: Event) -> Self:
        if event.seq <= self.last_seq:
            return self
        changes: dict[str, Any] = {"last_seq": event.seq}
        if self.terminal:
            return self.model_copy(update=changes)
        if event.step is not None:
            changes["step"] = event.step
        match event.type:
            case EventType.RUN_STARTED:
                changes |= {"status": RunStatus.RUNNING, "started_at": self.started_at or event.ts}
            case EventType.RUN_PAUSED:
                changes["status"] = RunStatus.PAUSED
            case EventType.RUN_RESUMED:
                changes["status"] = RunStatus.RUNNING
            case EventType.RUN_RESTARTING:
                changes |= {"status": RunStatus.QUEUED, "restarts": self.restarts + 1}
            case EventType.TRAIN_STARTED:
                changes["max_steps"] = event.data.get("max_steps")
            case outcome if outcome in _OUTCOMES:
                changes |= {"status": _OUTCOMES[outcome], "finished_at": event.ts}
                if outcome is EventType.RUN_FAILED:
                    changes["error"] = event.data.get("message")
            case _:
                pass
        return self.model_copy(update=changes)

    def apply_all(self, events: Iterable[Event]) -> Self:
        state = self
        for event in events:
            state = state.apply(event)
        return state
