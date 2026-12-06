from datetime import datetime
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field

from nebulith.events import Event, RunState
from nebulith.spec import Severity, SpecIssue

RUN_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"
TOKEN_ENV = "NEBULITH_AGENT_TOKEN"  # noqa: S105


class WireModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class Issue(WireModel):
    path: str
    message: str
    code: str
    severity: Severity = Severity.ERROR

    @classmethod
    def of(cls, issue: SpecIssue) -> Self:
        return cls(path=issue.path, message=issue.message, code=issue.code, severity=issue.severity)


class AgentInfo(WireModel):
    version: str
    hostname: str
    os: str
    pid: int
    runs_root: str


class RunSubmission(WireModel):
    run_id: str = Field(pattern=RUN_ID_PATTERN)
    spec: dict[str, Any]


class AgentRun(WireModel):
    id: str
    name: str
    created_at: datetime
    directory: str
    state: RunState
    pid: int | None = None
    cancel_requested: bool = False


class EventPage(WireModel):
    events: list[Event]
    state: RunState


class LogTail(WireModel):
    text: str
    size: int
