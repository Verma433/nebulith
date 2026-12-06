from datetime import datetime
from typing import Any, Self

from pydantic import BaseModel, ConfigDict

from nebulith.events import RunStatus
from nebulith.protocol import Issue
from nebulith.server.db import RunRecord


class ApiModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class Health(ApiModel):
    status: str
    version: str


class SpecPayload(ApiModel):
    spec: dict[str, Any] | str


class RunRequest(SpecPayload):
    target: str = "local"


class ValidationReport(ApiModel):
    valid: bool
    issues: list[Issue]


class TargetOut(ApiModel):
    name: str
    kind: str
    connected: bool
    error: str | None = None


class RunOut(ApiModel):
    id: str
    name: str
    target: str
    status: RunStatus
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    last_seq: int
    step: int | None
    max_steps: int | None
    error: str | None
    directory: str | None

    @classmethod
    def of(cls, record: RunRecord) -> Self:
        return cls(
            id=record.id,
            name=record.name,
            target=record.target,
            status=RunStatus(record.status),
            created_at=record.created_at,
            started_at=record.started_at,
            finished_at=record.finished_at,
            last_seq=record.last_seq,
            step=record.step,
            max_steps=record.max_steps,
            error=record.error,
            directory=record.directory,
        )


class RunDetail(RunOut):
    spec: str

    @classmethod
    def of(cls, record: RunRecord) -> Self:
        return cls.model_validate(RunOut.of(record).model_dump() | {"spec": record.spec})
