from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any, cast

from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nebulith.events import EventType, RunStatus
from nebulith.protocol import Provenance
from nebulith.server.access import ProjectRole, Visibility
from nebulith.server.db import (
    Database,
    EventRecord,
    PresetRecord,
    ProjectMemberRecord,
    ProjectRecord,
    RunRecord,
)
from nebulith.server.errors import ConflictError, NotFoundError
from nebulith.server.lineage import project_lineage
from nebulith.server.schemas import (
    Lineage,
    MemberKind,
    ProjectDataset,
    ProjectDetail,
    ProjectIn,
    ProjectModel,
    ProjectOut,
)

TERMINAL = [status.value for status in RunStatus if status.terminal]

EventRow = tuple[str, str, datetime, dict[str, Any]]


class ProjectNotFoundError(NotFoundError):
    def __init__(self, name: str) -> None:
        super().__init__("project", name)


class ProjectService:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def list_projects(self, visibility: Visibility | None = None) -> list[ProjectOut]:
        query = select(ProjectRecord)
        if visibility is not None:
            query = query.where(ProjectRecord.name.in_(visibility.projects))
        async with self._db.session() as session:
            records = (await session.scalars(query)).all()
            counts = await _counts(session)
        projects = [ProjectOut.of(record, **counts.get(record.name, {})) for record in records]
        return sorted(projects, key=lambda p: p.last_activity or p.created_at, reverse=True)

    async def detail(self, name: str) -> ProjectDetail:
        async with self._db.session() as session:
            record = await _load(session, name)
            counts = (await _counts(session, name)).get(name, {})
            provenance = await _events(session, name, EventType.RUN_PROVENANCE)
            artifacts = await _events(session, name, EventType.ARTIFACT_CREATED)
        return ProjectDetail.model_validate(
            ProjectOut.of(record, **counts).model_dump()
            | {"datasets": _datasets(provenance), "models": _models(artifacts)}
        )

    async def lineage(self, name: str) -> Lineage:
        async with self._db.session() as session:
            await _load(session, name)
        return await project_lineage(self._db, name)

    async def summary(self, name: str) -> ProjectOut:
        async with self._db.session() as session:
            record = await _load(session, name)
            counts = (await _counts(session, name)).get(name, {})
        return ProjectOut.of(record, **counts)

    async def exists(self, name: str) -> bool:
        async with self._db.session() as session:
            return await session.get(ProjectRecord, name) is not None

    async def create(self, payload: ProjectIn, creator: str | None = None) -> ProjectOut:
        async with self._db.session() as session:
            if await session.get(ProjectRecord, payload.name) is not None:
                raise ConflictError(f"project {payload.name} already exists")
            record = ProjectRecord(
                name=payload.name, description=payload.description, created_at=datetime.now(UTC)
            )
            session.add(record)
            await session.flush()
            _make_maintainer(session, payload.name, creator)
            await session.commit()
            return ProjectOut.of(record)

    async def update(self, name: str, description: str) -> ProjectOut:
        async with self._db.session() as session:
            record = await _load(session, name)
            record.description = description
            await session.commit()
            counts = (await _counts(session, name)).get(name, {})
            return ProjectOut.of(record, **counts)

    async def delete(self, name: str) -> None:
        async with self._db.session() as session:
            record = await _load(session, name)
            counts = (await _counts(session, name)).get(name, {})
            if counts.get("runs") or counts.get("presets"):
                raise ConflictError(
                    f"project {name} still has runs or presets; move or delete them first"
                )
            await session.delete(record)
            await session.commit()

    async def require(self, session: AsyncSession, name: str) -> None:
        await _load(session, name)

    @staticmethod
    def make_maintainer(session: AsyncSession, project: str, creator: str | None) -> None:
        _make_maintainer(session, project, creator)

    @staticmethod
    async def ensure(session: AsyncSession, name: str, creator: str | None = None) -> None:
        if await session.get(ProjectRecord, name) is None:
            session.add(ProjectRecord(name=name, description="", created_at=datetime.now(UTC)))
            await session.flush()
            _make_maintainer(session, name, creator)


def _make_maintainer(session: AsyncSession, project: str, creator: str | None) -> None:
    if creator is not None:
        session.add(
            ProjectMemberRecord(
                project=project,
                kind=MemberKind.USER.value,
                member=creator,
                role=ProjectRole.MAINTAINER.value,
            )
        )


async def _load(session: AsyncSession, name: str) -> ProjectRecord:
    record = await session.get(ProjectRecord, name)
    if record is None:
        raise ProjectNotFoundError(name)
    return record


async def _counts(session: AsyncSession, name: str | None = None) -> dict[str, dict[str, Any]]:
    runs = select(
        RunRecord.project,
        func.count(),
        func.count().filter(RunRecord.status.not_in(TERMINAL)),
        func.max(RunRecord.created_at),
    ).group_by(RunRecord.project)
    presets = select(PresetRecord.project, func.count()).group_by(PresetRecord.project)
    if name is not None:
        runs = runs.where(RunRecord.project == name)
        presets = presets.where(PresetRecord.project == name)
    counts: dict[str, dict[str, Any]] = {}
    for project, total, active, latest in (await session.execute(runs)).all():
        if project is not None:
            counts[project] = {"runs": total, "active_runs": active, "last_activity": latest}
    for project, total in (await session.execute(presets)).all():
        if project is not None:
            counts.setdefault(project, {})["presets"] = total
    return counts


async def _events(session: AsyncSession, name: str, event_type: EventType) -> list[EventRow]:
    query = (
        select(RunRecord.id, RunRecord.name, EventRecord.ts, EventRecord.data)
        .join(EventRecord, EventRecord.run_id == RunRecord.id)
        .where(RunRecord.project == name, EventRecord.type == event_type.value)
        .order_by(EventRecord.ts.desc())
    )
    return [cast(EventRow, tuple(row)) for row in (await session.execute(query)).all()]


def _datasets(rows: Iterable[EventRow]) -> list[ProjectDataset]:
    versions: dict[tuple[str, str, str | None, str | None], dict[str, Any]] = {}
    for run_id, _name, ts, data in rows:
        try:
            provenance = Provenance.model_validate(data)
        except ValidationError:
            continue
        for dataset in provenance.datasets:
            key = (dataset.path, dataset.format, dataset.sha256, dataset.commit)
            entry = versions.setdefault(
                key,
                {
                    "path": dataset.path,
                    "format": dataset.format,
                    "sha256": dataset.sha256,
                    "commit": dataset.commit,
                    "bytes": dataset.bytes,
                    "files": dataset.files,
                    "runs": [],
                    "last_used": ts,
                },
            )
            if run_id not in entry["runs"]:
                entry["runs"].append(run_id)
    return [ProjectDataset.model_validate(entry) for entry in versions.values()]


def _models(rows: Iterable[EventRow]) -> list[ProjectModel]:
    return [
        ProjectModel(
            run_id=run_id,
            run_name=name,
            kind=str(data.get("kind", "")),
            path=str(data.get("path", "")),
            bytes=data.get("bytes"),
            created_at=ts,
        )
        for run_id, name, ts, data in rows
    ]
