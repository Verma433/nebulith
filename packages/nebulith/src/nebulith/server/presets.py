from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from nebulith.common.ids import new_id
from nebulith.server.access import Visibility, visible
from nebulith.server.db import Database, PresetRecord
from nebulith.server.errors import ConflictError, NotFoundError
from nebulith.server.projects import ProjectService
from nebulith.server.schemas import PresetIn, PresetOut
from nebulith.server.specs import SpecRejectedError, issues_of
from nebulith.spec import SpecValidationError, dump_yaml, read_yaml, validate_spec


class PresetNotFoundError(NotFoundError):
    def __init__(self, preset_id: str) -> None:
        super().__init__("preset", preset_id)


class PresetService:
    def __init__(self, db: Database, projects: ProjectService) -> None:
        self._db = db
        self._projects = projects

    async def list_presets(
        self, project: str | None = None, visibility: Visibility | None = None
    ) -> list[PresetOut]:
        query = (
            select(PresetRecord)
            .where(visible(visibility, PresetRecord.project, PresetRecord.owner))
            .order_by(PresetRecord.updated_at.desc())
        )
        if project is not None:
            query = query.where(PresetRecord.project == project)
        async with self._db.session() as session:
            records = (await session.scalars(query)).all()
        return [_out(record) for record in records]

    async def get(self, preset_id: str) -> PresetOut:
        async with self._db.session() as session:
            return _out(await _load(session, preset_id))

    async def create(self, payload: PresetIn, owner: str | None = None) -> PresetOut:
        text = _spec_text(payload.spec)
        now = datetime.now(UTC)
        async with self._db.session() as session:
            await self._check(session, payload, owner)
            record = PresetRecord(
                id=new_id(),
                name=payload.name,
                description=payload.description,
                project=payload.project,
                spec=text,
                created_at=now,
                updated_at=now,
                owner=owner,
            )
            session.add(record)
            await session.commit()
            return _out(record)

    async def update(self, preset_id: str, payload: PresetIn) -> PresetOut:
        text = _spec_text(payload.spec)
        async with self._db.session() as session:
            record = await _load(session, preset_id)
            await self._check(session, payload, record.owner, ignore=preset_id)
            record.name = payload.name
            record.description = payload.description
            record.project = payload.project
            record.spec = text
            record.updated_at = datetime.now(UTC)
            await session.commit()
            return _out(record)

    async def delete(self, preset_id: str) -> None:
        async with self._db.session() as session:
            await session.delete(await _load(session, preset_id))
            await session.commit()

    async def _check(
        self,
        session: AsyncSession,
        payload: PresetIn,
        owner: str | None,
        ignore: str | None = None,
    ) -> None:
        if payload.project is not None:
            await self._projects.require(session, payload.project)
            scope = PresetRecord.project == payload.project
        else:
            scope = PresetRecord.project.is_(None) & (
                PresetRecord.owner.is_(None) if owner is None else PresetRecord.owner == owner
            )
        query = select(PresetRecord.id).where(PresetRecord.name == payload.name, scope)
        clash = (await session.scalars(query)).first()
        if clash is not None and clash != ignore:
            where = f"project {payload.project}" if payload.project else "your presets"
            raise ConflictError(f"a preset named {payload.name} already exists in {where}")


async def _load(session: AsyncSession, preset_id: str) -> PresetRecord:
    record = await session.get(PresetRecord, preset_id)
    if record is None:
        raise PresetNotFoundError(preset_id)
    return record


def _spec_text(spec: dict[str, Any] | str) -> str:
    if not isinstance(spec, str):
        return dump_yaml(spec)
    try:
        read_yaml(spec)
    except SpecValidationError as exc:
        raise SpecRejectedError(issues_of(exc.issues)) from exc
    return spec


def _out(record: PresetRecord) -> PresetOut:
    try:
        valid = validate_spec(read_yaml(record.spec)).ok
    except SpecValidationError:
        valid = False
    return PresetOut.of(record, valid=valid)
