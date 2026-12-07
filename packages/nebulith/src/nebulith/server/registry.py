from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nebulith.common.ids import new_id
from nebulith.events import Event, EventType
from nebulith.server.access import Visibility, visible
from nebulith.server.db import Database, ModelRecord, RunRecord
from nebulith.server.errors import NotFoundError
from nebulith.server.schemas import ModelDetail, ModelOut, ModelRef, ModelUpdate
from nebulith.server.specs import SpecRejectedError, accepted_job
from nebulith.spec import TrainingJob
from nebulith.spec.model import HubModel, LocalModel

REGISTERED_KINDS = frozenset({"adapter", "model", "merged", "gguf"})
FULL_WEIGHTS = ("model", "merged")
MAX_ANCESTORS = 32


class ModelNotFoundError(NotFoundError):
    def __init__(self, model_id: str) -> None:
        super().__init__("model", model_id)


class ModelRegistry:
    """Versions of the models runs exported, with their lineage and tags (ADR-0018)."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def list_models(
        self,
        name: str | None = None,
        tag: str | None = None,
        project: str | None = None,
        visibility: Visibility | None = None,
    ) -> list[ModelOut]:
        query = (
            select(ModelRecord)
            .where(visible(visibility, ModelRecord.project, ModelRecord.owner))
            .order_by(ModelRecord.name, ModelRecord.version.desc(), ModelRecord.kind)
        )
        if name is not None:
            query = query.where(ModelRecord.name == name)
        if project is not None:
            query = query.where(ModelRecord.project == project)
        async with self._db.session() as session:
            records = (await session.scalars(query)).all()
        return [ModelOut.of(record) for record in records if tag is None or tag in record.tags]

    async def detail(self, model_id: str) -> ModelDetail:
        async with self._db.session() as session:
            record = await _load(session, model_id)
            ancestors: list[ModelRef] = []
            parent_id = record.parent_id
            while parent_id and len(ancestors) < MAX_ANCESTORS:
                parent = await session.get(ModelRecord, parent_id)
                if parent is None:
                    break
                ancestors.append(
                    ModelRef(
                        id=parent.id, name=parent.name, version=parent.version, kind=parent.kind
                    )
                )
                parent_id = parent.parent_id
            return ModelDetail.model_validate(
                ModelOut.of(record).model_dump() | {"ancestors": ancestors}
            )

    async def update(self, model_id: str, payload: ModelUpdate) -> ModelOut:
        async with self._db.session() as session:
            record = await _load(session, model_id)
            if payload.tags is not None:
                record.tags = list(dict.fromkeys(payload.tags))
            if payload.description is not None:
                record.description = payload.description
            await session.commit()
            return ModelOut.of(record)

    async def delete(self, model_id: str) -> None:
        async with self._db.session() as session:
            await session.delete(await _load(session, model_id))
            await session.commit()

    @staticmethod
    async def register(
        session: AsyncSession, run: RunRecord, events: Sequence[Event]
    ) -> list[ModelRecord]:
        """Add the models a run exported; the caller commits."""
        artifacts = [
            event
            for event in events
            if event.type is EventType.ARTIFACT_CREATED
            and event.data.get("kind") in REGISTERED_KINDS
        ]
        if not artifacts:
            return []
        job = _job(run.spec)
        version = await _version(session, run)
        base_model, parent_id = await _origin(session, run, job)
        added: list[ModelRecord] = []
        for event in artifacts:
            size = event.data.get("bytes")
            added.append(
                ModelRecord(
                    id=new_id(),
                    name=run.name,
                    version=version,
                    kind=str(event.data["kind"]),
                    run_id=run.id,
                    target=run.target,
                    path=str(event.data.get("path", "")),
                    bytes=size if isinstance(size, int) else None,
                    base_model=base_model,
                    parent_id=parent_id,
                    project=run.project,
                    tags=list(job.metadata.tags) if job else [],
                    description="",
                    created_at=event.ts or datetime.now(UTC),
                    owner=run.owner,
                )
            )
        session.add_all(added)
        return added


async def _load(session: AsyncSession, model_id: str) -> ModelRecord:
    record = await session.get(ModelRecord, model_id)
    if record is None:
        raise ModelNotFoundError(model_id)
    return record


def _job(spec: str) -> TrainingJob | None:
    try:
        return accepted_job(spec)
    except SpecRejectedError:
        return None


async def _version(session: AsyncSession, run: RunRecord) -> int:
    existing = await session.scalar(
        select(ModelRecord.version).where(ModelRecord.run_id == run.id).limit(1)
    )
    if existing is not None:
        return existing
    latest = await session.scalar(
        select(func.max(ModelRecord.version)).where(ModelRecord.name == run.name)
    )
    return (latest or 0) + 1


async def _origin(
    session: AsyncSession, run: RunRecord, job: TrainingJob | None
) -> tuple[str | None, str | None]:
    match job.model if job else None:
        case HubModel(id=name):
            return name, None
        case LocalModel(path=path):
            candidates = await session.scalars(
                select(ModelRecord).where(
                    ModelRecord.target == run.target, ModelRecord.kind.in_(FULL_WEIGHTS)
                )
            )
            wanted = _normalized(path)
            for candidate in candidates:
                if _normalized(candidate.path) == wanted:
                    return candidate.base_model or path, candidate.id
            return path, None
        case None:
            return None, None
        case _:
            return "config", None


def _normalized(path: str) -> str:
    return path.replace("\\", "/").rstrip("/")
