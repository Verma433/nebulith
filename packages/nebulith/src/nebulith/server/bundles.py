import io
import json
import re
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select

from nebulith import __version__
from nebulith.common.ids import new_id
from nebulith.events import RunStatus
from nebulith.server.db import (
    Database,
    EventRecord,
    ModelRecord,
    PresetRecord,
    ProjectRecord,
    RunRecord,
)
from nebulith.server.errors import ConflictError
from nebulith.server.projects import ProjectService
from nebulith.server.schemas import ProjectOut
from nebulith.spec import NAME_PATTERN, dump_yaml, read_yaml

BUNDLE_FORMAT = "nebulith.project-bundle"
BUNDLE_VERSION = 1
MAX_BUNDLE_BYTES = 512 * 1024 * 1024
MAX_UNPACKED_BYTES = 4 * 1024 * 1024 * 1024
MAX_ENTRIES = 100_000
_RUN_EVENTS = re.compile(r"^events/([A-Za-z0-9_.-]{1,128})\.jsonl$")
_FIELDS: dict[type[Any], tuple[str, ...]] = {
    RunRecord: (
        "id", "name", "target", "spec", "status", "created_at", "started_at", "finished_at",
        "last_seq", "step", "max_steps", "error", "directory", "parent_id", "parent_relation",
        "parent_checkpoint", "priority", "owner",
    ),
    PresetRecord: ("id", "name", "description", "spec", "created_at", "updated_at", "owner"),
    ModelRecord: (
        "id", "name", "version", "kind", "run_id", "target", "path", "bytes", "base_model",
        "parent_id", "tags", "description", "created_at", "owner",
    ),
}  # fmt: skip


class BundleError(ValueError):
    pass


class Manifest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    format: str
    version: int
    project: str = Field(pattern=NAME_PATTERN)
    description: str = ""
    nebulith: str = ""
    exported_at: datetime | None = None


class ProjectBundles:
    """Whole projects as portable zip files: runs, events, presets and model records (PRJ-5)."""

    def __init__(self, db: Database, projects: ProjectService) -> None:
        self._db = db
        self._projects = projects

    async def export(self, name: str) -> bytes:
        async with self._db.session() as session:
            await self._projects.require(session, name)
            project = await session.get(ProjectRecord, name)
            runs = (await session.scalars(select(RunRecord).where(RunRecord.project == name))).all()
            presets = (
                await session.scalars(select(PresetRecord).where(PresetRecord.project == name))
            ).all()
            models = (
                await session.scalars(select(ModelRecord).where(ModelRecord.project == name))
            ).all()
            events: dict[str, list[EventRecord]] = {run.id: [] for run in runs}
            query = (
                select(EventRecord)
                .where(EventRecord.run_id.in_(list(events)))
                .order_by(EventRecord.run_id, EventRecord.seq)
            )
            for event in (await session.scalars(query)).all():
                events[event.run_id].append(event)
        manifest = Manifest(
            format=BUNDLE_FORMAT,
            version=BUNDLE_VERSION,
            project=name,
            description=project.description if project else "",
            nebulith=__version__,
            exported_at=datetime.now(UTC),
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", manifest.model_dump_json(indent=2))
            archive.writestr("runs.jsonl", _jsonl(_row(run) for run in runs))
            archive.writestr("presets.jsonl", _jsonl(_row(preset) for preset in presets))
            archive.writestr("models.jsonl", _jsonl(_row(model) for model in models))
            for run_id, records in events.items():
                archive.writestr(f"events/{run_id}.jsonl", _jsonl(_event(e) for e in records))
        return buffer.getvalue()

    async def import_bundle(
        self, data: bytes, *, name: str | None = None, owner: str | None = None
    ) -> ProjectOut:
        contents = _read(data)
        manifest = contents.manifest
        project = name or manifest.project
        if re.fullmatch(NAME_PATTERN, project) is None:
            raise BundleError(f"{project} is not a valid project name")
        now = datetime.now(UTC)
        run_ids = {row["id"]: new_id() for row in contents.runs}
        model_ids = {row["id"]: new_id() for row in contents.models}
        async with self._db.session() as session:
            if await session.get(ProjectRecord, project) is not None:
                raise ConflictError(f"project {project} already exists; import it under a new name")
            session.add(
                ProjectRecord(name=project, description=manifest.description, created_at=now)
            )
            await session.flush()
            ProjectService.make_maintainer(session, project, owner)
            for row in contents.runs:
                old = row["id"]
                record = _record(RunRecord, row, id=run_ids[old], project=project, owner=owner)
                record.spec = _respec(record.spec, project)
                record.parent_id = run_ids.get(row.get("parent_id") or "")
                if record.parent_id is None:
                    record.parent_relation = record.parent_checkpoint = None
                status = _status(record.status)
                if not status.terminal:
                    record.status = RunStatus.CANCELLED.value
                    record.error = f"imported while {status.value}"
                    record.finished_at = record.finished_at or now
                session.add(record)
            await session.flush()
            for old, new in run_ids.items():
                session.add_all(_event_record(new, event) for event in contents.events.get(old, []))
            for row in contents.presets:
                preset = _record(PresetRecord, row, id=new_id(), project=project, owner=owner)
                preset.spec = _respec(preset.spec, project)
                session.add(preset)
            for row in contents.models:
                model = _record(
                    ModelRecord,
                    row,
                    id=model_ids[row["id"]],
                    project=project,
                    owner=owner,
                    run_id=run_ids.get(row.get("run_id") or "", ""),
                )
                model.parent_id = model_ids.get(row.get("parent_id") or "")
                session.add(model)
            await session.commit()
        return await self._projects.summary(project)


class _Contents(BaseModel):
    manifest: Manifest
    runs: list[dict[str, Any]]
    presets: list[dict[str, Any]]
    models: list[dict[str, Any]]
    events: dict[str, list[dict[str, Any]]]


def _read(data: bytes) -> _Contents:
    if len(data) > MAX_BUNDLE_BYTES:
        raise BundleError(f"the bundle is larger than {MAX_BUNDLE_BYTES // 2**20} MiB")
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise BundleError("the file is not a zip archive") from exc
    with archive:
        entries = archive.infolist()
        if len(entries) > MAX_ENTRIES:
            raise BundleError(f"the bundle has more than {MAX_ENTRIES} files")
        if sum(entry.file_size for entry in entries) > MAX_UNPACKED_BYTES:
            raise BundleError("the bundle unpacks to more than 4 GiB")
        names = {entry.filename for entry in entries}
        if "manifest.json" not in names:
            raise BundleError("the bundle has no manifest.json")
        try:
            manifest = Manifest.model_validate_json(archive.read("manifest.json"))
        except ValidationError as exc:
            raise BundleError(f"manifest.json is not valid: {exc.errors()[0]['msg']}") from exc
        if manifest.format != BUNDLE_FORMAT or manifest.version > BUNDLE_VERSION:
            raise BundleError(
                f"this is not a project bundle this version can read ({manifest.format} "
                f"v{manifest.version})"
            )

        def lines(member: str) -> list[dict[str, Any]]:
            if member not in names:
                return []
            try:
                text = archive.read(member).decode("utf-8")
                return [json.loads(line) for line in text.splitlines() if line.strip()]
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BundleError(f"{member} is not JSON Lines") from exc

        events = {
            match.group(1): lines(entry)
            for entry in names
            if (match := _RUN_EVENTS.fullmatch(entry)) is not None
        }
        contents = _Contents(
            manifest=manifest,
            runs=lines("runs.jsonl"),
            presets=lines("presets.jsonl"),
            models=lines("models.jsonl"),
            events=events,
        )
    for kind, rows in (
        ("runs", contents.runs),
        ("presets", contents.presets),
        ("models", contents.models),
    ):
        if any(not isinstance(row.get("id"), str) for row in rows):
            raise BundleError(f"{kind}.jsonl has records without an id")
    return contents


def _status(value: str) -> RunStatus:
    try:
        return RunStatus(value)
    except ValueError as exc:
        raise BundleError(f"a run in the bundle has an unknown status {value!r}") from exc


def _row(record: Any) -> dict[str, Any]:
    return {name: getattr(record, name) for name in _FIELDS[type(record)]}


def _record[R](model: type[R], row: dict[str, Any], **overrides: Any) -> R:
    fields = _FIELDS[model]
    values: dict[str, Any] = {name: row.get(name) for name in fields} | overrides
    for name in ("created_at", "updated_at", "started_at", "finished_at"):
        value = values.get(name)
        if isinstance(value, str):
            values[name] = datetime.fromisoformat(value)
    if model is ModelRecord:
        tags = values.get("tags")
        values["tags"] = (
            [str(tag) for tag in cast(list[object], tags)] if isinstance(tags, list) else []
        )
    try:
        return model(**values)
    except (TypeError, ValueError) as exc:
        raise BundleError(f"a {model.__name__} in the bundle is not valid: {exc}") from exc


def _respec(spec: str | None, project: str) -> str:
    if not spec:
        return ""
    try:
        data = read_yaml(spec)
    except ValueError:
        return spec
    metadata = data.get("metadata")
    if isinstance(metadata, dict):
        metadata["project"] = project
    return dump_yaml(data)


def _event(record: EventRecord) -> dict[str, Any]:
    return {
        "seq": record.seq,
        "ts": record.ts.isoformat(),
        "type": record.type,
        "step": record.step,
        "data": record.data,
    }


def _event_record(run_id: str, event: dict[str, Any]) -> EventRecord:
    try:
        return EventRecord(
            run_id=run_id,
            seq=int(event["seq"]),
            ts=datetime.fromisoformat(str(event["ts"])),
            type=str(event["type"]),
            step=event.get("step"),
            data=dict(event.get("data") or {}),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise BundleError(f"an event of run {run_id} is not valid") from exc


def _jsonl(rows: Iterator[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, default=_default) + "\n" for row in rows)


def _default(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")
