from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, cast

from pydantic import ValidationError
from sqlalchemy import select

from nebulith.events import EventType
from nebulith.protocol import Provenance
from nebulith.server.db import Database, EventRecord, ModelRecord, RunRecord
from nebulith.server.schemas import Lineage, LineageEdge, LineageNode

MAX_CHECKPOINTS_PER_RUN = 8
MODEL_ARTIFACTS = frozenset({"adapter", "model", "merged", "gguf", "ollama", "vllm", "hub"})
EventRow = tuple[str, str, datetime, int | None, dict[str, Any]]
_LINEAGE_EVENTS = (EventType.RUN_PROVENANCE, EventType.CHECKPOINT_SAVED, EventType.ARTIFACT_CREATED)


@dataclass(slots=True)
class _Graph:
    nodes: dict[str, LineageNode] = field(default_factory=dict[str, LineageNode])
    edges: dict[tuple[str, str], LineageEdge] = field(
        default_factory=dict[tuple[str, str], LineageEdge]
    )

    def node(self, node: LineageNode) -> str:
        self.nodes.setdefault(node.id, node)
        return node.id

    def edge(self, source: str, target: str, relation: str) -> None:
        self.edges.setdefault(
            (source, target), LineageEdge(source=source, target=target, relation=relation)
        )

    def build(self) -> Lineage:
        return Lineage(nodes=list(self.nodes.values()), edges=list(self.edges.values()))


async def project_lineage(db: Database, project: str) -> Lineage:
    """Datasets and base models → runs → checkpoints → exported and registered models (PRJ-4)."""
    async with db.session() as session:
        runs = list(
            (
                await session.scalars(
                    select(RunRecord)
                    .where(RunRecord.project == project)
                    .order_by(RunRecord.created_at)
                )
            ).all()
        )
        ids = [run.id for run in runs]
        events = (
            await session.execute(
                select(
                    EventRecord.run_id,
                    EventRecord.type,
                    EventRecord.ts,
                    EventRecord.step,
                    EventRecord.data,
                )
                .where(
                    EventRecord.run_id.in_(ids),
                    EventRecord.type.in_([event.value for event in _LINEAGE_EVENTS]),
                )
                .order_by(EventRecord.run_id, EventRecord.seq)
            )
        ).all()
        models = list(
            (await session.scalars(select(ModelRecord).where(ModelRecord.run_id.in_(ids)))).all()
        )
    rows = [cast(EventRow, tuple(row)) for row in events]
    return build_lineage(runs, rows, models)


def build_lineage(
    runs: Sequence[RunRecord],
    events: Iterable[EventRow],
    models: Sequence[ModelRecord],
) -> Lineage:
    graph = _Graph()
    by_run: dict[str, list[tuple[str, datetime, int | None, dict[str, Any]]]] = {}
    for run_id, event_type, ts, step, data in events:
        by_run.setdefault(run_id, []).append((event_type, ts, step, data))
    registered = {(model.run_id, model.kind, _normalized(model.path)): model for model in models}
    model_paths = {_normalized(model.path): model for model in models}
    known = {run.id for run in runs}

    for run in runs:
        run_node = graph.node(
            LineageNode(
                id=_run_id(run.id), kind="run", label=run.name, run_id=run.id, status=run.status
            )
        )
        checkpoints: list[tuple[int | None, str]] = []
        for event_type, ts, step, data in by_run.get(run.id, []):
            match event_type:
                case EventType.RUN_PROVENANCE:
                    _sources(graph, run_node, data, model_paths)
                case EventType.CHECKPOINT_SAVED:
                    checkpoints.append((step, str(data.get("path", ""))))
                case EventType.ARTIFACT_CREATED if data.get("kind") in MODEL_ARTIFACTS:
                    _export(graph, run, run_node, data, ts, registered)
                case _:
                    pass
        referenced = {
            _basename(child.parent_checkpoint)
            for child in runs
            if child.parent_id == run.id and child.parent_checkpoint
        }
        kept = checkpoints[-MAX_CHECKPOINTS_PER_RUN:] + [
            checkpoint for checkpoint in checkpoints if _basename(checkpoint[1]) in referenced
        ]
        for step, path in kept:
            name = _basename(path)
            node = graph.node(
                LineageNode(
                    id=_checkpoint_id(run.id, name),
                    kind="checkpoint",
                    label=name,
                    detail=f"step {step}" if step is not None else None,
                    run_id=run.id,
                    path=path,
                )
            )
            graph.edge(run_node, node, "saved")

    for run in runs:
        if run.parent_id is None or run.parent_id not in known:
            continue
        relation = run.parent_relation or "derived"
        checkpoint = _checkpoint_id(run.parent_id, _basename(run.parent_checkpoint or ""))
        source = checkpoint if checkpoint in graph.nodes else _run_id(run.parent_id)
        graph.edge(source, _run_id(run.id), relation)

    for model in models:
        if model.parent_id and _model_id(model.parent_id) in graph.nodes:
            graph.edge(_model_id(model.parent_id), _model_id(model.id), "fine_tuned")
    return graph.build()


def _sources(
    graph: _Graph, run_node: str, data: dict[str, Any], model_paths: dict[str, ModelRecord]
) -> None:
    try:
        provenance = Provenance.model_validate(data)
    except ValidationError:
        return
    for dataset in provenance.datasets:
        version = dataset.sha256 or dataset.commit or ""
        node = graph.node(
            LineageNode(
                id=f"dataset:{dataset.path}@{version}",
                kind="dataset",
                label=_basename(dataset.path) or dataset.path,
                detail=version[:12] or None,
                path=dataset.path,
            )
        )
        graph.edge(node, run_node, "trained_on" if dataset.split == "train" else "validated_on")
    base = provenance.model
    parent = model_paths.get(_normalized(base.name)) if base.source == "local" else None
    if parent is not None:
        graph.edge(_model_node(graph, parent), run_node, "started_from")
        return
    if base.source == "config":
        return
    version = base.commit or base.revision or ""
    node = graph.node(
        LineageNode(
            id=f"base:{base.name}@{version}",
            kind="base_model",
            label=base.name,
            detail=version[:12] or None,
            path=base.name if base.source == "local" else None,
        )
    )
    graph.edge(node, run_node, "started_from")


def _export(  # noqa: PLR0917
    graph: _Graph,
    run: RunRecord,
    run_node: str,
    data: dict[str, Any],
    ts: datetime,
    registered: dict[tuple[str, str, str], ModelRecord],
) -> None:
    kind, path = str(data.get("kind")), str(data.get("path", ""))
    model = registered.get((run.id, kind, _normalized(path)))
    if model is not None:
        graph.edge(run_node, _model_node(graph, model), "exported")
        return
    node = graph.node(
        LineageNode(
            id=f"artifact:{run.id}:{kind}:{path}",
            kind="artifact",
            label=kind,
            detail=ts.date().isoformat(),
            run_id=run.id,
            path=path,
        )
    )
    graph.edge(run_node, node, "exported")


def _model_node(graph: _Graph, model: ModelRecord) -> str:
    return graph.node(
        LineageNode(
            id=_model_id(model.id),
            kind="model",
            label=f"{model.name} v{model.version}",
            detail=model.kind,
            run_id=model.run_id,
            model_id=model.id,
            path=model.path,
        )
    )


def _run_id(run_id: str) -> str:
    return f"run:{run_id}"


def _checkpoint_id(run_id: str, name: str) -> str:
    return f"checkpoint:{run_id}:{name}"


def _model_id(model_id: str) -> str:
    return f"model:{model_id}"


def _basename(path: str) -> str:
    return _normalized(path).rsplit("/", 1)[-1]


def _normalized(path: str) -> str:
    return path.replace("\\", "/").rstrip("/")
