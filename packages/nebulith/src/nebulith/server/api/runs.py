import asyncio
import contextlib
from typing import Annotated

from fastapi import APIRouter, Path, Query, WebSocket, status
from fastapi.responses import StreamingResponse

from nebulith.events import Event
from nebulith.protocol import RUN_ID_PATTERN, CheckpointInfo, GenerationRequest, LogTail, Provenance
from nebulith.server.access import can_see
from nebulith.server.api.caller import CallerDep
from nebulith.server.auth import SUBPROTOCOL
from nebulith.server.hub import RunUpdate
from nebulith.server.runs import RunNotFoundError
from nebulith.server.schemas import (
    FreeSpaceRequest,
    FreeSpaceResult,
    RunDetail,
    RunOut,
    RunRequest,
    RunUpdateRequest,
)
from nebulith.server.services import services
from nebulith.server.specs import accepted_job
from nebulith.spec import NAME_PATTERN

WS_UNKNOWN_RUN = 4404
NDJSON = "application/x-ndjson"

router = APIRouter(prefix="/runs", tags=["runs"])
streams = APIRouter(prefix="/runs", tags=["runs"])
RunId = Annotated[str, Path(pattern=RUN_ID_PATTERN)]


@router.post("", status_code=status.HTTP_201_CREATED)
async def submit(payload: RunRequest, caller: CallerDep) -> RunOut:
    await caller.submission(accepted_job(payload.spec, payload.target))
    if payload.parent is not None:
        await caller.run(payload.parent.id)
    run = await caller.services.runs.submit(
        payload.spec, payload.target, payload.parent, payload.priority, owner=caller.owner
    )
    await caller.audit("run.submitted", f"run:{run.id}", name=run.name, target=run.target)
    return run


@router.get("")
async def list_runs(
    caller: CallerDep, project: Annotated[str | None, Query(pattern=NAME_PATTERN)] = None
) -> list[RunOut]:
    return await caller.services.runs.list_runs(project, caller.visibility)


@router.get("/{run_id}")
async def get_run(run_id: RunId, caller: CallerDep) -> RunDetail:
    await caller.run(run_id)
    return await caller.services.runs.detail(run_id)


@router.patch("/{run_id}")
async def update_run(run_id: RunId, payload: RunUpdateRequest, caller: CallerDep) -> RunOut:
    await caller.run(run_id, change=True)
    run = await caller.services.runs.prioritize(run_id, payload.priority)
    await caller.audit("run.reprioritized", f"run:{run_id}", priority=payload.priority)
    return run


@router.post("/{run_id}/cancel")
async def cancel(run_id: RunId, caller: CallerDep) -> RunOut:
    await caller.run(run_id, change=True)
    run = await caller.services.runs.cancel(run_id)
    await caller.audit("run.cancelled", f"run:{run_id}")
    return run


@router.post("/{run_id}/pause")
async def pause(run_id: RunId, caller: CallerDep) -> RunOut:
    await caller.run(run_id, change=True)
    run = await caller.services.runs.pause(run_id)
    await caller.audit("run.paused", f"run:{run_id}")
    return run


@router.post("/{run_id}/resume")
async def resume(run_id: RunId, caller: CallerDep) -> RunOut:
    await caller.run(run_id, change=True)
    run = await caller.services.runs.resume(run_id)
    await caller.audit("run.resumed", f"run:{run_id}")
    return run


@router.post("/{run_id}/restart", status_code=status.HTTP_201_CREATED)
async def restart(run_id: RunId, caller: CallerDep) -> RunOut:
    await caller.run(run_id)
    await caller.submission(accepted_job((await caller.services.runs.detail(run_id)).spec))
    run = await caller.services.runs.restart(run_id, owner=caller.owner)
    await caller.audit("run.submitted", f"run:{run.id}", restart_of=run_id)
    return run


@router.post("/{run_id}/reproduce", status_code=status.HTTP_201_CREATED)
async def reproduce(run_id: RunId, caller: CallerDep) -> RunOut:
    await caller.run(run_id)
    await caller.submission(accepted_job((await caller.services.runs.detail(run_id)).spec))
    run = await caller.services.runs.reproduce(run_id, owner=caller.owner)
    await caller.audit("run.submitted", f"run:{run.id}", reproduction_of=run_id)
    return run


@router.get("/{run_id}/provenance")
async def provenance(run_id: RunId, caller: CallerDep) -> Provenance:
    await caller.run(run_id)
    return await caller.services.runs.provenance(run_id)


@router.post("/{run_id}/free-space")
async def free_space(
    run_id: RunId, payload: FreeSpaceRequest, caller: CallerDep
) -> FreeSpaceResult:
    await caller.run(run_id, change=True)
    result = await caller.services.runs.free_space(run_id, payload.scope)
    await caller.audit(
        "run.files_deleted",
        f"run:{run_id}",
        scope=payload.scope.value,
        freed_bytes=result.freed_bytes,
        models_removed=result.models_removed,
    )
    return result


@router.get("/{run_id}/checkpoints")
async def checkpoints(run_id: RunId, caller: CallerDep) -> list[CheckpointInfo]:
    await caller.run(run_id)
    return await caller.services.runs.checkpoints(run_id)


@router.post(
    "/{run_id}/generate",
    response_class=StreamingResponse,
    responses={200: {"content": {NDJSON: {}}, "description": "Generation chunks, one per line."}},
)
async def generate(
    run_id: RunId, request: GenerationRequest, caller: CallerDep
) -> StreamingResponse:
    run = await caller.run(run_id)
    await caller.contribute(run.project)
    await caller.target(run.target)
    chunks = await caller.services.runs.generate(run_id, request)
    await caller.audit("playground.generated", f"run:{run_id}", checkpoint=request.checkpoint)
    return StreamingResponse(chunks, media_type=NDJSON)


@router.get("/{run_id}/events")
async def events(
    run_id: RunId,
    caller: CallerDep,
    after_seq: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=10_000)] = 1000,
) -> list[Event]:
    await caller.run(run_id)
    return await caller.services.runs.events(run_id, after_seq, limit)


@router.get("/{run_id}/logs")
async def logs(
    run_id: RunId,
    caller: CallerDep,
    tail_bytes: Annotated[int, Query(ge=1, le=10_000_000)] = 65_536,
) -> LogTail:
    await caller.run(run_id)
    return await caller.services.runs.logs(run_id, tail_bytes)


@streams.websocket("/{run_id}/events/stream")
async def stream(
    websocket: WebSocket,
    run_id: RunId,
    after_seq: Annotated[int, Query(ge=0)] = 0,
) -> None:
    context = services(websocket)
    principal = await context.auth.websocket(websocket)
    if principal is None:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    try:
        run = await context.runs.get(run_id)
    except RunNotFoundError:
        await websocket.close(code=WS_UNKNOWN_RUN)
        return
    if not can_see(principal, run.project, run.owner):
        await websocket.close(code=WS_UNKNOWN_RUN)
        return
    offered: list[str] = websocket.scope.get("subprotocols", [])
    await websocket.accept(subprotocol=SUBPROTOCOL if SUBPROTOCOL in offered else None)

    with context.hub.subscribe(run_id) as updates:
        backlog = await context.runs.events(run_id, after_seq)
        last = await _send(websocket, run, backlog, after_seq)
        disconnected = asyncio.ensure_future(_disconnect(websocket))
        try:
            while not run.status.terminal:
                update = await _next(updates, disconnected)
                if update is None:
                    return
                run = update.run
                last = await _send(websocket, run, update.events, last)
            await websocket.send_json({"type": "end", "run": run.model_dump(mode="json")})
            await websocket.close()
        finally:
            disconnected.cancel()


async def _send(websocket: WebSocket, run: RunOut, events: list[Event], after: int) -> int:
    fresh = [event for event in events if event.seq > after]
    await websocket.send_json(
        {
            "type": "update",
            "run": run.model_dump(mode="json"),
            "events": [event.model_dump(mode="json") for event in fresh],
        }
    )
    return fresh[-1].seq if fresh else after


async def _next(
    updates: asyncio.Queue[RunUpdate], disconnected: asyncio.Future[None]
) -> RunUpdate | None:
    getter = asyncio.ensure_future(updates.get())
    await asyncio.wait({getter, disconnected}, return_when=asyncio.FIRST_COMPLETED)
    if getter.done():
        return getter.result()
    getter.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await getter
    return None


async def _disconnect(websocket: WebSocket) -> None:
    while (await websocket.receive())["type"] != "websocket.disconnect":
        pass
