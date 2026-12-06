import asyncio
import contextlib
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, WebSocket, status

from nebulith.events import Event
from nebulith.protocol import RUN_ID_PATTERN, LogTail
from nebulith.server.auth import SUBPROTOCOL
from nebulith.server.hub import RunUpdate
from nebulith.server.runs import RunNotFoundError
from nebulith.server.schemas import RunDetail, RunOut, RunRequest
from nebulith.server.services import Services, services

WS_UNKNOWN_RUN = 4404

router = APIRouter(prefix="/runs", tags=["runs"])
streams = APIRouter(prefix="/runs", tags=["runs"])
Context = Annotated[Services, Depends(services)]
RunId = Annotated[str, Path(pattern=RUN_ID_PATTERN)]


@router.post("", status_code=status.HTTP_201_CREATED)
async def submit(payload: RunRequest, context: Context) -> RunOut:
    return await context.runs.submit(payload.spec, payload.target)


@router.get("")
async def list_runs(context: Context) -> list[RunOut]:
    return await context.runs.list_runs()


@router.get("/{run_id}")
async def get_run(run_id: RunId, context: Context) -> RunDetail:
    return await context.runs.detail(run_id)


@router.post("/{run_id}/cancel")
async def cancel(run_id: RunId, context: Context) -> RunOut:
    return await context.runs.cancel(run_id)


@router.get("/{run_id}/events")
async def events(
    run_id: RunId,
    context: Context,
    after_seq: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=10_000)] = 1000,
) -> list[Event]:
    return await context.runs.events(run_id, after_seq, limit)


@router.get("/{run_id}/logs")
async def logs(
    run_id: RunId,
    context: Context,
    tail_bytes: Annotated[int, Query(ge=1, le=10_000_000)] = 65_536,
) -> LogTail:
    return await context.runs.logs(run_id, tail_bytes)


@streams.websocket("/{run_id}/events/stream")
async def stream(
    websocket: WebSocket,
    run_id: RunId,
    context: Context,
    after_seq: Annotated[int, Query(ge=0)] = 0,
) -> None:
    if not context.guard.websocket(websocket):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    try:
        run = await context.runs.get(run_id)
    except RunNotFoundError:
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
