import asyncio
import os
import platform
import secrets
import time
from pathlib import Path as FilePath
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, FastAPI, Header, HTTPException, Path, Query, status
from fastapi.requests import Request
from fastapi.responses import JSONResponse

from nebulith import __version__
from nebulith.agent.engine import EngineBusyError, EngineInstaller, engine_router
from nebulith.agent.inspection import inspection_router
from nebulith.agent.launchers import LaunchError
from nebulith.agent.playground import playground_router
from nebulith.agent.registry import (
    RunExistsError,
    RunRegistry,
    RunStateError,
    UnknownRunError,
)
from nebulith.hardware import ProfileError, estimate_report, load_profile, probe
from nebulith.inspection import Inspector
from nebulith.playground import Playground
from nebulith.plugins import Group, installed, refresh
from nebulith.plugins import check as check_plugins
from nebulith.protocol import (
    RUN_ID_PATTERN,
    AgentInfo,
    AgentRun,
    CheckpointInfo,
    EstimateReport,
    EventPage,
    FileScope,
    HardwareSnapshot,
    InstalledPlugin,
    Issue,
    LogTail,
    RunSubmission,
    RunUsage,
)
from nebulith.spec import (
    Severity,
    SpecIssue,
    TrainingJob,
    relative_paths,
    resolve_paths,
    validate_spec,
)

POLL_INTERVAL_SECONDS = 0.25
MAX_WAIT_SECONDS = 60.0

RunId = Annotated[str, Path(pattern=RUN_ID_PATTERN)]


def create_app(
    registry: RunRegistry,
    *,
    token: str,
    inspector: Inspector | None = None,
    playground: Playground | None = None,
    installer: EngineInstaller | None = None,
) -> FastAPI:
    expected = f"Bearer {token}".encode()

    def authorize(authorization: Annotated[str | None, Header()] = None) -> None:
        if authorization is None or not secrets.compare_digest(authorization.encode(), expected):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                "invalid or missing token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    router = APIRouter(prefix="/v1", dependencies=[Depends(authorize)])
    runs_root = registry.runs_root
    engine = installer or EngineInstaller(runs_root)

    @router.get("/info")
    async def info() -> AgentInfo:
        return AgentInfo(
            version=__version__,
            hostname=platform.node(),
            os=platform.system(),
            pid=os.getpid(),
            runs_root=str(runs_root),
        )

    @router.post("/estimate")
    async def estimate(spec: Annotated[dict[str, Any], Body(embed=True)]) -> EstimateReport:
        job = _accepted(spec)
        try:
            profile = await asyncio.to_thread(load_profile, job.model, None)
        except ProfileError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        snapshot = await asyncio.to_thread(probe, [runs_root])
        return estimate_report(job, profile, snapshot)

    @router.post("/runs", status_code=status.HTTP_202_ACCEPTED)
    async def submit(submission: RunSubmission) -> AgentRun:
        if engine.running:
            raise EngineBusyError("the training engine is being installed; start the run after it")
        job = resolve_paths(_accepted(submission.spec), runs_root)
        try:
            return registry.submit(submission.run_id, job)
        except RunExistsError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        except LaunchError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    @router.get("/runs")
    async def list_runs() -> list[AgentRun]:
        return registry.list_runs()

    @router.get("/runs/{run_id}")
    async def get_run(run_id: RunId) -> AgentRun:
        return registry.get(run_id)

    @router.post("/runs/{run_id}/cancel")
    async def cancel(run_id: RunId) -> AgentRun:
        return registry.cancel(run_id)

    @router.post("/runs/{run_id}/pause")
    async def pause(run_id: RunId) -> AgentRun:
        return registry.pause(run_id)

    @router.post("/runs/{run_id}/resume")
    async def resume(run_id: RunId) -> AgentRun:
        try:
            return registry.resume(run_id)
        except LaunchError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    @router.get("/runs/{run_id}/events")
    async def events(
        run_id: RunId,
        after_seq: Annotated[int, Query(ge=0)] = 0,
        wait: Annotated[float, Query(ge=0, le=MAX_WAIT_SECONDS)] = 0,
        limit: Annotated[int, Query(ge=1, le=10_000)] = 1000,
    ) -> EventPage:
        deadline = time.monotonic() + wait
        while True:
            page = registry.events(run_id, after_seq, limit)
            if page.events or page.state.terminal or time.monotonic() >= deadline:
                return page
            await asyncio.sleep(POLL_INTERVAL_SECONDS)

    @router.get("/runs/{run_id}/logs")
    async def logs(
        run_id: RunId, tail_bytes: Annotated[int, Query(ge=1, le=10_000_000)] = 65_536
    ) -> LogTail:
        return registry.logs(run_id, tail_bytes)

    app = FastAPI(title="Nebulith agent", version=__version__, docs_url=None, redoc_url=None)
    router.include_router(_files_router(registry))
    router.include_router(_host_router(runs_root))
    router.include_router(inspection_router(inspector or Inspector()))
    router.include_router(playground_router(registry, playground or Playground()))
    router.include_router(engine_router(registry, engine))
    app.include_router(router)
    app.add_exception_handler(UnknownRunError, _unknown_run)
    app.add_exception_handler(RunStateError, _conflict)
    app.add_exception_handler(EngineBusyError, _conflict)
    return app


def _files_router(registry: RunRegistry) -> APIRouter:
    router = APIRouter()

    @router.get("/runs/{run_id}/checkpoints")
    async def checkpoints(run_id: RunId) -> list[CheckpointInfo]:
        return await asyncio.to_thread(registry.checkpoints, run_id)

    @router.get("/runs/{run_id}/usage")
    async def usage(run_id: RunId) -> RunUsage:
        return await asyncio.to_thread(registry.usage, run_id)

    @router.delete("/runs/{run_id}/files")
    async def delete_files(run_id: RunId, scope: FileScope) -> RunUsage:
        return await asyncio.to_thread(registry.delete_files, run_id, scope)

    return router


def _host_router(runs_root: FilePath) -> APIRouter:
    router = APIRouter()

    @router.get("/hardware")
    async def hardware() -> HardwareSnapshot:
        return await asyncio.to_thread(probe, [runs_root])

    @router.get("/plugins")
    async def plugins() -> list[InstalledPlugin]:
        return await asyncio.to_thread(_installed_plugins)

    return router


def _accepted(spec: dict[str, Any]) -> TrainingJob:
    result = validate_spec(spec)
    if result.job is None or not result.ok:
        raise _spec_error(result.errors)
    problems = relative_paths(result.job) + [
        issue
        for issue in check_plugins(result.job, require={Group.SCHEDULERS})
        if issue.severity is Severity.ERROR
    ]
    if problems:
        raise _spec_error(problems)
    return result.job


def _installed_plugins() -> list[InstalledPlugin]:
    refresh()
    return [
        InstalledPlugin(
            group=info.group.value,
            name=info.name,
            target=info.target,
            builtin=info.builtin,
            distribution=info.distribution,
            version=info.version,
            description=info.description,
            error=info.error,
        )
        for info in installed()
    ]


def _spec_error(issues: tuple[SpecIssue, ...] | list[SpecIssue]) -> HTTPException:
    detail = [Issue.of(issue).model_dump(mode="json") for issue in issues]
    return HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail)


async def _unknown_run(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": f"unknown run {exc.args[0]}"}, status.HTTP_404_NOT_FOUND)


async def _conflict(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status.HTTP_409_CONFLICT)
