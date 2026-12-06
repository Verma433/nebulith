from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from nebulith import __version__
from nebulith.server.agents import AgentRejectedError, AgentUnavailableError
from nebulith.server.api import protected_router, public_router, stream_router
from nebulith.server.auth import TokenGuard
from nebulith.server.connectors import AgentConnector, LocalAgentConnector
from nebulith.server.db import Database
from nebulith.server.hub import EventHub
from nebulith.server.runs import RunNotFoundError, RunService
from nebulith.server.services import Services
from nebulith.server.settings import ServerSettings
from nebulith.server.specs import SpecRejectedError
from nebulith.server.targets import TargetNotFoundError, Targets, TargetUnavailableError
from nebulith.server.web import WebApp

Handler = Callable[[Request, Exception], Coroutine[Any, Any, JSONResponse]]


def create_app(
    settings: ServerSettings, connectors: Mapping[str, AgentConnector] | None = None
) -> FastAPI:
    guard = TokenGuard(settings.token)
    if connectors is None:
        connectors = {"local": LocalAgentConnector(settings.runs_root, settings.data_dir / "agent")}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        database = Database(settings.database)
        await database.migrate()
        targets = Targets(connectors)
        await targets.connect_all()
        hub = EventHub()
        runs = RunService(database, targets, hub)
        await runs.start()
        app.state.services = Services(guard=guard, targets=targets, runs=runs, hub=hub)
        try:
            yield
        finally:
            await runs.stop()
            await targets.close()
            await database.dispose()

    app = FastAPI(title="Nebulith", version=__version__, lifespan=lifespan)
    app.include_router(public_router())
    app.include_router(protected_router(), dependencies=[Depends(guard.http)])
    app.include_router(stream_router())
    for error, handler in _HANDLERS.items():
        app.add_exception_handler(error, handler)
    if settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.allowed_origins),
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
            allow_headers=["Authorization", "Content-Type"],
        )
    if settings.web_dir is not None:
        app.mount("/", WebApp(settings.web_dir), name="web")
    return app


def _responder(code: int, detail: Callable[[Any], Any]) -> Handler:
    async def respond(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": detail(exc)}, status_code=code)

    return respond


async def _agent_rejected(_request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, AgentRejectedError):
        raise exc
    code = exc.status_code if exc.status_code < 500 else status.HTTP_502_BAD_GATEWAY
    return JSONResponse({"detail": exc.detail}, status_code=code)


_HANDLERS: dict[type[Exception], Handler] = {
    RunNotFoundError: _responder(404, lambda exc: f"unknown run {exc.args[0]}"),
    TargetNotFoundError: _responder(404, lambda exc: f"unknown target {exc.args[0]}"),
    TargetUnavailableError: _responder(503, str),
    AgentUnavailableError: _responder(503, str),
    SpecRejectedError: _responder(
        422, lambda exc: [issue.model_dump(mode="json") for issue in exc.issues]
    ),
    AgentRejectedError: _agent_rejected,
}
