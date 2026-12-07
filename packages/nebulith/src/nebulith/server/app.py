import logging
from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from nebulith import __version__
from nebulith.server.access import LOCAL_USER, ForbiddenError, Principal
from nebulith.server.accounts import Accounts
from nebulith.server.agents import AgentRejectedError, AgentUnavailableError
from nebulith.server.api import protected_router, public_router, stream_router
from nebulith.server.api.caller import client_address
from nebulith.server.audit import AuditLog, AuditOutcome
from nebulith.server.auth import Authenticator, UnauthenticatedError
from nebulith.server.bundles import BundleError, ProjectBundles
from nebulith.server.cloud import (
    CloudConnector,
    CloudTargetError,
    InstanceLedger,
    ProviderLookup,
    registry_provider,
)
from nebulith.server.connectors import AgentConnector, LocalAgentConnector
from nebulith.server.connectors.ssh import SshAgentConnector
from nebulith.server.connectors.wheel import WheelSource, engine_constraints
from nebulith.server.db import Database
from nebulith.server.errors import ConflictError, NotFoundError, TooManyAttemptsError
from nebulith.server.hub import EventHub
from nebulith.server.notifications import Notifier
from nebulith.server.passwords import PasswordPolicy, PasswordRejectedError
from nebulith.server.presets import PresetService
from nebulith.server.projects import ProjectService
from nebulith.server.quotas import QuotaService
from nebulith.server.registry import ModelRegistry
from nebulith.server.runs import RunService
from nebulith.server.schemas import CloudSettings, SshSettings
from nebulith.server.services import Services, services
from nebulith.server.sessions import LoginThrottle, Sessions
from nebulith.server.settings import ServerSettings
from nebulith.server.specs import SpecRejectedError
from nebulith.server.sso.identity import SsoError
from nebulith.server.sso.service import SingleSignOn
from nebulith.server.targets import (
    CloudFactory,
    ConnectorFactory,
    TargetNotFoundError,
    Targets,
    TargetUnavailableError,
)
from nebulith.server.web import WebApp
from nebulith.spec.sweep import SweepError

logger = logging.getLogger(__name__)

Handler = Callable[[Request, Exception], Coroutine[Any, Any, JSONResponse]]


def create_app(
    settings: ServerSettings,
    connectors: Mapping[str, AgentConnector] | None = None,
    factory: ConnectorFactory | None = None,
    sso: Callable[[Database], SingleSignOn] | None = None,
    cloud: CloudFactory | None = None,
) -> FastAPI:
    policy = PasswordPolicy(settings.password_blocklist)
    if connectors is None:
        connectors = {"local": LocalAgentConnector(settings.runs_root, settings.data_dir / "agent")}
    if factory is None:
        factory = ssh_connectors(settings)
    if cloud is None:
        cloud = cloud_connectors(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        database = Database(settings.database)
        await database.migrate()
        accounts = Accounts(database, policy)
        sessions = Sessions(
            database,
            idle=timedelta(minutes=settings.session_idle_minutes),
            lifetime=timedelta(hours=settings.session_hours),
        )
        await sessions.purge()
        audit = AuditLog(database)
        single_sign_on = sso(database) if sso else SingleSignOn(settings.auth, database)
        await single_sign_on.purge()
        if settings.multi_user and not await accounts.count_users():
            logger.warning("no accounts yet; create one with: nebulith users add NAME --role admin")
        targets = Targets(
            connectors,
            db=database,
            factory=factory,
            cloud=cloud,
            local_capacity=settings.max_concurrent_runs,
        )
        await targets.start()
        hub = EventHub()
        projects = ProjectService(database)
        quotas = QuotaService(database)
        runs = RunService(
            database,
            targets,
            hub,
            projects,
            audit=audit,
            notifier=Notifier(settings.smtp),
            quotas=quotas,
        )
        await runs.start()
        app.state.services = Services(
            auth=Authenticator(
                accounts=accounts,
                sessions=sessions,
                token=settings.token,
                multi_user=settings.multi_user,
                allowed_origins=settings.allowed_origins,
            ),
            accounts=accounts,
            audit=audit,
            throttle=LoginThrottle(),
            targets=targets,
            runs=runs,
            hub=hub,
            projects=projects,
            presets=PresetService(database, projects),
            models=ModelRegistry(database),
            bundles=ProjectBundles(database, projects),
            sso=single_sign_on,
            quotas=quotas,
        )
        try:
            yield
        finally:
            await runs.stop()
            await targets.close()
            await database.dispose()

    app = FastAPI(title="Nebulith", version=__version__, lifespan=lifespan)
    app.include_router(public_router())
    app.include_router(protected_router())
    app.include_router(stream_router())
    for error, handler in _HANDLERS.items():
        app.add_exception_handler(error, handler)
    if settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.allowed_origins),
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "X-CSRF-Token"],
            allow_credentials=settings.multi_user,
        )
    if settings.web_dir is not None:
        app.mount("/", WebApp(settings.web_dir), name="web")
    return app


def ssh_connectors(settings: ServerSettings) -> ConnectorFactory:
    wheel = WheelSource(settings.data_dir / "wheels")
    known_hosts = settings.data_dir / "known_hosts"

    def connector(_name: str, ssh: SshSettings, token: str) -> AgentConnector:
        return SshAgentConnector(
            ssh,
            token=token,
            known_hosts=known_hosts,
            wheel=wheel,
            constraints=engine_constraints(),
        )

    return connector


def cloud_connectors(
    settings: ServerSettings, provider: ProviderLookup = registry_provider
) -> CloudFactory:
    wheel = WheelSource(settings.data_dir / "wheels")

    def connector(
        name: str, cloud: CloudSettings, token: str, ledger: InstanceLedger
    ) -> CloudConnector:
        def ssh(ssh: SshSettings, known_hosts: Path) -> AgentConnector:
            return SshAgentConnector(
                ssh,
                token=token,
                known_hosts=known_hosts,
                wheel=wheel,
                constraints=engine_constraints(),
                user_known_hosts=False,
            )

        return CloudConnector(
            name,
            cloud,
            provider=provider(cloud.provider),
            ledger=ledger,
            folder=settings.data_dir / "cloud" / name,
            ssh=ssh,
        )

    return connector


def _responder(code: int, detail: Callable[[Any], Any]) -> Handler:
    async def respond(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": detail(exc)}, status_code=code)

    return respond


async def _forbidden(request: Request, exc: Exception) -> JSONResponse:
    principal = getattr(request.state, "principal", None)
    actor = principal.username if isinstance(principal, Principal) else LOCAL_USER
    if not isinstance(principal, Principal) or not principal.local:
        await services(request).audit.record(
            actor,
            "access.denied",
            f"{request.method} {request.url.path}",
            outcome=AuditOutcome.DENIED,
            address=client_address(request),
            details={"reason": str(exc)},
        )
    return JSONResponse({"detail": str(exc)}, status_code=status.HTTP_403_FORBIDDEN)


async def _unauthenticated(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        {"detail": str(exc)},
        status_code=status.HTTP_401_UNAUTHORIZED,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def _too_many(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        {"detail": str(exc)},
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        headers={"Retry-After": "900"},
    )


async def _agent_rejected(_request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, AgentRejectedError):
        raise exc
    code = exc.status_code if exc.status_code < 500 else status.HTTP_502_BAD_GATEWAY
    return JSONResponse({"detail": exc.detail}, status_code=code)


_HANDLERS: dict[type[Exception], Handler] = {
    NotFoundError: _responder(404, str),
    TargetNotFoundError: _responder(404, lambda exc: f"unknown target {exc.args[0]}"),
    ConflictError: _responder(409, str),
    TargetUnavailableError: _responder(503, str),
    ForbiddenError: _forbidden,
    UnauthenticatedError: _unauthenticated,
    TooManyAttemptsError: _too_many,
    PasswordRejectedError: _responder(422, str),
    SsoError: _unauthenticated,
    SweepError: _responder(422, str),
    CloudTargetError: _responder(422, str),
    BundleError: _responder(422, str),
    AgentUnavailableError: _responder(503, str),
    SpecRejectedError: _responder(
        422, lambda exc: [issue.model_dump(mode="json") for issue in exc.issues]
    ),
    AgentRejectedError: _agent_rejected,
}
