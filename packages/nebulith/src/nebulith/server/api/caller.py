from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import Depends, Request

from nebulith.protocol import DatasetInspection, ModelInspection
from nebulith.server.access import (
    ForbiddenError,
    Principal,
    Role,
    Visibility,
    can_change,
    can_contribute,
    can_create_project,
    can_manage_project,
    can_see,
    can_use_target,
    outside_roots,
    project_role,
)
from nebulith.server.audit import AuditOutcome
from nebulith.server.presets import PresetNotFoundError
from nebulith.server.projects import ProjectNotFoundError
from nebulith.server.registry import ModelNotFoundError
from nebulith.server.runs import RunNotFoundError
from nebulith.server.schemas import ModelDetail, PresetOut, RunOut, TargetAccess
from nebulith.server.services import Services, services
from nebulith.server.targets import TargetNotFoundError
from nebulith.spec import TrainingJob, local_paths
from nebulith.spec.model import ConfigModel, LocalModel, ModelSpec


@dataclass(frozen=True, slots=True)
class Caller:
    """The authenticated principal of one request, with the checks every router makes."""

    services: Services
    principal: Principal
    address: str | None

    @property
    def username(self) -> str:
        return self.principal.username

    @property
    def owner(self) -> str | None:
        return self.principal.owner

    @property
    def visibility(self) -> Visibility | None:
        return Visibility.of(self.principal)

    async def audit(
        self,
        action: str,
        resource: str = "",
        *,
        outcome: AuditOutcome = AuditOutcome.OK,
        **details: Any,
    ) -> None:
        await self.services.audit.record(
            self.username,
            action,
            resource,
            outcome=outcome,
            address=self.address,
            details=details or None,
        )

    def require_admin(self) -> None:
        if not self.principal.admin:
            raise ForbiddenError("only administrators may do this")

    async def run(self, run_id: str, *, change: bool = False) -> RunOut:
        run = await self.services.runs.get(run_id)
        if not can_see(self.principal, run.project, run.owner):
            raise RunNotFoundError(run_id)
        if change and not can_change(self.principal, run.project, run.owner):
            raise ForbiddenError(f"you may not change run {run_id}")
        return run

    async def project(self, name: str, *, manage: bool = False) -> None:
        if project_role(self.principal, name) is None:
            raise ProjectNotFoundError(name)
        if manage and (
            self.principal.role is Role.VIEWER or not can_manage_project(self.principal, name)
        ):
            raise ForbiddenError(f"only maintainers of project {name} may do this")

    async def contribute(self, project: str | None) -> None:
        """Allow a new run or preset in a project, which a run may create if it is missing."""
        if project is not None and project_role(self.principal, project) is None:
            if await self.services.projects.exists(project) or not can_create_project(
                self.principal
            ):
                raise ProjectNotFoundError(project)
        elif not can_contribute(self.principal, project):
            raise ForbiddenError(
                f"you may not add to project {project}" if project else "viewers may not do this"
            )

    async def submission(self, job: TrainingJob) -> None:
        await self.contribute(job.metadata.project)
        target = job.resources.target
        await self.target(target)
        await self.paths(target, [*local_paths(job), *_tokenizer_path(job.tokenizer.path)])
        await self.services.quotas.check_submission(
            self.owner, gpus=job.resources.gpus_per_node > 0
        )

    async def target(self, name: str) -> TargetAccess:
        self.services.targets.get(name)
        access = await self.services.accounts.access_of(name)
        if not can_use_target(self.principal, access.groups):
            raise TargetNotFoundError(name)
        return access

    async def paths(self, target: str, paths: Iterable[str]) -> None:
        if self.principal.admin:
            return
        roots = (await self.services.accounts.access_of(target)).roots
        if not roots:
            return
        for path in paths:
            if outside_roots(path, roots):
                raise ForbiddenError(f"{path} is outside the data folders of target {target}")

    async def browse_path(self, target: str, path: str | None) -> str | None:
        access = await self.target(target)
        if self.principal.admin or not access.roots:
            return path
        if path is None:
            return access.roots[0]
        await self.paths(target, [path])
        return path

    async def inspection(self, target: str, request: DatasetInspection | ModelInspection) -> None:
        await self.target(target)
        paths: list[str] = []
        if isinstance(request, DatasetInspection) and request.source.on_target:
            paths.append(request.source.path)
        if request.model is not None:
            paths.extend(_model_paths(request.model))
        paths.extend(_tokenizer_path(request.tokenizer.path))
        await self.paths(target, paths)

    async def preset(self, preset_id: str, *, change: bool = False) -> PresetOut:
        preset = await self.services.presets.get(preset_id)
        if not can_see(self.principal, preset.project, preset.owner):
            raise PresetNotFoundError(preset_id)
        if change and not can_change(self.principal, preset.project, preset.owner):
            raise ForbiddenError(f"you may not change preset {preset.name}")
        return preset

    async def model(self, model_id: str, *, change: bool = False) -> ModelDetail:
        model = await self.services.models.detail(model_id)
        if not can_see(self.principal, model.project, model.owner):
            raise ModelNotFoundError(model_id)
        if change and not can_change(self.principal, model.project, model.owner):
            raise ForbiddenError(f"you may not change model {model.name} v{model.version}")
        return model


async def caller(request: Request) -> Caller:
    context = services(request)
    principal = await context.auth.authenticate(request)
    request.state.principal = principal
    return Caller(context, principal, client_address(request))


def client_address(request: Request) -> str | None:
    return request.client.host if request.client else None


def _model_paths(model: ModelSpec) -> list[str]:
    match model:
        case LocalModel(path=path):
            return [path]
        case ConfigModel(config=str() as path):
            return [path]
        case _:
            return []


def _tokenizer_path(path: str | None) -> list[str]:
    if path and (path.startswith(("/", "~", ".", "\\")) or path[1:3] in {":\\", ":/"}):
        return [path]
    return []


CallerDep = Annotated[Caller, Depends(caller)]
