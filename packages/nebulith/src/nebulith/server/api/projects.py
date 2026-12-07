from typing import Annotated

from fastapi import APIRouter, Path, Query, Request, Response, status

from nebulith.server.access import ForbiddenError, can_create_project, project_role
from nebulith.server.api.caller import Caller, CallerDep
from nebulith.server.bundles import MAX_BUNDLE_BYTES, BundleError
from nebulith.server.schemas import (
    USERNAME_PATTERN,
    Lineage,
    MemberKind,
    ProjectDetail,
    ProjectIn,
    ProjectMember,
    ProjectOut,
    ProjectUpdate,
)
from nebulith.spec import NAME_PATTERN

router = APIRouter(prefix="/projects", tags=["projects"])
ProjectName = Annotated[str, Path(pattern=NAME_PATTERN)]
MemberName = Annotated[str, Path(pattern=USERNAME_PATTERN)]


@router.get("")
async def list_projects(caller: CallerDep) -> list[ProjectOut]:
    projects = await caller.services.projects.list_projects(caller.visibility)
    return [_with_role(caller, project) for project in projects]


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_project(caller: CallerDep, payload: ProjectIn) -> ProjectOut:
    if not can_create_project(caller.principal):
        raise ForbiddenError("only maintainers and administrators create projects")
    project = await caller.services.projects.create(payload, creator=caller.owner)
    await caller.audit("project.created", f"project:{project.name}")
    return _with_role(caller, project)


@router.post(
    "/import",
    status_code=status.HTTP_201_CREATED,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
async def import_project(
    caller: CallerDep,
    request: Request,
    name: Annotated[str | None, Query(pattern=NAME_PATTERN)] = None,
) -> ProjectOut:
    """Creates a project from a bundle exported by any Nebulith server (PRJ-5)."""
    if not can_create_project(caller.principal):
        raise ForbiddenError("only maintainers and administrators create projects")
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BUNDLE_BYTES:
            raise BundleError(f"the bundle is larger than {MAX_BUNDLE_BYTES // 2**20} MiB")
    project = await caller.services.bundles.import_bundle(
        bytes(data), name=name, owner=caller.owner
    )
    await caller.audit("project.imported", f"project:{project.name}", runs=project.runs)
    return _with_role(caller, project)


@router.get(
    "/{name}/bundle",
    response_class=Response,
    responses={
        200: {"content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}}}
    },
)
async def export_project(caller: CallerDep, name: ProjectName) -> Response:
    """The project's runs with their events, presets and model records as a zip file (PRJ-5)."""
    await caller.project(name)
    data = await caller.services.bundles.export(name)
    await caller.audit("project.exported", f"project:{name}", bytes=len(data))
    return Response(
        data,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{name}.nebulith.zip"'},
    )


@router.get("/{name}")
async def get_project(caller: CallerDep, name: ProjectName) -> ProjectDetail:
    await caller.project(name)
    return _with_role(caller, await caller.services.projects.detail(name))


@router.get("/{name}/lineage")
async def get_lineage(caller: CallerDep, name: ProjectName) -> Lineage:
    """Datasets and base models, runs, checkpoints and models of the project, linked (PRJ-4)."""
    await caller.project(name)
    return await caller.services.projects.lineage(name)


@router.patch("/{name}")
async def update_project(
    caller: CallerDep, name: ProjectName, payload: ProjectUpdate
) -> ProjectOut:
    await caller.project(name, manage=True)
    project = await caller.services.projects.update(name, payload.description)
    await caller.audit("project.updated", f"project:{name}")
    return _with_role(caller, project)


@router.delete("/{name}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(caller: CallerDep, name: ProjectName) -> None:
    await caller.project(name, manage=True)
    await caller.services.projects.delete(name)
    await caller.audit("project.deleted", f"project:{name}")


@router.get("/{name}/members")
async def list_members(caller: CallerDep, name: ProjectName) -> list[ProjectMember]:
    await caller.project(name)
    return await caller.services.accounts.project_members(name)


@router.put("/{name}/members")
async def set_member(
    caller: CallerDep, name: ProjectName, member: ProjectMember
) -> list[ProjectMember]:
    await caller.project(name, manage=True)
    await caller.services.projects.detail(name)
    await caller.services.accounts.set_project_member(name, member)
    await caller.audit(
        "project.member_set",
        f"project:{name}",
        kind=member.kind,
        member=member.name,
        role=member.role,
    )
    return await caller.services.accounts.project_members(name)


@router.delete("/{name}/members/{kind}/{member}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_member(
    caller: CallerDep, name: ProjectName, kind: MemberKind, member: MemberName
) -> None:
    await caller.project(name, manage=True)
    await caller.services.accounts.remove_project_member(name, kind, member)
    await caller.audit("project.member_removed", f"project:{name}", kind=kind, member=member)


def _with_role[T: ProjectOut](caller: Caller, project: T) -> T:
    return project.model_copy(update={"role": project_role(caller.principal, project.name)})
