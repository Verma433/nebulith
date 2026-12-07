from fastapi import APIRouter, status

from nebulith.protocol import (
    DatasetInspection,
    DatasetReport,
    DirectoryListing,
    EngineInstall,
    EngineInstallRequest,
    EngineStatus,
    EstimateReport,
    HardwareSnapshot,
    InstalledPlugin,
    ModelInspection,
    ModelReport,
)
from nebulith.server.access import can_use_target
from nebulith.server.api.caller import Caller, CallerDep
from nebulith.server.schemas import (
    SpecPayload,
    TargetAccess,
    TargetIn,
    TargetOut,
    TargetUpdate,
    TrustRequest,
)
from nebulith.server.specs import accepted_job
from nebulith.server.targets import TargetConflictError
from nebulith.spec import local_paths

router = APIRouter(prefix="/targets", tags=["targets"])


@router.get("")
async def list_targets(caller: CallerDep) -> list[TargetOut]:
    sharing = await caller.services.accounts.target_access()
    return [
        _with_access(caller, target, sharing.get(target.name, TargetAccess()))
        for target in caller.services.targets.describe()
        if can_use_target(caller.principal, sharing.get(target.name, TargetAccess()).groups)
    ]


@router.post("", status_code=status.HTTP_201_CREATED)
async def add_target(payload: TargetIn, caller: CallerDep) -> TargetOut:
    caller.require_admin()
    target = await caller.services.targets.add(payload)
    await _audit_settings(caller, "target.added", payload.name, payload)
    return _with_access(caller, target, TargetAccess())


@router.get("/{name}")
async def get_target(name: str, caller: CallerDep) -> TargetOut:
    access = await caller.target(name)
    return _with_access(caller, caller.services.targets.get(name), access)


@router.put("/{name}")
async def update_target(name: str, payload: TargetUpdate, caller: CallerDep) -> TargetOut:
    caller.require_admin()
    target = await caller.services.targets.update(name, payload)
    await _audit_settings(caller, "target.updated", name, payload)
    return _with_access(caller, target, await caller.services.accounts.access_of(name))


@router.delete("/{name}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_target(name: str, caller: CallerDep) -> None:
    caller.require_admin()
    caller.services.targets.get(name)
    active = await caller.services.runs.active_on(name)
    if active:
        raise TargetConflictError(
            f"target {name} still has {active} unfinished run(s); cancel them first"
        )
    await caller.services.targets.remove(name)
    await caller.services.accounts.forget_target(name)
    await caller.audit("target.removed", f"target:{name}")


@router.get("/{name}/access")
async def get_access(name: str, caller: CallerDep) -> TargetAccess:
    caller.require_admin()
    caller.services.targets.get(name)
    return await caller.services.accounts.access_of(name)


@router.put("/{name}/access")
async def share_target(name: str, access: TargetAccess, caller: CallerDep) -> TargetAccess:
    caller.require_admin()
    caller.services.targets.get(name)
    shared = await caller.services.accounts.share_target(name, access)
    await caller.audit("target.shared", f"target:{name}", groups=shared.groups, roots=shared.roots)
    return shared


@router.post("/{name}/connect")
async def reconnect_target(name: str, caller: CallerDep) -> TargetOut:
    access = await caller.target(name)
    return _with_access(caller, await caller.services.targets.reconnect(name), access)


@router.post("/{name}/terminate")
async def terminate_instance(name: str, caller: CallerDep) -> TargetOut:
    caller.require_admin()
    caller.services.targets.get(name)
    held = await caller.services.runs.held_on(name)
    if held:
        raise TargetConflictError(
            f"target {name} has {len(held)} unfinished run(s) on its instance; cancel them first"
        )
    target = await caller.services.targets.terminate(name)
    await caller.audit("target.instance_stopped", f"target:{name}")
    return _with_access(caller, target, await caller.services.accounts.access_of(name))


@router.post("/{name}/trust")
async def trust_target(name: str, request: TrustRequest, caller: CallerDep) -> TargetOut:
    caller.require_admin()
    target = await caller.services.targets.trust(name, request.fingerprint)
    await caller.audit("target.trusted", f"target:{name}", fingerprint=request.fingerprint)
    return _with_access(caller, target, await caller.services.accounts.access_of(name))


@router.get("/{name}/hardware")
async def hardware(name: str, caller: CallerDep) -> HardwareSnapshot:
    await caller.target(name)
    return await caller.services.targets.client(name).hardware()


@router.get("/{name}/plugins")
async def plugins(name: str, caller: CallerDep) -> list[InstalledPlugin]:
    await caller.target(name)
    return await caller.services.targets.client(name).plugins()


@router.get("/{name}/engine")
async def engine(name: str, caller: CallerDep) -> EngineStatus:
    await caller.target(name)
    return await caller.services.targets.client(name).engine()


@router.post("/{name}/engine/install", status_code=status.HTTP_202_ACCEPTED)
async def install_engine(
    name: str, request: EngineInstallRequest, caller: CallerDep
) -> EngineInstall:
    caller.require_admin()
    install = await caller.services.targets.client(name).install_engine(request)
    await caller.audit("target.engine_installed", f"target:{name}")
    return install


@router.post("/{name}/estimate")
async def estimate(name: str, payload: SpecPayload, caller: CallerDep) -> EstimateReport:
    await caller.target(name)
    job = accepted_job(payload.spec, name)
    await caller.paths(name, local_paths(job))
    client = caller.services.targets.client(name)
    return await client.estimate(job.model_dump(mode="json", by_alias=True))


@router.get("/{name}/files")
async def files(name: str, caller: CallerDep, path: str | None = None) -> DirectoryListing:
    allowed = await caller.browse_path(name, path)
    listing = await caller.services.targets.client(name).files(allowed)
    await caller.audit("data.browsed", f"target:{name}", path=listing.path)
    return listing


@router.post("/{name}/datasets/inspect")
async def inspect_dataset(
    name: str, request: DatasetInspection, caller: CallerDep
) -> DatasetReport:
    await caller.inspection(name, request)
    report = await caller.services.targets.client(name).inspect_dataset(request)
    await caller.audit("data.inspected", f"target:{name}", path=request.source.path)
    return report


@router.post("/{name}/models/inspect")
async def inspect_model(name: str, request: ModelInspection, caller: CallerDep) -> ModelReport:
    await caller.inspection(name, request)
    report = await caller.services.targets.client(name).inspect_model(request)
    await caller.audit("model.inspected", f"target:{name}", model=report.name)
    return report


@router.post("/{name}/playground/unload", status_code=status.HTTP_204_NO_CONTENT)
async def unload_playground(name: str, caller: CallerDep) -> None:
    await caller.target(name)
    await caller.services.targets.client(name).unload_playground()


async def _audit_settings(
    caller: Caller, action: str, name: str, payload: TargetIn | TargetUpdate
) -> None:
    if payload.ssh is not None:
        await caller.audit(action, f"target:{name}", host=payload.ssh.host)
    elif payload.cloud is not None:
        await caller.audit(action, f"target:{name}", provider=payload.cloud.provider)


def _with_access(caller: Caller, target: TargetOut, access: TargetAccess) -> TargetOut:
    return target.model_copy(update={"access": access if caller.principal.admin else None})
