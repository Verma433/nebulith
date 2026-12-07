from typing import Annotated

from fastapi import APIRouter, Path, status

from nebulith.server.api.caller import CallerDep
from nebulith.server.schemas import (
    USERNAME_PATTERN,
    AccountUsage,
    MemberKind,
    QuotaIn,
    QuotaOut,
)

quotas = APIRouter(prefix="/quotas", tags=["quotas"])
usage = APIRouter(prefix="/usage", tags=["quotas"])
Name = Annotated[str, Path(pattern=USERNAME_PATTERN)]


@quotas.get("")
async def list_quotas(caller: CallerDep) -> list[QuotaOut]:
    caller.require_admin()
    return await caller.services.quotas.list_quotas()


@quotas.put("/{kind}/{name}")
async def set_quota(caller: CallerDep, kind: MemberKind, name: Name, payload: QuotaIn) -> QuotaOut:
    caller.require_admin()
    quota = await caller.services.quotas.set_quota(kind, name, payload)
    await caller.audit("quota.set", f"{kind.value}:{name}", **payload.model_dump(exclude_none=True))
    return quota


@quotas.delete("/{kind}/{name}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_quota(caller: CallerDep, kind: MemberKind, name: Name) -> None:
    caller.require_admin()
    await caller.services.quotas.remove_quota(kind, name)
    await caller.audit("quota.removed", f"{kind.value}:{name}")


@usage.get("")
async def my_usage(caller: CallerDep) -> AccountUsage:
    return await caller.services.quotas.usage(caller.username, caller.owner)


@usage.get("/{username}")
async def user_usage(caller: CallerDep, username: Name) -> AccountUsage:
    caller.require_admin()
    await caller.services.accounts.get_user(username)
    return await caller.services.quotas.usage(username, username)
