from typing import Annotated

from fastapi import APIRouter, Path, status

from nebulith.server.api.caller import CallerDep
from nebulith.server.schemas import (
    GROUP_PATTERN,
    USERNAME_PATTERN,
    GroupIn,
    GroupOut,
    GroupUpdate,
    MemberKind,
    UserIn,
    UserOut,
    UserUpdate,
)

users = APIRouter(prefix="/users", tags=["users"])
groups = APIRouter(prefix="/groups", tags=["users"])
Username = Annotated[str, Path(pattern=USERNAME_PATTERN)]
GroupName = Annotated[str, Path(pattern=GROUP_PATTERN)]


@users.get("")
async def list_users(caller: CallerDep) -> list[UserOut]:
    return await caller.services.accounts.list_users()


@users.post("", status_code=status.HTTP_201_CREATED)
async def create_user(caller: CallerDep, payload: UserIn) -> UserOut:
    caller.require_admin()
    user = await caller.services.accounts.create_user(payload)
    await caller.audit("user.created", f"user:{user.username}", role=user.role)
    return user


@users.get("/{username}")
async def get_user(caller: CallerDep, username: Username) -> UserOut:
    return await caller.services.accounts.get_user(username)


@users.patch("/{username}")
async def update_user(caller: CallerDep, username: Username, payload: UserUpdate) -> UserOut:
    caller.require_admin()
    user = await caller.services.accounts.update_user(username, payload)
    changes = payload.model_dump(exclude_none=True, exclude={"password"})
    if payload.password:
        changes["password"] = "reset"  # noqa: S105 - records that it changed
    await caller.audit("user.updated", f"user:{username}", **changes)
    return user


@groups.get("")
async def list_groups(caller: CallerDep) -> list[GroupOut]:
    return await caller.services.accounts.list_groups()


@groups.post("", status_code=status.HTTP_201_CREATED)
async def create_group(caller: CallerDep, payload: GroupIn) -> GroupOut:
    caller.require_admin()
    group = await caller.services.accounts.create_group(payload)
    await caller.audit("group.created", f"group:{group.name}", members=group.members)
    return group


@groups.get("/{name}")
async def get_group(caller: CallerDep, name: GroupName) -> GroupOut:
    return await caller.services.accounts.get_group(name)


@groups.patch("/{name}")
async def update_group(caller: CallerDep, name: GroupName, payload: GroupUpdate) -> GroupOut:
    caller.require_admin()
    group = await caller.services.accounts.update_group(name, payload)
    await caller.audit("group.updated", f"group:{name}", **payload.model_dump(exclude_none=True))
    return group


@groups.delete("/{name}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_group(caller: CallerDep, name: GroupName) -> None:
    caller.require_admin()
    await caller.services.accounts.delete_group(name)
    await caller.services.quotas.forget(MemberKind.GROUP, name)
    await caller.audit("group.deleted", f"group:{name}")
