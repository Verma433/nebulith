import asyncio
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from nebulith.server.access import EVERYONE, Principal, ProjectRole, Role
from nebulith.server.db import (
    Database,
    GroupMemberRecord,
    GroupRecord,
    IdentityRecord,
    ProjectMemberRecord,
    SessionRecord,
    TargetAccessRecord,
    UserRecord,
)
from nebulith.server.errors import ConflictError, NotFoundError
from nebulith.server.passwords import (
    PasswordPolicy,
    hash_password,
    needs_rehash,
    verify_password,
)
from nebulith.server.schemas import (
    GroupIn,
    GroupOut,
    GroupUpdate,
    MemberKind,
    ProjectMember,
    TargetAccess,
    UserIn,
    UserOut,
    UserUpdate,
)
from nebulith.server.sso.config import Mapping
from nebulith.server.sso.identity import ExternalIdentity, SsoError

ROLE_ORDER = (Role.VIEWER, Role.USER, Role.MAINTAINER, Role.ADMIN)
USERNAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


class UserNotFoundError(NotFoundError):
    def __init__(self, username: str) -> None:
        super().__init__("user", username)


class GroupNotFoundError(NotFoundError):
    def __init__(self, name: str) -> None:
        super().__init__("group", name)


class InvalidCredentialsError(PermissionError):
    pass


@dataclass(frozen=True, slots=True)
class ExternalSignIn:
    username: str
    created: bool
    role: Role


def local_username(value: str) -> str:
    """A Nebulith username for a provider's username: lower case, unsupported characters as -."""
    name = re.sub(r"[^a-z0-9._-]", "-", value.strip().casefold())
    name = name.lstrip("._-")[:64]
    if not USERNAME.match(name):
        raise SsoError(f"{value!r} cannot be used as a username")
    return name


def mapped_role(identity: ExternalIdentity, mapping: Mapping) -> Role | None:
    roles = [mapping.roles[group] for group in identity.groups if group in mapping.roles]
    return max(roles, key=ROLE_ORDER.index) if roles else None


class Accounts:
    """Users, groups, project memberships and target sharing (ADR-0019)."""

    def __init__(self, db: Database, policy: PasswordPolicy | None = None) -> None:
        self._db = db
        self._policy = policy or PasswordPolicy()

    async def count_users(self) -> int:
        async with self._db.session() as session:
            return await session.scalar(select(func.count()).select_from(UserRecord)) or 0

    async def list_users(self) -> list[UserOut]:
        async with self._db.session() as session:
            users = (await session.scalars(select(UserRecord).order_by(UserRecord.username))).all()
            groups = await _groups_by_user(session)
        return [_user(record, groups.get(record.username, [])) for record in users]

    async def get_user(self, username: str) -> UserOut:
        async with self._db.session() as session:
            record = await _load_user(session, username)
            groups = await _groups_by_user(session, username)
        return _user(record, groups.get(username, []))

    async def create_user(self, payload: UserIn) -> UserOut:
        password_hash = await self._new_hash(payload.password, payload.username)
        now = datetime.now(UTC)
        async with self._db.session() as session:
            if await session.get(UserRecord, payload.username) is not None:
                raise ConflictError(f"user {payload.username} already exists")
            record = UserRecord(
                username=payload.username,
                display_name=payload.display_name,
                role=payload.role.value,
                password_hash=password_hash,
                active=True,
                created_at=now,
                updated_at=now,
            )
            session.add(record)
            await session.commit()
        return _user(record, [])

    async def update_user(self, username: str, payload: UserUpdate) -> UserOut:
        password_hash = (
            await self._new_hash(payload.password, username) if payload.password else None
        )
        async with self._db.session() as session:
            record = await _load_user(session, username)
            if payload.display_name is not None:
                record.display_name = payload.display_name
            if payload.role is not None:
                await _keep_an_admin(session, record, role=payload.role)
                record.role = payload.role.value
            if payload.active is not None:
                if not payload.active:
                    await _keep_an_admin(session, record, active=False)
                record.active = payload.active
            if password_hash is not None:
                record.password_hash = password_hash
            if password_hash is not None or payload.active is False:
                await session.execute(
                    delete(SessionRecord).where(SessionRecord.username == username)
                )
            record.updated_at = datetime.now(UTC)
            await session.commit()
            groups = await _groups_by_user(session, username)
        return _user(record, groups.get(username, []))

    async def authenticate(self, username: str, password: str) -> UserRecord:
        async with self._db.session() as session:
            record = await session.get(UserRecord, username)
        stored = record.password_hash if record is not None and record.active else None
        verified = await asyncio.to_thread(verify_password, password, stored)
        if record is None or stored is None or not verified:
            raise InvalidCredentialsError("invalid username or password")
        if needs_rehash(stored):
            await self._store_hash(username, await asyncio.to_thread(hash_password, password))
        return record

    async def change_password(self, username: str, current: str, new: str) -> None:
        await self.authenticate(username, current)
        password_hash = await self._new_hash(new, username)
        await self._store_hash(username, password_hash)

    async def principal(self, username: str) -> Principal | None:
        async with self._db.session() as session:
            record = await session.get(UserRecord, username)
            if record is None or not record.active:
                return None
            groups = frozenset(
                (
                    await session.scalars(
                        select(GroupMemberRecord.group).where(
                            GroupMemberRecord.username == username
                        )
                    )
                ).all()
            ) | {EVERYONE}
            memberships = (
                await session.scalars(
                    select(ProjectMemberRecord).where(
                        or_(
                            (ProjectMemberRecord.kind == MemberKind.USER.value)
                            & (ProjectMemberRecord.member == username),
                            (ProjectMemberRecord.kind == MemberKind.GROUP.value)
                            & ProjectMemberRecord.member.in_(groups),
                        )
                    )
                )
            ).all()
        projects: dict[str, ProjectRole] = {}
        for membership in memberships:
            role = ProjectRole(membership.role)
            current = projects.get(membership.project)
            if current is None or role.rank > current.rank:
                projects[membership.project] = role
        return Principal(
            username=record.username,
            role=Role(record.role),
            display_name=record.display_name,
            groups=groups,
            projects=projects,
            source=record.source,
        )

    async def external_sign_in(
        self, identity: ExternalIdentity, mapping: Mapping
    ) -> ExternalSignIn:
        now = datetime.now(UTC)
        role = mapped_role(identity, mapping)
        async with self._db.session() as session:
            link = await session.get(IdentityRecord, (identity.provider, identity.subject))
            created = link is None
            if link is None:
                record = await self._provision(
                    session, identity, mapping, role or mapping.default_role
                )
                link = IdentityRecord(
                    provider=identity.provider,
                    subject=identity.subject,
                    username=record.username,
                    created_at=now,
                )
                session.add(link)
            else:
                record = await _load_user(session, link.username)
                if not record.active:
                    raise SsoError("this account is deactivated")
                if mapping.roles:
                    await self._sync_role(session, record, role or mapping.default_role)
            link.last_login_at = now
            if identity.display_name and identity.display_name != record.display_name:
                record.display_name = identity.display_name[:128]
                record.updated_at = now
            await _sync_groups(session, record.username, identity, mapping)
            await session.commit()
        return ExternalSignIn(record.username, created, Role(record.role))

    async def link_identity(self, username: str, provider: str, subject: str) -> None:
        async with self._db.session() as session:
            await _load_user(session, username)
            existing = await session.get(IdentityRecord, (provider, subject))
            if existing is not None:
                raise ConflictError(f"that identity is already linked to {existing.username}")
            session.add(
                IdentityRecord(
                    provider=provider,
                    subject=subject,
                    username=username,
                    created_at=datetime.now(UTC),
                )
            )
            await session.commit()

    @staticmethod
    async def _provision(
        session: AsyncSession, identity: ExternalIdentity, mapping: Mapping, role: Role
    ) -> UserRecord:
        if not mapping.allow_new_users:
            raise SsoError("no account is linked to this identity; ask an administrator")
        username = local_username(identity.username)
        if await session.get(UserRecord, username) is not None:
            raise SsoError(
                f"an account named {username} already exists; an administrator can link it "
                "with nebulith users link"
            )
        now = datetime.now(UTC)
        record = UserRecord(
            username=username,
            display_name=identity.display_name[:128],
            role=role.value,
            password_hash=None,
            active=True,
            source=identity.provider,
            created_at=now,
            updated_at=now,
        )
        session.add(record)
        await session.flush()
        return record

    @staticmethod
    async def _sync_role(session: AsyncSession, record: UserRecord, role: Role) -> None:
        if record.role == role.value:
            return
        try:
            await _keep_an_admin(session, record, role=role)
        except ConflictError:
            return
        record.role = role.value
        record.updated_at = datetime.now(UTC)

    async def list_groups(self) -> list[GroupOut]:
        async with self._db.session() as session:
            records = (await session.scalars(select(GroupRecord).order_by(GroupRecord.name))).all()
            members = await _members_by_group(session)
            everyone = (
                await session.scalars(
                    select(UserRecord.username)
                    .where(UserRecord.active.is_(True))
                    .order_by(UserRecord.username)
                )
            ).all()
        builtin = GroupOut(
            name=EVERYONE,
            description="Every active user.",
            members=list(everyone),
            builtin=True,
        )
        return [builtin, *(_group(record, members.get(record.name, [])) for record in records)]

    async def get_group(self, name: str) -> GroupOut:
        for group in await self.list_groups():
            if group.name == name:
                return group
        raise GroupNotFoundError(name)

    async def create_group(self, payload: GroupIn) -> GroupOut:
        if payload.name == EVERYONE:
            raise ConflictError(f"{EVERYONE} is built in")
        async with self._db.session() as session:
            if await session.get(GroupRecord, payload.name) is not None:
                raise ConflictError(f"group {payload.name} already exists")
            await _require_users(session, payload.members)
            record = GroupRecord(
                name=payload.name, description=payload.description, created_at=datetime.now(UTC)
            )
            session.add(record)
            await session.flush()
            session.add_all(
                GroupMemberRecord(group=payload.name, username=member)
                for member in dict.fromkeys(payload.members)
            )
            await session.commit()
        return await self.get_group(payload.name)

    async def update_group(self, name: str, payload: GroupUpdate) -> GroupOut:
        async with self._db.session() as session:
            record = await _load_group(session, name)
            if payload.description is not None:
                record.description = payload.description
            if payload.members is not None:
                await _require_users(session, payload.members)
                await session.execute(
                    delete(GroupMemberRecord).where(GroupMemberRecord.group == name)
                )
                session.add_all(
                    GroupMemberRecord(group=name, username=member)
                    for member in dict.fromkeys(payload.members)
                )
            await session.commit()
        return await self.get_group(name)

    async def delete_group(self, name: str) -> None:
        async with self._db.session() as session:
            record = await _load_group(session, name)
            await session.execute(
                delete(ProjectMemberRecord).where(
                    ProjectMemberRecord.kind == MemberKind.GROUP.value,
                    ProjectMemberRecord.member == name,
                )
            )
            for access in (await session.scalars(select(TargetAccessRecord))).all():
                if name in access.groups:
                    access.groups = [group for group in access.groups if group != name]
            await session.delete(record)
            await session.commit()

    async def project_members(self, project: str) -> list[ProjectMember]:
        async with self._db.session() as session:
            records = (
                await session.scalars(
                    select(ProjectMemberRecord)
                    .where(ProjectMemberRecord.project == project)
                    .order_by(ProjectMemberRecord.kind.desc(), ProjectMemberRecord.member)
                )
            ).all()
        return [
            ProjectMember(
                kind=MemberKind(record.kind), name=record.member, role=ProjectRole(record.role)
            )
            for record in records
        ]

    async def set_project_member(self, project: str, member: ProjectMember) -> None:
        async with self._db.session() as session:
            await self.add_project_member(session, project, member)
            await session.commit()

    async def add_project_member(
        self, session: AsyncSession, project: str, member: ProjectMember
    ) -> None:
        if member.kind is MemberKind.USER:
            await _load_user(session, member.name)
        elif member.name != EVERYONE:
            await _load_group(session, member.name)
        existing = await session.scalar(
            select(ProjectMemberRecord).where(
                ProjectMemberRecord.project == project,
                ProjectMemberRecord.kind == member.kind.value,
                ProjectMemberRecord.member == member.name,
            )
        )
        if existing is None:
            session.add(
                ProjectMemberRecord(
                    project=project,
                    kind=member.kind.value,
                    member=member.name,
                    role=member.role.value,
                )
            )
        else:
            existing.role = member.role.value

    async def remove_project_member(self, project: str, kind: MemberKind, name: str) -> None:
        async with self._db.session() as session:
            result = await session.execute(
                delete(ProjectMemberRecord).where(
                    ProjectMemberRecord.project == project,
                    ProjectMemberRecord.kind == kind.value,
                    ProjectMemberRecord.member == name,
                )
            )
            if not getattr(result, "rowcount", 0):
                raise NotFoundError(f"member of project {project}", name)
            await session.commit()

    async def target_access(self) -> dict[str, TargetAccess]:
        async with self._db.session() as session:
            records = (await session.scalars(select(TargetAccessRecord))).all()
        return {
            record.target: TargetAccess(groups=record.groups, roots=record.roots)
            for record in records
        }

    async def access_of(self, target: str) -> TargetAccess:
        return (await self.target_access()).get(target, TargetAccess())

    async def share_target(self, target: str, access: TargetAccess) -> TargetAccess:
        async with self._db.session() as session:
            groups = [group for group in dict.fromkeys(access.groups) if group != EVERYONE]
            known = set(
                (
                    await session.scalars(
                        select(GroupRecord.name).where(GroupRecord.name.in_(groups))
                    )
                ).all()
            )
            if missing := [group for group in groups if group not in known]:
                raise GroupNotFoundError(missing[0])
            record = await session.get(TargetAccessRecord, target)
            values = {
                "groups": list(dict.fromkeys(access.groups)),
                "roots": list(dict.fromkeys(access.roots)),
            }
            if record is None:
                session.add(TargetAccessRecord(target=target, **values))
            else:
                record.groups, record.roots = values["groups"], values["roots"]
            await session.commit()
        return TargetAccess.model_validate(values)

    async def forget_target(self, target: str) -> None:
        async with self._db.session() as session:
            await session.execute(
                delete(TargetAccessRecord).where(TargetAccessRecord.target == target)
            )
            await session.commit()

    async def _new_hash(self, password: str, username: str) -> str:
        self._policy.check(password, username)
        return await asyncio.to_thread(hash_password, password)

    async def _store_hash(self, username: str, password_hash: str) -> None:
        async with self._db.session() as session:
            record = await _load_user(session, username)
            record.password_hash = password_hash
            record.updated_at = datetime.now(UTC)
            await session.commit()


async def _load_user(session: AsyncSession, username: str) -> UserRecord:
    record = await session.get(UserRecord, username)
    if record is None:
        raise UserNotFoundError(username)
    return record


async def _load_group(session: AsyncSession, name: str) -> GroupRecord:
    record = await session.get(GroupRecord, name)
    if record is None:
        raise GroupNotFoundError(name)
    return record


async def _require_users(session: AsyncSession, usernames: Iterable[str]) -> None:
    wanted = set(usernames)
    if not wanted:
        return
    known = set(
        (
            await session.scalars(
                select(UserRecord.username).where(UserRecord.username.in_(wanted))
            )
        ).all()
    )
    if missing := sorted(wanted - known):
        raise UserNotFoundError(missing[0])


async def _keep_an_admin(
    session: AsyncSession, record: UserRecord, *, role: Role | None = None, active: bool = True
) -> None:
    losing = record.role == Role.ADMIN.value and record.active
    staying = (role is None or role is Role.ADMIN) and active
    if not losing or staying:
        return
    others = await session.scalar(
        select(func.count())
        .select_from(UserRecord)
        .where(
            UserRecord.role == Role.ADMIN.value,
            UserRecord.active.is_(True),
            UserRecord.username != record.username,
        )
    )
    if not others:
        raise ConflictError("the last active administrator cannot be demoted or deactivated")


async def _sync_groups(
    session: AsyncSession, username: str, identity: ExternalIdentity, mapping: Mapping
) -> None:
    managed = set(mapping.groups.values())
    if not managed:
        return
    wanted = {mapping.groups[group] for group in identity.groups if group in mapping.groups}
    existing = set(
        (await session.scalars(select(GroupRecord.name).where(GroupRecord.name.in_(managed)))).all()
    )
    current = set(
        (
            await session.scalars(
                select(GroupMemberRecord.group).where(
                    GroupMemberRecord.username == username, GroupMemberRecord.group.in_(existing)
                )
            )
        ).all()
    )
    for group in sorted((wanted & existing) - current):
        session.add(GroupMemberRecord(group=group, username=username))
    if stale := (current - wanted):
        await session.execute(
            delete(GroupMemberRecord).where(
                GroupMemberRecord.username == username, GroupMemberRecord.group.in_(stale)
            )
        )


async def _groups_by_user(
    session: AsyncSession, username: str | None = None
) -> dict[str, list[str]]:
    query = select(GroupMemberRecord).order_by(GroupMemberRecord.group)
    if username is not None:
        query = query.where(GroupMemberRecord.username == username)
    groups: dict[str, list[str]] = {}
    for member in (await session.scalars(query)).all():
        groups.setdefault(member.username, []).append(member.group)
    return groups


async def _members_by_group(session: AsyncSession) -> dict[str, list[str]]:
    members: dict[str, list[str]] = {}
    query = select(GroupMemberRecord).order_by(GroupMemberRecord.username)
    for member in (await session.scalars(query)).all():
        members.setdefault(member.group, []).append(member.username)
    return members


def _user(record: UserRecord, groups: list[str]) -> UserOut:
    return UserOut(
        username=record.username,
        display_name=record.display_name,
        role=Role(record.role),
        active=record.active,
        groups=groups,
        source=record.source,
        created_at=record.created_at,
    )


def _group(record: GroupRecord, members: list[str]) -> GroupOut:
    return GroupOut(
        name=record.name,
        description=record.description,
        members=members,
        created_at=record.created_at,
    )
