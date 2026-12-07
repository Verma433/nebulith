from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from sqlalchemy import ColumnElement, and_, false, or_, true
from sqlalchemy.orm import InstrumentedAttribute

EVERYONE = "everyone"
LOCAL_USER = "local"


class Role(StrEnum):
    ADMIN = "admin"
    MAINTAINER = "maintainer"
    USER = "user"
    VIEWER = "viewer"


class ProjectRole(StrEnum):
    MAINTAINER = "maintainer"
    USER = "user"
    VIEWER = "viewer"

    @property
    def rank(self) -> int:
        return _RANKS[self]


_RANKS = {ProjectRole.VIEWER: 0, ProjectRole.USER: 1, ProjectRole.MAINTAINER: 2}


class ForbiddenError(PermissionError):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class Principal:
    """Who is calling, with the memberships every permission is decided from (ADR-0019)."""

    username: str
    role: Role
    display_name: str = ""
    groups: frozenset[str] = frozenset({EVERYONE})
    projects: Mapping[str, ProjectRole] = field(default_factory=dict[str, ProjectRole])
    local: bool = False
    source: str = "local"

    @property
    def admin(self) -> bool:
        return self.role is Role.ADMIN

    @property
    def owner(self) -> str | None:
        """What is stored as the owner of what this principal creates."""
        return None if self.local else self.username


LOCAL = Principal(username=LOCAL_USER, role=Role.ADMIN, display_name="Local user", local=True)


def project_role(principal: Principal, project: str) -> ProjectRole | None:
    if principal.admin:
        return ProjectRole.MAINTAINER
    role = principal.projects.get(project)
    if role is not None and principal.role is Role.VIEWER:
        return ProjectRole.VIEWER
    return role


def can_see(principal: Principal, project: str | None, owner: str | None) -> bool:
    if principal.admin:
        return True
    if project is None:
        return owner is not None and owner == principal.username
    return project_role(principal, project) is not None


def can_change(principal: Principal, project: str | None, owner: str | None) -> bool:
    """Control a run, or edit a preset or model: the owner, a project maintainer or an admin."""
    if principal.admin:
        return True
    if principal.role is Role.VIEWER:
        return False
    if project is None:
        return owner is not None and owner == principal.username
    role = project_role(principal, project)
    return role is ProjectRole.MAINTAINER or (
        role is ProjectRole.USER and owner == principal.username
    )


def can_contribute(principal: Principal, project: str | None) -> bool:
    """Submit a run or create a preset, personally or in a project."""
    if principal.admin:
        return True
    if principal.role is Role.VIEWER:
        return False
    if project is None:
        return True
    role = project_role(principal, project)
    return role is not None and role.rank >= ProjectRole.USER.rank


def can_manage_project(principal: Principal, project: str) -> bool:
    return project_role(principal, project) is ProjectRole.MAINTAINER


def can_create_project(principal: Principal) -> bool:
    return principal.role in {Role.ADMIN, Role.MAINTAINER}


def can_use_target(principal: Principal, groups: Iterable[str]) -> bool:
    return principal.admin or not principal.groups.isdisjoint(groups)


@dataclass(frozen=True, slots=True)
class Visibility:
    """Which projects and personal items a list may include; None means everything."""

    projects: frozenset[str]
    owner: str

    @classmethod
    def of(cls, principal: Principal) -> "Visibility | None":
        if principal.admin:
            return None
        return cls(frozenset(principal.projects), principal.username)

    def allows(self, project: str | None, owner: str | None) -> bool:
        return project in self.projects if project is not None else owner == self.owner

    def clause(
        self,
        project: InstrumentedAttribute[str | None],
        owner: InstrumentedAttribute[str | None],
    ) -> ColumnElement[bool]:
        in_projects = project.in_(self.projects) if self.projects else false()
        return or_(in_projects, and_(project.is_(None), owner == self.owner))


def visible(
    visibility: Visibility | None,
    project: InstrumentedAttribute[str | None],
    owner: InstrumentedAttribute[str | None],
) -> ColumnElement[bool]:
    return true() if visibility is None else visibility.clause(project, owner)


def outside_roots(path: str, roots: Iterable[str]) -> bool:
    """True when a path is not under any data root, compared as text (ADR-0019)."""
    normalized = _normalized(path)
    if ".." in normalized.split("/"):
        return True
    for root in roots:
        base = _normalized(root)
        prefix = base if base.endswith("/") else f"{base}/"
        if normalized == base or normalized.startswith(prefix):
            return False
    return True


def _normalized(path: str) -> str:
    text = path.replace("\\", "/")
    while "//" in text:
        text = text.replace("//", "/")
    return text.rstrip("/") or "/"
