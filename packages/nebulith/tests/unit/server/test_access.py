from pathlib import Path

import pytest

from nebulith.server import passwords
from nebulith.server.access import (
    LOCAL,
    Principal,
    ProjectRole,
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
from nebulith.server.passwords import (
    PasswordPolicy,
    PasswordRejectedError,
    hash_password,
    needs_rehash,
    verify_password,
)


def _principal(role: Role, **projects: ProjectRole) -> Principal:
    return Principal(username="ada", role=role, projects=projects)


@pytest.mark.parametrize(
    ("role", "membership", "expected"),
    [
        (Role.ADMIN, None, ProjectRole.MAINTAINER),
        (Role.USER, ProjectRole.MAINTAINER, ProjectRole.MAINTAINER),
        (Role.USER, None, None),
        (Role.VIEWER, ProjectRole.MAINTAINER, ProjectRole.VIEWER),
        (Role.MAINTAINER, ProjectRole.USER, ProjectRole.USER),
    ],
)
def test_project_roles_come_from_membership_capped_for_viewers(
    role: Role, membership: ProjectRole | None, expected: ProjectRole | None
) -> None:
    principal = _principal(role, **({"vision": membership} if membership else {}))
    assert project_role(principal, "vision") is expected


def test_personal_items_belong_to_their_owner() -> None:
    ada = _principal(Role.USER)

    assert can_see(ada, None, "ada")
    assert can_change(ada, None, "ada")
    assert not can_see(ada, None, "grace")
    assert not can_see(ada, None, None)
    assert can_see(LOCAL, None, None)


def test_project_members_see_and_change_by_role() -> None:
    viewer = _principal(Role.USER, vision=ProjectRole.VIEWER)
    member = _principal(Role.USER, vision=ProjectRole.USER)
    maintainer = _principal(Role.USER, vision=ProjectRole.MAINTAINER)

    assert can_see(viewer, "vision", "grace")
    assert not can_change(viewer, "vision", "ada")
    assert not can_contribute(viewer, "vision")
    assert can_change(member, "vision", "ada")
    assert not can_change(member, "vision", "grace")
    assert can_contribute(member, "vision")
    assert can_change(maintainer, "vision", "grace")
    assert can_manage_project(maintainer, "vision")
    assert not can_manage_project(member, "vision")


def test_viewers_never_change_anything() -> None:
    viewer = _principal(Role.VIEWER, vision=ProjectRole.MAINTAINER)

    assert can_see(viewer, "vision", "ada")
    assert not can_change(viewer, "vision", "ada")
    assert not can_change(viewer, None, "ada")
    assert not can_contribute(viewer, None)


def test_creating_projects_and_using_targets() -> None:
    assert can_create_project(_principal(Role.MAINTAINER))
    assert not can_create_project(_principal(Role.USER))
    assert can_use_target(_principal(Role.USER), ["everyone"])
    assert not can_use_target(_principal(Role.USER), ["vision-team"])
    assert not can_use_target(_principal(Role.USER), [])
    assert can_use_target(_principal(Role.ADMIN), [])


def test_visibility_is_unrestricted_for_admins() -> None:
    visibility = Visibility.of(_principal(Role.USER, vision=ProjectRole.VIEWER))

    assert Visibility.of(LOCAL) is None
    assert visibility is not None
    assert visibility.allows("vision", "grace")
    assert visibility.allows(None, "ada")
    assert not visibility.allows("speech", "ada")


@pytest.mark.parametrize(
    ("path", "outside"),
    [
        ("/data/shared/corpus.jsonl", False),
        ("/data/shared", False),
        ("/data/sharedother/x", True),
        ("/data/shared/../secret", True),
        ("/home/grace/data.jsonl", True),
        ("D:\\datasets\\chat", False),
        ("D:/datasets/chat/train.jsonl", False),
        ("~/data/x", True),
    ],
)
def test_data_roots_compare_paths_as_text(path: str, outside: bool) -> None:
    assert outside_roots(path, ["/data/shared/", "D:\\datasets"]) is outside


def test_the_filesystem_root_allows_every_absolute_path() -> None:
    assert not outside_roots("/anything/at/all", ["/"])


@pytest.fixture
def cheap_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(passwords, "SCRYPT_N", 2**4)


@pytest.mark.usefixtures("cheap_hashing")
def test_passwords_hash_and_verify() -> None:
    encoded = hash_password("correct horse battery staple")

    assert encoded.startswith("scrypt$16$8$1$")
    assert verify_password("correct horse battery staple", encoded)
    assert not verify_password("correct horse battery stapler", encoded)
    assert not verify_password("anything", None)
    assert not verify_password("anything", "md5$abc")
    assert hash_password("correct horse battery staple") != encoded


@pytest.mark.usefixtures("cheap_hashing")
def test_weaker_hashes_are_upgraded(monkeypatch: pytest.MonkeyPatch) -> None:
    encoded = hash_password("correct horse battery staple")
    monkeypatch.setattr(passwords, "SCRYPT_N", 2**5)

    assert needs_rehash(encoded)
    assert not needs_rehash(hash_password("correct horse battery staple"))
    assert needs_rehash("bcrypt$whatever")


@pytest.mark.parametrize(
    ("password", "reason"),
    [
        ("short", "at least 12"),
        ("x" * 129, "at most 128"),
        ("aaaaaaaaaaaaaaa", "too common"),
        ("Password1234", "too common"),
        ("ada-lovelace-1815", "username"),
    ],
)
def test_the_password_policy_refuses_weak_passwords(password: str, reason: str) -> None:
    with pytest.raises(PasswordRejectedError, match=reason):
        PasswordPolicy().check(password, "ada-lovelace")


def test_a_blocklist_adds_refused_passwords(tmp_path: Path) -> None:
    blocklist = tmp_path / "breached.txt"
    blocklist.write_text("Institution2026!\n\n", encoding="utf-8")
    policy = PasswordPolicy(blocklist)

    policy.check("a long unusual passphrase", "ada")
    with pytest.raises(PasswordRejectedError, match="too common"):
        policy.check("institution2026!", "ada")
