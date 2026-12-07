import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, create_engine
from typer.testing import CliRunner

from nebulith.cli import app as cli_app
from nebulith.server import passwords
from nebulith.server.audit import AuditLog
from nebulith.server.db import Base, Database, UserRecord
from nebulith.server.db.database import upgrade
from nebulith.server.schemas import ApiTokenIn
from nebulith.server.sessions import LoginThrottle, Sessions

PASSWORD = "correct horse battery staple"


@pytest.fixture(autouse=True)
def cheap_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(passwords, "SCRYPT_N", 2**4)


def _database(path: Path) -> Database:
    return Database(f"sqlite+aiosqlite:///{path}")


def test_the_audit_log_cannot_be_changed_and_detects_tampering(tmp_path: Path) -> None:
    path = tmp_path / "audit.db"

    async def write() -> None:
        database = _database(path)
        await database.migrate()
        log = AuditLog(database)
        for action in ("auth.login", "run.submitted", "auth.logout"):
            await log.record("ada", action, details={"n": 1})
        assert (await log.verify()).valid
        await database.dispose()

    asyncio.run(write())
    with sqlite3.connect(path) as connection:
        for statement in ("UPDATE audit_events SET actor = 'eve'", "DELETE FROM audit_events"):
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                connection.execute(statement)
        connection.execute("DROP TRIGGER audit_events_no_update")
        connection.execute("UPDATE audit_events SET actor = 'eve' WHERE seq = 2")

    async def verify() -> tuple[bool, int | None, int]:
        database = _database(path)
        result = await AuditLog(database).verify()
        await database.dispose()
        return result.valid, result.broken_at, result.entries

    assert asyncio.run(verify()) == (False, 2, 1)


def test_audit_entries_filter_by_actor_action_and_time(tmp_path: Path) -> None:
    async def scenario() -> list[list[str]]:
        database = _database(tmp_path / "audit.db")
        await database.migrate()
        log = AuditLog(database)
        await log.record("ada", "auth.login")
        await log.record("ben", "run.submitted", "run:1")
        await log.record("ada", "run.cancelled", "run:1")
        later = datetime.now(UTC) + timedelta(minutes=1)
        results = [
            [entry.action for entry in await log.entries(actor="ada")],
            [entry.action for entry in await log.entries(action="run")],
            [entry.action for entry in await log.entries(action="run.cancelled")],
            [entry.action for entry in await log.entries(since=later)],
            [entry.action for entry in await log.entries(before_seq=2)],
        ]
        await database.dispose()
        return results

    assert asyncio.run(scenario()) == [
        ["run.cancelled", "auth.login"],
        ["run.cancelled", "run.submitted"],
        ["run.cancelled"],
        [],
        ["auth.login"],
    ]


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 6, 9, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


def test_sessions_end_when_idle_or_too_old_and_tokens_expire(tmp_path: Path) -> None:
    clock = Clock()

    async def scenario() -> list[object]:
        database = _database(tmp_path / "sessions.db")
        await database.migrate()
        async with database.session() as session:
            session.add(
                UserRecord(
                    username="ada",
                    display_name="",
                    role="user",
                    password_hash=None,
                    active=True,
                    created_at=clock.now,
                    updated_at=clock.now,
                )
            )
            await session.commit()
        sessions = Sessions(
            database, idle=timedelta(minutes=30), lifetime=timedelta(hours=2), clock=clock
        )
        idle = await sessions.open("ada", "10.0.0.1")
        busy = await sessions.open("ada", None)
        token = await sessions.create_token("ada", ApiTokenIn(name="ci", expires_days=1))
        outcomes: list[object] = []
        for _ in range(5):
            clock.now += timedelta(minutes=20)
            outcomes.append(await sessions.resolve(busy.token) is not None)
        outcomes.append(await sessions.resolve(idle.token) is not None)
        outcomes.append(await sessions.token_owner(token.token))
        clock.now += timedelta(minutes=20)
        outcomes.append(await sessions.resolve(busy.token) is not None)
        clock.now += timedelta(days=1)
        outcomes.append(await sessions.token_owner(token.token))
        await database.dispose()
        return outcomes

    assert asyncio.run(scenario()) == [True, True, True, True, True, False, "ada", False, None]


def test_throttling_forgets_old_failures() -> None:
    now = [0.0]
    throttle = LoginThrottle(per_user=2, per_address=3, window_seconds=60, clock=lambda: now[0])
    throttle.failed("ada", "10.0.0.1")
    throttle.failed("ADA", "10.0.0.1")
    blocked_user = throttle.blocked("ada", "10.0.0.2")
    throttle.failed("ben", "10.0.0.1")
    blocked_address = throttle.blocked("cy", "10.0.0.1")
    now[0] = 61
    recovered = throttle.blocked("ada", "10.0.0.1")

    assert blocked_user
    assert blocked_address
    assert not recovered


def test_the_users_command_manages_accounts(tmp_path: Path) -> None:
    runner = CliRunner()
    data_dir = ["--data-dir", str(tmp_path)]

    def run(*args: str, password: str | None = None) -> tuple[int, str]:
        result = runner.invoke(
            cli_app, ["users", *args, *data_dir], input=f"{password}\n" if password else None
        )
        return result.exit_code, result.output

    added = run("add", "ada", "--role", "admin", "--password-stdin", password=PASSWORD)
    second = run("add", "ben", "--display-name", "Ben", "--password-stdin", password=PASSWORD)
    duplicate = run("add", "ada", "--password-stdin", password=PASSWORD)
    invalid = run("add", "Not Valid", "--password-stdin", password=PASSWORD)
    weak = run("add", "cy", "--password-stdin", password="short")
    bad_role = run("add", "cy", "--role", "root", "--password-stdin", password=PASSWORD)
    reset = run("set-password", "ben", "--password-stdin", password="another long passphrase")
    deactivated = run("update", "ben", "--inactive", "--role", "viewer")
    last_admin = run("update", "ada", "--role", "user")
    listed = run("list")

    assert added[0] == 0
    assert second[0] == 0
    assert duplicate[0] == 1
    assert "already exists" in duplicate[1]
    assert invalid[0] == 2
    assert weak[0] == 1
    assert "at least 12" in weak[1]
    assert bad_role[0] == 2
    assert reset[0] == 0
    assert deactivated[0] == 0
    assert last_admin[0] == 1
    assert "ada" in listed[1]
    assert "viewer" in listed[1]

    async def actions() -> list[str]:
        database = _database(tmp_path / "nebulith.db")
        entries = await AuditLog(database).entries()
        await database.dispose()
        return [f"{entry.actor.split(':')[0]} {entry.action}" for entry in entries]

    assert asyncio.run(actions()) == [
        "cli user.updated",
        "cli user.updated",
        "cli user.created",
        "cli user.created",
    ]


def test_the_models_match_the_migrations(tmp_path: Path) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'schema.db'}")
    with engine.begin() as connection:
        upgrade(connection)
    with engine.connect() as connection:
        differences = _differences(connection)
    engine.dispose()

    assert differences == []


def _differences(connection: Connection) -> list[object]:
    context = MigrationContext.configure(connection, opts={"compare_type": False})
    return [
        difference
        for difference in compare_metadata(context, Base.metadata)
        if not (isinstance(difference, tuple) and difference[0] == "remove_table")
    ]
