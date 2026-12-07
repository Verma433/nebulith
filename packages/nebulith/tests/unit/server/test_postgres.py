import asyncio
from typing import Any

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import Connection, text
from sqlalchemy.exc import DBAPIError

from nebulith.server.audit import AuditLog
from nebulith.server.db import Base, Database
from nebulith.server.db.database import MIGRATIONS, normalize_url

pytestmark = pytest.mark.postgres


def _run(work: Any) -> Any:
    return asyncio.run(work)


async def _with_database(url: str, work: Any) -> Any:
    database = Database(url)
    try:
        await database.migrate()
        return await work(database)
    finally:
        await database.dispose()


def test_urls_get_their_async_driver() -> None:
    assert normalize_url("postgres://u:p@h:5432/d") == "postgresql+asyncpg://u:p@h:5432/d"
    assert normalize_url("postgresql://h/d") == "postgresql+asyncpg://h/d"
    assert normalize_url("sqlite:///x.db") == "sqlite+aiosqlite:///x.db"
    with pytest.raises(ValueError, match="unsupported database mysql"):
        normalize_url("mysql://h/d")


def test_the_migrations_build_the_models_on_postgresql(postgres_url: str) -> None:
    async def differences(database: Database) -> list[object]:
        async with database.engine.connect() as connection:
            return await connection.run_sync(_differences)

    assert _run(_with_database(postgres_url, differences)) == []


def test_the_audit_log_is_append_only_on_postgresql(postgres_url: str) -> None:
    async def tamper(database: Database) -> list[str]:
        await AuditLog(database).record("ada", "auth.login")
        refused: list[str] = []
        for statement in (
            "UPDATE audit_events SET actor = 'eve'",
            "DELETE FROM audit_events",
            "TRUNCATE audit_events",
        ):
            async with database.engine.connect() as connection:
                with pytest.raises(DBAPIError, match="append-only"):
                    await connection.execute(text(statement))
                refused.append(statement.split()[0])
        return refused

    assert _run(_with_database(postgres_url, tamper)) == ["UPDATE", "DELETE", "TRUNCATE"]


def test_concurrent_writers_keep_one_chain(postgres_url: str) -> None:
    async def write(database: Database) -> tuple[bool, int]:
        others = [Database(postgres_url) for _ in range(3)]
        logs = [AuditLog(database), *(AuditLog(other) for other in others)]
        try:
            await asyncio.gather(
                *(
                    log.record(f"user{index}", "run.submitted", details={"n": n})
                    for n in range(10)
                    for index, log in enumerate(logs)
                )
            )
            result = await logs[0].verify()
        finally:
            for other in others:
                await other.dispose()
        return result.valid, result.entries

    assert _run(_with_database(postgres_url, write)) == (True, 40)


def test_the_migrations_downgrade_and_upgrade_again(postgres_url: str) -> None:
    async def roundtrip(database: Database) -> list[str]:
        async with database.engine.begin() as connection:
            await connection.run_sync(_alembic, "downgrade", "base")
        async with database.engine.begin() as connection:
            await connection.run_sync(_alembic, "upgrade", "head")
        async with database.engine.connect() as connection:
            rows = await connection.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
            )
            return sorted(row[0] for row in rows)

    tables = _run(_with_database(postgres_url, roundtrip))

    assert {"runs", "users", "audit_events", "identities", "sso_requests"} <= set(tables)


def _alembic(connection: Connection, action: str, revision: str) -> None:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    config.attributes["connection"] = connection
    getattr(command, action)(config, revision)


def _differences(connection: Connection) -> list[object]:
    context = MigrationContext.configure(connection, opts={"compare_type": False})
    return [
        difference
        for difference in compare_metadata(context, Base.metadata)
        if not (isinstance(difference, tuple) and difference[0] == "remove_table")
    ]
