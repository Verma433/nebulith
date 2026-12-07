import asyncio
import os

from alembic import context
from sqlalchemy import Connection

from nebulith.server.db.models import Base

DATABASE_URL_ENV = "NEBULITH_DATABASE_URL"


def run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=Base.metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


async def run_standalone(url: str) -> None:
    from nebulith.server.db.database import Database  # noqa: PLC0415

    database = Database(url)
    try:
        async with database.engine.begin() as connection:
            await connection.run_sync(run_migrations)
    finally:
        await database.dispose()


provided = context.config.attributes.get("connection")
if isinstance(provided, Connection):
    run_migrations(provided)
else:
    url = os.environ.get(DATABASE_URL_ENV) or context.config.get_main_option("sqlalchemy.url")
    if not url:
        raise RuntimeError(f"set {DATABASE_URL_ENV} or sqlalchemy.url to run migrations")
    asyncio.run(run_standalone(url))
