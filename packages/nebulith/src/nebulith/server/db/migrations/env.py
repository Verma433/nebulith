import os

from alembic import context
from sqlalchemy import Connection, create_engine

from nebulith.server.db.models import Base

DATABASE_URL_ENV = "NEBULITH_DATABASE_URL"


def run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=Base.metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


def run_standalone() -> None:
    url = os.environ.get(DATABASE_URL_ENV) or context.config.get_main_option("sqlalchemy.url")
    if not url:
        raise RuntimeError(f"set {DATABASE_URL_ENV} or sqlalchemy.url to run migrations")
    engine = create_engine(url.replace("+aiosqlite", ""))
    with engine.begin() as connection:
        run_migrations(connection)


provided = context.config.attributes.get("connection")
if isinstance(provided, Connection):
    run_migrations(provided)
else:
    run_standalone()
