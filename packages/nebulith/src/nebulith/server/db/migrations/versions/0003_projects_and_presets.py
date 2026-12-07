"""Projects, presets and the project of each run."""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import cast

import sqlalchemy as sa
from alembic import op
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from nebulith.server.db.types import UtcDateTime

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    projects = op.create_table(
        "projects",
        sa.Column("name", sa.String(128), primary_key=True),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("created_at", UtcDateTime(), nullable=False),
    )
    op.create_table(
        "presets",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("project", sa.String(128), nullable=True),
        sa.Column("spec", sa.Text(), nullable=False),
        sa.Column("created_at", UtcDateTime(), nullable=False),
        sa.Column("updated_at", UtcDateTime(), nullable=False),
    )
    op.create_index("ix_presets_project", "presets", ["project"])
    with op.batch_alter_table("runs") as batch:
        batch.add_column(sa.Column("project", sa.String(128), nullable=True))
        batch.create_index("ix_runs_project", ["project"])
    _assign_existing_runs(projects)


def downgrade() -> None:
    with op.batch_alter_table("runs") as batch:
        batch.drop_index("ix_runs_project")
        batch.drop_column("project")
    op.drop_index("ix_presets_project", table_name="presets")
    op.drop_table("presets")
    op.drop_table("projects")


def _assign_existing_runs(projects: sa.Table) -> None:
    connection = op.get_bind()
    runs = sa.table("runs", sa.column("id"), sa.column("spec"), sa.column("project"))
    names: set[str] = set()
    for run_id, spec in connection.execute(sa.select(runs.c.id, runs.c.spec)).all():
        name = _project_of(spec)
        if name:
            names.add(name)
            connection.execute(runs.update().where(runs.c.id == run_id).values(project=name))
    now = datetime.now(UTC)
    for name in sorted(names):
        connection.execute(projects.insert().values(name=name, description="", created_at=now))


def _project_of(spec: str) -> str | None:
    try:
        document: object = YAML(typ="safe", pure=True).load(spec)  # pyright: ignore[reportUnknownMemberType]
    except YAMLError:
        return None
    metadata = (
        cast(dict[str, object], document).get("metadata") if isinstance(document, dict) else None
    )
    project = (
        cast(dict[str, object], metadata).get("project") if isinstance(metadata, dict) else None
    )
    return project if isinstance(project, str) and project else None
