"""Run lineage: the run a restart or resume came from."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("runs") as batch:
        batch.add_column(sa.Column("parent_id", sa.String(128), nullable=True))
        batch.add_column(sa.Column("parent_relation", sa.String(16), nullable=True))
        batch.add_column(sa.Column("parent_checkpoint", sa.Text(), nullable=True))
        batch.create_index("ix_runs_parent_id", ["parent_id"])


def downgrade() -> None:
    with op.batch_alter_table("runs") as batch:
        batch.drop_index("ix_runs_parent_id")
        batch.drop_column("parent_checkpoint")
        batch.drop_column("parent_relation")
        batch.drop_column("parent_id")
