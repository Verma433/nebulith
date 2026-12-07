"""Instances that cloud targets started, for re-attaching and monthly instance hours."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from nebulith.server.db.types import UtcDateTime

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "cloud_instances",
        sa.Column("target", sa.String(64), primary_key=True),
        sa.Column("instance_id", sa.String(128), primary_key=True),
        sa.Column("provider", sa.String(64), nullable=False),
        sa.Column("host", sa.String(255), nullable=True),
        sa.Column("port", sa.Integer(), nullable=False),
        sa.Column("user", sa.String(64), nullable=True),
        sa.Column("host_key", sa.Text(), nullable=True),
        sa.Column("hourly_price", sa.Float(), nullable=True),
        sa.Column("launched_at", UtcDateTime(), nullable=False),
        sa.Column("terminated_at", UtcDateTime(), nullable=True),
    )
    op.create_index(
        "ix_cloud_instances_terminated_at", "cloud_instances", ["terminated_at"], unique=False
    )


def downgrade() -> None:
    op.drop_index("ix_cloud_instances_terminated_at", table_name="cloud_instances")
    op.drop_table("cloud_instances")
