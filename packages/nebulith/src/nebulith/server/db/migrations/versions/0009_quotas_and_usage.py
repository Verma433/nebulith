"""Quotas, GPU-hour usage, run storage and queue holds; model sizes above 2 GiB."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from nebulith.server.db.types import UtcDateTime

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("runs") as batch:
        batch.add_column(sa.Column("gpus", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("gpu_seconds", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("active_since", UtcDateTime(), nullable=True))
        batch.add_column(sa.Column("storage_bytes", sa.BigInteger(), nullable=True))
        batch.add_column(sa.Column("storage_measured_at", UtcDateTime(), nullable=True))
        batch.add_column(sa.Column("hold_reason", sa.String(256), nullable=True))
    with op.batch_alter_table("models") as batch:
        batch.alter_column("bytes", type_=sa.BigInteger(), existing_type=sa.Integer())
    op.create_table(
        "quotas",
        sa.Column("kind", sa.String(8), primary_key=True),
        sa.Column("name", sa.String(64), primary_key=True),
        sa.Column("max_concurrent_runs", sa.Integer(), nullable=True),
        sa.Column("gpu_hours_per_month", sa.Float(), nullable=True),
        sa.Column("storage_bytes", sa.BigInteger(), nullable=True),
        sa.Column("per_member", sa.Boolean(), nullable=False),
        sa.Column("updated_at", UtcDateTime(), nullable=False),
    )
    op.create_table(
        "gpu_usage",
        sa.Column("owner", sa.String(64), primary_key=True),
        sa.Column("period", sa.String(7), primary_key=True),
        sa.Column("run_id", sa.String(128), primary_key=True),
        sa.Column("gpu_seconds", sa.Float(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("gpu_usage")
    op.drop_table("quotas")
    with op.batch_alter_table("models") as batch:
        batch.alter_column("bytes", type_=sa.Integer(), existing_type=sa.BigInteger())
    with op.batch_alter_table("runs") as batch:
        for column in (
            "hold_reason",
            "storage_measured_at",
            "storage_bytes",
            "active_since",
            "gpu_seconds",
            "gpus",
        ):
            batch.drop_column(column)
