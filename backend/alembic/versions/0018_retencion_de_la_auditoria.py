"""Ajustes de la aplicación; el primero, cuánto tiempo se guarda la auditoría

Revision ID: 0018
Revises: 0017
Create Date: 2026-12-23
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0018"
down_revision: str | None = "0017"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "app_setting",
        sa.Column("key", sa.String(length=100), nullable=False),
        sa.Column("value", sa.JSON(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("key"),
    )
    op.create_index("ix_query_run_created_at", "query_run", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_query_run_created_at", table_name="query_run")
    op.drop_table("app_setting")
