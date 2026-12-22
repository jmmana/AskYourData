"""Turnos de chat recientes, para que el límite de uso valga en todas las réplicas

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-22
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "turn_hit",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("key", sa.String(length=64), nullable=False),
        sa.Column("at", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_turn_hit"),
    )
    op.create_index("ix_turn_hit_key_at", "turn_hit", ["key", "at"])
    op.create_index("ix_turn_hit_at", "turn_hit", ["at"])


def downgrade() -> None:
    op.drop_index("ix_turn_hit_at", table_name="turn_hit")
    op.drop_index("ix_turn_hit_key_at", table_name="turn_hit")
    op.drop_table("turn_hit")
