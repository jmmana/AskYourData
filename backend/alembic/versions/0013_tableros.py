"""Tableros de preguntas guardadas y conversaciones que no salen en la lista

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-22
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "conversation",
        sa.Column("hidden", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.create_table(
        "dashboard",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["user_id"], ["user.id"], name=op.f("fk_dashboard_user_id_user"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_dashboard")),
    )
    op.create_index(op.f("ix_dashboard_user_id"), "dashboard", ["user_id"])
    op.create_table(
        "dashboard_item",
        sa.Column("dashboard_id", sa.Uuid(), nullable=False),
        sa.Column("saved_question_id", sa.Uuid(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["dashboard_id"],
            ["dashboard.id"],
            name=op.f("fk_dashboard_item_dashboard_id_dashboard"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["saved_question_id"],
            ["saved_question.id"],
            name=op.f("fk_dashboard_item_saved_question_id_saved_question"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "dashboard_id", "saved_question_id", name=op.f("pk_dashboard_item")
        ),
    )
    op.create_index(
        op.f("ix_dashboard_item_saved_question_id"), "dashboard_item", ["saved_question_id"]
    )


def downgrade() -> None:
    op.drop_table("dashboard_item")
    op.drop_table("dashboard")
    op.drop_column("conversation", "hidden")
