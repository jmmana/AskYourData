"""Diagramas del modelo, notas para la IA y comentarios

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-09
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _ds() -> sa.Column[sa.Uuid]:
    return sa.Column(
        "datasource_id",
        sa.Uuid(),
        sa.ForeignKey("datasource.id", ondelete="CASCADE", name="fk_datasource"),
        nullable=False,
    )


def _user(name: str) -> sa.Column[sa.Uuid]:
    return sa.Column(
        name,
        sa.Uuid(),
        sa.ForeignKey("user.id", ondelete="SET NULL", name=f"fk_{name}"),
        nullable=True,
    )


def upgrade() -> None:
    op.create_table(
        "diagram",
        sa.Column("id", sa.Uuid(), nullable=False),
        _ds(),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("tables", sa.JSON(), nullable=False),
        sa.Column("layout", sa.JSON(), nullable=False),
        _user("created_by"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_diagram"),
    )
    op.create_index("ix_diagram_datasource_id", "diagram", ["datasource_id"])
    op.create_table(
        "model_note",
        sa.Column("id", sa.Uuid(), nullable=False),
        _ds(),
        sa.Column("target_kind", sa.String(length=20), nullable=False),
        sa.Column("target_ref", sa.String(length=600), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        _user("created_by"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_model_note"),
    )
    op.create_index("ix_model_note_datasource_id", "model_note", ["datasource_id"])
    op.create_table(
        "model_comment",
        sa.Column("id", sa.Uuid(), nullable=False),
        _ds(),
        sa.Column("target_kind", sa.String(length=20), nullable=False),
        sa.Column("target_ref", sa.String(length=600), nullable=False),
        sa.Column(
            "parent_id",
            sa.Uuid(),
            sa.ForeignKey("model_comment.id", ondelete="CASCADE", name="fk_parent"),
            nullable=True,
        ),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("resolved", sa.Boolean(), nullable=False),
        _user("resolved_by"),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        _user("created_by"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_model_comment"),
    )
    op.create_index("ix_model_comment_datasource_id", "model_comment", ["datasource_id"])
    op.create_index("ix_model_comment_parent_id", "model_comment", ["parent_id"])


def downgrade() -> None:
    op.drop_table("model_comment")
    op.drop_table("model_note")
    op.drop_table("diagram")
