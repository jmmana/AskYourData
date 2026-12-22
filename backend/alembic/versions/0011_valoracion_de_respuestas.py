"""Valoración (👍/👎) y comentario de cada respuesta

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-22
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("query_run", sa.Column("rating", sa.String(length=10), nullable=True))
    op.add_column("query_run", sa.Column("rating_comment", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("query_run", "rating_comment")
    op.drop_column("query_run", "rating")
