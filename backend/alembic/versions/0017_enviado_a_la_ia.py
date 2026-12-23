"""Lo enviado a la IA en cada turno, sin datos de la base (auditoría)

Revision ID: 0017
Revises: 0016
Create Date: 2026-12-23
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0017"
down_revision: str | None = "0016"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("query_run", sa.Column("prompts", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("query_run", "prompts")
