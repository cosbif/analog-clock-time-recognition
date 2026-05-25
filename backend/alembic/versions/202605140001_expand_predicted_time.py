from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "202605140001"
down_revision: str | None = "202605120001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column(
        "recognitions",
        "predicted_time",
        existing_type=sa.String(length=5),
        type_=sa.String(length=8),
        existing_nullable=False,
    )


def downgrade() -> None:
    op.alter_column(
        "recognitions",
        "predicted_time",
        existing_type=sa.String(length=8),
        type_=sa.String(length=5),
        existing_nullable=False,
    )
