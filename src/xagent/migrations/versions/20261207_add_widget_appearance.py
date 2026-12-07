"""add the widget appearance settings to agents and deployments

``agents.widget_appearance`` and ``deployments.widget_appearance`` are nullable
JSON columns. NULL means every appearance default, so existing agent and
workforce widgets look as before until their owner changes something.

Each table and column is checked before it is touched, so the upgrade does
nothing for a missing table and skips a column that already exists.

Revision ID: 20261207_add_widget_appearance
Revises: 20261203_enable_chargebee
Create Date: 2026-12-07

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261207_add_widget_appearance"
down_revision: str | None = "20261203_enable_chargebee"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLES = ("agents", "deployments")
COLUMN = "widget_appearance"


def _columns(table: str) -> set[str] | None:
    """The column names of ``table`` now, or None without it; never cached."""
    inspector = sa.inspect(op.get_bind())
    if table not in inspector.get_table_names():
        return None
    return {column["name"] for column in inspector.get_columns(table)}


def upgrade() -> None:
    for table in TABLES:
        columns = _columns(table)
        if columns is None or COLUMN in columns:
            continue
        op.add_column(table, sa.Column(COLUMN, sa.JSON(), nullable=True))


def downgrade() -> None:
    for table in TABLES:
        if COLUMN in (_columns(table) or set()):
            op.drop_column(table, COLUMN)
