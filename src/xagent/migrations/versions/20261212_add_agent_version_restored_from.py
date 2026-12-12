"""add agent_versions.restored_from_version_no

A nullable column for the number of the earlier version of the same agent
that a version restores. Existing rows keep NULL: none of them restores an
earlier version.

Revision ID: 20261212_agent_version_restored
Revises: 20261209_kb_web_recrawl
Create Date: 2026-12-12

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261212_agent_version_restored"
down_revision: Union[str, None] = "20261209_kb_web_recrawl"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "agent_versions"
COLUMN = "restored_from_version_no"


def _has_column(inspector: sa.Inspector) -> bool:
    return any(column["name"] == COLUMN for column in inspector.get_columns(TABLE))


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    # The table is created from the models, with the column, in
    # installations where it did not exist yet.
    if not inspector.has_table(TABLE) or _has_column(inspector):
        return
    op.add_column(TABLE, sa.Column(COLUMN, sa.Integer(), nullable=True))


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(TABLE) or not _has_column(inspector):
        return
    # In place: a batch rebuild on SQLite would lose the table's
    # AUTOINCREMENT and its sqlite_sequence row.
    op.drop_column(TABLE, COLUMN)
