"""add reasoning_effort to agents

The column holds how much the agent's model reasons: ``off``, ``low``,
``medium``, ``high``, or NULL for no agent-level preference. Existing rows stay
NULL and behave as before.

Revision ID: 20261216_agent_reasoning_effort
Revises: 20261215_agent_tool_choice
Create Date: 2026-12-16 00:00:00.000000

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261216_agent_reasoning_effort"
down_revision: Union[str, None] = "20261215_agent_tool_choice"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "agents"
COLUMN = "reasoning_effort"


def _column_names(bind: sa.engine.Connection) -> set[str]:
    inspector = sa.inspect(bind)
    if TABLE not in inspector.get_table_names():
        return set()
    return {column["name"] for column in inspector.get_columns(TABLE)}


def upgrade() -> None:
    columns = _column_names(op.get_bind())
    if not columns or COLUMN in columns:
        return
    with op.batch_alter_table(TABLE) as batch_op:
        batch_op.add_column(sa.Column(COLUMN, sa.String(length=16), nullable=True))


def downgrade() -> None:
    columns = _column_names(op.get_bind())
    if not columns or COLUMN not in columns:
        return
    with op.batch_alter_table(TABLE) as batch_op:
        batch_op.drop_column(COLUMN)
