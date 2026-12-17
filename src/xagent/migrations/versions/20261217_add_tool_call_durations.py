"""add tool_call_durations for per-tool execution time statistics

Past tool calls get no rows: their stored events do not say how long the tool
itself ran.

An older release that is already running keeps working on the schema this
revision leaves: the only change is a new table, which it neither reads nor
writes. The table has no foreign keys, so creating it locks no existing table
and the revision sets no lock_timeout.

Revision ID: 20261217_tool_call_durations
Revises: 20261216_agent_reasoning_effort
Create Date: 2026-12-17

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261217_tool_call_durations"
down_revision: Union[str, None] = "20261216_agent_reasoning_effort"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "tool_call_durations"
INDEX = "ix_tool_call_durations_finished_at_tool_name"


def upgrade() -> None:
    # The index is checked on its own: SQLite can commit the table before the
    # index is created, so a run that stopped in between left only the table.
    # Offline (--sql) has no database to inspect, so it emits both statements.
    offline = op.get_context().as_sql
    if offline or not sa.inspect(op.get_bind()).has_table(TABLE):
        op.create_table(
            TABLE,
            sa.Column(
                "id",
                sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
                primary_key=True,
            ),
            sa.Column("tool_name", sa.String(255), nullable=False),
            sa.Column("duration_ms", sa.Integer(), nullable=False),
            sa.Column("success", sa.Boolean(), nullable=False),
            sa.Column("finished_at", sa.DateTime(timezone=True), nullable=False),
        )
    if offline or INDEX not in {
        index["name"] for index in sa.inspect(op.get_bind()).get_indexes(TABLE)
    }:
        op.create_index(INDEX, TABLE, ["finished_at", "tool_name"])


def downgrade() -> None:
    # Dropping the table drops its index too.
    if op.get_context().as_sql or sa.inspect(op.get_bind()).has_table(TABLE):
        op.drop_table(TABLE)
