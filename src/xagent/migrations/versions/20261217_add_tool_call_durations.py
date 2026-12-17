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
    # A table created from the models already has the index.
    if sa.inspect(op.get_bind()).has_table(TABLE):
        return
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
    op.create_index(INDEX, TABLE, ["finished_at", "tool_name"])


def downgrade() -> None:
    if not sa.inspect(op.get_bind()).has_table(TABLE):
        return
    op.drop_index(INDEX, table_name=TABLE)
    op.drop_table(TABLE)
