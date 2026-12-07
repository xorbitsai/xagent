"""store the external account identity resolved for an MCP OAuth grant

Revision ID: 20261207_mcp_oauth_account_identity
Revises: 20261203_enable_chargebee
Create Date: 2026-12-07

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261207_mcp_oauth_account_identity"
down_revision: Union[str, None] = "20261203_enable_chargebee"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "mcp_oauth_grants"
COLUMN = "account_identity"


def upgrade() -> None:
    if op.get_context().as_sql:
        op.add_column(TABLE, sa.Column(COLUMN, sa.JSON(), nullable=True))
        return
    inspector = sa.inspect(op.get_bind())
    if TABLE not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns(TABLE)}
    if COLUMN not in columns:
        op.add_column(TABLE, sa.Column(COLUMN, sa.JSON(), nullable=True))


def downgrade() -> None:
    if op.get_context().as_sql:
        op.drop_column(TABLE, COLUMN)
        return
    inspector = sa.inspect(op.get_bind())
    if TABLE not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns(TABLE)}
    if COLUMN in columns:
        op.drop_column(TABLE, COLUMN)
