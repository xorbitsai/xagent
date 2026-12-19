"""mark MCP servers that an embedding application holds provisionally

``mcp_servers.pending_connect_until`` is set while a server exists only so its
owner can sign in with MCP OAuth before the server is made visible. A row with
a value is never listed, loaded into a task or started by a connector session.
NULL, the value of every existing row, changes nothing.

Revision ID: 20261210_mcp_pending_connect
Revises: 20261209_config_operations
Create Date: 2026-12-10 00:00:00.000000

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261210_mcp_pending_connect"
down_revision: Union[str, None] = "20261209_config_operations"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _columns(table_name: str) -> set[str]:
    inspector = sa.inspect(op.get_bind())
    if table_name not in inspector.get_table_names():
        return set()
    return {column["name"] for column in inspector.get_columns(table_name)}


def upgrade() -> None:
    columns = _columns("mcp_servers")
    if columns and "pending_connect_until" not in columns:
        op.add_column(
            "mcp_servers",
            sa.Column(
                "pending_connect_until", sa.DateTime(timezone=True), nullable=True
            ),
        )


def downgrade() -> None:
    if "pending_connect_until" in _columns("mcp_servers"):
        op.drop_column("mcp_servers", "pending_connect_until")
