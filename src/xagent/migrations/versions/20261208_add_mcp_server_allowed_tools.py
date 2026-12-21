"""add an owner tool allowlist to MCP servers

``mcp_servers.allowed_tools`` holds the raw MCP tool names the owner of a
custom server allows the model to use, as a JSON list. NULL means no owner
allowlist. The column is only added; existing rows stay NULL and behave as
before.

Revision ID: 20261208_mcp_allowed_tools
Revises: 20261207_add_widget_appearance
Create Date: 2026-12-08 00:00:00.000000

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261208_mcp_allowed_tools"
down_revision: Union[str, None] = "20261207_add_widget_appearance"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _columns(table_name: str) -> set[str]:
    inspector = sa.inspect(op.get_bind())
    if table_name not in inspector.get_table_names():
        return set()
    return {column["name"] for column in inspector.get_columns(table_name)}


def upgrade() -> None:
    columns = _columns("mcp_servers")
    if columns and "allowed_tools" not in columns:
        op.add_column(
            "mcp_servers",
            sa.Column("allowed_tools", sa.JSON(none_as_null=True), nullable=True),
        )


def downgrade() -> None:
    if "allowed_tools" in _columns("mcp_servers"):
        op.drop_column("mcp_servers", "allowed_tools")
