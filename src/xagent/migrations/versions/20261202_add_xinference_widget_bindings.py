"""Add persisted Xinference Widget bindings.

Revision ID: 20261202_xinference_widget_bind
Revises: 20261201_user_oauth_account_prefs
Create Date: 2026-12-02
"""

from typing import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261202_xinference_widget_bind"
down_revision: str | None = "20261201_user_oauth_account_prefs"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLE = "xinference_widget_bindings"


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    # Fresh installations can create agents and their bindings via ORM metadata.
    if (
        inspector.has_table(TABLE)
        or not inspector.has_table("agents")
        or not inspector.has_table("mcp_servers")
    ):
        return
    op.create_table(
        TABLE,
        sa.Column(
            "agent_id",
            sa.Integer(),
            sa.ForeignKey("agents.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column(
            "connector_id",
            sa.Integer(),
            sa.ForeignKey("mcp_servers.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("mcp_url", sa.String(500), nullable=False),
        sa.Column("encrypted_secret", sa.Text(), nullable=False),
    )


def downgrade() -> None:
    if sa.inspect(op.get_bind()).has_table(TABLE):
        op.drop_table(TABLE)
