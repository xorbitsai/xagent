"""add config_operations for agent and skill actions that versions do not answer

Existing agents get no rows: operations are recorded from now on.

Revision ID: 20261209_config_operations
Revises: 20261208_mcp_allowed_tools
Create Date: 2026-12-09

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261209_config_operations"
down_revision: Union[str, None] = "20261208_mcp_allowed_tools"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "config_operations"
# Index name -> columns; the same indexes as the model.
INDEXES = {
    f"ix_{TABLE}_actor_user_id": ("actor_user_id",),
    f"ix_{TABLE}_skill_id": ("skill_id",),
    f"ix_{TABLE}_owner_user_id": ("owner_user_id",),
    f"ix_{TABLE}_agent_id_created_at_id": ("agent_id", "created_at", "id"),
    f"ix_{TABLE}_team_id_created_at_id": ("team_id", "created_at", "id"),
}


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    # ``agents`` and ``users`` are metadata-owned in Alembic-only
    # installations; this table is then created from the models with them.
    if (
        not inspector.has_table("agents")
        or not inspector.has_table("users")
        or inspector.has_table(TABLE)
    ):
        return
    op.create_table(
        TABLE,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("actor_kind", sa.String(16), nullable=False),
        sa.Column(
            "actor_user_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("actor_key_prefix", sa.String(32), nullable=True),
        sa.Column("actor_source", sa.String(64), nullable=True),
        sa.Column("target_type", sa.String(16), nullable=False),
        sa.Column(
            "agent_id",
            sa.Integer(),
            sa.ForeignKey("agents.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("skill_id", sa.Integer(), nullable=True),
        sa.Column("target_name", sa.String(200), nullable=False),
        sa.Column("previous_name", sa.String(200), nullable=True),
        sa.Column(
            "owner_user_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("team_id", sa.Integer(), nullable=True),
        sa.Column("action", sa.String(40), nullable=False),
        sa.Column("version_no", sa.Integer(), nullable=True),
        sa.Column("changed_fields", sa.JSON(), nullable=True),
        sqlite_autoincrement=True,
    )
    for name, columns in INDEXES.items():
        op.create_index(name, TABLE, list(columns))


def downgrade() -> None:
    if not sa.inspect(op.get_bind()).has_table(TABLE):
        return
    for name in INDEXES:
        op.drop_index(name, table_name=TABLE)
    op.drop_table(TABLE)
