"""add user_oauth_default_accounts for an actor's default credential per app

An actor may hold several credentials for one app (for example two Gmail
accounts). This table names the one the runtime uses by default. Existing
credentials get no rows: no row means "no explicit default", and readers keep
choosing the way they did before this revision.

MIGRATION_OVERLAP_REVIEW: the change is one additive table. The older release
never reads or writes it. A credential the older release deletes may leave a
row pointing at it on SQLite without foreign keys; readers ignore a row whose
credential is gone, and PostgreSQL removes it through ON DELETE CASCADE.

Revision ID: 20261201_user_oauth_default_accounts
Revises: 20261119_agent_versions
Create Date: 2026-12-01

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261201_user_oauth_default_accounts"
down_revision: Union[str, None] = "20261119_agent_versions"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "user_oauth_default_accounts"
UNIQUE = "uq_user_oauth_default_account_owner_provider"
ACCOUNT_INDEX = "ix_user_oauth_default_accounts_oauth_account_id"


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    # ``users`` and ``user_oauth`` are metadata-owned in Alembic-only
    # installations; this table is then created from the models with them.
    if (
        not inspector.has_table("users")
        or not inspector.has_table("user_oauth")
        or inspector.has_table(TABLE)
    ):
        return
    op.create_table(
        TABLE,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "user_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("resource_owner_key", sa.String(512), nullable=False),
        sa.Column("provider", sa.String(50), nullable=False),
        sa.Column(
            "oauth_account_id",
            sa.Integer(),
            sa.ForeignKey("user_oauth.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint("user_id", "resource_owner_key", "provider", name=UNIQUE),
    )
    op.create_index(ACCOUNT_INDEX, TABLE, ["oauth_account_id"])


def downgrade() -> None:
    if not sa.inspect(op.get_bind()).has_table(TABLE):
        return
    op.drop_index(ACCOUNT_INDEX, table_name=TABLE)
    op.drop_table(TABLE)
