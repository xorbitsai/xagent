"""Store opt-in consent decisions and the latest pending personal request.

Older releases ignore the new table and omit the nullable column on writes.
NULL means a legacy grant. No backfill or data rewrite. Enable selection only
after the application rollout and expiry of pre-rollout authorization flows.
"""

import sqlalchemy as sa
from alembic import op

revision = "20261221_connector_scopes"
down_revision = "20261217_tool_call_durations"
branch_labels = None
depends_on = None


def upgrade() -> None:
    offline = op.get_context().as_sql
    if op.get_context().dialect.name == "postgresql":
        op.execute("SET LOCAL lock_timeout = '3s'")
    if offline or not sa.inspect(op.get_bind()).has_table("actor_scope_requests"):
        op.create_table(
            "actor_scope_requests",
            sa.Column("owner_app", sa.String(64), primary_key=True),
            sa.Column("nonce", sa.String(64), nullable=False),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        )
    if offline or not any(
        c["name"] == "scope_decision"
        for c in sa.inspect(op.get_bind()).get_columns("user_oauth")
    ):
        op.add_column(
            "user_oauth",
            sa.Column("scope_decision", sa.JSON(none_as_null=True), nullable=True),
        )


def downgrade() -> None:
    op.drop_column("user_oauth", "scope_decision")
    op.drop_table("actor_scope_requests")
