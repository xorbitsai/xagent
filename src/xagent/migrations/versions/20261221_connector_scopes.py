"""Store opt-in consent decisions and the latest pending personal request.

Older releases ignore the new table and omit the nullable column on writes.
NULL means a legacy grant. No backfill or data rewrite. Enable selection only
after the application rollout and expiry of pre-rollout authorization flows.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.engine import Inspector

revision = "20261221_connector_scopes"
down_revision = "20261217_tool_call_durations"
branch_labels = None
depends_on = None


def _prepare() -> Inspector | None:
    if op.get_context().dialect.name == "postgresql":
        op.execute("SET LOCAL lock_timeout = '3s'")
    return None if op.get_context().as_sql else sa.inspect(op.get_bind())


def _scope_columns(inspector: Inspector) -> set[str] | None:
    # Older partial schemas get missing tables from create_all after upgrade.
    if not inspector.has_table("user_oauth"):
        return None
    return {column["name"] for column in inspector.get_columns("user_oauth")}


def upgrade() -> None:
    inspector = _prepare()
    if inspector is None or not inspector.has_table("actor_scope_requests"):
        op.create_table(
            "actor_scope_requests",
            sa.Column("owner_app", sa.String(64), primary_key=True),
            sa.Column("nonce", sa.String(64), nullable=False),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        )
    columns = set() if inspector is None else _scope_columns(inspector)
    if columns is not None and "scope_decision" not in columns:
        op.add_column(
            "user_oauth",
            sa.Column("scope_decision", sa.JSON(none_as_null=True), nullable=True),
        )


def downgrade() -> None:
    inspector = _prepare()
    if inspector is None or "scope_decision" in (_scope_columns(inspector) or set()):
        op.drop_column("user_oauth", "scope_decision")
    if inspector is None or inspector.has_table("actor_scope_requests"):
        op.drop_table("actor_scope_requests")
