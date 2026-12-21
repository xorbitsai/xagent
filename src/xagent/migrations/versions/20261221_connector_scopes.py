"""Store opt-in consent decisions and the latest pending personal request.

Older releases ignore the new table and omit the nullable column on writes.
NULL means a legacy grant. No backfill or data rewrite. Enable selection only
after the application rollout and expiry of pre-rollout authorization flows.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import sqlalchemy as sa
from alembic import op
from sqlalchemy.engine import Inspector

revision = "20261221_connector_scopes"
down_revision = "20261217_tool_call_durations"
branch_labels = None
depends_on = None


@contextmanager
def _revision_ddl() -> Iterator[Inspector | None]:
    context = op.get_context()
    postgres = context.dialect.name == "postgresql"
    if postgres:
        # Offline scripts can share one transaction across revisions. Save
        # the effective timeout at execution time, including any SET LOCAL.
        op.execute(
            "SELECT set_config('xagent.connector_scopes_prev_timeout', "
            "current_setting('lock_timeout'), true)"
        )
        op.execute("SET LOCAL lock_timeout = '3s'")
    yield None if context.as_sql else sa.inspect(op.get_bind())
    # A failed DDL statement aborts the transaction and rollback restores
    # its local settings. Do not issue another query over the original error.
    if postgres:
        op.execute(
            "SELECT set_config('lock_timeout', "
            "current_setting('xagent.connector_scopes_prev_timeout'), true)"
        )


def _scope_columns(inspector: Inspector) -> set[str] | None:
    # Older partial schemas get missing tables from create_all after upgrade.
    if not inspector.has_table("user_oauth"):
        return None
    return {column["name"] for column in inspector.get_columns("user_oauth")}


def upgrade() -> None:
    with _revision_ddl() as inspector:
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
    with _revision_ddl() as inspector:
        if inspector is None or "scope_decision" in (
            _scope_columns(inspector) or set()
        ):
            op.drop_column("user_oauth", "scope_decision")
        if inspector is None or inspector.has_table("actor_scope_requests"):
            op.drop_table("actor_scope_requests")
