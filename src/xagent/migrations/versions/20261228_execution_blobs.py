"""Add task-scoped execution blobs and widen PostgreSQL event IDs.

Overlap: old processes ignore the new table and read bigint IDs as Python
integers. PostgreSQL takes an exclusive lock for the width change, so schedule
before enabling event storage on high-volume deployments. SQLite INTEGER
PRIMARY KEY already allocates signed 64-bit rowids.
"""

from collections.abc import Callable
from time import sleep

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

from xagent.migrations.ddl_lock_retry import LOCK_NOT_AVAILABLE

revision = "20261228_execution_blobs"
down_revision = "20261222_slack_user_scopes"

_LOCK_TIMEOUT = "5s"


def _apply(change: Callable[[], None]) -> None:
    context = op.get_context()
    if context.dialect.name != "postgresql":
        change()
        return
    if context.as_sql:
        # Alembic emits a transaction around PostgreSQL offline DDL.
        op.execute("SET LOCAL lock_timeout = '5s'")
        change()
        op.execute("SET LOCAL lock_timeout TO DEFAULT")
        return

    # The shared single-statement helper commits independently. Instead keep
    # both the FK on tasks and the ID changes in Alembic's revision transaction.
    # A failed attempt releases its locks before the retry delay.
    bind = op.get_bind()
    for delay in (2, 4, None):
        try:
            with bind.begin_nested():
                bind.execute(
                    sa.text("SELECT set_config('lock_timeout', :timeout, true)"),
                    {"timeout": _LOCK_TIMEOUT},
                )
                change()
            return
        except sa.exc.DBAPIError as exc:
            code = getattr(exc.orig, "pgcode", None) or getattr(
                exc.orig, "sqlstate", None
            )
            if code != LOCK_NOT_AVAILABLE:
                raise
            if delay is None:
                raise RuntimeError(
                    "Could not lock execution event or task tables; retry the migration"
                ) from exc
            sleep(delay)


def _resize_event_ids(sql_type: str) -> None:
    # Check both types independently, including partially upgraded schemas.
    op.execute(f"""DO $$
    BEGIN
        IF EXISTS (SELECT FROM pg_attribute
                   WHERE attrelid = 'task_execution_events'::regclass
                   AND attname = 'id' AND atttypid <> '{sql_type}'::regtype) THEN
            ALTER TABLE task_execution_events ALTER COLUMN id TYPE {sql_type};
        END IF;
        IF EXISTS (SELECT FROM pg_sequence
                   WHERE seqrelid = 'task_execution_events_id_seq'::regclass
                   AND seqtypid <> '{sql_type}'::regtype) THEN
            ALTER SEQUENCE task_execution_events_id_seq AS {sql_type};
        END IF;
    END $$""")


def upgrade() -> None:
    _apply(_upgrade)


def _upgrade() -> None:
    # Metadata may have created the whole schema already, or Alembic may
    # run before the metadata-owned task tables exist. Offline SQL targets
    # an existing installation and cannot inspect its schema.
    context = op.get_context()
    schema = None if context.as_sql else sa.inspect(op.get_bind())
    if context.dialect.name == "postgresql" and (
        schema is None or schema.has_table("task_execution_events")
    ):
        _resize_event_ids("bigint")
    if schema is not None and (
        not schema.has_table("tasks") or schema.has_table("task_execution_blobs")
    ):
        return
    op.create_table(
        "task_execution_blobs",
        sa.Column(
            "task_id",
            sa.Integer(),
            sa.ForeignKey("tasks.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("kind", sa.String(64), primary_key=True),
        sa.Column("content_hash", sa.String(80), primary_key=True),
        sa.Column(
            "payload", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=False
        ),
        sa.Column("payload_bytes", sa.BigInteger(), nullable=False),
    )


def downgrade() -> None:
    # Offline SQL cannot check for live references before dropping the table.
    if op.get_context().as_sql:
        raise RuntimeError("Execution blob downgrade requires an online connection")
    _apply(_downgrade)


def _downgrade() -> None:
    bind = op.get_bind()
    schema = sa.inspect(bind)
    has_blobs = schema.has_table("task_execution_blobs")
    if has_blobs and bind.dialect.name == "postgresql":
        # Do not let a writer race the emptiness check and DROP.
        op.execute("LOCK TABLE task_execution_blobs IN ACCESS EXCLUSIVE MODE")
    if has_blobs and bind.scalar(sa.text("SELECT 1 FROM task_execution_blobs LIMIT 1")):
        raise RuntimeError("Cannot downgrade with live execution blobs")
    if bind.dialect.name == "postgresql" and schema.has_table("task_execution_events"):
        _resize_event_ids("integer")
    if has_blobs:
        op.drop_table("task_execution_blobs")
