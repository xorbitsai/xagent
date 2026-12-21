"""Add the owning task to tool_call_durations.

Revision ID: 20261221_tool_duration_task_id
Revises: 20261217_tool_call_durations
Create Date: 2026-12-21

``task_id`` records which task a duration row belongs to, so the row is deleted
together with that task's execution records. It is nullable, and it is not a
foreign key: a foreign key would make this upgrade lock the table and then
``tasks``, the opposite of the order a writer uses, which can deadlock.

Existing rows get no value and nothing is deleted here. The prune loop deletes
rows without a task on its next run, so the statistics start again from zero.

MIGRATION_OVERLAP_REVIEW: the change is additive. A release that does not know
the column keeps working on this schema: it inserts rows without it, which
read as NULL, and it never selects it. Those rows are deleted by the next prune
of a release that knows the column. There is no backfill, so nothing races the
older release's writes. PostgreSQL DDL runs under a five-second lock_timeout
with two bounded retries, so a long transaction on ``tool_call_durations`` makes
the revision fail instead of queueing every writer of the table behind it. The
index is built non-concurrently: the table holds at most 30 days of rows and
has no foreign keys. SQLite uses the normal add/drop path.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

from xagent.migrations.ddl_lock_retry import (
    offline_ddl_with_lock_timeout,
    run_ddl_with_lock_retry,
)

revision: str = "20261221_tool_duration_task_id"
down_revision: Union[str, None] = "20261217_tool_call_durations"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "tool_call_durations"
COLUMN = "task_id"
INDEX = "ix_tool_call_durations_task_id"

_PG_ADD_COLUMN = f"ALTER TABLE {TABLE} ADD COLUMN {COLUMN} INTEGER"
_PG_CREATE_INDEX = f"CREATE INDEX {INDEX} ON {TABLE} ({COLUMN})"
_PG_DROP_INDEX = f"DROP INDEX {INDEX}"
_PG_DROP_COLUMN = f"ALTER TABLE {TABLE} DROP COLUMN {COLUMN}"

_LOCK_TIMEOUT = "5s"
_LOCK_RETRY_DELAYS = (2.0, 4.0)


def _pg(statement: str) -> None:
    """Run one PostgreSQL DDL statement under the lock timeout, online or offline."""
    if op.get_context().as_sql:
        offline_ddl_with_lock_timeout(statement, lock_timeout=_LOCK_TIMEOUT)
    else:
        run_ddl_with_lock_retry(
            statement,
            table=TABLE,
            lock_timeout=_LOCK_TIMEOUT,
            retry_delays=_LOCK_RETRY_DELAYS,
        )


def _existing_names() -> set[str] | None:
    """Column and index names already on the table, or None when it is absent.

    A missing table is created later by ``create_all`` with the column and the
    index already in place, so both directions skip it. The column and the
    index are looked up separately: a run that stopped between the two
    statements leaves only the column.
    """
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(TABLE):
        return None
    return {column["name"] for column in inspector.get_columns(TABLE)} | {
        name for index in inspector.get_indexes(TABLE) if (name := index["name"])
    }


def upgrade() -> None:
    context = op.get_context()
    # Offline SQL cannot inspect: emit every statement against a bare table.
    existing = set() if context.as_sql else _existing_names()
    if existing is None:
        return
    postgresql = context.dialect.name == "postgresql"
    if COLUMN not in existing:
        if postgresql:
            _pg(_PG_ADD_COLUMN)
        else:
            op.add_column(TABLE, sa.Column(COLUMN, sa.Integer(), nullable=True))
    if INDEX not in existing:
        if postgresql:
            _pg(_PG_CREATE_INDEX)
        else:
            op.create_index(INDEX, TABLE, [COLUMN])


def downgrade() -> None:
    context = op.get_context()
    # Offline SQL cannot inspect: drop everything this revision added.
    existing = {INDEX, COLUMN} if context.as_sql else _existing_names()
    if existing is None:
        return
    postgresql = context.dialect.name == "postgresql"
    if INDEX in existing:
        if postgresql:
            _pg(_PG_DROP_INDEX)
        else:
            op.drop_index(INDEX, table_name=TABLE)
    if COLUMN in existing:
        if postgresql:
            _pg(_PG_DROP_COLUMN)
        else:
            # The column has no foreign key and its index is already gone, so
            # SQLite can drop it directly without rebuilding the table.
            op.drop_column(TABLE, COLUMN)
