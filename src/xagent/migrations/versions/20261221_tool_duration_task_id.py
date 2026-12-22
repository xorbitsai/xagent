"""Add the owning task to tool_call_durations.

Revision ID: 20261221_tool_duration_task_id
Revises: 20261221_connector_scopes
Create Date: 2026-12-21

``task_id`` records which task a duration row belongs to, so the row is deleted
together with that task's execution records. It is nullable, and it is not a
foreign key: a foreign key would make this upgrade lock the table and then
``tasks``, the opposite of the order a writer uses, which can deadlock.

Existing rows get no value and nothing is deleted here. The next successful run
of the prune loop deletes rows without a task, so from then on the statistics
hold only calls whose task is known.

MIGRATION_OVERLAP_REVIEW: the change is additive. A process of a release that
does not know the column, if it is already running, keeps working on this
schema: it inserts rows without it, which read as NULL, and it never selects it.
The next successful prune of a release that knows the column deletes those rows.
There is no backfill, so nothing races the older release's writes. The older
release's deletes do not know the column either. When it deletes a task, clears
its content or expires its execution records, the rows a newer release wrote for
that task stay, and count in the statistics, until they are 30 days old.

Do not start or restart a process of such a release while this revision runs or
afterwards. During the index build it waits for the startup lock with a blocking
call, which can deadlock with the build, and either side can be the one that
fails. Once this revision is recorded, that release refuses to start because it
does not know the revision. Start replacements, and retry the migration, with the
release that contains this revision.

PostgreSQL adds the column under a five-second lock_timeout with two bounded
retries, so a long transaction on ``tool_call_durations`` makes the revision fail
instead of queueing every writer of the table behind it. The index is built with
``CONCURRENTLY`` outside a transaction, so writers continue during the build
whatever the size of the table. The build waits for older transactions in the
database, and this revision sets no lock_timeout for it: the wait blocks no
writer, and giving up would leave an invalid index. After a failure, run the
online migration again. It keeps the column and replaces an index that is invalid
or on another column.

Offline SQL (``--sql``) records the revision in a transaction after the index
build. Run the script with a client that stops at the first error, for example
``psql -v ON_ERROR_STOP=1 -f``. Otherwise a failed build is still recorded as
applied, and a later online upgrade skips this revision and leaves the index
invalid. The script does not check what already exists, so after a failure finish
with an online upgrade, which repairs the index.

The downgrade drops the index with a plain ``DROP INDEX`` under the same
lock_timeout, because dropping the column needs the same exclusive lock anyway.
SQLite uses the normal add/drop path.
"""

from contextlib import nullcontext
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

from xagent.migrations.ddl_lock_retry import (
    offline_ddl_with_lock_timeout,
    run_ddl_with_lock_retry,
)

revision: str = "20261221_tool_duration_task_id"
down_revision: Union[str, None] = "20261221_connector_scopes"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "tool_call_durations"
COLUMN = "task_id"
INDEX = "ix_tool_call_durations_task_id"

_PG_ADD_COLUMN = f"ALTER TABLE {TABLE} ADD COLUMN {COLUMN} INTEGER"
_PG_DROP_INDEX = f"DROP INDEX {INDEX}"
_PG_DROP_COLUMN = f"ALTER TABLE {TABLE} DROP COLUMN {COLUMN}"

_PG_INDEX_IS_VALID = sa.text(
    "SELECT indisvalid FROM pg_catalog.pg_index "
    "WHERE indexrelid = pg_catalog.to_regclass(:name)"
)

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


def _index_is_usable() -> bool:
    """Whether the existing index covers the column and finished building.

    An interrupted concurrent build leaves an index that has the right name and
    columns but is marked invalid, and that PostgreSQL never reads.
    """
    bind = op.get_bind()
    (columns,) = [
        index["column_names"]
        for index in sa.inspect(bind).get_indexes(TABLE)
        if index["name"] == INDEX
    ]
    if columns != [COLUMN]:
        return False
    if bind.dialect.name != "postgresql":
        return True
    return bool(bind.execute(_PG_INDEX_IS_VALID, {"name": INDEX}).scalar_one())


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
    if INDEX in existing and _index_is_usable():
        return
    # PostgreSQL refuses a concurrent build inside a transaction.
    with context.autocommit_block() if postgresql else nullcontext():
        if INDEX in existing:
            op.drop_index(INDEX, table_name=TABLE, postgresql_concurrently=True)
        op.create_index(INDEX, TABLE, [COLUMN], postgresql_concurrently=True)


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
