"""add kb_web_recrawl_schedules for scheduled website re-imports

Revision ID: 20261209_kb_web_recrawl
Revises: 20261209_config_operations
Create Date: 2026-12-09

One row per knowledge base holds the parameters of its latest successful
manual website import and the schedule that replays them. The table is new;
no existing table, column or row changes. On PostgreSQL every statement runs
under a five-second lock timeout (``run_ddl_with_lock_retry`` online,
``offline_ddl_with_lock_timeout`` for ``--sql``): the foreign keys take a brief
lock on ``users`` and ``background_jobs``, and the timeout, with up to three
attempts online, keeps the migration from queueing behind a long transaction.

MIGRATION_OVERLAP_REVIEW: additive; the revision only creates the new table
kb_web_recrawl_schedules, and no existing table, column or row changes. The
older release has no model for this table and neither reads nor writes it, so
its inserts, updates and reads are unaffected. The follow-up code that reads
the table treats a knowledge base without a row as having no schedule and no
recorded source, so the empty table needs no backfill and nothing races the
older release's writes. PostgreSQL DDL runs statement by statement under a five-second
lock_timeout with up to three attempts, and the offline SQL sets and resets the
same timeout around each statement; SQLite uses the normal create-table path.
No flow spans the two releases through this table: the older release never
touches it, and a website import does not depend on it to complete.
"""

from typing import Any, Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable, DropIndex, DropTable

from xagent.migrations.ddl_lock_retry import (
    offline_ddl_with_lock_timeout,
    run_ddl_with_lock_retry,
)

revision: str = "20261209_kb_web_recrawl"
down_revision: Union[str, None] = "20261209_config_operations"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "kb_web_recrawl_schedules"
UNIQUE = "uq_kb_web_recrawl_schedules_collection"
DUE_INDEX = "ix_kb_web_recrawl_schedules_due"
ID_INDEX = "ix_kb_web_recrawl_schedules_id"
_LOCK_TIMEOUT = "5s"
# Seconds to wait after the first and the second lock timeout.
_LOCK_RETRY_DELAYS = (2.0, 4.0)


def _columns() -> list[sa.Column]:
    return [
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("collection", sa.String(255), nullable=False),
        sa.Column(
            "storage_user_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("frequency", sa.String(16), nullable=False),
        sa.Column(
            "enabled_by_user_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("start_url", sa.Text(), nullable=True),
        sa.Column("crawl_config", sa.JSON(), nullable=False),
        sa.Column("ingestion_config", sa.JSON(), nullable=False),
        sa.Column(
            "source_job_id",
            sa.String(36),
            sa.ForeignKey("background_jobs.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("next_run_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "last_job_id",
            sa.String(36),
            sa.ForeignKey("background_jobs.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("disabled_reason", sa.String(64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=True,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=True,
        ),
    ]


# The tables a statement can wait on, named by an exhausted lock retry.
_CREATE_TABLE_LOCKS = "users or background_jobs"
_DROP_TABLE_LOCKS = f"{TABLE}, users or background_jobs"


def _render(construct: Any) -> str:
    return str(construct.compile(dialect=postgresql.dialect())).strip()


def _postgresql_create_statements(
    *, create_table: bool = True, indexes: tuple[str, ...] = (ID_INDEX, DUE_INDEX)
) -> list[tuple[str, str]]:
    """The PostgreSQL DDL that creates the table and the named indexes.

    Each statement comes with the tables its lock can wait on.
    """
    metadata = sa.MetaData()
    # Stand-ins for the referenced tables, so the foreign keys can be rendered.
    sa.Table("users", metadata, sa.Column("id", sa.Integer(), primary_key=True))
    sa.Table(
        "background_jobs", metadata, sa.Column("id", sa.String(36), primary_key=True)
    )
    table = sa.Table(
        TABLE, metadata, *_columns(), sa.UniqueConstraint("collection", name=UNIQUE)
    )
    index_columns = {
        ID_INDEX: (table.c.id,),
        DUE_INDEX: (table.c.frequency, table.c.next_run_at),
    }
    statements = (
        [(_render(CreateTable(table)), _CREATE_TABLE_LOCKS)] if create_table else []
    )
    statements += [
        (_render(CreateIndex(sa.Index(n, *index_columns[n]))), TABLE) for n in indexes
    ]
    return statements


def _postgresql_drop_statements(indexes: tuple[str, ...]) -> list[tuple[str, str]]:
    """The PostgreSQL DDL that drops the named indexes, then the table.

    Each statement comes with the tables its lock can wait on.
    """
    table = sa.Table(TABLE, sa.MetaData(), sa.Column("id", sa.Integer()))
    return [(_render(DropIndex(sa.Index(n, table.c.id))), TABLE) for n in indexes] + [
        (_render(DropTable(table)), _DROP_TABLE_LOCKS)
    ]


def _run_postgresql(statements: list[tuple[str, str]]) -> None:
    """Run each statement under the lock timeout, online or as offline SQL."""
    for statement, locks in statements:
        if op.get_context().as_sql:
            offline_ddl_with_lock_timeout(statement, lock_timeout=_LOCK_TIMEOUT)
        else:
            run_ddl_with_lock_retry(
                statement,
                table=locks,
                lock_timeout=_LOCK_TIMEOUT,
                retry_delays=_LOCK_RETRY_DELAYS,
            )


def upgrade() -> None:
    context = op.get_context()
    create_table = True
    indexes: tuple[str, ...] = (ID_INDEX, DUE_INDEX)
    if not context.as_sql:
        inspector = sa.inspect(op.get_bind())
        # ``users`` and ``background_jobs`` are metadata-owned in Alembic-only
        # installations; this table is then created from the models with them.
        if not inspector.has_table("users") or not inspector.has_table(
            "background_jobs"
        ):
            return
        # Each statement commits on its own on PostgreSQL, so a run that
        # created the table but not every index finishes the rest when re-run.
        if inspector.has_table(TABLE):
            create_table = False
            existing = {ix["name"] for ix in inspector.get_indexes(TABLE)}
            indexes = tuple(n for n in indexes if n not in existing)
    if context.dialect.name == "postgresql":
        _run_postgresql(
            _postgresql_create_statements(create_table=create_table, indexes=indexes)
        )
        return
    if create_table:
        op.create_table(
            TABLE, *_columns(), sa.UniqueConstraint("collection", name=UNIQUE)
        )
    if ID_INDEX in indexes:
        op.create_index(ID_INDEX, TABLE, ["id"])
    if DUE_INDEX in indexes:
        op.create_index(DUE_INDEX, TABLE, ["frequency", "next_run_at"])


def downgrade() -> None:
    context = op.get_context()
    indexes: tuple[str, ...] = (DUE_INDEX, ID_INDEX)
    if not context.as_sql:
        inspector = sa.inspect(op.get_bind())
        if not inspector.has_table(TABLE):
            return
        existing = {ix["name"] for ix in inspector.get_indexes(TABLE)}
        indexes = tuple(n for n in indexes if n in existing)
    if context.dialect.name == "postgresql":
        _run_postgresql(_postgresql_drop_statements(indexes))
        return
    for name in indexes:
        op.drop_index(name, table_name=TABLE)
    op.drop_table(TABLE)
