"""Add a per-account label and default flag to actor OAuth grants.

Revision ID: 20261201_user_oauth_account_prefs
Revises: 20261119_agent_versions

An actor (for example a Toby member) may soon hold several grants for one app,
such as two Gmail accounts. Two member-owned preferences need to live on each
grant row:

* ``label`` -- an optional, member-chosen name ("Support", "Personal") the
  agent can match when a request names an account. NULL means no label.
* ``is_default`` -- the account used when a request does not name one. It is
  ``NOT NULL DEFAULT false`` so there is no third state to interpret.

``uq_user_oauth_actor_default`` is a partial unique index on
``(user_id, resource_owner_key, provider) WHERE resource_owner_key IS NOT NULL
AND is_default``: at most one default account per actor and app. Ordinary
(non-actor) rows never set the flag and are outside the index.

MIGRATION_OVERLAP_REVIEW: both columns are additive. The older release neither
reads nor writes them; its inserts get ``is_default = false`` from the server
default and ``label = NULL``, which the newer release reads as "no explicit
default" and falls back to the earliest-created grant -- the same account a
single-grant actor already has. The index only constrains rows with
``is_default`` true, which only the newer release writes, so it cannot reject
an older release's insert. There is no backfill, so nothing races the older
release's writes. PostgreSQL DDL runs under a five-second lock_timeout with
bounded retries; ``ADD COLUMN ... DEFAULT false`` is a catalog-only change on
PostgreSQL 11+, and the index is built non-concurrently because ``user_oauth``
is small (one row per connected account). SQLite uses the normal add/drop
column path.
"""

import sqlalchemy as sa
from alembic import op

from xagent.migrations.ddl_lock_retry import (
    offline_ddl_with_lock_timeout,
    run_ddl_with_lock_retry,
)

revision = "20261201_user_oauth_account_prefs"
down_revision = "20261119_agent_versions"
branch_labels = None
depends_on = None

TABLE = "user_oauth"
LABEL_COLUMN = "label"
DEFAULT_COLUMN = "is_default"
LABEL_MAX_LENGTH = 100
DEFAULT_INDEX = "uq_user_oauth_actor_default"
DEFAULT_INDEX_COLUMNS = ("user_id", "resource_owner_key", "provider")
DEFAULT_INDEX_WHERE = "resource_owner_key IS NOT NULL AND is_default"

# PostgreSQL statements, shared by the online and offline (--sql) paths.
_PG_ADD_LABEL = (
    f"ALTER TABLE {TABLE} ADD COLUMN {LABEL_COLUMN} VARCHAR({LABEL_MAX_LENGTH})"
)
_PG_ADD_DEFAULT = (
    f"ALTER TABLE {TABLE} ADD COLUMN {DEFAULT_COLUMN} BOOLEAN NOT NULL DEFAULT false"
)
_PG_CREATE_INDEX = (
    f"CREATE UNIQUE INDEX {DEFAULT_INDEX} ON {TABLE} "
    f"({', '.join(DEFAULT_INDEX_COLUMNS)}) WHERE {DEFAULT_INDEX_WHERE}"
)
_PG_DROP_INDEX = f"DROP INDEX {DEFAULT_INDEX}"
_PG_DROP_LABEL = f"ALTER TABLE {TABLE} DROP COLUMN {LABEL_COLUMN}"
_PG_DROP_DEFAULT = f"ALTER TABLE {TABLE} DROP COLUMN {DEFAULT_COLUMN}"

_LOCK_TIMEOUT = "5s"
_LOCK_RETRY_DELAYS = (2.0, 4.0)


def _label_column() -> sa.Column:
    return sa.Column(LABEL_COLUMN, sa.String(LABEL_MAX_LENGTH), nullable=True)


def _default_column() -> sa.Column:
    return sa.Column(
        DEFAULT_COLUMN, sa.Boolean(), nullable=False, server_default=sa.false()
    )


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

    Legacy partial schemas may omit the relation; metadata creates it later
    with both columns and the index already in place, so both directions skip
    it.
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
    if LABEL_COLUMN not in existing:
        if postgresql:
            _pg(_PG_ADD_LABEL)
        else:
            op.add_column(TABLE, _label_column())
    if DEFAULT_COLUMN not in existing:
        if postgresql:
            _pg(_PG_ADD_DEFAULT)
        else:
            op.add_column(TABLE, _default_column())
    if DEFAULT_INDEX not in existing:
        if postgresql:
            _pg(_PG_CREATE_INDEX)
        else:
            op.create_index(
                DEFAULT_INDEX,
                TABLE,
                list(DEFAULT_INDEX_COLUMNS),
                unique=True,
                sqlite_where=sa.text(DEFAULT_INDEX_WHERE),
            )


def downgrade() -> None:
    context = op.get_context()
    everything = {DEFAULT_INDEX, DEFAULT_COLUMN, LABEL_COLUMN}
    # Offline SQL cannot inspect: drop everything this revision added.
    existing = everything if context.as_sql else _existing_names()
    if existing is None:
        return
    dialect = context.dialect.name
    if DEFAULT_INDEX in existing:
        if dialect == "postgresql":
            _pg(_PG_DROP_INDEX)
        else:
            op.drop_index(DEFAULT_INDEX, table_name=TABLE)
    for column, pg_statement in (
        (DEFAULT_COLUMN, _PG_DROP_DEFAULT),
        (LABEL_COLUMN, _PG_DROP_LABEL),
    ):
        if column not in existing:
            continue
        if dialect == "postgresql":
            _pg(pg_statement)
        elif dialect == "sqlite" and not context.as_sql:
            # Batch mode rebuilds the table, which needs a live connection.
            with op.batch_alter_table(TABLE) as batch:
                batch.drop_column(column)
        else:
            op.drop_column(TABLE, column)
