"""The actor OAuth account label/default columns migrate both ways.

SQLite always runs; the ``postgresql`` cases run on a real server in a
throwaway schema when ``XAGENT_TEST_POSTGRES_URL`` is set.
"""

import importlib
import io
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from xagent.web.models.user_oauth import UserOAuth

MIGRATION = "xagent.migrations.versions.20261201_user_oauth_account_prefs"
DEFAULT_INDEX = "uq_user_oauth_actor_default"
ACCOUNT_INDEX = "uq_user_oauth_actor_account"
LEGACY_COLUMNS = {"id", "user_id", "provider", "resource_owner_key", "provider_user_id"}


@pytest.fixture
def sqlite_engine(tmp_path: Path) -> Iterator[sa.Engine]:
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    yield engine
    engine.dispose()


@pytest.fixture
def postgresql_engine() -> Iterator[sa.Engine]:
    """An engine on a fresh schema, dropped afterwards, so the shared test
    database's own ``user_oauth`` is never touched."""
    url = os.environ.get("XAGENT_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("XAGENT_TEST_POSTGRES_URL is not set")
    schema = f"oauth_prefs_{uuid.uuid4().hex[:12]}"
    admin = sa.create_engine(url)
    with admin.begin() as connection:
        connection.execute(sa.text(f"CREATE SCHEMA {schema}"))
    engine = sa.create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
    try:
        yield engine
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(sa.text(f"DROP SCHEMA {schema} CASCADE"))
        admin.dispose()


@pytest.fixture(
    params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgresql)]
)
def engine(request: pytest.FixtureRequest) -> sa.Engine:
    return request.getfixturevalue(f"{request.param}_engine")


def _create_legacy_user_oauth(engine: sa.Engine) -> None:
    """``user_oauth`` as the previous revision leaves it, trimmed to the keys
    this revision touches."""
    actor = sa.text("resource_owner_key IS NOT NULL")
    metadata = sa.MetaData()
    sa.Table(
        "user_oauth",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("user_id", sa.Integer, nullable=False),
        sa.Column("provider", sa.String(50), nullable=False),
        sa.Column("resource_owner_key", sa.String(512), nullable=True),
        sa.Column("provider_user_id", sa.String, nullable=True),
        sa.Index(
            ACCOUNT_INDEX,
            "user_id",
            "resource_owner_key",
            "provider",
            "provider_user_id",
            unique=True,
            sqlite_where=actor,
            postgresql_where=actor,
        ),
    )
    metadata.create_all(engine)


def _run(engine: sa.Engine, *steps: str) -> None:
    """Run each step as Alembic does, so PostgreSQL autocommit blocks work."""
    migration = importlib.import_module(MIGRATION)
    with engine.connect() as connection:
        context = MigrationContext.configure(
            connection, opts={"transaction_per_migration": True}
        )
        with Operations.context(context):
            for step in steps:
                with context.begin_transaction(_per_migration=True):
                    getattr(migration, step)()


def _insert(
    connection: sa.Connection,
    sub: str,
    *,
    owner: str | None = "member-1",
    **values: object,
) -> None:
    columns = ["user_id", "provider", "resource_owner_key", "provider_user_id", *values]
    connection.execute(
        sa.text(
            f"INSERT INTO user_oauth ({', '.join(columns)}) "
            f"VALUES (1, 'gmail', :owner, :sub{''.join(f', :{key}' for key in values)})"
        ),
        {"owner": owner, "sub": sub, **values},
    )


def _index_predicate(engine: sa.Engine, index: dict) -> object | None:
    return index["dialect_options"].get(f"{engine.dialect.name}_where")


def test_upgrade_is_idempotent_and_downgrade_restores_the_table(engine: sa.Engine):
    _create_legacy_user_oauth(engine)

    _run(engine, "upgrade", "upgrade")
    inspector = sa.inspect(engine)
    columns = {column["name"]: column for column in inspector.get_columns("user_oauth")}
    assert columns["label"]["nullable"] is True
    assert columns["label"]["type"].length == 100
    assert columns["is_default"]["nullable"] is False
    indexes = {index["name"]: index for index in inspector.get_indexes("user_oauth")}
    assert indexes[DEFAULT_INDEX]["unique"]
    assert indexes[DEFAULT_INDEX]["column_names"] == [
        "user_id",
        "resource_owner_key",
        "provider",
    ]

    _run(engine, "downgrade", "downgrade")
    inspector = sa.inspect(engine)
    assert {column["name"] for column in inspector.get_columns("user_oauth")} == (
        LEGACY_COLUMNS
    )
    indexes = {index["name"]: index for index in inspector.get_indexes("user_oauth")}
    assert set(indexes) == {ACCOUNT_INDEX}
    # SQLite drops columns by rebuilding the table; the surviving index must
    # stay partial.
    assert _index_predicate(engine, indexes[ACCOUNT_INDEX]) is not None


def test_older_release_inserts_and_the_single_default_rule(engine: sa.Engine):
    _create_legacy_user_oauth(engine)
    _run(engine, "upgrade")

    with engine.begin() as connection:
        # An older release writes neither column.
        _insert(connection, "legacy")
        is_default, label = connection.execute(
            sa.text("SELECT is_default, label FROM user_oauth")
        ).one()
        assert (bool(is_default), label) == (False, None)
        _insert(connection, "default", is_default=True)
        _insert(connection, "other", is_default=False)
        # Another actor, and ordinary (non-actor) rows, are outside the rule.
        _insert(connection, "other-member", owner="member-2", is_default=True)
        _insert(connection, "ordinary-1", owner=None, is_default=True)
        _insert(connection, "ordinary-2", owner=None, is_default=True)

    with pytest.raises(sa.exc.IntegrityError), engine.begin() as connection:
        _insert(connection, "second-default", is_default=True)


def test_a_schema_without_user_oauth_is_skipped(sqlite_engine: sa.Engine):
    _run(sqlite_engine, "upgrade", "downgrade")
    assert sa.inspect(sqlite_engine).get_table_names() == []


@pytest.mark.parametrize("step", ["upgrade", "downgrade"])
def test_offline_postgresql_sql_bounds_every_statement_with_a_lock_timeout(step):
    migration = importlib.import_module(MIGRATION)
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name="postgresql", opts={"as_sql": True, "output_buffer": buffer}
    )
    with Operations.context(context):
        getattr(migration, step)()
    sql = buffer.getvalue()
    expected = (
        [
            "ADD COLUMN label",
            "ADD COLUMN is_default",
            f"CREATE UNIQUE INDEX {DEFAULT_INDEX}",
        ]
        if step == "upgrade"
        else [
            f"DROP INDEX {DEFAULT_INDEX}",
            "DROP COLUMN is_default",
            "DROP COLUMN label",
        ]
    )
    positions = [sql.index(fragment) for fragment in expected]
    assert positions == sorted(positions)
    assert sql.count("SET lock_timeout = '5s'") == len(expected)


def test_model_declares_the_migrated_columns_and_index():
    table = UserOAuth.__table__
    assert table.c.label.type.length == 100
    assert table.c.label.nullable is True
    assert table.c.is_default.nullable is False
    index = next(index for index in table.indexes if index.name == DEFAULT_INDEX)
    assert index.unique
    assert [column.name for column in index.columns] == [
        "user_id",
        "resource_owner_key",
        "provider",
    ]
    for dialect in ("postgresql", "sqlite"):
        assert str(index.dialect_options[dialect]["where"]) == (
            "resource_owner_key IS NOT NULL AND is_default"
        )


@pytest.mark.parametrize("step", ["upgrade", "downgrade"])
def test_offline_sqlite_sql_needs_no_live_connection(step):
    migration = importlib.import_module(MIGRATION)
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name="sqlite", opts={"as_sql": True, "output_buffer": buffer}
    )
    with Operations.context(context):
        getattr(migration, step)()
    assert ("is_default" in buffer.getvalue()) and ("label" in buffer.getvalue())
