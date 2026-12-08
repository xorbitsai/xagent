"""The ``config_operations`` migration on SQLite and PostgreSQL.

The PostgreSQL half comes from ``disposable_database_factory``, which reads
``XAGENT_TEST_POSTGRES_URL`` and skips when it is unset.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.migration import MigrationContext
from alembic.operations import Operations

from tests.shared.postgres_disposable import (
    disposable_database_factory,
    load_migration_module,
)
from xagent.db.config import create_alembic_config
from xagent.web.models.config_operation import ConfigOperation
from xagent.web.models.database import Base

REVISION = "20261120_config_operations"
DOWN_REVISION = "20261208_mcp_allowed_tools"
TABLE = "config_operations"
MIGRATION = (
    Path(__file__).parents[2]
    / "src/xagent/migrations/versions/20261120_add_config_operations.py"
)
INDEXED = {
    "created_at",
    "actor_user_id",
    "agent_id",
    "skill_id",
    "owner_user_id",
    "team_id",
}


@pytest.fixture(
    params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgresql)]
)
def engine(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[sa.Engine]:
    if request.param == "sqlite":
        sqlite_engine = sa.create_engine(f"sqlite:///{tmp_path / 'm.db'}")
        try:
            yield sqlite_engine
        finally:
            sqlite_engine.dispose()
        return
    with disposable_database_factory("xagent_config_operations_mig") as make_database:
        yield make_database("m")


def _create_schema_before_revision(connection: sa.Connection) -> None:
    tables = [t for t in Base.metadata.sorted_tables if t.name != TABLE]
    Base.metadata.create_all(connection, tables=tables)


def _assert_table_shape(connection: sa.Connection) -> None:
    inspector = sa.inspect(connection)
    columns = {c["name"]: c for c in inspector.get_columns(TABLE)}
    assert set(columns) == {c.name for c in ConfigOperation.__table__.columns}
    nullable = {name for name, column in columns.items() if column["nullable"]}
    assert nullable == {
        "actor_user_id",
        "actor_key_prefix",
        "actor_source",
        "agent_id",
        "skill_id",
        "previous_name",
        "owner_user_id",
        "team_id",
        "version_no",
        "changed_fields",
    }

    foreign_keys = {
        tuple(fk["constrained_columns"]): (
            fk["referred_table"],
            (fk.get("options") or {}).get("ondelete"),
        )
        for fk in inspector.get_foreign_keys(TABLE)
    }
    assert foreign_keys == {
        ("agent_id",): ("agents", "SET NULL"),
        ("actor_user_id",): ("users", "SET NULL"),
        ("owner_user_id",): ("users", "SET NULL"),
    }
    # Every foreign key column, and created_at (lists order by it), leads
    # an index, in the models and in the database.
    assert {fk.parent.name for fk in ConfigOperation.__table__.foreign_keys} < INDEXED
    model_indexes = {i.columns[0].name for i in ConfigOperation.__table__.indexes}
    assert model_indexes == INDEXED
    indexes = {tuple(i["column_names"]) for i in inspector.get_indexes(TABLE)}
    assert {(column,) for column in INDEXED} <= indexes
    if connection.dialect.name == "sqlite":
        ddl = connection.exec_driver_sql(
            "SELECT sql FROM sqlite_master WHERE name = 'config_operations'"
        ).scalar_one()
        assert "AUTOINCREMENT" in ddl


def _commit(connection: sa.Connection) -> None:
    # On PostgreSQL the environment runs each revision in its own
    # transaction, so the connection must not be inside one when it starts.
    if connection.in_transaction():
        connection.commit()


def test_upgrade_to_revision_and_back(engine: sa.Engine) -> None:
    config = create_alembic_config(engine)
    with engine.connect() as connection:
        _create_schema_before_revision(connection)
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        command.upgrade(config, REVISION)
        _commit(connection)
        _assert_table_shape(connection)
        assert (
            connection.exec_driver_sql(
                "SELECT version_num FROM alembic_version"
            ).scalar_one()
            == REVISION
        )

        _commit(connection)
        command.downgrade(config, DOWN_REVISION)
        _commit(connection)
        assert TABLE not in sa.inspect(connection).get_table_names()
        assert "agents" in sa.inspect(connection).get_table_names()

        _commit(connection)
        command.upgrade(config, REVISION)
        _commit(connection)
        _assert_table_shape(connection)


def test_upgrade_skips_a_table_created_from_the_models(engine: sa.Engine) -> None:
    migration = load_migration_module(MIGRATION)
    with engine.begin() as connection:
        Base.metadata.create_all(connection)
        migration.op = Operations(MigrationContext.configure(connection))
        migration.upgrade()
        _assert_table_shape(connection)
        migration.downgrade()
        migration.downgrade()
        assert TABLE not in sa.inspect(connection).get_table_names()


def test_upgrade_skips_without_agents(tmp_path: Path) -> None:
    migration = load_migration_module(MIGRATION)
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql("CREATE TABLE unrelated (id INTEGER)")
            migration.op = Operations(MigrationContext.configure(connection))
            migration.upgrade()
            migration.downgrade()
            assert sa.inspect(connection).get_table_names() == ["unrelated"]
    finally:
        engine.dispose()
