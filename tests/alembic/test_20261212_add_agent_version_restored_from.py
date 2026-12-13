"""The ``agent_versions.restored_from_version_no`` migration on SQLite and
PostgreSQL.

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
from xagent.web.models.database import Base

REVISION = "20261212_agent_version_restored"
DOWN_REVISION = "20261209_kb_web_recrawl"
TABLE = "agent_versions"
COLUMN = "restored_from_version_no"
MIGRATION = (
    Path(__file__).parents[2]
    / "src/xagent/migrations/versions/20261212_add_agent_version_restored_from.py"
)
TABLE_MIGRATION = (
    Path(__file__).parents[2]
    / "src/xagent/migrations/versions/20261119_add_agent_versions.py"
)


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
    with disposable_database_factory("xagent_agent_version_restored") as make_database:
        yield make_database("m")


def _commit(connection: sa.Connection) -> None:
    """End the open transaction before the next Alembic command.

    On PostgreSQL the environment runs each revision in its own transaction,
    so the connection must not be inside one when it starts.
    """
    if connection.in_transaction():
        connection.commit()


def _columns(connection: sa.Connection) -> dict[str, dict]:
    return {c["name"]: c for c in sa.inspect(connection).get_columns(TABLE)}


def _create_table_as_earlier_revision(connection: sa.Connection) -> None:
    """Every other table from the models; ``agent_versions`` from its own
    revision, which declares ``AUTOINCREMENT`` on SQLite."""
    tables = [t for t in Base.metadata.sorted_tables if t.name != TABLE]
    Base.metadata.create_all(connection, tables=tables)
    migration = load_migration_module(TABLE_MIGRATION, "agent_versions_revision")
    migration.op = Operations(MigrationContext.configure(connection))
    migration.upgrade()


def _insert_versions(connection: sa.Connection) -> None:
    """Insert versions 1 and 2, then delete version 2, the row with the
    highest id, so that on SQLite only ``sqlite_sequence`` still remembers
    that id."""
    users = Base.metadata.tables["users"]
    agents = Base.metadata.tables["agents"]
    user_id = connection.execute(
        users.insert().values(username="u", password_hash="x", is_admin=False)
    ).inserted_primary_key[0]
    agent_id = connection.execute(
        agents.insert().values(user_id=user_id, name="a")
    ).inserted_primary_key[0]
    # Through a reflected table: the model has the column the old one lacks.
    versions = sa.Table(TABLE, sa.MetaData(), autoload_with=connection)
    for version_no in (1, 2):
        connection.execute(
            versions.insert().values(
                agent_id=agent_id,
                version_no=version_no,
                kind="create",
                actor_kind="user",
                content={},
            )
        )
    connection.execute(versions.delete().where(versions.c.version_no == 2))


def _sqlite_table_state(connection: sa.Connection) -> tuple[str, int | None]:
    """The table's DDL and its ``sqlite_sequence`` value."""
    ddl = connection.exec_driver_sql(
        f"SELECT sql FROM sqlite_master WHERE type = 'table' AND name = '{TABLE}'"
    ).scalar_one()
    seq = connection.exec_driver_sql(
        f"SELECT seq FROM sqlite_sequence WHERE name = '{TABLE}'"
    ).scalar_one_or_none()
    return ddl, seq


def test_upgrade_to_revision_and_back(engine: sa.Engine) -> None:
    config = create_alembic_config(engine)
    with engine.connect() as connection:
        _create_table_as_earlier_revision(connection)
        _insert_versions(connection)
        _commit(connection)
        sqlite = connection.dialect.name == "sqlite"
        if sqlite:
            before_ddl, before_seq = _sqlite_table_state(connection)
            assert "AUTOINCREMENT" in before_ddl
            assert before_seq == 2
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        command.upgrade(config, REVISION)
        _commit(connection)
        columns = _columns(connection)
        assert columns[COLUMN]["nullable"] is True
        # Existing rows restore no earlier version.
        assert (
            connection.exec_driver_sql(f"SELECT {COLUMN} FROM {TABLE}").scalar_one()
            is None
        )
        assert (
            connection.exec_driver_sql(
                "SELECT version_num FROM alembic_version"
            ).scalar_one()
            == REVISION
        )

        command.downgrade(config, DOWN_REVISION)
        _commit(connection)
        assert COLUMN not in _columns(connection)
        assert (
            connection.exec_driver_sql(f"SELECT count(*) FROM {TABLE}").scalar_one()
            == 1
        )
        if sqlite:
            ddl, seq = _sqlite_table_state(connection)
            # The downgrade keeps the table the earlier revision created: a
            # rebuilt table would lose AUTOINCREMENT or restart the sequence
            # below the id of the deleted version.
            assert "AUTOINCREMENT" in ddl
            assert seq == before_seq

        command.upgrade(config, REVISION)
        _commit(connection)
        assert COLUMN in _columns(connection)


def test_upgrade_skips_a_column_created_from_the_models(engine: sa.Engine) -> None:
    migration = load_migration_module(MIGRATION)
    with engine.begin() as connection:
        Base.metadata.create_all(connection)
        migration.op = Operations(MigrationContext.configure(connection))
        migration.upgrade()
        assert COLUMN in _columns(connection)
        migration.downgrade()
        migration.downgrade()
        assert COLUMN not in _columns(connection)


def test_upgrade_and_downgrade_skip_without_the_table(tmp_path: Path) -> None:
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
