"""The widget appearance migration on agents and deployments."""

import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

MIGRATION_PATH = (
    Path(__file__).parent.parent.parent
    / "src/xagent/migrations/versions/20261207_add_widget_appearance.py"
)
TABLES = ("agents", "deployments")
COLUMN = "widget_appearance"


def _migration():
    spec = importlib.util.spec_from_file_location(
        "add_widget_appearance_migration", MIGRATION_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _run(connection, step) -> None:
    with Operations.context(MigrationContext.configure(connection)):
        step()


def _legacy_schema(connection, *, with_column: bool = False) -> None:
    extra = f", {COLUMN} JSON" if with_column else ""
    for table in TABLES:
        connection.exec_driver_sql(
            f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, name VARCHAR(50){extra})"
        )
        connection.exec_driver_sql(f"INSERT INTO {table} (id, name) VALUES (1, 'a')")


def _column(connection, table: str) -> dict | None:
    return next(
        (c for c in sa.inspect(connection).get_columns(table) if c["name"] == COLUMN),
        None,
    )


def test_upgrade_downgrade_upgrade_round_trip() -> None:
    migration = _migration()
    engine = sa.create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        _legacy_schema(connection)
        _run(connection, migration.upgrade)
        for table in TABLES:
            column = _column(connection, table)
            assert column is not None
            assert column["nullable"] is True
            # Existing rows read NULL: every appearance default.
            values = connection.exec_driver_sql(
                f"SELECT {COLUMN} FROM {table}"
            ).scalars()
            assert list(values) == [None]
        _run(connection, migration.downgrade)
        for table in TABLES:
            assert _column(connection, table) is None
        _run(connection, migration.upgrade)
        for table in TABLES:
            assert _column(connection, table) is not None


@pytest.mark.parametrize("state", ["column_exists", "tables_missing"])
def test_upgrade_tolerates_existing_column_and_missing_tables(state) -> None:
    migration = _migration()
    engine = sa.create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        if state == "column_exists":
            _legacy_schema(connection, with_column=True)
        _run(connection, migration.upgrade)
        _run(connection, migration.upgrade)
        tables = set(sa.inspect(connection).get_table_names())
        assert tables == (set(TABLES) if state == "column_exists" else set())
        _run(connection, migration.downgrade)
        _run(connection, migration.downgrade)
