"""The kb_web_recrawl_schedules migration on SQLite and PostgreSQL.

The PostgreSQL half comes from ``disposable_database_factory``, which reads
``XAGENT_TEST_POSTGRES_URL`` and skips when it is unset.
"""

from __future__ import annotations

import importlib
import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.migration import MigrationContext
from alembic.operations import Operations

from tests.shared.postgres_disposable import disposable_database_factory
from xagent.db.config import create_alembic_config
from xagent.web.models.database import Base

REVISION = "20261209_kb_web_recrawl"
DOWN_REVISION = "20261209_config_operations"
migration = importlib.import_module(
    "xagent.migrations.versions.20261209_add_kb_web_recrawl_schedules"
)
TABLE = migration.TABLE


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
    with disposable_database_factory("xagent_kb_web_recrawl_mig") as make_database:
        yield make_database("m")


def _create_schema_before_revision(connection: sa.Connection) -> None:
    tables = [t for t in Base.metadata.sorted_tables if t.name != TABLE]
    Base.metadata.create_all(connection, tables=tables)


def _commit(connection: sa.Connection) -> None:
    # On PostgreSQL the environment runs each revision in its own
    # transaction, so the connection must not be inside one when it starts.
    if connection.in_transaction():
        connection.commit()


def _shape(connection: sa.Connection) -> dict[str, Any]:
    inspector = sa.inspect(connection)
    return {
        "columns": {
            c["name"]: (str(c["type"]), c["nullable"], str(c["default"]))
            for c in inspector.get_columns(TABLE)
        },
        "indexes": {
            i["name"]: (tuple(i["column_names"]), bool(i["unique"]))
            for i in inspector.get_indexes(TABLE)
        },
        "unique": {
            u["name"]: tuple(u["column_names"])
            for u in inspector.get_unique_constraints(TABLE)
        },
        "foreign_keys": {
            tuple(fk["constrained_columns"]): (
                fk["referred_table"],
                tuple(fk["referred_columns"]),
                (fk.get("options") or {}).get("ondelete"),
            )
            for fk in inspector.get_foreign_keys(TABLE)
        },
    }


def test_upgrade_matches_the_model_and_downgrade_drops_the_table(
    engine: sa.Engine,
) -> None:
    config = create_alembic_config(engine)
    with engine.connect() as connection:
        _create_schema_before_revision(connection)
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        command.upgrade(config, REVISION)
        _commit(connection)
        migrated = _shape(connection)

        foreign_keys = migrated["foreign_keys"]
        assert foreign_keys[("enabled_by_user_id",)] == ("users", ("id",), "SET NULL")
        assert foreign_keys[("storage_user_id",)] == ("users", ("id",), "CASCADE")
        for column in ("source_job_id", "last_job_id"):
            assert foreign_keys[(column,)] == ("background_jobs", ("id",), "SET NULL")
        assert migrated["columns"]["enabled_by_user_id"][1] is True
        assert migrated["columns"]["storage_user_id"][1] is False
        types = {
            c["name"]: c["type"] for c in sa.inspect(connection).get_columns(TABLE)
        }
        assert isinstance(types["start_url"], sa.Text)
        assert migrated["unique"] == {migration.UNIQUE: ("collection",)}
        assert {migration.ID_INDEX, migration.DUE_INDEX} <= set(migrated["indexes"])
        assert migrated["indexes"][migration.DUE_INDEX][0] == (
            "frequency",
            "next_run_at",
        )

        command.downgrade(config, DOWN_REVISION)
        _commit(connection)
        assert TABLE not in sa.inspect(connection).get_table_names()
        assert "users" in sa.inspect(connection).get_table_names()

        # The table the model creates has the same shape as the migrated one.
        Base.metadata.tables[TABLE].create(connection)
        _commit(connection)
        modeled = _shape(connection)
        Base.metadata.tables[TABLE].drop(connection)
        _commit(connection)
        assert modeled == migrated


def test_rerun_creates_only_what_a_stopped_run_left_out(engine: sa.Engine) -> None:
    config = create_alembic_config(engine)
    with engine.connect() as connection:
        _create_schema_before_revision(connection)
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        command.upgrade(config, REVISION)
        _commit(connection)
        complete = _shape(connection)

        # A re-run with the table and both indexes present changes nothing.
        command.stamp(config, DOWN_REVISION)
        _commit(connection)
        command.upgrade(config, REVISION)
        _commit(connection)
        assert _shape(connection) == complete

        # A run that stopped after the table and the first index.
        connection.exec_driver_sql(f"DROP INDEX {migration.DUE_INDEX}")
        _commit(connection)
        assert migration.DUE_INDEX not in _shape(connection)["indexes"]
        command.stamp(config, DOWN_REVISION)
        _commit(connection)
        command.upgrade(config, REVISION)
        _commit(connection)
        assert _shape(connection) == complete

        # Downgrade when an index is already missing.
        connection.exec_driver_sql(f"DROP INDEX {migration.ID_INDEX}")
        _commit(connection)
        command.downgrade(config, DOWN_REVISION)
        _commit(connection)
        assert TABLE not in sa.inspect(connection).get_table_names()


def test_postgresql_ddl_names_the_tables_each_lock_can_wait_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        migration,
        "run_ddl_with_lock_retry",
        lambda statement, **kwargs: calls.append({"statement": statement, **kwargs}),
    )
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'p.db'}")
    with (
        engine.begin() as connection,
        Operations.context(MigrationContext.configure(connection)),
    ):
        migration._run_postgresql(migration._postgresql_create_statements())
        migration._run_postgresql(
            migration._postgresql_drop_statements(
                (migration.DUE_INDEX, migration.ID_INDEX)
            )
        )

    assert [(" ".join(c["statement"].split()[:3]), c["table"]) for c in calls] == [
        ("CREATE TABLE kb_web_recrawl_schedules", "users or background_jobs"),
        (f"CREATE INDEX {migration.ID_INDEX}", "kb_web_recrawl_schedules"),
        (f"CREATE INDEX {migration.DUE_INDEX}", "kb_web_recrawl_schedules"),
        (f"DROP INDEX {migration.DUE_INDEX}", "kb_web_recrawl_schedules"),
        (f"DROP INDEX {migration.ID_INDEX}", "kb_web_recrawl_schedules"),
        (
            "DROP TABLE kb_web_recrawl_schedules",
            "kb_web_recrawl_schedules, users or background_jobs",
        ),
    ]
    create_table = calls[0]["statement"]
    assert create_table.count("REFERENCES users (id) ON DELETE SET NULL") == 1
    assert create_table.count("REFERENCES users (id) ON DELETE CASCADE") == 1
    assert "REFERENCES background_jobs (id) ON DELETE SET NULL" in create_table
    assert all(call["lock_timeout"] == "5s" for call in calls)


def test_offline_postgresql_sql_sets_and_resets_the_lock_timeout() -> None:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name="postgresql", opts={"as_sql": True, "output_buffer": buffer}
    )
    with Operations.context(context):
        migration.upgrade()
        migration.downgrade()

    script = buffer.getvalue()
    assert script.count("SET lock_timeout = '5s'") == 6
    assert script.count("RESET lock_timeout") == 6
    assert "CREATE TABLE kb_web_recrawl_schedules" in script
    assert "DROP TABLE kb_web_recrawl_schedules" in script
