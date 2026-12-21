"""The ``tool_call_durations.task_id`` migration on SQLite and PostgreSQL.

The structure before the revision is written out here, so the test does not
follow the model. The PostgreSQL half comes from ``disposable_database_factory``,
which reads ``XAGENT_TEST_POSTGRES_URL`` and skips when it is unset.
"""

from __future__ import annotations

from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.migration import MigrationContext
from alembic.operations import Operations

from tests.alembic.test_20261217_add_tool_call_durations import INDEX as OLD_INDEX
from tests.alembic.test_20261217_add_tool_call_durations import (
    _commit,
    _frozen_table,
    _shape,
)
from tests.alembic.test_20261217_add_tool_call_durations import engine as engine_fixture
from tests.shared.postgres_disposable import (
    disposable_database_factory,
    load_migration_module,
)
from xagent.db.config import create_alembic_config
from xagent.web.models.database import Base
from xagent.web.models.tool_call_duration import ToolCallDuration

engine = engine_fixture

REVISION = "20261221_tool_duration_task_id"
DOWN_REVISION = "20261217_tool_call_durations"
TABLE = "tool_call_durations"
INDEX = "ix_tool_call_durations_task_id"
MIGRATION = (
    Path(__file__).parents[2]
    / "src/xagent/migrations/versions/20261221_tool_duration_task_id.py"
)


def _table(*, with_task_id: bool) -> sa.Table:
    """The table before this revision, or with the column and index it adds."""
    table = _frozen_table()
    if with_task_id:
        table.append_column(sa.Column("task_id", sa.Integer(), nullable=True))
        sa.Index(INDEX, table.c.task_id)
    return table


def _shape_of(connection: sa.Connection, *, with_task_id: bool) -> dict[str, object]:
    """The shape of a table written out here, which is dropped again."""
    table = _table(with_task_id=with_task_id)
    table.create(connection)
    shape = _shape(connection)
    table.drop(connection)
    return shape


def _prepare(connection: sa.Connection) -> tuple[dict[str, object], dict[str, object]]:
    """Swap the model's table for the old one and stamp the previous revision.

    Returns the shape the table has before the revision and the one after it.
    """
    Base.metadata.create_all(connection)
    ToolCallDuration.__table__.drop(connection)
    old = _shape_of(connection, with_task_id=False)
    new = _shape_of(connection, with_task_id=True)
    return old, new


def _insert_old_row(connection: sa.Connection) -> None:
    connection.execute(
        _table(with_task_id=False)
        .insert()
        .values(
            tool_name="search",
            duration_ms=12,
            success=True,
            finished_at=datetime.now(timezone.utc),
        )
    )
    connection.commit()


def test_the_model_has_the_column_and_index_the_revision_adds(
    engine: sa.Engine,
) -> None:
    with engine.connect() as connection:
        Base.metadata.create_all(connection)
        from_model = _shape(connection)
        ToolCallDuration.__table__.drop(connection)
        assert from_model == _shape_of(connection, with_task_id=True)


def test_upgrade_adds_the_column_keeping_rows_and_downgrade_removes_it(
    engine: sa.Engine,
) -> None:
    config = create_alembic_config(engine)
    with engine.connect() as connection:
        old, new = _prepare(connection)
        assert new["indexes"] == {
            OLD_INDEX: ["finished_at", "tool_name"],
            INDEX: ["task_id"],
        }
        _table(with_task_id=False).create(connection)
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        for _ in range(2):
            _insert_old_row(connection)
            command.upgrade(config, REVISION)
            _commit(connection)
            assert _shape(connection) == new
            # Rows written before the revision belong to no task.
            assert connection.execute(
                sa.text("SELECT task_id FROM tool_call_durations")
            ).scalars().all() == [None]

            command.downgrade(config, DOWN_REVISION)
            _commit(connection)
            assert _shape(connection) == old
            connection.execute(sa.text("DELETE FROM tool_call_durations"))
            connection.commit()


def test_a_table_built_from_the_model_is_downgraded(engine: sa.Engine) -> None:
    config = create_alembic_config(engine)
    with engine.connect() as connection:
        Base.metadata.create_all(connection)
        ToolCallDuration.__table__.drop(connection)
        old = _shape_of(connection, with_task_id=False)
        Base.metadata.create_all(connection)
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, REVISION)
        _commit(connection)

        command.downgrade(config, DOWN_REVISION)
        _commit(connection)

        assert _shape(connection) == old


def test_a_run_that_stopped_after_the_column_is_completed(engine: sa.Engine) -> None:
    config = create_alembic_config(engine)
    with engine.connect() as connection:
        old, new = _prepare(connection)
        table = _table(with_task_id=True)
        table.create(connection)
        (index,) = [i for i in table.indexes if i.name == INDEX]
        index.drop(connection)
        assert INDEX not in _shape(connection)["indexes"]  # type: ignore[operator]
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        command.upgrade(config, REVISION)
        _commit(connection)
        assert _shape(connection) == new

        # A downgrade that stopped after dropping the index is finished too.
        index.drop(connection)
        _commit(connection)
        command.downgrade(config, DOWN_REVISION)
        _commit(connection)
        assert _shape(connection) == old


def _run(engine: sa.Engine, *steps: str, migration: Any = None) -> None:
    """Run each step as Alembic does, so PostgreSQL autocommit blocks work."""
    migration = migration or load_migration_module(MIGRATION)
    with engine.connect() as connection:
        context = MigrationContext.configure(
            connection, opts={"transaction_per_migration": True}
        )
        with Operations.context(context):
            for step in steps:
                with context.begin_transaction(_per_migration=True):
                    getattr(migration, step)()


def test_a_schema_without_the_table_is_left_to_create_all(engine: sa.Engine) -> None:
    _run(engine, "upgrade", "downgrade")

    assert not sa.inspect(engine).has_table(TABLE)


def test_upgrade_and_downgrade_can_be_repeated(engine: sa.Engine) -> None:
    _table(with_task_id=False).create(engine)
    with engine.connect() as connection:
        old = _shape(connection)

    _run(engine, "upgrade")
    with engine.connect() as connection:
        new = _shape(connection)
    assert "task_id" in new["columns"]  # type: ignore[operator]

    _run(engine, "upgrade")
    with engine.connect() as connection:
        assert _shape(connection) == new

    _run(engine, "downgrade", "downgrade")
    with engine.connect() as connection:
        assert _shape(connection) == old


def test_offline_sql_adds_and_removes_the_same_column(engine: sa.Engine) -> None:
    config = create_alembic_config(engine)

    def run_script(connection: sa.Connection) -> None:
        for statement in config.output_buffer.getvalue().split(";"):
            # The script brackets each PostgreSQL statement with session
            # settings and transaction control a live connection already has.
            if statement.strip().upper().split()[:1] in (
                ["SET"],
                ["RESET"],
                ["COMMIT"],
                ["BEGIN"],
                [],
            ):
                continue
            connection.exec_driver_sql(statement)
        config.output_buffer = StringIO()

    with engine.connect() as connection:
        old, new = _prepare(connection)
        _table(with_task_id=False).create(connection)
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        config.output_buffer = StringIO()
        command.upgrade(config, f"{DOWN_REVISION}:{REVISION}", sql=True)
        run_script(connection)
        assert _shape(connection) == new

        command.downgrade(config, f"{REVISION}:{DOWN_REVISION}", sql=True)
        run_script(connection)
        assert _shape(connection) == old


@pytest.mark.parametrize("step", ["upgrade", "downgrade"])
def test_offline_postgresql_sql_bounds_every_statement_with_a_lock_timeout(
    step: str,
) -> None:
    migration = load_migration_module(MIGRATION)
    buffer = StringIO()
    context = MigrationContext.configure(
        dialect_name="postgresql", opts={"as_sql": True, "output_buffer": buffer}
    )
    with Operations.context(context):
        getattr(migration, step)()
    sql = buffer.getvalue()
    expected = (
        ["ADD COLUMN task_id", f"CREATE INDEX {INDEX}"]
        if step == "upgrade"
        else [f"DROP INDEX {INDEX}", "DROP COLUMN task_id"]
    )
    positions = [sql.index(fragment) for fragment in expected]
    assert positions == sorted(positions)
    assert sql.count("SET lock_timeout = '5s'") == len(expected)


@pytest.mark.postgresql
def test_postgresql_statements_go_through_the_lock_retry_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migration = load_migration_module(MIGRATION)
    calls: list[tuple[str, str]] = []
    real = migration.run_ddl_with_lock_retry

    def recording(statement: str, *, table: str, **kwargs: Any) -> None:
        calls.append((statement, table))
        real(statement, table=table, **kwargs)

    monkeypatch.setattr(migration, "run_ddl_with_lock_retry", recording)
    with disposable_database_factory("xagent_tool_duration_task_id") as make:
        engine = make("lock_retry")
        _table(with_task_id=False).create(engine)

        _run(engine, "upgrade", migration=migration)
        assert calls == [
            ("ALTER TABLE tool_call_durations ADD COLUMN task_id INTEGER", TABLE),
            (f"CREATE INDEX {INDEX} ON tool_call_durations (task_id)", TABLE),
        ]

        calls.clear()
        _run(engine, "downgrade", migration=migration)
        assert calls == [
            (f"DROP INDEX {INDEX}", TABLE),
            ("ALTER TABLE tool_call_durations DROP COLUMN task_id", TABLE),
        ]
