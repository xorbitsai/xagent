"""The ``tool_call_durations.task_id`` migration on SQLite and PostgreSQL.

The structure before the revision is written out here, so the test does not
follow the model. The PostgreSQL half comes from ``disposable_database_factory``,
which reads ``XAGENT_TEST_POSTGRES_URL`` and skips when it is unset.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.migration import MigrationContext
from alembic.operations import Operations

from tests.alembic.lock_retry_support import counting, held_lock, release_before_nth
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
from xagent.db.migration import (
    POSTGRES_MIGRATION_ADVISORY_LOCK_ID,
    database_startup_lock,
)
from xagent.migrations.ddl_lock_retry import LOCK_NOT_AVAILABLE
from xagent.web.models.database import Base
from xagent.web.models.tool_call_duration import ToolCallDuration

engine = engine_fixture

REVISION = "20261221_tool_duration_task_id"
DOWN_REVISION = "20261221_connector_scopes"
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

    with counting(engine, "INDEX") as index_statements:
        _run(engine, "upgrade")
    assert index_statements == []
    with engine.connect() as connection:
        assert _shape(connection) == new

    _run(engine, "downgrade", "downgrade")
    with engine.connect() as connection:
        assert _shape(connection) == old


def test_offline_sql_adds_and_removes_the_same_column(engine: sa.Engine) -> None:
    config = create_alembic_config(engine)

    def run_script() -> None:
        # Every statement runs as written, transaction control included, the way
        # psql runs the file with ON_ERROR_STOP: PostgreSQL refuses a concurrent
        # build between BEGIN and COMMIT.
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as raw:
            for statement in config.output_buffer.getvalue().split(";"):
                if statement.strip():
                    raw.exec_driver_sql(statement)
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
    run_script()
    with engine.connect() as connection:
        assert _shape(connection) == new

    command.downgrade(config, f"{REVISION}:{DOWN_REVISION}", sql=True)
    run_script()
    with engine.connect() as connection:
        assert _shape(connection) == old


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (
            "upgrade",
            [
                "BEGIN",
                "COMMIT",
                "SET lock_timeout = '5s'",
                "ALTER TABLE tool_call_durations ADD COLUMN task_id INTEGER",
                "RESET lock_timeout",
                "BEGIN",
                "COMMIT",
                f"CREATE INDEX CONCURRENTLY {INDEX} ON tool_call_durations (task_id)",
                "BEGIN",
                "COMMIT",
            ],
        ),
        (
            "downgrade",
            [
                "BEGIN",
                "COMMIT",
                "SET lock_timeout = '5s'",
                f"DROP INDEX {INDEX}",
                "RESET lock_timeout",
                "BEGIN",
                "COMMIT",
                "SET lock_timeout = '5s'",
                "ALTER TABLE tool_call_durations DROP COLUMN task_id",
                "RESET lock_timeout",
                "BEGIN",
                "COMMIT",
            ],
        ),
    ],
)
def test_offline_postgresql_statements(step: str, expected: list[str]) -> None:
    migration = load_migration_module(MIGRATION)
    buffer = StringIO()
    context = MigrationContext.configure(
        dialect_name="postgresql", opts={"as_sql": True, "output_buffer": buffer}
    )
    with Operations.context(context), context.begin_transaction():
        getattr(migration, step)()
    statements = [part.strip() for part in buffer.getvalue().split(";")]
    assert [statement for statement in statements if statement] == expected


def test_an_index_on_another_column_is_replaced(engine: sa.Engine) -> None:
    table = _frozen_table()
    table.append_column(sa.Column("task_id", sa.Integer(), nullable=True))
    sa.Index(INDEX, table.c.tool_name)
    table.create(engine)

    _run(engine, "upgrade")

    with engine.connect() as connection:
        assert _shape(connection)["indexes"] == {
            OLD_INDEX: ["finished_at", "tool_name"],
            INDEX: ["task_id"],
        }


@pytest.fixture
def pg_engine() -> Iterator[sa.Engine]:
    with disposable_database_factory("xagent_tool_duration_task_id") as make:
        yield make("m")


def _index_is_valid(connection: sa.Connection) -> bool | None:
    return connection.execute(
        sa.text(
            "SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass(:name)"
        ),
        {"name": INDEX},
    ).scalar_one_or_none()


@pytest.mark.postgresql
def test_a_failed_index_build_is_repaired_by_the_next_run(
    pg_engine: sa.Engine,
) -> None:
    config = create_alembic_config(pg_engine)
    with pg_engine.connect() as connection:
        _, new = _prepare(connection)
        _table(with_task_id=False).create(connection)
        # The build inherits the session's lock timeout, so it gives up on the
        # open transaction below instead of waiting for it.
        connection.execute(sa.text("SET lock_timeout = '200ms'"))
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        # An old snapshot takes no lock on the table: the column is added, and
        # only the build has to wait for the snapshot.
        with pg_engine.connect().execution_options(
            isolation_level="REPEATABLE READ"
        ) as reader:
            reader.execute(sa.text("SELECT count(*) FROM alembic_version"))
            with pytest.raises(sa.exc.OperationalError) as failure:
                command.upgrade(config, REVISION)
            assert failure.value.orig.pgcode == LOCK_NOT_AVAILABLE
        connection.rollback()

        assert _shape(connection) == new
        assert _index_is_valid(connection) is False
        assert connection.execute(
            sa.text("SELECT version_num FROM alembic_version")
        ).scalars().all() == [DOWN_REVISION]
        _commit(connection)

        with counting(pg_engine, "INDEX") as index_statements:
            command.upgrade(config, REVISION)
        _commit(connection)
        # Neither statement may block writers, so both are concurrent.
        assert [statement.strip() for statement in index_statements] == [
            f"DROP INDEX CONCURRENTLY {INDEX}",
            f"CREATE INDEX CONCURRENTLY {INDEX} ON tool_call_durations (task_id)",
        ]
        assert _shape(connection) == new
        assert _index_is_valid(connection) is True


@pytest.mark.postgresql
def test_rows_are_written_while_the_index_is_built(pg_engine: sa.Engine) -> None:
    table = _table(with_task_id=True)
    table.create(pg_engine)
    (index,) = [i for i in table.indexes if i.name == INDEX]
    index.drop(pg_engine)

    building = sa.text(
        "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
        "AND query LIKE 'CREATE INDEX%' AND wait_event_type = 'Lock'"
    )
    # An open writer transaction holds the build at a known point, however it is
    # built. It ends before the pool waits for the thread.
    with ThreadPoolExecutor(max_workers=1) as pool, held_lock(pg_engine, TABLE) as held:
        build = pool.submit(_run, pg_engine, "upgrade")
        with pg_engine.connect().execution_options(
            isolation_level="AUTOCOMMIT"
        ) as observer:
            deadline = time.monotonic() + 30
            while not observer.execute(building).scalar_one():
                assert not build.done(), build.result()
                assert time.monotonic() < deadline, "the build never started to wait"
                time.sleep(0.02)

        with pg_engine.begin() as writer:
            writer.execute(sa.text("SET LOCAL lock_timeout = '1s'"))
            writer.execute(
                table.insert().values(
                    tool_name="search",
                    duration_ms=12,
                    success=True,
                    finished_at=datetime.now(timezone.utc),
                    task_id=7,
                )
            )
        assert not build.done()
        held.rollback()
        build.result(timeout=30)

    with pg_engine.connect() as connection:
        assert _index_is_valid(connection) is True


@pytest.mark.postgresql
def test_the_build_finishes_while_a_process_waits_for_the_startup_lock(
    pg_engine: sa.Engine,
) -> None:
    config = create_alembic_config(pg_engine)
    with pg_engine.connect() as connection:
        _table(with_task_id=False).create(connection)
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

    def wait_for_the_startup_lock() -> str:
        with database_startup_lock(pg_engine) as connection:
            assert connection is not None
            return connection.execute(
                sa.text("SELECT version_num FROM alembic_version")
            ).scalar_one()

    blocked = sa.text(
        "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
        "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
    )
    with (
        counting(pg_engine, "advisory_lock(") as attempts,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        with database_startup_lock(pg_engine) as owner:
            waiting = pool.submit(wait_for_the_startup_lock)
            with pg_engine.connect().execution_options(
                isolation_level="AUTOCOMMIT"
            ) as observer:
                deadline = time.monotonic() + 30
                # The owner's attempt and two of the waiter's, or one that blocks.
                while len(attempts) < 3 and not observer.execute(blocked).scalar_one():
                    assert time.monotonic() < deadline, "the waiter never tried"
                    time.sleep(0.02)
            config.attributes["connection"] = owner
            command.upgrade(config, REVISION)
        assert waiting.result(timeout=30) == REVISION

    with pg_engine.connect() as connection:
        assert _index_is_valid(connection) is True


def _set_on_new_connections(engine: sa.Engine, **settings: str) -> None:
    def on_connect(dbapi_connection: Any, _record: Any) -> None:
        with dbapi_connection.cursor() as cursor:
            for name, value in settings.items():
                cursor.execute(f"SET {name} = '{value}'")
        dbapi_connection.commit()

    sa.event.listen(engine, "connect", on_connect)


@pytest.mark.postgresql
@pytest.mark.parametrize(
    "settings",
    [
        {"lock_timeout": "700ms"},
        {"statement_timeout": "700ms"},
        {"transaction_timeout": "700ms"},
        {"lock_timeout": "30s", "statement_timeout": "700ms"},
    ],
    ids=["lock", "statement", "transaction", "lock-30s-statement"],
)
def test_the_wait_for_the_startup_lock_ends_at_the_shortest_timeout(
    pg_engine: sa.Engine, settings: dict[str, str]
) -> None:
    def wait_for_the_startup_lock() -> None:
        with database_startup_lock(pg_engine):
            pass

    with ThreadPoolExecutor(max_workers=1) as pool:
        with database_startup_lock(pg_engine):
            _set_on_new_connections(pg_engine, **settings)
            started = time.monotonic()
            waiting = pool.submit(wait_for_the_startup_lock)
            with pytest.raises(sa.exc.OperationalError) as failure:
                waiting.result(timeout=10)
            assert failure.value.orig.pgcode == LOCK_NOT_AVAILABLE
            assert time.monotonic() - started >= 0.7


@pytest.mark.postgresql
def test_a_startup_lock_freed_at_the_timeout_is_held_with_session_settings_kept(
    pg_engine: sa.Engine,
) -> None:
    lock_id = {"lock_id": POSTGRES_MIGRATION_ADVISORY_LOCK_ID}
    with pg_engine.connect() as owner:
        owner.execute(sa.text("SELECT pg_advisory_xact_lock(:lock_id)"), lock_id)
        _set_on_new_connections(pg_engine, lock_timeout="200ms")
        with (
            counting(pg_engine, "SET LOCAL lock_timeout = '1ms'") as bounded,
            release_before_nth(pg_engine, owner, "pg_advisory_lock(", 1),
            database_startup_lock(pg_engine) as connection,
        ):
            assert connection is not None
            assert not connection.in_transaction()
            assert len(bounded) == 1
            assert (
                connection.execute(sa.text("SHOW lock_timeout")).scalar_one() == "200ms"
            )
            assert not owner.execute(
                sa.text("SELECT pg_try_advisory_lock(:lock_id)"), lock_id
            ).scalar_one()


@pytest.mark.postgresql
def test_postgresql_table_locks_go_through_the_lock_retry_helper(
    pg_engine: sa.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    migration = load_migration_module(MIGRATION)
    calls: list[tuple[str, str]] = []
    real = migration.run_ddl_with_lock_retry

    def recording(statement: str, *, table: str, **kwargs: Any) -> None:
        calls.append((statement, table))
        real(statement, table=table, **kwargs)

    monkeypatch.setattr(migration, "run_ddl_with_lock_retry", recording)
    _table(with_task_id=False).create(pg_engine)

    _run(pg_engine, "upgrade", migration=migration)
    assert calls == [
        ("ALTER TABLE tool_call_durations ADD COLUMN task_id INTEGER", TABLE)
    ]

    calls.clear()
    _run(pg_engine, "downgrade", migration=migration)
    assert calls == [
        (f"DROP INDEX {INDEX}", TABLE),
        ("ALTER TABLE tool_call_durations DROP COLUMN task_id", TABLE),
    ]
