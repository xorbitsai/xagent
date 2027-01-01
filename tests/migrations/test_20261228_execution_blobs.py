from io import StringIO
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.migration import MigrationContext
from alembic.operations import Operations

from tests.migrations.test_20260905_add_task_execution_events import (
    engine as engine_fixture,
)
from tests.shared.postgres_disposable import load_migration_module
from xagent.db.config import create_alembic_config
from xagent.web.models import TaskExecutionBlob
from xagent.web.models.database import Base

engine = engine_fixture
migration = load_migration_module(
    Path(__file__).parents[2]
    / "src/xagent/migrations/versions/20261228_execution_blobs.py"
)


def _assert_blob_schema(conn):
    inspector = sa.inspect(conn)
    table = TaskExecutionBlob.__table__
    columns = {c["name"]: c for c in inspector.get_columns(table.name)}
    assert set(columns) == set(table.columns.keys())
    assert inspector.get_pk_constraint(table.name)["constrained_columns"] == list(
        table.primary_key.columns.keys()
    )
    (fk,) = inspector.get_foreign_keys(table.name)
    assert fk["referred_table"] == "tasks" and fk["options"]["ondelete"] == "CASCADE"
    assert columns["payload"]["nullable"] is False
    assert columns["payload_bytes"]["nullable"] is False
    assert isinstance(columns["payload_bytes"]["type"], sa.BigInteger)
    if conn.dialect.name == "postgresql":
        assert isinstance(columns["payload"]["type"], sa.dialects.postgresql.JSONB)


def test_event_blobs_upgrade_and_cascade(engine):
    with (
        engine.connect() as conn,
        Operations.context(context := MigrationContext.configure(conn)),
        context.begin_transaction(),
    ):
        conn.exec_driver_sql("CREATE TABLE tasks (id INTEGER PRIMARY KEY)")
        pk = "SERIAL" if engine.dialect.name == "postgresql" else "INTEGER"
        conn.exec_driver_sql(
            f"CREATE TABLE task_execution_events (id {pk} PRIMARY KEY)"
        )
        conn.exec_driver_sql("INSERT INTO task_execution_events DEFAULT VALUES")
        migration.upgrade()
        _assert_blob_schema(conn)
        if engine.dialect.name == "postgresql":
            assert isinstance(
                sa.inspect(conn).get_columns("task_execution_events")[0]["type"],
                sa.BigInteger,
            )
            assert (
                conn.scalar(
                    sa.text(
                        "SELECT max_value FROM pg_sequences WHERE sequencename='task_execution_events_id_seq'"
                    )
                )
                == 2**63 - 1
            )
        assert (
            conn.exec_driver_sql(
                "INSERT INTO task_execution_events DEFAULT VALUES RETURNING id"
            ).scalar_one()
            == 2
        )
        conn.exec_driver_sql("INSERT INTO tasks VALUES (1)")
        conn.execute(
            sa.insert(TaskExecutionBlob).values(
                task_id=1, kind="message", content_hash="a", payload={}, payload_bytes=2
            )
        )
        with pytest.raises(RuntimeError, match="live execution blobs"):
            migration.downgrade()
        conn.exec_driver_sql("DELETE FROM tasks")
        migration.downgrade()
        assert conn.exec_driver_sql(
            "SELECT id FROM task_execution_events ORDER BY id"
        ).scalars().all() == [1, 2]
        assert not sa.inspect(conn).has_table("task_execution_blobs")


def test_metadata_first_upgrade(engine):
    Base.metadata.create_all(engine)
    with (
        engine.connect() as conn,
        Operations.context(context := MigrationContext.configure(conn)),
        context.begin_transaction(),
    ):
        migration.upgrade()
        _assert_blob_schema(conn)


@pytest.mark.parametrize("with_tasks", [False, True])
def test_alembic_round_trip_without_event_table(engine, with_tasks):
    config = create_alembic_config(engine)
    with engine.connect() as conn:
        if with_tasks:
            conn.exec_driver_sql("CREATE TABLE tasks (id INTEGER PRIMARY KEY)")
        config.attributes["connection"] = conn
        command.stamp(config, migration.down_revision)
        conn.commit()
        command.upgrade(config, migration.revision)
        conn.commit()
        assert sa.inspect(conn).has_table("task_execution_blobs") is with_tasks
        if with_tasks:
            _assert_blob_schema(conn)
        conn.rollback()
        command.downgrade(config, migration.down_revision)
        conn.commit()
        assert not sa.inspect(conn).has_table("task_execution_blobs")


@pytest.mark.parametrize("dialect", ["sqlite", "postgresql"])
def test_offline_upgrade_and_downgrade_guard(dialect):
    output = StringIO()
    context = MigrationContext.configure(
        dialect_name=dialect, opts={"as_sql": True, "output_buffer": output}
    )
    with Operations.context(context):
        migration.upgrade()
        with pytest.raises(RuntimeError, match="online connection"):
            migration.downgrade()
    sql = output.getvalue()
    assert "CREATE TABLE task_execution_blobs" in sql
    assert ("ALTER SEQUENCE task_execution_events_id_seq AS bigint" in sql) == (
        dialect == "postgresql"
    )
    if dialect == "postgresql":
        assert sql.index("SET LOCAL lock_timeout = '5s'") < sql.index("ALTER TABLE")
        assert (
            sql.index("ALTER SEQUENCE")
            < sql.index("CREATE TABLE task_execution_blobs")
            < sql.index("SET LOCAL lock_timeout TO DEFAULT")
        )
    assert "DROP TABLE" not in sql


@pytest.mark.postgresql
def test_postgres_atomic_ddl_and_retry(monkeypatch):
    from tests.shared.postgres_disposable import disposable_database_factory

    monkeypatch.setattr(migration, "_LOCK_TIMEOUT", "100ms")
    waits = []
    monkeypatch.setattr(migration, "sleep", waits.append)
    with disposable_database_factory("blob_locks") as make:
        db = make("atomic")
        with db.begin() as conn:
            conn.exec_driver_sql("CREATE TABLE tasks (id INTEGER PRIMARY KEY)")
            conn.exec_driver_sql("INSERT INTO tasks VALUES (1)")
            conn.exec_driver_sql(
                "CREATE TABLE task_execution_events (id SERIAL PRIMARY KEY)"
            )

        def run(change):
            with (
                db.begin() as conn,
                Operations.context(MigrationContext.configure(conn)),
            ):
                change()

        def check(expected, has_blobs):
            with db.connect() as conn:
                assert (
                    conn.exec_driver_sql(
                        "SELECT atttypid::regtype::text FROM pg_attribute WHERE attrelid='task_execution_events'::regclass AND attname='id'"
                    ).scalar_one()
                    == expected
                )
                assert (
                    conn.exec_driver_sql(
                        "SELECT seqtypid::regtype::text FROM pg_sequence WHERE seqrelid='task_execution_events_id_seq'::regclass"
                    ).scalar_one()
                    == expected
                )
                assert sa.inspect(conn).has_table("task_execution_blobs") is has_blobs

        for change, expected in [
            (migration.upgrade, "integer"),
            (migration.downgrade, "bigint"),
        ]:
            with db.connect() as blocker:
                blocker.exec_driver_sql("UPDATE tasks SET id = id")
                waits.clear()
                with pytest.raises(RuntimeError, match="Could not lock"):
                    run(change)
                assert waits == [2, 4]
                check(expected, change is migration.downgrade)
                monkeypatch.setattr(migration, "sleep", lambda _: blocker.rollback())
                run(change)
                monkeypatch.setattr(migration, "sleep", waits.append)
            with db.connect() as reader:
                reader.exec_driver_sql("SELECT id FROM task_execution_events")
                # A redundant ALTER would block on the reader.
                run(change)
            check(
                "bigint" if change is migration.upgrade else "integer",
                change is migration.upgrade,
            )
