from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from tests.migrations.test_20260905_add_task_execution_events import (
    engine as engine_fixture,
)
from tests.shared.postgres_disposable import load_migration_module
from xagent.web.models.task_execution_event import TaskExecutionBlob

engine = engine_fixture
migration = load_migration_module(
    Path(__file__).parents[2]
    / "src/xagent/migrations/versions/20261228_execution_blobs.py"
)


def test_event_blobs_upgrade_and_cascade(engine):
    with engine.begin() as conn, Operations.context(MigrationContext.configure(conn)):
        conn.exec_driver_sql("CREATE TABLE tasks (id INTEGER PRIMARY KEY)")
        pk = "SERIAL" if engine.dialect.name == "postgresql" else "INTEGER"
        conn.exec_driver_sql(
            f"CREATE TABLE task_execution_events (id {pk} PRIMARY KEY)"
        )
        conn.exec_driver_sql("INSERT INTO task_execution_events DEFAULT VALUES")
        migration.upgrade()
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
        assert conn.scalar(sa.text("SELECT id FROM task_execution_events")) == 1
        assert not sa.inspect(conn).has_table("task_execution_blobs")
