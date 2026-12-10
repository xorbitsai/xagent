"""Migration tests for the kb_web_recrawl_schedules table."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_migration_creates_and_drops_the_table(tmp_path):
    import importlib

    migration = importlib.import_module(
        "xagent.migrations.versions.20261209_add_kb_web_recrawl_schedules"
    )
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'm.db'}")
    metadata = sa.MetaData()
    sa.Table("users", metadata, sa.Column("id", sa.Integer, primary_key=True))
    sa.Table(
        "background_jobs", metadata, sa.Column("id", sa.String(36), primary_key=True)
    )
    metadata.create_all(engine)
    with (
        engine.begin() as connection,
        Operations.context(MigrationContext.configure(connection)),
    ):
        migration.upgrade()
        migration.upgrade()
        inspector = sa.inspect(connection)
        columns = {c["name"]: c["type"] for c in inspector.get_columns(migration.TABLE)}
        assert isinstance(columns["start_url"], sa.Text)
        assert [
            u["column_names"] for u in inspector.get_unique_constraints(migration.TABLE)
        ] == [["collection"]]
        migration.downgrade()
        assert not sa.inspect(connection).has_table(migration.TABLE)


def test_migration_rerun_finishes_indexes_a_failed_run_left_out(tmp_path):
    import importlib

    migration = importlib.import_module(
        "xagent.migrations.versions.20261209_add_kb_web_recrawl_schedules"
    )
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'r.db'}")
    metadata = sa.MetaData()
    sa.Table("users", metadata, sa.Column("id", sa.Integer, primary_key=True))
    sa.Table(
        "background_jobs", metadata, sa.Column("id", sa.String(36), primary_key=True)
    )
    metadata.create_all(engine)
    with (
        engine.begin() as connection,
        Operations.context(MigrationContext.configure(connection)),
    ):
        migration.upgrade()
        # A run that stopped after the table and the first index.
        Operations(MigrationContext.configure(connection)).drop_index(
            migration.DUE_INDEX, table_name=migration.TABLE
        )
        migration.upgrade()
        names = {
            ix["name"] for ix in sa.inspect(connection).get_indexes(migration.TABLE)
        }
        assert {migration.ID_INDEX, migration.DUE_INDEX} <= names

        Operations(MigrationContext.configure(connection)).drop_index(
            migration.ID_INDEX, table_name=migration.TABLE
        )
        migration.downgrade()
        assert not sa.inspect(connection).has_table(migration.TABLE)


@pytest.mark.skipif(shutil.which("bash") is None, reason="requires bash")
def test_migration_chain_has_a_single_head():
    # Pin the script to this interpreter instead of its default `uv run`.
    env = {**os.environ, "ALEMBIC_CHECK_PYTHON": sys.executable}
    done = subprocess.run(
        ["bash", "scripts/check_alembic_heads.sh"],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def _load_migration():
    import importlib

    return importlib.import_module(
        "xagent.migrations.versions.20261209_add_kb_web_recrawl_schedules"
    )


def test_postgresql_ddl_runs_through_the_lock_retry(tmp_path, monkeypatch):
    migration = _load_migration()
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

    statements = [call["statement"] for call in calls]
    assert statements[0].startswith("CREATE TABLE kb_web_recrawl_schedules")
    assert "REFERENCES users (id) ON DELETE CASCADE" in statements[0]
    assert "REFERENCES background_jobs (id) ON DELETE SET NULL" in statements[0]
    assert [s.split(" ON ")[0] for s in statements[1:]] == [
        f"CREATE INDEX {migration.ID_INDEX}",
        f"CREATE INDEX {migration.DUE_INDEX}",
    ]
    assert all(call["table"] == migration.TABLE for call in calls)
    assert all(call["lock_timeout"] == "5s" for call in calls)


def test_offline_postgresql_sql_sets_and_resets_the_lock_timeout():
    import io

    migration = _load_migration()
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
