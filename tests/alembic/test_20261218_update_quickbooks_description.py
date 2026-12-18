"""Tests for updating the QuickBooks connector's description."""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, text


def _load_migration_module():
    migration_file = (
        Path(__file__).parent.parent.parent
        / "src/xagent/migrations/versions/20261218_update_quickbooks_description.py"
    )
    spec = importlib.util.spec_from_file_location(
        "update_quickbooks_description_migration", migration_file
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _operations(connection):
    return Operations(MigrationContext.configure(connection))


def _create_table(
    connection, description: str | None, with_description_column: bool = True
):
    description_column = "description TEXT," if with_description_column else ""
    connection.execute(
        text(
            f"""
            CREATE TABLE public_mcp_apps (
                id INTEGER PRIMARY KEY,
                app_id VARCHAR(100) NOT NULL UNIQUE,
                {description_column}
                oauth_scopes JSON
            )
            """
        )
    )
    description_col = ", description" if with_description_column else ""
    description_val = ", :description" if with_description_column else ""
    connection.execute(
        text(
            f"INSERT INTO public_mcp_apps (app_id{description_col}) "
            f"VALUES ('quickbooks'{description_val})"
        ),
        {"description": description},
    )


def _description(connection):
    return connection.execute(
        text("SELECT description FROM public_mcp_apps WHERE app_id='quickbooks'")
    ).scalar()


def test_upgrade_updates_description(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection, description=migration.PREVIOUS_DESCRIPTION)
        with patch.object(migration, "op", _operations(connection)):
            migration.upgrade()
        assert _description(connection) == migration.CURRENT_DESCRIPTION


def test_upgrade_is_idempotent(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection, description=migration.PREVIOUS_DESCRIPTION)
        with patch.object(migration, "op", _operations(connection)):
            migration.upgrade()
            migration.upgrade()
        assert _description(connection) == migration.CURRENT_DESCRIPTION


def test_downgrade_restores_previous_description(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection, description=migration.PREVIOUS_DESCRIPTION)
        with patch.object(migration, "op", _operations(connection)):
            migration.upgrade()
            migration.downgrade()
        assert _description(connection) == migration.PREVIOUS_DESCRIPTION


def test_upgrade_preserves_admin_customized_description(tmp_path):
    """description is not in _BUILTIN_PROTECTED_FIELDS (admin_mcp.py), so an
    operator can have edited it via the admin PATCH endpoint. The migration
    must not clobber a value that no longer matches the last-known default.
    """
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    custom = "Our bookkeeping connector"
    with engine.begin() as connection:
        _create_table(connection, description=custom)
        with patch.object(migration, "op", _operations(connection)):
            migration.upgrade()
        assert _description(connection) == custom


def test_upgrade_preserves_null_description(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection, description=None)
        with patch.object(migration, "op", _operations(connection)):
            migration.upgrade()
        assert _description(connection) is None


def test_upgrade_without_description_column_is_a_noop(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(
            connection,
            description=migration.PREVIOUS_DESCRIPTION,
            with_description_column=False,
        )
        with patch.object(migration, "op", _operations(connection)):
            migration.upgrade()  # must not raise when description is missing
        columns = {
            c["name"] for c in sa.inspect(connection).get_columns("public_mcp_apps")
        }
        assert "description" not in columns


def test_upgrade_without_table_is_a_noop(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        with patch.object(migration, "op", _operations(connection)):
            migration.upgrade()  # must not raise when the table doesn't exist
        assert "public_mcp_apps" not in set(sa.inspect(connection).get_table_names())


def test_current_description_matches_registry_and_seed():
    from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app_rows

    migration = _load_migration_module()
    seed_file = (
        Path(__file__).parent.parent.parent
        / "src/xagent/migrations/versions/20261207_seed_quickbooks_mcp_app.py"
    )
    spec = importlib.util.spec_from_file_location(
        "seed_quickbooks_migration", seed_file
    )
    seed = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(seed)
    registry_row = next(
        r for r in get_builtin_public_mcp_app_rows() if r["app_id"] == migration.APP_ID
    )
    assert registry_row["description"] == migration.CURRENT_DESCRIPTION
    assert seed.ROW["description"] == migration.CURRENT_DESCRIPTION


def test_down_revision_matches_the_previous_head():
    migration = _load_migration_module()

    assert migration.down_revision == "20261217_tool_call_durations"


def _offline_context(dialect: str, output):
    return MigrationContext.configure(
        dialect_name=dialect,
        opts={"as_sql": True, "output_buffer": output},
    )


def test_offline_upgrade_renders_the_guarded_update(tmp_path):
    """``alembic upgrade --sql`` has no connection to inspect, so the guard is
    the statement itself: only the still-seeded description is rewritten."""
    import sqlite3
    from io import StringIO

    migration = _load_migration_module()
    output = StringIO()
    with Operations.context(_offline_context("sqlite", output)):
        migration.upgrade()

    sql = output.getvalue()
    assert "UPDATE public_mcp_apps SET description=" in sql
    assert migration.APP_ID in sql
    assert "%(" not in sql

    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE public_mcp_apps (app_id TEXT, description TEXT)")
    connection.executemany(
        "INSERT INTO public_mcp_apps VALUES (?, ?)",
        [
            ("quickbooks", migration.PREVIOUS_DESCRIPTION),
            ("quickbooks-custom", "untouched"),
            ("quickbooks", "Our bookkeeping connector"),
        ],
    )
    connection.executescript(sql)
    rows = connection.execute(
        "SELECT description FROM public_mcp_apps ORDER BY rowid"
    ).fetchall()
    connection.close()

    assert rows == [
        (migration.CURRENT_DESCRIPTION,),
        ("untouched",),
        ("Our bookkeeping connector",),
    ]


def test_offline_downgrade_renders_the_reverse_update(tmp_path):
    import sqlite3
    from io import StringIO

    migration = _load_migration_module()
    output = StringIO()
    with Operations.context(_offline_context("postgresql", output)):
        migration.downgrade()

    sql = output.getvalue()
    assert "UPDATE public_mcp_apps SET description=" in sql
    assert "%(" not in sql

    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE public_mcp_apps (app_id TEXT, description TEXT)")
    connection.execute(
        "INSERT INTO public_mcp_apps VALUES (?, ?)",
        (migration.APP_ID, migration.CURRENT_DESCRIPTION),
    )
    connection.executescript(sql)
    (description,) = connection.execute(
        "SELECT description FROM public_mcp_apps"
    ).fetchone()
    connection.close()

    assert description == migration.PREVIOUS_DESCRIPTION


def _alembic_config():
    from alembic.config import Config

    config = Config()
    config.set_main_option("sqlalchemy.url", "postgresql://user@localhost/db")
    config.set_main_option(
        "script_location",
        str(Path(__file__).parent.parent.parent / "src/xagent/migrations"),
    )
    return config


def test_incremental_offline_upgrade_renders_sql():
    """The documented ``--sql`` workflow renders this revision alone, from its
    predecessor, instead of failing on the un-inspectable mock connection."""
    from contextlib import redirect_stdout
    from io import StringIO

    from alembic import command

    migration = _load_migration_module()
    output = StringIO()
    with redirect_stdout(output):
        command.upgrade(
            _alembic_config(),
            f"{migration.down_revision}:{migration.revision}",
            sql=True,
        )

    sql = output.getvalue()
    assert f"Running upgrade {migration.down_revision} -> {migration.revision}" in sql
    assert "UPDATE public_mcp_apps SET description=" in sql


def test_incremental_offline_downgrade_renders_sql():
    from contextlib import redirect_stdout
    from io import StringIO

    from alembic import command

    migration = _load_migration_module()
    output = StringIO()
    with redirect_stdout(output):
        command.downgrade(
            _alembic_config(),
            f"{migration.revision}:{migration.down_revision}",
            sql=True,
        )

    sql = output.getvalue()
    assert f"Running downgrade {migration.revision} -> {migration.down_revision}" in sql
    assert "UPDATE public_mcp_apps SET description=" in sql
