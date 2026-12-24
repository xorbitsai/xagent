"""Tests for the QuickBooks (Composio OAuth) connector seed migration."""

import importlib.util
import json
import logging
from pathlib import Path
from unittest.mock import patch

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, text


def _load_migration_module():
    migration_file = (
        Path(__file__).parent.parent.parent
        / "src/xagent/migrations/versions/20261207_seed_quickbooks_mcp_app.py"
    )
    spec = importlib.util.spec_from_file_location(
        "seed_quickbooks_migration", migration_file
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_COLUMNS = """
    id INTEGER PRIMARY KEY,
    app_id VARCHAR(100) NOT NULL UNIQUE,
    name VARCHAR(200) NOT NULL,
    description TEXT,
    icon VARCHAR(1000),
    transport VARCHAR(50) NOT NULL DEFAULT 'oauth',
    provider_name VARCHAR(50),
    category VARCHAR(100),
    oauth_scopes JSON,
    is_visible_in_connector BOOLEAN NOT NULL DEFAULT 1,
    launch_config JSON
"""


def _create_table(connection, columns: str = _COLUMNS):
    connection.execute(text(f"CREATE TABLE public_mcp_apps ({columns})"))


def _app_ids(connection):
    return set(connection.execute(text("SELECT app_id FROM public_mcp_apps")).scalars())


def _insert_custom(connection, *, app_id: str, name: str):
    connection.execute(
        text(
            "INSERT INTO public_mcp_apps (app_id, name, transport, "
            "is_visible_in_connector, launch_config) "
            "VALUES (:app_id, :name, 'stdio', 0, :launch)"
        ),
        {
            "app_id": app_id,
            "name": name,
            "launch": json.dumps({"command": "operator-cmd"}),
        },
    )


def _upgrade(migration, connection):
    with patch.object(
        migration, "op", Operations(MigrationContext.configure(connection))
    ):
        migration.upgrade()


def _downgrade(migration, connection):
    with patch.object(
        migration, "op", Operations(MigrationContext.configure(connection))
    ):
        migration.downgrade()


def test_upgrade_inserts_the_row(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection)
        _upgrade(migration, connection)
        row = (
            connection.execute(
                text(
                    "SELECT name, transport, provider_name, is_visible_in_connector, "
                    "launch_config FROM public_mcp_apps WHERE app_id='quickbooks'"
                )
            )
            .mappings()
            .one()
        )
    assert row["name"] == "QuickBooks"
    assert row["transport"] == "oauth"
    assert row["provider_name"] == "quickbooks"
    assert row["is_visible_in_connector"] == 1
    launch = json.loads(row["launch_config"])
    assert launch == {
        "command": "python",
        "args": ["-m", "xagent.web.tools.mcp.quickbooks"],
        "builtin_provenance": {
            "registry": "xagent",
            "app_id": "quickbooks",
            "version": 1,
        },
    }


def test_upgrade_creates_no_provider_row(tmp_path):
    """QuickBooks has no native client: nothing is seeded in oauth_providers."""
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection)
        connection.execute(text("CREATE TABLE oauth_providers (provider_name TEXT)"))
        _upgrade(migration, connection)
        providers = connection.execute(text("SELECT * FROM oauth_providers")).all()
    assert providers == []


def test_seed_row_matches_registry():
    from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app_rows

    migration = _load_migration_module()
    (registry_row,) = [
        r for r in get_builtin_public_mcp_app_rows() if r["app_id"] == "quickbooks"
    ]
    from xagent.web.mcp_apps import _app_to_dict
    from xagent.web.models.public_mcp import PublicMCPApp

    # The frozen seed advertised writes. Only its display copy has changed.
    assert {**migration.ROW, "description": registry_row["description"]} == registry_row
    assert "Create customers and invoices" in registry_row["description"]
    row = PublicMCPApp(**migration.ROW)
    assert _app_to_dict(row)["description"] == registry_row["description"]
    row.description = (
        "Connect to QuickBooks Online to view company details, query customers, "
        "invoices and bills, and run reports such as a balance sheet or profit and loss. "
        "New connections are read-only."
    )
    assert _app_to_dict(row)["description"] == registry_row["description"]
    row.description = "Custom company instructions"
    assert _app_to_dict(row)["description"] == row.description


def test_seed_row_classifies_builtin_oauth():
    from xagent.web.mcp_apps import classify_app_auth

    migration = _load_migration_module()
    assert (
        classify_app_auth(migration.ROW["transport"], migration.ROW["launch_config"])
        == "builtin_oauth"
    )


def test_upgrade_is_idempotent(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection)
        _upgrade(migration, connection)
        _upgrade(migration, connection)
        count = connection.execute(
            text("SELECT COUNT(*) FROM public_mcp_apps WHERE app_id='quickbooks'")
        ).scalar()
    assert count == 1


def test_missing_launch_config_column_fails_loudly(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(
            connection,
            "id INTEGER PRIMARY KEY, app_id VARCHAR(100), name VARCHAR(200)",
        )
        with pytest.raises(RuntimeError, match="launch_config"):
            _upgrade(migration, connection)


def test_upgrade_refuses_an_exact_app_id_row_without_provenance(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection)
        _insert_custom(connection, app_id="quickbooks", name="Operator QuickBooks")
        with pytest.raises(RuntimeError, match="builtin_provenance"):
            _upgrade(migration, connection)


def test_normalized_identity_collision_skips_the_seed(tmp_path, caplog):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection)
        _insert_custom(connection, app_id="QuickBooks ", name="Books")
        with caplog.at_level(logging.WARNING):
            _upgrade(migration, connection)
        assert _app_ids(connection) == {"QuickBooks "}
    assert any("collides" in r.getMessage() for r in caplog.records)


def test_downgrade_removes_only_the_seeded_row(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection)
        _upgrade(migration, connection)
        _downgrade(migration, connection)
        assert "quickbooks" not in _app_ids(connection)
        _insert_custom(connection, app_id="quickbooks", name="Operator QuickBooks")
        _downgrade(migration, connection)
        assert "quickbooks" in _app_ids(connection)


def test_upgrade_and_downgrade_no_op_without_table(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _upgrade(migration, connection)
        _downgrade(migration, connection)
