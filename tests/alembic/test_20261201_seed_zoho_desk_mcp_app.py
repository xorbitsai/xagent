"""Tests for the hidden Zoho Desk connector seed migration."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, text


def _load_migration_module():
    migration_file = (
        Path(__file__).parent.parent.parent
        / "src/xagent/migrations/versions/20261201_seed_zoho_desk_mcp_app.py"
    )
    spec = importlib.util.spec_from_file_location(
        "seed_zoho_desk_migration", migration_file
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_APP_COLUMNS = """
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

_PROVIDER_COLUMNS = """
    id INTEGER PRIMARY KEY,
    provider_name VARCHAR(50) NOT NULL UNIQUE,
    name VARCHAR(100),
    client_id VARCHAR(500),
    client_secret VARCHAR(500),
    auth_url VARCHAR(500),
    token_url VARCHAR(500),
    redirect_uri VARCHAR(500),
    userinfo_url VARCHAR(500),
    user_id_path VARCHAR(100),
    email_path VARCHAR(100),
    default_scopes JSON
"""


def _create_tables(connection):
    connection.execute(text(f"CREATE TABLE public_mcp_apps ({_APP_COLUMNS})"))
    connection.execute(text(f"CREATE TABLE oauth_providers ({_PROVIDER_COLUMNS})"))


def _run(migration, connection, step: str):
    with patch.object(
        migration, "op", Operations(MigrationContext.configure(connection))
    ):
        getattr(migration, step)()


def _app(connection):
    return (
        connection.execute(
            text(
                "SELECT provider_name, transport, is_visible_in_connector, "
                "oauth_scopes, launch_config FROM public_mcp_apps "
                "WHERE app_id='zoho-desk'"
            )
        )
        .mappings()
        .one_or_none()
    )


def _provider(connection):
    return (
        connection.execute(
            text(
                "SELECT client_id, client_secret, auth_url, token_url "
                "FROM oauth_providers WHERE provider_name='zoho-desk'"
            )
        )
        .mappings()
        .one_or_none()
    )


def test_upgrade_inserts_a_hidden_app_and_a_blank_provider(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_tables(connection)
        _run(migration, connection, "upgrade")
        app = _app(connection)
        provider = _provider(connection)
    assert app["provider_name"] == "zoho-desk"
    assert app["transport"] == "oauth"
    assert app["is_visible_in_connector"] == 0
    launch = json.loads(app["launch_config"])
    assert launch["args"] == ["-m", "xagent.web.tools.mcp.zoho_desk"]
    assert launch["builtin_provenance"]["app_id"] == "zoho-desk"
    assert provider["client_id"] == ""
    assert provider["client_secret"] == ""
    assert provider["auth_url"] == "https://accounts.zoho.com/oauth/v2/auth"


def test_seed_rows_match_the_registry():
    from xagent.web.builtin_mcp_registry import (
        get_builtin_oauth_provider_rows,
        get_builtin_public_mcp_app_rows,
    )

    migration = _load_migration_module()
    assert migration.ROW == next(
        r for r in get_builtin_public_mcp_app_rows() if r["app_id"] == "zoho-desk"
    )
    assert migration.PROVIDER_ROW == next(
        r
        for r in get_builtin_oauth_provider_rows()
        if r["provider_name"] == "zoho-desk"
    )


def test_upgrade_is_idempotent_and_keeps_an_operator_provider(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_tables(connection)
        connection.execute(
            text(
                "INSERT INTO oauth_providers (provider_name, client_id, "
                "client_secret) VALUES ('zoho-desk', 'operator-id', 'operator-secret')"
            )
        )
        _run(migration, connection, "upgrade")
        _run(migration, connection, "upgrade")
        apps = connection.execute(
            text("SELECT COUNT(*) FROM public_mcp_apps WHERE app_id='zoho-desk'")
        ).scalar()
        provider = _provider(connection)
    assert apps == 1
    assert provider["client_id"] == "operator-id"


def test_upgrade_refuses_an_exact_app_id_row_without_provenance(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_tables(connection)
        connection.execute(
            text(
                "INSERT INTO public_mcp_apps (app_id, name, transport, "
                "launch_config) VALUES ('zoho-desk', 'Mine', 'stdio', '{}')"
            )
        )
        with pytest.raises(RuntimeError, match="builtin_provenance"):
            _run(migration, connection, "upgrade")


def test_downgrade_removes_the_seeded_app_and_keeps_the_provider(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_tables(connection)
        _run(migration, connection, "upgrade")
        _run(migration, connection, "downgrade")
        assert _app(connection) is None
        # Nothing durable says this migration created the provider row, so it
        # is never deleted; without the app row nothing uses it.
        assert _provider(connection)["client_id"] == ""

        # Upgrading again brings the app back next to the kept row.
        _run(migration, connection, "upgrade")
        assert _app(connection) is not None
        count = connection.execute(
            text("SELECT COUNT(*) FROM oauth_providers WHERE provider_name='zoho-desk'")
        ).scalar()
        assert count == 1


def test_downgrade_keeps_an_operator_provider_with_blank_credentials(tmp_path):
    # An operator-created row that keeps its client in the environment looks
    # blank in the table, like the seeded one, but carries its own settings.
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_tables(connection)
        connection.execute(
            text(
                "INSERT INTO oauth_providers (provider_name, client_id, "
                "client_secret, redirect_uri, default_scopes) VALUES "
                "('zoho-desk', '', '', "
                "'https://xagent.acme.example/api/auth/zoho-desk/callback', "
                '\'["Desk.tickets.READ", "Desk.tasks.READ"]\')'
            )
        )
        _run(migration, connection, "upgrade")
        _run(migration, connection, "downgrade")
        row = (
            connection.execute(
                text(
                    "SELECT client_id, client_secret, redirect_uri, default_scopes "
                    "FROM oauth_providers WHERE provider_name='zoho-desk'"
                )
            )
            .mappings()
            .one()
        )
    assert row["client_id"] == ""
    assert row["client_secret"] == ""
    assert row["redirect_uri"] == (
        "https://xagent.acme.example/api/auth/zoho-desk/callback"
    )
    assert json.loads(row["default_scopes"]) == ["Desk.tickets.READ", "Desk.tasks.READ"]


def test_upgrade_and_downgrade_no_op_without_tables(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _run(migration, connection, "upgrade")
        _run(migration, connection, "downgrade")
