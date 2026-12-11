"""Tests for adding the instagram_manage_insights Instagram scope."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, text

from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app_rows

_ENV_VARS = (
    "META_INSTAGRAM_CONFIG_ID",
    "META_CONFIG_ID",
    "XAGENT_INSTAGRAM_AUTH_BACKEND",
)
_PREVIOUS = [
    "pages_show_list",
    "pages_read_engagement",
    "instagram_basic",
    "instagram_content_publish",
]


def _load_migration_module():
    migration_file = (
        Path(__file__).parent.parent.parent
        / "src/xagent/migrations/versions/20261211_add_instagram_insights_scope.py"
    )
    spec = importlib.util.spec_from_file_location(
        "add_instagram_insights_scope_migration", migration_file
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def connection(tmp_path, monkeypatch):
    for env_var in _ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE public_mcp_apps (id INTEGER PRIMARY KEY, "
                "app_id VARCHAR(100) NOT NULL UNIQUE, oauth_scopes JSON)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO public_mcp_apps (app_id, oauth_scopes) VALUES "
                "('instagram', :ig), ('facebook', :fb)"
            ),
            {"ig": json.dumps(_PREVIOUS), "fb": json.dumps(["pages_show_list"])},
        )
        conn.execute(
            text(
                "CREATE TABLE user_oauth (id INTEGER PRIMARY KEY, "
                "user_id INTEGER NOT NULL, provider VARCHAR(50) NOT NULL, "
                "access_token VARCHAR NOT NULL, token_type VARCHAR(50))"
            )
        )
        conn.execute(
            text(
                "INSERT INTO user_oauth (user_id, provider, access_token) VALUES "
                # token_type NULL: rows written before the column was used.
                "(1, 'instagram', 'old-instagram-token'), "
                "(1, 'facebook', 'old-facebook-token')"
            )
        )
        yield conn


def _run(connection, step):
    migration = _load_migration_module()
    with patch.object(
        migration, "op", Operations(MigrationContext.configure(connection))
    ):
        getattr(migration, step)()


def _scopes(connection, app_id="instagram"):
    value = connection.execute(
        text("SELECT oauth_scopes FROM public_mcp_apps WHERE app_id = :a"),
        {"a": app_id},
    ).scalar_one()
    return json.loads(value) if isinstance(value, str) else value


def _tokens(connection):
    return dict(
        connection.execute(
            text(
                "SELECT provider, access_token FROM user_oauth "
                "WHERE token_type IS NULL OR token_type != 'composio'"
            )
        ).all()
    )


def test_upgrade_matches_the_registry(connection):
    _run(connection, "upgrade")

    registry = {row["app_id"]: row for row in get_builtin_public_mcp_app_rows()}
    assert _scopes(connection) == registry["instagram"]["oauth_scopes"]
    assert "instagram_manage_insights" in _scopes(connection)
    assert _scopes(connection, "facebook") == ["pages_show_list"]


def test_upgrade_is_idempotent(connection):
    _run(connection, "upgrade")
    _run(connection, "upgrade")

    assert _scopes(connection) == [*_PREVIOUS, "instagram_manage_insights"]


def test_upgrade_clears_instagram_grants_when_scopes_come_from_the_registry(
    connection,
):
    _run(connection, "upgrade")

    assert _tokens(connection) == {
        "instagram": "",
        "facebook": "old-facebook-token",
    }


@pytest.mark.parametrize(
    "env_var, value",
    [
        ("META_INSTAGRAM_CONFIG_ID", "2411406349598886"),
        ("META_CONFIG_ID", "shared-config"),
        ("XAGENT_INSTAGRAM_AUTH_BACKEND", "composio"),
    ],
)
def test_upgrade_keeps_grants_when_scopes_come_from_elsewhere(
    connection, monkeypatch, caplog, env_var, value
):
    """A reconnect would land on the same permissions; say what to change."""
    monkeypatch.setenv(env_var, value)

    _run(connection, "upgrade")

    assert _tokens(connection)["instagram"] == "old-instagram-token"
    assert "instagram_manage_insights" in _scopes(connection)
    assert env_var in caplog.text


def test_downgrade_restores_the_previous_scopes(connection):
    _run(connection, "upgrade")
    _run(connection, "downgrade")

    assert _scopes(connection) == _PREVIOUS


def test_upgrade_keeps_composio_backed_instagram_rows(connection):
    """Their token is Composio's account id; clearing it orphans the account."""
    connection.execute(
        text(
            "INSERT INTO user_oauth (user_id, provider, access_token, token_type) "
            "VALUES (2, 'instagram', 'ca_composio_account', 'composio'), "
            "(3, 'instagram', 'native-token', 'bearer')"
        )
    )

    _run(connection, "upgrade")

    rows = dict(
        connection.execute(
            text(
                "SELECT user_id, access_token FROM user_oauth "
                "WHERE provider = 'instagram'"
            )
        ).all()
    )
    assert rows == {1: "", 2: "ca_composio_account", 3: ""}


def test_upgrade_clears_grants_in_a_table_without_token_type(tmp_path, monkeypatch):
    for env_var in _ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE user_oauth (id INTEGER PRIMARY KEY, "
                "provider VARCHAR(50) NOT NULL, access_token VARCHAR NOT NULL)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO user_oauth (provider, access_token) "
                "VALUES ('instagram', 't')"
            )
        )
        _run(conn, "upgrade")
        token = conn.execute(text("SELECT access_token FROM user_oauth")).scalar_one()
        assert token == ""


def test_composio_backend_wins_over_a_login_configuration(
    connection, monkeypatch, caplog
):
    """US sets both; its new connections go through Composio."""
    monkeypatch.setenv("META_INSTAGRAM_CONFIG_ID", "2411406349598886")
    monkeypatch.setenv("XAGENT_INSTAGRAM_AUTH_BACKEND", " Composio ")

    _run(connection, "upgrade")

    assert "instagram_business_manage_insights" in caplog.text
    assert _tokens(connection)["instagram"] == "old-instagram-token"


def test_upgrade_leaves_bare_meta_grants_alone(connection):
    """A bare meta grant also serves Facebook and Meta Ads; reconnecting
    Instagram supersedes it for Instagram."""
    connection.execute(
        text(
            "INSERT INTO user_oauth (user_id, provider, access_token) "
            "VALUES (4, 'meta', 'bare-meta-token')"
        )
    )

    _run(connection, "upgrade")

    assert _tokens(connection)["meta"] == "bare-meta-token"
