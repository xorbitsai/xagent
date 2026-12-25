"""Both Slack OAuth entry points must request member lookup scopes."""

import json
from importlib import import_module
from unittest.mock import patch

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from xagent.web.builtin_mcp_registry import (
    get_builtin_oauth_provider_rows,
    get_builtin_public_mcp_app,
    seed_builtin_oauth_and_public_mcp_apps,
)

OLD = import_module("xagent.migrations.versions.20260825_add_slack_channels_join_scope")
REQUIRED = ["users:read", "users:read.email"]


def test_slack_registry_requests_user_scopes():
    app = get_builtin_public_mcp_app("slack")
    assert app is not None
    provider = next(
        p for p in get_builtin_oauth_provider_rows() if p["provider_name"] == "slack"
    )
    assert (
        app["oauth_scopes"]
        == provider["default_scopes"]
        == OLD.CURRENT_SCOPES + REQUIRED
    )


@pytest.mark.parametrize(
    "custom",
    [
        [],
        ["custom:read"],
        ["users:read", "extra"],
        OLD.CURRENT_SCOPES,
        OLD.CURRENT_SCOPES + ["users:read"],
        OLD.CURRENT_SCOPES + REQUIRED,
        OLD.PREVIOUS_SCOPES + ["channels:join"],
    ],
)
def test_upgrade_and_downgrade(custom):
    migration = import_module("xagent.migrations.versions.20261222_slack_user_scopes")
    metadata = sa.MetaData()
    app = sa.Table(
        "public_mcp_apps",
        metadata,
        sa.Column("app_id", sa.String),
        sa.Column("oauth_scopes", sa.JSON),
    )
    provider = sa.Table(
        "oauth_providers",
        metadata,
        sa.Column("provider_name", sa.String),
        sa.Column("default_scopes", sa.JSON),
    )
    with (
        sa.create_engine("sqlite://").begin() as conn,
        patch.object(migration, "op", Operations(MigrationContext.configure(conn))),
    ):
        migration.upgrade()
        metadata.create_all(conn)
        conn.execute(
            app.insert().values(app_id="slack", oauth_scopes=OLD.CURRENT_SCOPES)
        )
        conn.execute(
            provider.insert(),
            [
                dict(provider_name="slack", default_scopes=custom),
                dict(provider_name="other", default_scopes=["extra"]),
            ],
        )
        read = sa.select(provider.c.default_scopes).where(
            provider.c.provider_name == "slack"
        )
        for _ in range(2):
            migration.upgrade()
            assert (
                conn.scalar(sa.select(app.c.oauth_scopes))
                == OLD.CURRENT_SCOPES + REQUIRED
            )
            if set(custom) == set(OLD.CURRENT_SCOPES):
                assert conn.scalar(read) == custom + REQUIRED
            else:
                assert conn.scalar(read) == custom
        migration.downgrade()
        assert conn.scalar(sa.select(app.c.oauth_scopes)) == OLD.CURRENT_SCOPES
        assert conn.scalar(read) == custom
        assert conn.scalar(
            sa.select(provider.c.default_scopes).where(
                provider.c.provider_name == "other"
            )
        ) == ["extra"]


@pytest.mark.parametrize("raw", [None, "null"])
def test_provider_raw_null_survives_round_trip(raw):
    """An admin clear is JSON null. Only SQL NULL means uninitialized."""
    migration = import_module("xagent.migrations.versions.20261222_slack_user_scopes")
    with (
        sa.create_engine("sqlite://").begin() as conn,
        patch.object(migration, "op", Operations(MigrationContext.configure(conn))),
    ):
        conn.exec_driver_sql(
            "CREATE TABLE oauth_providers (provider_name TEXT, default_scopes JSON)"
        )
        conn.execute(
            sa.text("INSERT INTO oauth_providers VALUES ('slack', :raw)"), {"raw": raw}
        )
        read = sa.text(
            "SELECT CAST(default_scopes AS TEXT) FROM oauth_providers WHERE provider_name='slack'"
        )
        for _ in range(2):
            migration.upgrade()
            stored = conn.execute(read).scalar_one()
            if raw is None:
                assert json.loads(stored) == OLD.CURRENT_SCOPES + REQUIRED
            else:
                assert stored == "null"
        migration.downgrade()
        assert conn.execute(read).scalar_one() == raw


def test_malformed_provider_does_not_block_upgrade():
    migration = import_module("xagent.migrations.versions.20261222_slack_user_scopes")
    with (
        sa.create_engine("sqlite://").begin() as conn,
        patch.object(migration, "op", Operations(MigrationContext.configure(conn))),
    ):
        conn.exec_driver_sql(
            "CREATE TABLE oauth_providers (provider_name TEXT, default_scopes JSON)"
        )
        conn.exec_driver_sql("INSERT INTO oauth_providers VALUES ('slack', 'invalid')")
        migration.upgrade()
        assert (
            conn.scalar(sa.text("SELECT default_scopes FROM oauth_providers"))
            == "invalid"
        )


@pytest.mark.parametrize("change", ["replaced", "reordered", "edited"])
def test_downgrade_skips_superseded_provider(change):
    migration = import_module("xagent.migrations.versions.20261222_slack_user_scopes")
    with (
        sa.create_engine("sqlite://").begin() as conn,
        patch.object(migration, "op", Operations(MigrationContext.configure(conn))),
    ):
        provider = sa.Table(
            "oauth_providers",
            sa.MetaData(),
            sa.Column("id", sa.Integer, primary_key=True),
            sa.Column("provider_name", sa.String),
            sa.Column("default_scopes", sa.JSON),
        )
        provider.create(conn)
        conn.execute(
            provider.insert().values(
                id=1, provider_name="slack", default_scopes=OLD.CURRENT_SCOPES
            )
        )
        migration.upgrade()
        scopes = OLD.CURRENT_SCOPES + REQUIRED
        if change == "replaced":
            conn.execute(provider.delete())
            conn.execute(
                provider.insert().values(
                    id=2, provider_name="slack", default_scopes=scopes
                )
            )
        else:
            scopes = scopes[::-1] if change == "reordered" else scopes + ["custom:read"]
            conn.execute(provider.update().values(default_scopes=scopes))
        migration.downgrade()
        assert conn.scalar(sa.select(provider.c.default_scopes)) == scopes


@pytest.mark.parametrize("preconfigured", [False, True])
def test_fresh_seed_only_owns_rows_it_inserts(preconfigured):
    migration = import_module("xagent.migrations.versions.20261222_slack_user_scopes")
    with (
        sa.create_engine("sqlite://").begin() as conn,
        patch.object(migration, "op", Operations(MigrationContext.configure(conn))),
    ):
        conn.exec_driver_sql(
            "CREATE TABLE oauth_providers (id INTEGER PRIMARY KEY, provider_name TEXT, default_scopes JSON)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE public_mcp_apps (id INTEGER PRIMARY KEY, app_id TEXT, oauth_scopes JSON, is_visible_in_connector BOOLEAN)"
        )
        provider = sa.table(
            "oauth_providers",
            sa.column("provider_name"),
            sa.column("default_scopes", sa.JSON),
        )
        current = OLD.CURRENT_SCOPES + REQUIRED
        if preconfigured:
            conn.execute(
                provider.insert().values(provider_name="slack", default_scopes=current)
            )
        # Empty databases are stamped at head, without running upgrade().
        seed_builtin_oauth_and_public_mcp_apps(conn)
        seed_builtin_oauth_and_public_mcp_apps(conn)
        read = sa.select(provider.c.default_scopes).where(
            provider.c.provider_name == "slack"
        )
        app = sa.text(
            "SELECT oauth_scopes FROM public_mcp_apps WHERE app_id='slack'"
        ).columns(oauth_scopes=sa.JSON)
        assert conn.scalar(read) == current
        assert conn.scalar(app) == current
        migration.downgrade()
        assert conn.scalar(read) == (current if preconfigured else OLD.CURRENT_SCOPES)
        assert conn.scalar(app) == OLD.CURRENT_SCOPES


def test_downgrade_does_not_overwrite_an_intervening_edit():
    """SQLite ignores FOR UPDATE. Simulate an edit between read and write."""
    migration = import_module("xagent.migrations.versions.20261222_slack_user_scopes")
    with (
        sa.create_engine("sqlite://").begin() as conn,
        patch.object(migration, "op", Operations(MigrationContext.configure(conn))),
    ):
        conn.exec_driver_sql(
            "CREATE TABLE oauth_providers (id INTEGER PRIMARY KEY, provider_name TEXT, default_scopes JSON)"
        )
        conn.exec_driver_sql(
            "INSERT INTO oauth_providers(provider_name) VALUES ('slack')"
        )
        migration.upgrade()

        @sa.event.listens_for(conn, "before_cursor_execute")
        def change_scopes(
            connection, cursor, statement, parameters, context, executemany
        ):
            if statement.startswith("UPDATE oauth_providers"):
                cursor.execute(
                    """UPDATE oauth_providers SET default_scopes='["custom:read"]'"""
                )

        migration.downgrade()
        assert (
            conn.scalar(sa.text("SELECT default_scopes FROM oauth_providers"))
            == '["custom:read"]'
        )


def test_slack_upgrade_keeps_intervening_revisions():
    """Upgrading to Slack from the old branch point must run both main revisions."""
    from alembic import command

    from xagent.db.config import create_alembic_config

    migration = import_module("xagent.migrations.versions.20261222_slack_user_scopes")
    engine = sa.create_engine("sqlite://")
    config = create_alembic_config(engine)
    with engine.connect() as conn:
        config.attributes["connection"] = conn
        conn.exec_driver_sql("CREATE TABLE user_oauth (id INTEGER PRIMARY KEY)")
        conn.exec_driver_sql(
            "CREATE TABLE tool_call_durations (id INTEGER PRIMARY KEY)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE oauth_providers (provider_name TEXT, default_scopes JSON)"
        )
        conn.execute(
            sa.text("INSERT INTO oauth_providers VALUES ('slack', :scopes)"),
            {"scopes": json.dumps(OLD.CURRENT_SCOPES)},
        )
        conn.commit()
        command.stamp(config, "20261217_tool_call_durations")
        command.upgrade(config, migration.revision)
        read = sa.text(
            "SELECT default_scopes FROM oauth_providers WHERE provider_name='slack'"
        )
        assert json.loads(conn.scalar(read)) == OLD.CURRENT_SCOPES + REQUIRED

        def assert_main_schema():
            inspector = sa.inspect(conn)
            assert inspector.has_table("actor_scope_requests")
            assert "scope_decision" in {
                c["name"] for c in inspector.get_columns("user_oauth")
            }
            assert "task_id" in {
                c["name"] for c in inspector.get_columns("tool_call_durations")
            }

        assert_main_schema()
        command.downgrade(config, "20261221_tool_duration_task_id")
        assert_main_schema()
        assert json.loads(conn.scalar(read)) == OLD.CURRENT_SCOPES
