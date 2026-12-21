"""Both Slack OAuth entry points must request member lookup scopes."""

from importlib import import_module
from unittest.mock import patch

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from xagent.web.builtin_mcp_registry import (
    get_builtin_oauth_provider_rows,
    get_builtin_public_mcp_app,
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
        None,
        [],
        ["custom:read"],
        ["users:read", "extra"],
        OLD.CURRENT_SCOPES,
        OLD.CURRENT_SCOPES + ["users:read"],
        OLD.PREVIOUS_SCOPES + ["channels:join"],
    ],
)
def test_upgrade_and_downgrade(custom):
    migration = import_module("xagent.migrations.versions.20261221_slack_user_scopes")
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
            expected = OLD.CURRENT_SCOPES if custom is None else custom
            if set(expected) == set(OLD.CURRENT_SCOPES):
                assert conn.scalar(read) == expected + REQUIRED
            else:
                assert conn.scalar(read) == expected
        migration.downgrade()
        assert conn.scalar(sa.select(app.c.oauth_scopes)) == OLD.CURRENT_SCOPES
        assert conn.scalar(read) == expected
        assert conn.scalar(
            sa.select(provider.c.default_scopes).where(
                provider.c.provider_name == "other"
            )
        ) == ["extra"]


def test_malformed_provider_does_not_block_upgrade():
    migration = import_module("xagent.migrations.versions.20261221_slack_user_scopes")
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
