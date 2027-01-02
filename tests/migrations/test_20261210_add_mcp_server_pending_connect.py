"""The MCP server pending-connect column migrates both ways and is idempotent."""

import importlib

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from xagent.web.models.mcp import MCPServer

MIGRATION = "xagent.migrations.versions.20261210_add_mcp_server_pending_connect"


def _columns(connection) -> dict:
    return {
        column["name"]: column
        for column in sa.inspect(connection).get_columns(MCPServer.__tablename__)
    }


def test_pending_connect_migrates_both_ways_and_keeps_existing_rows_unset(tmp_path):
    migration = importlib.import_module(MIGRATION)
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'm.db'}")
    MCPServer.__table__.create(engine)
    with (
        engine.begin() as connection,
        Operations.context(MigrationContext.configure(connection)),
    ):
        migration.downgrade()
        migration.downgrade()
        assert "pending_connect_until" not in _columns(connection)
        connection.execute(
            MCPServer.__table__.insert().values(
                name="old", managed="external", transport="sse"
            )
        )

        migration.upgrade()
        migration.upgrade()
        assert _columns(connection)["pending_connect_until"]["nullable"] is True
        assert (
            connection.execute(
                sa.text("SELECT pending_connect_until IS NULL FROM mcp_servers")
            ).scalar_one()
            == 1
        )
        assert set(_columns(connection)) == set(MCPServer.__table__.columns.keys())


def test_missing_table_is_left_to_the_table_migration(tmp_path):
    migration = importlib.import_module(MIGRATION)
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'm.db'}")
    with (
        engine.begin() as connection,
        Operations.context(MigrationContext.configure(connection)),
    ):
        migration.upgrade()
        migration.downgrade()
        assert not sa.inspect(connection).has_table(MCPServer.__tablename__)
