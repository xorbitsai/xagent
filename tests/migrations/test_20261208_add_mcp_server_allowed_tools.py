"""The MCP server allowed-tools column migrates both ways and is idempotent."""

import importlib

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from xagent.web.models.mcp import MCPServer

MIGRATION = "xagent.migrations.versions.20261208_add_mcp_server_allowed_tools"


def _columns(connection) -> dict:
    return {
        column["name"]: column
        for column in sa.inspect(connection).get_columns(MCPServer.__tablename__)
    }


def test_allowed_tools_migrates_both_ways_and_keeps_existing_rows_unset(tmp_path):
    migration = importlib.import_module(MIGRATION)
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'm.db'}")
    MCPServer.__table__.create(engine)
    with (
        engine.begin() as connection,
        Operations.context(MigrationContext.configure(connection)),
    ):
        migration.downgrade()
        migration.downgrade()
        assert "allowed_tools" not in _columns(connection)
        connection.execute(
            MCPServer.__table__.insert().values(
                name="old", managed="external", transport="sse"
            )
        )

        migration.upgrade()
        migration.upgrade()
        assert _columns(connection)["allowed_tools"]["nullable"] is True
        assert (
            connection.execute(
                sa.text("SELECT allowed_tools IS NULL FROM mcp_servers")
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
