"""The ``tool_call_durations`` migration on SQLite and PostgreSQL.

The PostgreSQL half comes from ``disposable_database_factory``, which reads
``XAGENT_TEST_POSTGRES_URL`` and skips when it is unset.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.orm import Session

from tests.shared.postgres_disposable import (
    disposable_database_factory,
    load_migration_module,
)
from xagent.db.config import create_alembic_config
from xagent.web.models.database import Base
from xagent.web.models.tool_call_duration import ToolCallDuration

REVISION = "20261217_tool_call_durations"
DOWN_REVISION = "20261216_agent_reasoning_effort"
TABLE = "tool_call_durations"
MIGRATION = (
    Path(__file__).parents[2]
    / "src/xagent/migrations/versions/20261217_add_tool_call_durations.py"
)


@pytest.fixture(
    params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgresql)]
)
def engine(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[sa.Engine]:
    if request.param == "sqlite":
        sqlite_engine = sa.create_engine(f"sqlite:///{tmp_path / 'm.db'}")
        try:
            yield sqlite_engine
        finally:
            sqlite_engine.dispose()
        return
    with disposable_database_factory("xagent_tool_durations_mig") as make_database:
        yield make_database("m")


def _shape(connection: sa.Connection) -> dict[str, object]:
    inspector = sa.inspect(connection)
    return {
        "columns": {
            column["name"]: (
                column["type"].compile(connection.dialect),
                column["nullable"],
            )
            for column in inspector.get_columns(TABLE)
        },
        "primary_key": inspector.get_pk_constraint(TABLE)["constrained_columns"],
        "indexes": {
            index["name"]: index["column_names"]
            for index in inspector.get_indexes(TABLE)
        },
        "foreign_keys": inspector.get_foreign_keys(TABLE),
    }


def _commit(connection: sa.Connection) -> None:
    # On PostgreSQL the environment runs each revision in its own
    # transaction, so the connection must not be inside one when it starts.
    if connection.in_transaction():
        connection.commit()


def test_upgrade_matches_the_model_and_downgrade_removes_it(engine: sa.Engine) -> None:
    config = create_alembic_config(engine)
    with engine.connect() as connection:
        Base.metadata.create_all(connection)
        from_models = _shape(connection)
        assert from_models["indexes"] == {
            "ix_tool_call_durations_finished_at_tool_name": ["finished_at", "tool_name"]
        }
        ToolCallDuration.__table__.drop(connection)
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        # This revision, not "head", so later revisions cannot change the shape.
        for _ in range(2):
            command.upgrade(config, REVISION)
            _commit(connection)
            assert _shape(connection) == from_models
            with Session(connection) as session:
                session.add(
                    ToolCallDuration(
                        tool_name="search",
                        duration_ms=12,
                        success=True,
                        finished_at=datetime.now(timezone.utc),
                    )
                )
                session.commit()

            command.downgrade(config, DOWN_REVISION)
            _commit(connection)
            assert not sa.inspect(connection).has_table(TABLE)
            assert sa.inspect(connection).has_table("agents")
            _commit(connection)


def test_a_table_without_its_index_is_completed_and_can_be_removed(
    engine: sa.Engine,
) -> None:
    # What a SQLite upgrade leaves when it stops after creating the table.
    config = create_alembic_config(engine)
    (index,) = ToolCallDuration.__table__.indexes
    with engine.connect() as connection:
        Base.metadata.create_all(connection)
        from_models = _shape(connection)
        index.drop(connection)
        assert _shape(connection)["indexes"] == {}
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        command.upgrade(config, REVISION)
        _commit(connection)
        assert _shape(connection) == from_models

        # The downgrade must not need the index either.
        index.drop(connection)
        _commit(connection)
        command.downgrade(config, DOWN_REVISION)
        _commit(connection)
        assert not sa.inspect(connection).has_table(TABLE)


def test_upgrade_and_downgrade_can_be_repeated(engine: sa.Engine) -> None:
    migration = load_migration_module(MIGRATION)
    with engine.begin() as connection:
        migration.op = Operations(MigrationContext.configure(connection))
        migration.upgrade()
        shape = _shape(connection)
        migration.upgrade()
        assert _shape(connection) == shape
        migration.downgrade()
        migration.downgrade()
        assert not sa.inspect(connection).has_table(TABLE)
