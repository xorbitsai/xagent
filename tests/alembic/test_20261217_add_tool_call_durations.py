"""The ``tool_call_durations`` migration on SQLite and PostgreSQL.

The expected structure is written out here and does not follow the model, which
has columns later revisions added. The PostgreSQL half comes from
``disposable_database_factory``, which reads ``XAGENT_TEST_POSTGRES_URL`` and
skips when it is unset.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.migration import MigrationContext
from alembic.operations import Operations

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
INDEX = "ix_tool_call_durations_finished_at_tool_name"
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


def _frozen_table() -> sa.Table:
    """The table as this revision creates it, whatever the model has become."""
    table = sa.Table(
        TABLE,
        sa.MetaData(),
        sa.Column(
            "id",
            sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
            primary_key=True,
        ),
        sa.Column("tool_name", sa.String(255), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=False),
        sa.Column("success", sa.Boolean(), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=False),
    )
    sa.Index(INDEX, table.c.finished_at, table.c.tool_name)
    return table


def _expected_shape(connection: sa.Connection) -> dict[str, object]:
    """The shape of the frozen table, which is left dropped again."""
    table = _frozen_table()
    table.create(connection)
    shape = _shape(connection)
    table.drop(connection)
    return shape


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


def test_upgrade_builds_the_table_and_downgrade_removes_it(engine: sa.Engine) -> None:
    config = create_alembic_config(engine)
    with engine.connect() as connection:
        Base.metadata.create_all(connection)
        ToolCallDuration.__table__.drop(connection)
        expected = _expected_shape(connection)
        assert expected["indexes"] == {INDEX: ["finished_at", "tool_name"]}
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        # This revision, not "head", so later revisions cannot change the shape.
        for _ in range(2):
            command.upgrade(config, REVISION)
            _commit(connection)
            assert _shape(connection) == expected
            connection.execute(
                _frozen_table()
                .insert()
                .values(
                    tool_name="search",
                    duration_ms=12,
                    success=True,
                    finished_at=datetime.now(timezone.utc),
                )
            )
            connection.commit()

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
    table = _frozen_table()
    (index,) = table.indexes
    with engine.connect() as connection:
        Base.metadata.create_all(connection)
        ToolCallDuration.__table__.drop(connection)
        expected = _expected_shape(connection)
        table.create(connection)
        index.drop(connection)
        assert _shape(connection)["indexes"] == {}
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        command.upgrade(config, REVISION)
        _commit(connection)
        assert _shape(connection) == expected

        # The downgrade must not need the index either.
        index.drop(connection)
        _commit(connection)
        command.downgrade(config, DOWN_REVISION)
        _commit(connection)
        assert not sa.inspect(connection).has_table(TABLE)


def test_offline_sql_builds_and_removes_the_same_table(engine: sa.Engine) -> None:
    config = create_alembic_config(engine)

    def run_script(connection: sa.Connection) -> None:
        for statement in config.output_buffer.getvalue().split(";"):
            if statement.strip():
                connection.exec_driver_sql(statement)
        config.output_buffer = StringIO()

    with engine.connect() as connection:
        Base.metadata.create_all(connection)
        ToolCallDuration.__table__.drop(connection)
        expected = _expected_shape(connection)
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        config.output_buffer = StringIO()
        command.upgrade(config, f"{DOWN_REVISION}:{REVISION}", sql=True)
        run_script(connection)
        assert _shape(connection) == expected

        command.downgrade(config, f"{REVISION}:{DOWN_REVISION}", sql=True)
        run_script(connection)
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
