"""The skill version tables migration on SQLite and PostgreSQL.

The PostgreSQL half comes from ``disposable_database_factory``, which reads
``XAGENT_TEST_POSTGRES_URL`` and skips when it is unset.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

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
from xagent.web.models.skill_version import SkillBlob, SkillVersion, SkillVersionFile

REVISION = "20261209_skill_versions"
DOWN_REVISION = "20261209_config_operations"
MODELS = (SkillBlob, SkillVersion, SkillVersionFile)
TABLES = {model.__tablename__ for model in MODELS}
MIGRATION = (
    Path(__file__).parents[2]
    / "src/xagent/migrations/versions/20261209_add_skill_versions.py"
)
FOREIGN_KEYS = {
    "skill_blobs": {("skill_id",): ("user_skills", "CASCADE")},
    "skill_versions": {
        ("skill_id",): ("user_skills", "CASCADE"),
        ("user_id",): ("users", "CASCADE"),
        ("actor_user_id",): ("users", "SET NULL"),
    },
    "skill_version_files": {
        ("skill_version_id",): ("skill_versions", "CASCADE"),
        ("blob_id",): ("skill_blobs", "CASCADE"),
    },
}
UNIQUE = {
    "skill_blobs": {"uq_skill_blobs_skill_id_sha256": ("skill_id", "sha256")},
    "skill_versions": {
        "uq_skill_versions_skill_id_version_no": ("skill_id", "version_no")
    },
    "skill_version_files": {
        "uq_skill_version_files_skill_version_id_path": ("skill_version_id", "path")
    },
}
NULLABLE = {
    "skill_blobs": set(),
    "skill_versions": {"actor_user_id", "actor_key_prefix", "actor_source"},
    "skill_version_files": set(),
}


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
    with disposable_database_factory("xagent_skill_versions_mig") as make_database:
        yield make_database("m")


def _create_schema_before_revision(connection: sa.Connection) -> None:
    tables = [t for t in Base.metadata.sorted_tables if t.name not in TABLES]
    Base.metadata.create_all(connection, tables=tables)


def _reflected_uniques(inspector: sa.Inspector, table: str) -> dict[str, tuple]:
    return {
        u["name"]: tuple(u["column_names"])
        for u in inspector.get_unique_constraints(table)
    }


def _leading_columns(inspector: sa.Inspector, table: str) -> set[str]:
    """First column of every index and unique constraint of ``table``."""
    leading = {i["column_names"][0] for i in inspector.get_indexes(table)}
    leading |= {u["column_names"][0] for u in inspector.get_unique_constraints(table)}
    return leading


def _assert_table_shape(connection: sa.Connection) -> None:
    inspector = sa.inspect(connection)
    for model in MODELS:
        table = model.__tablename__
        columns = {c["name"]: c for c in inspector.get_columns(table)}
        assert set(columns) == {c.name for c in model.__table__.columns}
        nullable = {name for name, column in columns.items() if column["nullable"]}
        assert nullable == NULLABLE[table]
        foreign_keys = {
            tuple(fk["constrained_columns"]): (
                fk["referred_table"],
                (fk.get("options") or {}).get("ondelete"),
            )
            for fk in inspector.get_foreign_keys(table)
        }
        assert foreign_keys == FOREIGN_KEYS[table]
        assert _reflected_uniques(inspector, table) == UNIQUE[table]


def _assert_foreign_keys_indexed(connection: sa.Connection) -> None:
    """Every foreign key column leads an index or a unique constraint, in the
    models and in the database."""
    inspector = sa.inspect(connection)
    for model in MODELS:
        table = model.__table__
        model_leading = {index.columns[0].name for index in table.indexes} | {
            constraint.columns[0].name
            for constraint in table.constraints
            if isinstance(constraint, sa.UniqueConstraint)
        }
        fk_columns = {fk.parent.name for fk in table.foreign_keys}
        assert fk_columns <= model_leading, table.name
        assert fk_columns <= _leading_columns(inspector, table.name), table.name


def _assert_matches_models(connection: sa.Connection) -> None:
    """Indexes, unique constraints, column types and server defaults equal
    the models'."""
    inspector = sa.inspect(connection)
    dialect = connection.dialect
    for model in MODELS:
        table = model.__table__
        model_indexes = {
            str(i.name): tuple(c.name for c in i.columns) for i in table.indexes
        }
        # PostgreSQL also lists the index behind each unique constraint.
        indexes = {
            i["name"]: tuple(i["column_names"])
            for i in inspector.get_indexes(table.name)
            if not i.get("duplicates_constraint")
        }
        assert indexes == model_indexes, table.name
        model_uniques = {
            str(c.name): tuple(column.name for column in c.columns)
            for c in table.constraints
            if isinstance(c, sa.UniqueConstraint)
        }
        assert _reflected_uniques(inspector, table.name) == model_uniques, table.name
        columns = {c["name"]: c for c in inspector.get_columns(table.name)}
        types = {
            name: str(column["type"].compile(dialect=dialect))
            for name, column in columns.items()
        }
        model_types = {
            c.name: str(c.type.compile(dialect=dialect)) for c in table.columns
        }
        assert types == model_types, table.name
        # Primary keys get a sequence default on PostgreSQL; no model sets one.
        defaults = {
            name
            for name, column in columns.items()
            if column["default"] is not None and not table.c[name].primary_key
        }
        assert defaults == {
            c.name for c in table.columns if c.server_default is not None
        }, table.name


def _commit(connection: sa.Connection) -> None:
    # On PostgreSQL the environment runs each revision in its own
    # transaction, so the connection must not be inside one when it starts.
    if connection.in_transaction():
        connection.commit()


def test_upgrade_to_revision_and_back(engine: sa.Engine) -> None:
    config = create_alembic_config(engine)
    with engine.connect() as connection:
        _create_schema_before_revision(connection)
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        command.upgrade(config, REVISION)
        _commit(connection)
        _assert_table_shape(connection)
        _assert_matches_models(connection)
        _assert_foreign_keys_indexed(connection)
        if connection.dialect.name == "sqlite":
            ddl = connection.exec_driver_sql(
                "SELECT sql FROM sqlite_master WHERE name = 'skill_versions'"
            ).scalar_one()
            assert "AUTOINCREMENT" in ddl
        assert (
            connection.exec_driver_sql(
                "SELECT version_num FROM alembic_version"
            ).scalar_one()
            == REVISION
        )

        _commit(connection)
        command.downgrade(config, DOWN_REVISION)
        _commit(connection)
        names = set(sa.inspect(connection).get_table_names())
        assert not names & TABLES
        assert "user_skills" in names

        _commit(connection)
        command.upgrade(config, REVISION)
        _commit(connection)
        _assert_table_shape(connection)
        _assert_matches_models(connection)


def test_upgrade_skips_tables_created_from_the_models(engine: sa.Engine) -> None:
    migration = load_migration_module(MIGRATION)
    with engine.begin() as connection:
        Base.metadata.create_all(connection)
        migration.op = Operations(MigrationContext.configure(connection))
        migration.upgrade()
        _assert_table_shape(connection)
        _assert_matches_models(connection)
        _assert_foreign_keys_indexed(connection)
        migration.downgrade()
        migration.downgrade()
        assert not set(sa.inspect(connection).get_table_names()) & TABLES


def test_upgrade_skips_without_user_skills(tmp_path: Path) -> None:
    migration = load_migration_module(MIGRATION)
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql("CREATE TABLE users (id INTEGER PRIMARY KEY)")
            migration.op = Operations(MigrationContext.configure(connection))
            migration.upgrade()
            migration.downgrade()
            assert sa.inspect(connection).get_table_names() == ["users"]
    finally:
        engine.dispose()


class _Crash(Exception):
    """Stands for the process dying between two statements of a revision."""


class _CrashingOperations:
    """Runs the revision's first ``budget`` creates, then raises ``_Crash``."""

    def __init__(self, operations: Operations, budget: int) -> None:
        self._operations = operations
        self._budget = budget

    def get_bind(self) -> sa.Connection:
        return self._operations.get_bind()

    def create_table(self, *args: Any, **kwargs: Any) -> Any:
        self._spend()
        return self._operations.create_table(*args, **kwargs)

    def create_index(self, *args: Any, **kwargs: Any) -> Any:
        self._spend()
        return self._operations.create_index(*args, **kwargs)

    def _spend(self) -> None:
        if self._budget == 0:
            raise _Crash
        self._budget -= 1


# Every create the revision runs: three tables, then one per index.
CREATES = len(TABLES) + len(load_migration_module(MIGRATION).INDEXES)


@pytest.mark.parametrize("budget", range(1, CREATES))
def test_a_partial_run_is_dropped_by_downgrade_and_completed_by_upgrade(
    engine: sa.Engine, budget: int
) -> None:
    migration = load_migration_module(MIGRATION)
    config = create_alembic_config(engine)
    with engine.connect() as connection:
        _create_schema_before_revision(connection)
        _commit(connection)
        config.attributes["connection"] = connection
        command.stamp(config, DOWN_REVISION)
        _commit(connection)

        def crash() -> None:
            operations = Operations(MigrationContext.configure(connection))
            migration.op = _CrashingOperations(operations, budget)
            with pytest.raises(_Crash):
                migration.upgrade()
            # SQLite has committed each create as it ran; on PostgreSQL, where
            # the revision runs in one transaction, this stands for objects
            # an earlier run or a person left behind.
            _commit(connection)
            assert set(sa.inspect(connection).get_table_names()) & TABLES

        crash()
        migration.op = Operations(MigrationContext.configure(connection))
        migration.downgrade()
        _commit(connection)
        assert not set(sa.inspect(connection).get_table_names()) & TABLES

        crash()
        command.upgrade(config, REVISION)
        _commit(connection)
        _assert_table_shape(connection)
        _assert_matches_models(connection)
        _assert_foreign_keys_indexed(connection)


def test_the_revision_runs_every_create_once(engine: sa.Engine) -> None:
    """A full run fits in ``CREATES`` creates; with the partial-run cases,
    whose last budget must still stop the run, it makes exactly that many."""
    migration = load_migration_module(MIGRATION)
    with engine.connect() as connection:
        _create_schema_before_revision(connection)
        operations = Operations(MigrationContext.configure(connection))
        migration.op = _CrashingOperations(operations, CREATES)
        migration.upgrade()
        _commit(connection)
        _assert_table_shape(connection)
