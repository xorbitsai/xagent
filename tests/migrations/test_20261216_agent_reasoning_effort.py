"""Tests for migration 20261216_agent_reasoning_effort (nullable
``agents.reasoning_effort``)."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

PARENT_REVISION = "20261215_agent_tool_choice"
TARGET_REVISION = "20261216_agent_reasoning_effort"


@pytest.fixture
def config_at_parent_revision(tmp_path: Path) -> Config:
    db_url = f"sqlite:///{tmp_path / 'test.db'}"
    config = Config()
    config.set_main_option("sqlalchemy.url", db_url)
    config.set_main_option("script_location", "src/xagent/migrations")
    engine = create_engine(db_url)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32))"))
        conn.execute(text(f"INSERT INTO alembic_version VALUES ('{PARENT_REVISION}')"))
        conn.execute(text("CREATE TABLE agents (id INTEGER PRIMARY KEY, name TEXT)"))
        conn.execute(text("INSERT INTO agents (id, name) VALUES (1, 'Agent')"))
    engine.dispose()
    return config


def _columns(config: Config) -> set[str]:
    engine = create_engine(config.get_main_option("sqlalchemy.url"))
    try:
        return {column["name"] for column in inspect(engine).get_columns("agents")}
    finally:
        engine.dispose()


def test_upgrade_adds_nullable_column_and_preserves_rows(
    config_at_parent_revision: Config,
) -> None:
    command.upgrade(config_at_parent_revision, TARGET_REVISION)

    assert "reasoning_effort" in _columns(config_at_parent_revision)
    engine = create_engine(config_at_parent_revision.get_main_option("sqlalchemy.url"))
    try:
        with engine.connect() as conn:
            row = conn.execute(text("SELECT name, reasoning_effort FROM agents")).one()
    finally:
        engine.dispose()
    assert (row.name, row.reasoning_effort) == ("Agent", None)


def test_downgrade_removes_column(config_at_parent_revision: Config) -> None:
    command.upgrade(config_at_parent_revision, TARGET_REVISION)
    command.downgrade(config_at_parent_revision, PARENT_REVISION)

    assert "reasoning_effort" not in _columns(config_at_parent_revision)
