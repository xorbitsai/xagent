"""Shared SQLite/PostgreSQL engine and persisted task fixtures."""

from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from tests.shared.postgres_disposable import disposable_database_factory
from xagent.web.models.database import Base
from xagent.web.models.task import Task
from xagent.web.models.user import User
from xagent.web.services import task_event_bridge, task_existing_command


@pytest.fixture(
    params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgresql)]
)
def engine(request, tmp_path):
    if request.param == "postgresql":
        with disposable_database_factory("tasks") as make:
            yield make("tasks")
    else:
        result = sa.create_engine(f"sqlite:///{tmp_path / 'tasks.db'}")

        @sa.event.listens_for(result, "connect")
        def enable_foreign_keys(connection, _record):
            connection.execute("PRAGMA foreign_keys=ON")

        try:
            yield result
        finally:
            result.dispose()


@pytest.fixture
def task_id(engine):
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        user = User(username="task-owner", password_hash="unused")
        db.add(user)
        db.flush()
        task = Task(user_id=user.id, title="Existing task", description="unchanged")
        db.add(task)
        db.commit()
        return task.id


@pytest.fixture(name="factory")
def factory_fixture(engine, monkeypatch: pytest.MonkeyPatch) -> sessionmaker:
    """Sessions of ``engine``, which is also the application's database."""
    Base.metadata.create_all(engine)
    result = sessionmaker(engine, autoflush=False, expire_on_commit=False)
    monkeypatch.setattr("xagent.web.models.database._SessionLocal", result)
    monkeypatch.setattr("xagent.web.models.database._engine", engine)
    monkeypatch.setenv("XAGENT_SHARED_TASK_EXECUTION_ENABLED", "false")
    for module in (task_event_bridge, task_existing_command):
        monkeypatch.setattr(module, "get_task_event_bridge", MagicMock())
    return result


@pytest.fixture(name="shared", params=["shared", "local"])
def shared_fixture(request, factory, monkeypatch: pytest.MonkeyPatch) -> bool:
    """Run the test with and without shared task execution."""
    is_shared = request.param == "shared"
    monkeypatch.setenv("XAGENT_SHARED_TASK_EXECUTION_ENABLED", str(is_shared).lower())
    return is_shared
