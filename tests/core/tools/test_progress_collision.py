"""Tests for progress task id collision prevention (#4101)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from xagent.core.tools.core.RAG_tools.core.schemas import DocumentProcessingStatus
from xagent.core.tools.core.RAG_tools.progress.manager import ProgressManager


@pytest.fixture
def manager():
    """Create a ProgressManager with a mock persistence layer."""
    mock_persistence = MagicMock()
    mgr = ProgressManager(persistence=mock_persistence)
    # Clear any singleton state from previous tests
    mgr._active_tasks.clear()
    return mgr


class TestCreateTaskCollisionGuard:
    """Verify create_task does not reuse a running task owned by another user."""

    def test_same_user_reuses_running_task(self, manager):
        """A second create_task with the same id and same user reuses the task."""
        task_id = manager.create_task(
            "ingestion", task_id="ingest_coll_test", user_id=1
        )
        assert task_id == "ingest_coll_test"

        # Same user, same id, task still running → reuse
        task_id2 = manager.create_task(
            "ingestion", task_id="ingest_coll_test", user_id=1
        )
        assert task_id2 == "ingest_coll_test"

    def test_different_user_gets_new_id(self, manager):
        """A second create_task with a colliding id but different user gets a new id."""
        task_id = manager.create_task(
            "ingestion", task_id="search_kb_0001", user_id=1
        )
        assert task_id == "search_kb_0001"

        # Different user, same derived id → must not reuse
        task_id2 = manager.create_task(
            "ingestion", task_id="search_kb_0001", user_id=2
        )
        assert task_id2 != "search_kb_0001"
        assert task_id2.startswith("search_kb_0001_")

        # The new task belongs to user 2
        task = manager.get_task_progress(task_id2)
        assert task is not None
        assert task.user_id == 2

        # The original task still belongs to user 1
        original = manager.get_task_progress("search_kb_0001")
        assert original is not None
        assert original.user_id == 1

    def test_terminal_state_allows_reuse_by_different_user(self, manager):
        """A completed task is cleaned up so a different user can reuse the id."""
        task_id = manager.create_task(
            "ingestion", task_id="ingest_done", user_id=1
        )
        manager.update_task_progress(
            task_id, status=DocumentProcessingStatus.SUCCESS, overall_progress=1.0
        )

        # Different user reuses the id after the original completed
        task_id2 = manager.create_task(
            "ingestion", task_id="ingest_done", user_id=2
        )
        assert task_id2 == "ingest_done"

        task = manager.get_task_progress(task_id2)
        assert task.user_id == 2

    def test_no_user_id_still_reuses(self, manager):
        """When neither caller supplies a user_id, reuse behaviour is unchanged."""
        task_id = manager.create_task("ingestion", task_id="ingest_anon")
        assert task_id == "ingest_anon"

        task_id2 = manager.create_task("ingestion", task_id="ingest_anon")
        assert task_id2 == "ingest_anon"

    def test_new_user_does_not_steal_task_with_no_owner(self, manager):
        """An unowned running task is not stolen by a user-id caller."""
        task_id = manager.create_task("ingestion", task_id="ingest_no_owner")
        assert task_id == "ingest_no_owner"

        # A caller with user_id should not reuse an unowned running task
        task_id2 = manager.create_task(
            "ingestion", task_id="ingest_no_owner", user_id=1
        )
        assert task_id2 != "ingest_no_owner"
        assert task_id2.startswith("ingest_no_owner_")