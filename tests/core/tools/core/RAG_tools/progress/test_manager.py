"""Unit tests for ProgressManager."""

from __future__ import annotations

import time

from xagent.core.tools.core.RAG_tools.core.schemas import DocumentProcessingStatus
from xagent.core.tools.core.RAG_tools.progress.manager import ProgressManager


class TestProgressManager:
    """Test ProgressManager functionality."""

    def test_singleton_pattern(self):
        """Test that ProgressManager follows singleton pattern."""
        manager1 = ProgressManager()
        manager2 = ProgressManager()

        # Should be the same instance
        assert manager1 is manager2

        # Should share the same tasks dict
        manager1._active_tasks["test"] = "value"
        assert manager2._active_tasks["test"] == "value"
        manager1._active_tasks.clear()

    def test_create_task(self):
        """Test task creation."""
        manager = ProgressManager()
        manager._active_tasks.clear()  # Clear any existing tasks

        task_id = "test_task_123"
        task_type = "ingestion"
        user_id = 1
        metadata = {"collection": "docs", "source": "test.pdf"}

        manager.create_task(
            task_type=task_type, task_id=task_id, user_id=user_id, metadata=metadata
        )

        assert task_id in manager._active_tasks
        task = manager._active_tasks[task_id]

        assert task.task_id == task_id
        assert task.user_id == user_id
        assert task.task_type == task_type
        assert task.status == DocumentProcessingStatus.PENDING
        assert task.metadata == metadata
        assert task.start_time is None
        assert task.end_time is None

    def test_get_task_progress(self):
        """Test retrieving task progress."""
        manager = ProgressManager()
        manager._active_tasks.clear()

        task_id = "test_task_789"
        manager.create_task("search", task_id)

        # Get existing task
        task = manager.get_task_progress(task_id)
        assert task is not None
        assert task.task_id == task_id

        # Get non-existing task
        non_existing = manager.get_task_progress("non_existing")
        assert non_existing is None

    def test_update_task_progress(self):
        """Test task progress updates."""
        manager = ProgressManager()
        manager._active_tasks.clear()

        task_id = "test_update"
        manager.create_task("ingestion", task_id)

        # Update status and step
        manager.update_task_progress(
            task_id=task_id,
            status=DocumentProcessingStatus.RUNNING,
            current_step="parse_document",
            overall_progress=0.5,
            metadata={"pages_parsed": 10, "total_pages": 20},
        )

        task = manager._active_tasks[task_id]
        assert task.status == DocumentProcessingStatus.RUNNING
        assert task.current_step == "parse_document"
        assert task.overall_progress == 0.5
        assert task.metadata["pages_parsed"] == 10
        assert task.start_time is not None

    def test_update_task_progress_start_time(self):
        """Test that start_time is set when status changes to RUNNING."""
        manager = ProgressManager()
        manager._active_tasks.clear()

        task_id = "test_start_time"
        manager.create_task("ingestion", task_id)

        # Initially no start time
        assert manager._active_tasks[task_id].start_time is None

        # Update to RUNNING should set start time
        manager.update_task_progress(task_id, DocumentProcessingStatus.RUNNING)
        assert manager._active_tasks[task_id].start_time is not None

    def test_update_task_progress_end_time(self):
        """Test that end_time is set when task completes."""
        manager = ProgressManager()
        manager._active_tasks.clear()

        task_id = "test_end_time"
        manager.create_task("ingestion", task_id)

        # Complete with success
        manager.update_task_progress(task_id, DocumentProcessingStatus.SUCCESS)
        task = manager._active_tasks[task_id]
        assert task.status == DocumentProcessingStatus.SUCCESS
        assert task.end_time is not None

        # Complete with failure
        task_id2 = "test_end_time2"
        manager.create_task("search", task_id2)
        manager.update_task_progress(task_id2, DocumentProcessingStatus.FAILED)
        task2 = manager._active_tasks[task_id2]
        assert task2.status == DocumentProcessingStatus.FAILED
        assert task2.end_time is not None

        # Complete with cancellation
        task_id3 = "test_end_time3"
        manager.create_task("search", task_id3)
        manager.update_task_progress(task_id3, DocumentProcessingStatus.CANCELLED)
        task3 = manager._active_tasks[task_id3]
        assert task3.status == DocumentProcessingStatus.CANCELLED
        assert task3.end_time is not None

    def test_complete_task(self):
        """Test task completion."""
        manager = ProgressManager()
        manager._active_tasks.clear()

        task_id = "test_complete"
        manager.create_task("ingestion", task_id)

        # Complete successfully
        manager.complete_task(task_id, success=True)

        task = manager._active_tasks[task_id]
        assert task.status == DocumentProcessingStatus.SUCCESS
        assert task.overall_progress == 1.0
        assert task.end_time is not None

    def test_get_active_tasks(self):
        """Test retrieving active tasks."""
        manager = ProgressManager()
        manager._active_tasks.clear()

        # Create tasks with different statuses
        manager.create_task("ingestion", "active_task")
        manager.create_task("search", "completed_task")
        manager.create_task("ingestion", "failed_task")
        manager.create_task("search", "cancelled_task")

        # Update task statuses
        manager.update_task_progress("completed_task", DocumentProcessingStatus.SUCCESS)
        manager.update_task_progress("failed_task", DocumentProcessingStatus.FAILED)
        manager.update_task_progress(
            "cancelled_task", DocumentProcessingStatus.CANCELLED
        )

        # We need to test list_active_tasks BEFORE they are cleaned up
        # The manager.get_active_tasks() calls _cleanup_stale_tasks()
        # By default max_age is 60s, so they should still be there if end_time is not set or recent.
        # But wait, complete_task sets end_time.

        active_tasks = manager.get_active_tasks()

        # Should include the active_task
        assert "active_task" in active_tasks
        assert active_tasks["active_task"].task_type == "ingestion"

    def test_task_isolation(self):
        """Test that tasks are properly isolated."""
        manager = ProgressManager()
        manager._active_tasks.clear()

        # Create two separate tasks
        manager.create_task("ingestion", "task1")
        manager.create_task("search", "task2")

        # Update task1
        manager.update_task_progress("task1", DocumentProcessingStatus.RUNNING, "step1")

        # task2 should not be affected
        task2 = manager._active_tasks["task2"]
        assert task2.status == DocumentProcessingStatus.PENDING
        assert task2.current_step is None

    def test_concurrent_access_safety(self):
        """Test that concurrent access doesn't break the manager."""
        manager = ProgressManager()
        manager._active_tasks.clear()

        # Simulate concurrent task creation and updates
        tasks = []
        for i in range(10):
            task_id = f"concurrent_task_{i}"
            manager.create_task("ingestion", task_id)
            manager.update_task_progress(
                task_id,
                status=DocumentProcessingStatus.RUNNING,
                current_step=f"step_{i}",
            )
            tasks.append(task_id)

        # Verify all tasks are properly stored
        for task_id in tasks:
            assert task_id in manager._active_tasks
            task = manager._active_tasks[task_id]
            assert task.status == DocumentProcessingStatus.RUNNING

    def test_timestamp_handling(self):
        """Test proper timestamp handling."""
        manager = ProgressManager()
        manager._active_tasks.clear()

        task_id = "timestamp_test"
        manager.create_task("ingestion", task_id)
        manager.update_task_progress(task_id, status=DocumentProcessingStatus.RUNNING)

        task = manager._active_tasks[task_id]
        assert task.start_time is not None
        assert task.start_time > 0

        # Complete task
        time.sleep(0.01)
        manager.complete_task(task_id, success=True)

        assert task.end_time is not None
        assert task.end_time > task.start_time

    def test_create_task_does_not_reuse_running_task_of_another_user(self):
        """A colliding task_id owned by another user allocates a separate task."""
        manager = ProgressManager()
        manager._active_tasks.clear()

        first_id = manager.create_task(
            "search", task_id="search_shared_0001", user_id=1, metadata={"q": "a"}
        )
        manager.update_task_progress(
            first_id,
            status=DocumentProcessingStatus.RUNNING,
            current_step="embed_query",
            overall_progress=0.4,
        )

        second_id = manager.create_task(
            "search", task_id="search_shared_0001", user_id=2, metadata={"q": "b"}
        )

        assert first_id == "search_shared_0001"
        assert second_id != first_id
        assert second_id.startswith("search_shared_0001_")

        first_task = manager.get_task_progress(first_id)
        second_task = manager.get_task_progress(second_id)
        assert first_task is not None
        assert second_task is not None
        assert first_task.user_id == 1
        assert first_task.status == DocumentProcessingStatus.RUNNING
        assert first_task.current_step == "embed_query"
        assert first_task.metadata == {"q": "a"}
        assert second_task.user_id == 2
        assert second_task.status == DocumentProcessingStatus.PENDING
        assert second_task.metadata == {"q": "b"}

    def test_create_task_does_not_reuse_ownerless_running_task_for_owned_caller(self):
        """An ownerless running task must not be reused by an authenticated caller."""
        manager = ProgressManager()
        manager._active_tasks.clear()

        first_id = manager.create_task(
            "search", task_id="search_anon_0001", user_id=None
        )
        manager.update_task_progress(first_id, status=DocumentProcessingStatus.RUNNING)

        second_id = manager.create_task("search", task_id="search_anon_0001", user_id=7)

        assert second_id != first_id
        first_task = manager.get_task_progress(first_id)
        second_task = manager.get_task_progress(second_id)
        assert first_task is not None
        assert second_task is not None
        assert first_task.user_id is None
        assert second_task.user_id == 7

    def test_create_task_reuses_running_task_for_same_owner(self):
        """Calling create_task with an active id owned by the same user reuses it."""
        manager = ProgressManager()
        manager._active_tasks.clear()

        first_id = manager.create_task("search", task_id="search_same_0001", user_id=3)
        manager.update_task_progress(first_id, status=DocumentProcessingStatus.RUNNING)

        second_id = manager.create_task("search", task_id="search_same_0001", user_id=3)

        assert second_id == first_id

    def test_create_task_resets_terminal_task_for_different_owner(self):
        """Once a task reaches a terminal state, another user may reuse the id."""
        manager = ProgressManager()
        manager._active_tasks.clear()

        first_id = manager.create_task("search", task_id="search_done_0001", user_id=1)
        manager.complete_task(first_id, success=True)

        second_id = manager.create_task("search", task_id="search_done_0001", user_id=2)

        assert second_id == first_id
        task = manager.get_task_progress(second_id)
        assert task is not None
        assert task.user_id == 2
        assert task.status == DocumentProcessingStatus.PENDING

    def test_cleanup_stale_tasks_sweeps_expired_persisted_files(
        self, monkeypatch, tmp_path
    ):
        """Stale-task cleanup periodically removes expired terminal JSON files."""
        from xagent.core.tools.core.RAG_tools.progress.persistence import (
            ProgressPersistence,
        )

        now = [1_700_000_000.0]
        monkeypatch.setattr(time, "time", lambda: now[0])

        manager = ProgressManager()
        orig_persistence = manager.persistence
        orig_last_cleanup = getattr(manager, "_last_persistence_cleanup", None)
        manager.persistence = ProgressPersistence(storage_dir=str(tmp_path))
        manager._last_persistence_cleanup = None
        manager._active_tasks.clear()
        try:
            task_id = manager.create_task(
                "search", task_id="search_expire_01", user_id=1
            )
            manager.complete_task(task_id, success=True)
            assert len(list(tmp_path.glob("*.json"))) == 1

            # Still inside retention window: file survives.
            now[0] += 2 * 3600
            manager._cleanup_stale_tasks()
            assert len(list(tmp_path.glob("*.json"))) == 1

            # Past 24-hour retention window: file is removed automatically.
            now[0] += 25 * 3600
            manager.create_task("search", task_id="search_fresh_02", user_id=1)
            remaining = [p.name for p in tmp_path.glob("*.json")]
            assert remaining == ["search_fresh_02.json"]
        finally:
            manager._active_tasks.clear()
            manager.persistence = orig_persistence
            manager._last_persistence_cleanup = orig_last_cleanup

    def test_create_task_does_not_publish_in_memory_when_initial_save_fails(
        self, monkeypatch
    ):
        """A failed initial persistence save must not leave an orphan PENDING task."""
        from xagent.core.tools.core.RAG_tools.core.exceptions import (
            ProgressPersistenceError,
        )

        manager = ProgressManager()
        orig_persistence = manager.persistence
        orig_last_cleanup = getattr(manager, "_last_persistence_cleanup", None)
        manager._active_tasks.clear()
        manager._last_persistence_cleanup = time.time()

        def fail_save(_task):
            raise ProgressPersistenceError("disk unavailable")

        monkeypatch.setattr(manager.persistence, "save_task_progress", fail_save)
        try:
            for idx in range(5):
                try:
                    manager.create_task(
                        "search",
                        task_id=f"search_fail_{idx}",
                        user_id=1,
                    )
                except ProgressPersistenceError:
                    pass
                else:
                    raise AssertionError("Expected ProgressPersistenceError")

            assert manager._active_tasks == {}
        finally:
            manager._active_tasks.clear()
            manager.persistence = orig_persistence
            manager._last_persistence_cleanup = orig_last_cleanup

    def test_cleanup_stale_tasks_runs_off_running_event_loop(
        self, monkeypatch, tmp_path
    ):
        """The host tracks the sweep and it runs outside the caller's thread."""
        import asyncio
        import threading

        from xagent.core.tools.core.RAG_tools.progress.persistence import (
            ProgressPersistence,
        )
        from xagent.core.utils import blocking

        manager = ProgressManager()
        persistence = ProgressPersistence(storage_dir=str(tmp_path))
        monkeypatch.setattr(manager, "persistence", persistence)
        monkeypatch.setattr(manager, "_last_persistence_cleanup", None)
        monkeypatch.setattr(manager, "_persistence_cleanup_running", False)
        caller_thread = threading.current_thread()
        worker_threads = []
        tracked = []

        def fake_cleanup(max_age_hours):
            worker_threads.append(threading.current_thread())
            return 0

        async def track(call):
            tracked.append(call)
            return await blocking.run_in_default_executor(call)

        monkeypatch.setattr(persistence, "cleanup_old_tasks", fake_cleanup)
        monkeypatch.setattr(blocking, "_tracker", track)

        async def trigger():
            manager._cleanup_stale_tasks()
            task = manager._persistence_cleanup_task
            assert task is not None
            await asyncio.wait_for(task, timeout=10)

        asyncio.run(trigger())
        assert len(tracked) == len(worker_threads) == 1
        assert worker_threads[0] is not caller_thread
        assert manager._persistence_cleanup_running is False
        assert manager._persistence_cleanup_task is None

    def test_cancelled_queued_sweep_can_be_rescheduled(self, monkeypatch):
        import asyncio

        manager = ProgressManager()
        monkeypatch.setattr(manager, "_last_persistence_cleanup", None)
        monkeypatch.setattr(manager, "_persistence_cleanup_running", False)
        calls = []
        monkeypatch.setattr(
            manager.persistence, "cleanup_old_tasks", lambda **kw: calls.append(kw)
        )

        async def trigger():
            manager._cleanup_stale_tasks()
            queued = manager._persistence_cleanup_task
            assert queued is not None
            queued.cancel()
            await asyncio.gather(queued, return_exceptions=True)
            assert not calls
            assert not manager._persistence_cleanup_running

            manager._cleanup_stale_tasks()
            retry = manager._persistence_cleanup_task
            assert retry is not None
            await asyncio.wait_for(retry, timeout=10)

        asyncio.run(trigger())
        assert calls == [{"max_age_hours": manager.PERSISTENCE_CLEANUP_MAX_AGE_HOURS}]

    def test_cancelled_running_sweep_stays_busy_until_the_worker_exits(
        self, monkeypatch
    ):
        import asyncio
        import threading

        manager = ProgressManager()
        monkeypatch.setattr(manager, "_last_persistence_cleanup", None)
        monkeypatch.setattr(manager, "_persistence_cleanup_running", False)
        monkeypatch.setattr(manager, "PERSISTENCE_CLEANUP_INTERVAL_SECONDS", 0)
        release = threading.Event()
        started = asyncio.Event()

        async def trigger():
            loop = asyncio.get_running_loop()

            def cleanup(**kwargs):
                loop.call_soon_threadsafe(started.set)
                release.wait(timeout=30)

            monkeypatch.setattr(manager.persistence, "cleanup_old_tasks", cleanup)
            manager._cleanup_stale_tasks()
            sweep = manager._persistence_cleanup_task
            assert sweep is not None
            try:
                await asyncio.wait_for(started.wait(), timeout=10)
                sweep.cancel()
                await asyncio.gather(sweep, return_exceptions=True)
                assert manager._persistence_cleanup_running
                manager._cleanup_stale_tasks()
                assert manager._persistence_cleanup_task is None
            finally:
                release.set()

        asyncio.run(trigger())
        assert not manager._persistence_cleanup_running
