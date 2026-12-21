"""Progress manager for coordinating progress tracking across RAG operations."""

from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

from .....utils.blocking import run_blocking
from ..core.schemas import DocumentProcessingStatus, TaskProgress
from ..utils import validate_and_convert_user_id
from .persistence import ProgressPersistence
from .realtime import ProgressBroadcaster, progress_broadcaster

logger = logging.getLogger(__name__)


class ProgressManager:
    """Central coordinator for progress tracking across RAG operations.

    Manages multiple concurrent tasks, coordinates persistence and real-time
    broadcasting, and provides a unified interface for progress updates.
    """

    _instance: Optional[ProgressManager] = None
    _instance_lock = threading.Lock()
    PERSISTENCE_CLEANUP_INTERVAL_SECONDS = 3600
    PERSISTENCE_CLEANUP_MAX_AGE_HOURS = 24

    def __new__(cls, *args: Any, **kwargs: Any) -> ProgressManager:
        """Ensure singleton pattern."""
        if not cls._instance:
            with cls._instance_lock:
                if not cls._instance:
                    cls._instance = super(ProgressManager, cls).__new__(cls)
        return cls._instance

    def __init__(
        self,
        persistence: Optional[ProgressPersistence] = None,
        broadcaster: Optional[ProgressBroadcaster] = None,
    ):
        # Only initialize once
        if hasattr(self, "_initialized") and self._initialized:
            return

        self.persistence = persistence or ProgressPersistence()
        self.broadcaster = broadcaster or progress_broadcaster
        self._active_tasks: Dict[str, TaskProgress] = {}
        self._lock = threading.RLock()
        self._last_persistence_cleanup: Optional[float] = None
        self._persistence_cleanup_running: bool = False
        self._persistence_cleanup_task: Optional[asyncio.Task[None]] = None
        self._initialized: bool = True

        # For broadcasting from sync context to async broadcaster
        self._main_loop: Optional[asyncio.AbstractEventLoop] = None
        try:
            self._main_loop = asyncio.get_running_loop()
        except RuntimeError:
            pass

    def create_task(
        self,
        task_type: str,
        task_id: Optional[str] = None,
        user_id: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Create a new progress tracking task.

        Args:
            task_type: Type of task ("ingestion", "retrieval", etc.)
            task_id: Optional custom task ID, auto-generated if not provided
            user_id: Optional user identifier for isolation (must be int or convertible to int)
            metadata: Optional metadata for the task

        Returns:
            The task ID

        Raises:
            ConfigurationError: If user_id is provided but cannot be converted to int
        """
        # Validate and convert user_id to int if provided
        user_id = validate_and_convert_user_id(user_id)

        # Lazily cleanup old tasks when creating a new one
        self._cleanup_stale_tasks()

        task_id = task_id or f"{task_type}_{uuid.uuid4().hex[:8]}"

        with self._lock:
            if task_id in self._active_tasks:
                existing_task = self._active_tasks[task_id]
                if existing_task.status in (
                    DocumentProcessingStatus.SUCCESS,
                    DocumentProcessingStatus.FAILED,
                    DocumentProcessingStatus.CANCELLED,
                ):
                    logger.info("Task %s exists in terminal state, resetting", task_id)
                    self._active_tasks.pop(task_id, None)
                elif existing_task.user_id == user_id:
                    logger.warning("Task %s already exists, reusing", task_id)
                    return task_id
                else:
                    # Do not reuse an active task owned by another caller;
                    # allocate a distinct id instead so progress stays isolated.
                    base_task_id = task_id
                    while task_id in self._active_tasks:
                        task_id = f"{base_task_id}_{uuid.uuid4().hex[:8]}"
                    logger.warning(
                        "Task %s is already active for user %s; "
                        "allocating %s for user %s",
                        base_task_id,
                        existing_task.user_id,
                        task_id,
                        user_id,
                    )

            task_progress = TaskProgress(
                task_id=task_id,
                user_id=user_id,
                task_type=task_type,
                status=DocumentProcessingStatus.PENDING,
                metadata=metadata or {},
            )

            # Persist initial state before publishing in memory so a failed save
            # cannot leave an orphaned PENDING task the caller has no id to close.
            self.persistence.save_task_progress(task_progress)
            self._active_tasks[task_id] = task_progress

            logger.info(
                "Created progress task: %s (%s) for user %s",
                task_id,
                task_type,
                user_id,
            )
            return task_id

    def _cleanup_stale_tasks(self, max_age_seconds: int = 60) -> None:
        """Cleanup completed tasks that are older than max_age_seconds."""
        import time

        now = time.time()
        tasks_to_remove = []
        run_persistence_cleanup = False

        with self._lock:
            for task_id, task in self._active_tasks.items():
                if task.status in (
                    DocumentProcessingStatus.SUCCESS,
                    DocumentProcessingStatus.FAILED,
                    DocumentProcessingStatus.CANCELLED,
                ):
                    if task.end_time and (now - task.end_time > max_age_seconds):
                        tasks_to_remove.append(task_id)

            for task_id in tasks_to_remove:
                self._active_tasks.pop(task_id, None)
                logger.debug("Cleaned up stale task: %s", task_id)

            last_cleanup = getattr(self, "_last_persistence_cleanup", None)
            cleanup_running = getattr(self, "_persistence_cleanup_running", False)
            if not cleanup_running and (
                last_cleanup is None
                or now < last_cleanup
                or now - last_cleanup >= self.PERSISTENCE_CLEANUP_INTERVAL_SECONDS
            ):
                self._last_persistence_cleanup = now
                self._persistence_cleanup_running = True
                run_persistence_cleanup = True

        if run_persistence_cleanup:
            persistence = self.persistence
            pending = True

            def _run_cleanup() -> None:
                nonlocal pending
                with self._lock:
                    if not pending:
                        return
                    pending = False
                try:
                    cleanup = getattr(persistence, "cleanup_old_tasks", None)
                    if callable(cleanup):
                        cleanup(max_age_hours=self.PERSISTENCE_CLEANUP_MAX_AGE_HOURS)
                except Exception as exc:
                    logger.debug("Failed to clean up old persisted tasks: %s", exc)
                finally:
                    with self._lock:
                        self._persistence_cleanup_running = False

            def _cleanup_done(task: asyncio.Task[None]) -> None:
                nonlocal pending
                with self._lock:
                    if self._persistence_cleanup_task is task:
                        self._persistence_cleanup_task = None
                    # Cancellation can beat executor dispatch. Only release a
                    # queued sweep here. A running worker owns its own cleanup.
                    if pending:
                        pending = False
                        self._persistence_cleanup_running = False
                        self._last_persistence_cleanup = None
                if not task.cancelled() and (error := task.exception()) is not None:
                    logger.debug("Failed to schedule progress cleanup: %s", error)

            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                _run_cleanup()
            else:
                sweep = loop.create_task(
                    run_blocking(_run_cleanup), name="rag-progress-cleanup"
                )
                self._persistence_cleanup_task = sweep
                sweep.add_done_callback(_cleanup_done)

    def get_task_progress(self, task_id: str) -> Optional[TaskProgress]:
        """Get current progress for a task."""
        with self._lock:
            return self._active_tasks.get(task_id)

    def update_task_progress(
        self,
        task_id: str,
        status: Optional[DocumentProcessingStatus] = None,
        current_step: Optional[str] = None,
        overall_progress: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Update progress for a task."""
        with self._lock:
            task = self._active_tasks.get(task_id)
            if not task:
                logger.warning("Task %s not found for update", task_id)
                return

            # Update fields
            if status is not None:
                task.status = status
            if current_step is not None:
                task.current_step = current_step
            if overall_progress is not None:
                task.overall_progress = max(0.0, min(1.0, overall_progress))
            if metadata:
                for key, value in metadata.items():
                    if (
                        key == "steps"
                        and isinstance(value, dict)
                        and isinstance(task.metadata.get("steps"), dict)
                    ):
                        task.metadata["steps"].update(value)
                    else:
                        task.metadata[key] = value

            # Update timestamps
            import time

            if status == DocumentProcessingStatus.RUNNING and not task.start_time:
                task.start_time = time.time()
            elif status in (
                DocumentProcessingStatus.SUCCESS,
                DocumentProcessingStatus.FAILED,
                DocumentProcessingStatus.CANCELLED,
            ):
                if not task.end_time:
                    task.end_time = time.time()

            # Persist
            try:
                self.persistence.save_task_progress(task)

                # Broadcast (handling async from sync)
                if self.broadcaster:
                    try:
                        loop = asyncio.get_running_loop()
                        self._main_loop = loop
                        if not loop.is_closed():
                            coro = self.broadcaster.broadcast_progress(task)
                            try:
                                loop.create_task(coro)
                            except Exception:
                                coro.close()
                                raise
                    except RuntimeError:
                        if (
                            self._main_loop
                            and self._main_loop.is_running()
                            and not self._main_loop.is_closed()
                        ):
                            coro = self.broadcaster.broadcast_progress(task)
                            try:
                                asyncio.run_coroutine_threadsafe(
                                    coro,
                                    self._main_loop,
                                )
                            except Exception:
                                coro.close()
                                raise
            except Exception as e:
                # For updates, we log as error but don't crash the pipeline
                logger.error("Failed to persist/broadcast task update: %s", e)

    def complete_task(self, task_id: str, success: bool = True) -> None:
        """Mark a task as completed."""
        status = (
            DocumentProcessingStatus.SUCCESS
            if success
            else DocumentProcessingStatus.FAILED
        )
        overall_progress = 1.0 if success else None
        self.update_task_progress(
            task_id, status=status, overall_progress=overall_progress
        )

        try:
            self._cleanup_stale_tasks()
        except Exception:
            pass

    @contextmanager
    def track_task(
        self,
        task_type: str,
        task_id: Optional[str] = None,
        user_id: Optional[int] = None,
        **metadata: Any,
    ) -> Iterator[Any]:
        """Context manager for tracking a complete task lifecycle."""
        # Circular import prevention
        from .tracker import ProgressTracker

        task_id = self.create_task(task_type, task_id, user_id, metadata)
        tracker = ProgressTracker(self, task_id)

        try:
            self.update_task_progress(task_id, status=DocumentProcessingStatus.RUNNING)
            yield tracker
            self.complete_task(task_id, success=True)
        except Exception as e:
            logger.exception("Task %s failed: %s", task_id, e)
            self.update_task_progress(
                task_id,
                status=DocumentProcessingStatus.FAILED,
                metadata={"error": str(e)},
            )
            self.complete_task(task_id, success=False)
            raise

    def get_active_tasks(
        self, user_id: Optional[int] = None
    ) -> Dict[str, TaskProgress]:
        """Get all currently active tasks, optionally filtered by user.

        Args:
            user_id: Optional user ID to filter tasks (must be int or convertible to int)

        Returns:
            Dictionary of active tasks, optionally filtered by user_id

        Raises:
            ConfigurationError: If user_id cannot be converted to int
        """
        # Validate and convert user_id to int if provided
        user_id = validate_and_convert_user_id(user_id)

        self._cleanup_stale_tasks()

        with self._lock:
            if user_id:
                return {
                    tid: t
                    for tid, t in self._active_tasks.items()
                    if t.user_id == user_id
                }
            return self._active_tasks.copy()


# Global singleton instance
_progress_manager: Optional[ProgressManager] = None


def get_progress_manager() -> ProgressManager:
    """Get or create the global progress manager singleton."""
    global _progress_manager
    if _progress_manager is None:
        _progress_manager = ProgressManager()
    return _progress_manager
