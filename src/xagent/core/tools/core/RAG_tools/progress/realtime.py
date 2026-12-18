"""Real-time progress broadcasting for live updates."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Optional, Protocol

from ..core.schemas import DocumentProcessingStatus, ProgressUpdateEvent, TaskProgress

logger = logging.getLogger(__name__)


class WebSocketConnection(Protocol):
    """Protocol for WebSocket-like connections."""

    async def send_text(self, data: str) -> None:
        """Send text data through the connection."""
        ...

    def is_connected(self) -> bool:
        """Check if connection is still active."""
        ...


class ProgressBroadcaster:
    """Broadcasts progress updates to connected clients in real-time.

    Task ids can be reused by different users, so each registration records the
    owner it was made for and an event is delivered only to registrations whose
    owner matches the event's owner.
    """

    def __init__(self) -> None:
        # task_id -> {connection: owner key fixed at connect time}
        self._connections: Dict[str, Dict[WebSocketConnection, Optional[str]]] = {}
        self._lock = asyncio.Lock()

    async def connect(
        self,
        task_id: str,
        connection: WebSocketConnection,
        *,
        owner_id: Optional[object] = None,
    ) -> None:
        """Connect a WebSocket to receive progress updates for a task.

        Args:
            task_id: Task identifier to subscribe to
            connection: WebSocket connection
            owner_id: Owner the registration is for; only events carrying the
                same owner are delivered to it. ``None`` matches ownerless events.
        """
        owner_key = None if owner_id is None else str(owner_id)
        async with self._lock:
            self._connections.setdefault(task_id, {})[connection] = owner_key

            logger.info("WebSocket connected for task %s", task_id)

    async def disconnect(self, task_id: str, connection: WebSocketConnection) -> None:
        """Disconnect a WebSocket from task updates.

        Args:
            task_id: Task identifier
            connection: WebSocket connection to remove
        """
        async with self._lock:
            if task_id in self._connections:
                self._connections[task_id].pop(connection, None)
                if not self._connections[task_id]:
                    del self._connections[task_id]

                logger.info("WebSocket disconnected from task %s", task_id)

    async def broadcast_progress(self, task_progress: TaskProgress) -> None:
        """Broadcast progress update to all subscribers of the task.

        Args:
            task_progress: Current task progress
        """
        import time

        event = ProgressUpdateEvent(
            task_id=task_progress.task_id,
            task_type=task_progress.task_type,
            status=task_progress.status,
            current_step=task_progress.current_step,
            overall_progress=task_progress.overall_progress,
            timestamp=time.time(),
            data={
                "start_time": task_progress.start_time,
                "end_time": task_progress.end_time,
                "metadata": task_progress.metadata,
            },
        )

        await self._broadcast_event(
            task_progress.task_id, event, owner_id=task_progress.user_id
        )

    async def broadcast_event(
        self,
        task_id: str,
        event_type: str,
        data: Optional[Dict[str, Any]] = None,
        *,
        owner_id: Optional[object] = None,
    ) -> None:
        """Broadcast a custom event to task subscribers.

        Args:
            task_id: Task identifier
            event_type: Type of event
            data: Event data
            owner_id: Owner of the event; only matching registrations receive it
        """
        import time

        # Create a minimal event for custom types
        # Note: We need a status and progress even for custom events to satisfy the schema
        # Ideally we'd have a separate schema for generic events, but reusing ProgressUpdateEvent works
        event = ProgressUpdateEvent(
            event_type=event_type,
            task_id=task_id,
            task_type="custom",  # placeholder
            status=DocumentProcessingStatus.RUNNING,  # placeholder
            overall_progress=0.0,
            timestamp=time.time(),
            data=data or {},
        )

        await self._broadcast_event(task_id, event, owner_id=owner_id)

    async def _broadcast_event(
        self,
        task_id: str,
        event: ProgressUpdateEvent,
        *,
        owner_id: Optional[object] = None,
    ) -> None:
        """Internal method to broadcast event to the owner's task subscribers."""
        owner_key = None if owner_id is None else str(owner_id)
        async with self._lock:
            connections = [
                conn
                for conn, key in self._connections.get(task_id, {}).items()
                if key == owner_key
            ]

        if not connections:
            return

        # Convert event to JSON using Pydantic's model_dump_json
        try:
            message = event.model_dump_json()
        except Exception as e:
            logger.error("Failed to serialize progress event: %s", e)
            return

        # Send to all connections
        disconnected = []
        for connection in connections:
            try:
                if connection.is_connected():
                    await connection.send_text(message)
                else:
                    disconnected.append(connection)
            except Exception as e:
                logger.warning("Failed to send progress update to connection: %s", e)
                disconnected.append(connection)

        # Clean up disconnected connections
        if disconnected:
            async with self._lock:
                task_connections = self._connections.get(task_id)
                if task_connections:
                    for conn in disconnected:
                        task_connections.pop(conn, None)
                    if not task_connections:
                        del self._connections[task_id]

    async def get_connection_count(self, task_id: str) -> int:
        """Get number of active connections for a task.

        Args:
            task_id: Task identifier

        Returns:
            Number of active connections
        """
        async with self._lock:
            return len(self._connections.get(task_id, {}))

    async def cleanup_task(self, task_id: str) -> None:
        """Clean up all connections for a completed task.

        Args:
            task_id: Task identifier
        """
        async with self._lock:
            if task_id in self._connections:
                # Close all connections
                connections = self._connections[task_id]
                for connection in connections:
                    try:
                        # Note: In real WebSocket implementation, you might want to
                        # send a completion message before closing
                        pass
                    except Exception:
                        pass

                del self._connections[task_id]
                logger.info("Cleaned up connections for completed task %s", task_id)

    async def _reset(self) -> None:
        """Reset the broadcaster state (FOR TESTING ONLY)."""
        async with self._lock:
            self._connections.clear()


# Global broadcaster instance
progress_broadcaster = ProgressBroadcaster()
