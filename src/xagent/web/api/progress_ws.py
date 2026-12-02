"""Progress monitoring WebSocket API endpoints."""

import logging
from typing import Any, Dict, Optional

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
)
from starlette.websockets import WebSocketState

from ...core.tools.core.RAG_tools.core.schemas import (
    ProgressUpdateEvent,
    TaskProgress,
)
from ...core.tools.core.RAG_tools.progress import (
    get_progress_manager,
    progress_broadcaster,
)
from ..auth_dependencies import get_current_user
from ..models.user import User
from .websocket_auth import (
    _WebSocketAuthenticationTerminated,
    accept_authenticated_websocket,
    get_authenticated_user,
    revalidate_websocket_session,
)

logger = logging.getLogger(__name__)

# Create router for progress WebSocket endpoints
progress_ws_router = APIRouter()

# Global progress manager instance (via singleton accessor)
# progress_manager = get_progress_manager()
# broadcaster = progress_broadcaster


def _owned_task_progress(task_id: str, user_id: object) -> Optional[TaskProgress]:
    """Return the task only when it exists and belongs to ``user_id``.

    Task ids are derived from collection names and paths, so they are
    guessable; a task that does not exist yet, or that carries no owner, must
    not be readable or subscribable either.
    """
    task_progress = get_progress_manager().get_task_progress(task_id)
    if task_progress is None or task_progress.user_id is None:
        return None
    if str(task_progress.user_id) != str(user_id):
        return None
    return task_progress


@progress_ws_router.websocket("/ws/progress/{task_id}")
@revalidate_websocket_session
async def progress_websocket_endpoint(
    websocket: WebSocket,
    task_id: str,
    token: Optional[str] = Query(
        None,
        description="Internal: populated from handshake headers; query value is rejected",
    ),
) -> None:
    """WebSocket endpoint for real-time progress monitoring."""
    try:
        # Verify token and get user
        try:
            user = await get_authenticated_user(websocket, token)
        except _WebSocketAuthenticationTerminated:
            return

        if not user:
            # Token validation failed but didn't raise exception
            await websocket.close(code=1008)  # Policy Violation
            return

        # Refuse before accepting or registering with the broadcaster: a
        # registration outlives this check and would receive every later
        # broadcast for the id, including one for a task created afterwards.
        if _owned_task_progress(task_id, user.id) is None:
            logger.warning(
                "Refused progress WebSocket for task %s (user %s): "
                "task not found or not owned",
                task_id,
                user.id,
            )
            await websocket.close(code=1008)  # Policy Violation
            return

        await accept_authenticated_websocket(websocket)
        logger.info(
            f"Progress WebSocket connected for task {task_id} (user: {user.id})"
        )

        subscriber_id = user.id

        # Create a simple WebSocket connection adapter for the broadcaster
        class WebSocketAdapter:
            def __init__(self, ws: WebSocket):
                self.ws = ws

            async def send_text(self, data: str) -> None:
                # The registration outlives admission, and collection names are
                # shared across users, so the id can later name someone else's
                # task. Deliver only while it still names the subscriber's own.
                if _owned_task_progress(task_id, subscriber_id) is None:
                    return
                await self.ws.send_text(data)

            def is_connected(self) -> bool:
                return self.ws.application_state is WebSocketState.CONNECTED

        adapter = WebSocketAdapter(websocket)

        try:
            # Own registration and the initial send too: revocation/cancellation
            # can arrive before the receive loop ever starts.
            await progress_broadcaster.connect(task_id, adapter)
            # Re-read for the latest state, owner-checked again: the id could
            # have been taken over since admission.
            task_progress = _owned_task_progress(task_id, user.id)
            if task_progress:
                event = ProgressUpdateEvent(
                    task_id=task_progress.task_id,
                    task_type=task_progress.task_type,
                    status=task_progress.status,
                    current_step=task_progress.current_step,
                    overall_progress=task_progress.overall_progress or 0.0,
                    timestamp=task_progress.start_time or 0,
                    data={
                        "start_time": task_progress.start_time,
                        "end_time": task_progress.end_time,
                        "metadata": task_progress.metadata,
                    },
                    event_type="progress_update",
                )
                await adapter.send_text(event.model_dump_json())

            # Keep connection alive and listen for client messages
            while True:
                # Wait for client messages (though we mainly send updates)
                data = await websocket.receive_text()
                if not await get_authenticated_user(websocket, token, revalidate=True):
                    break
                logger.debug(f"Received message from progress client: {data}")

                # For now, we don't handle client messages
                # Could be extended to handle commands like "cancel_task"

        except (WebSocketDisconnect, _WebSocketAuthenticationTerminated):
            logger.info(f"Progress WebSocket disconnected for task {task_id}")
        except Exception as e:
            logger.error(f"Progress WebSocket error for task {task_id}: {e}")
        finally:
            # Clean up connection
            await progress_broadcaster.disconnect(task_id, adapter)

    except WebSocketDisconnect:
        logger.info(f"Progress WebSocket disconnected for task {task_id}")
    except Exception as e:
        logger.error(f"Progress WebSocket error: {e}")
        try:
            await websocket.close(code=1011)  # Internal error
        except Exception:
            pass  # Ignore cleanup errors


@progress_ws_router.get("/api/progress/{task_id}")
async def get_task_progress(
    task_id: str,
    user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Get current progress status for a task."""
    try:
        # One 404 for missing, ownerless and foreign tasks, so the reply does
        # not reveal whether an id exists.
        task_progress = _owned_task_progress(task_id, user.id)
        if task_progress is None:
            raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

        return {
            "task_id": task_progress.task_id,
            "task_type": task_progress.task_type,
            "status": task_progress.status.value,
            "current_step": task_progress.current_step,
            "overall_progress": task_progress.overall_progress or 0.0,
            "start_time": task_progress.start_time,
            "end_time": task_progress.end_time,
            "metadata": task_progress.metadata,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting task progress for {task_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@progress_ws_router.get("/api/progress")
async def list_active_tasks(
    task_type: Optional[str] = Query(None, description="Filter by task type"),
    user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """List all active progress tasks for the current user."""
    try:
        active_tasks = get_progress_manager().get_active_tasks(user_id=int(user.id))

        # Filter by task type if specified
        if task_type:
            active_tasks = {
                task_id: task
                for task_id, task in active_tasks.items()
                if task.task_type == task_type
            }

        return {
            "tasks": [
                {
                    "task_id": task.task_id,
                    "task_type": task.task_type,
                    "status": task.status.value,
                    "current_step": task.current_step,
                    "overall_progress": task.overall_progress or 0.0,
                    "start_time": task.start_time,
                    "end_time": task.end_time,
                    "metadata": task.metadata,
                }
                for task in active_tasks.values()
            ],
            "count": len(active_tasks),
        }

    except Exception as e:
        logger.error(f"Error listing active tasks: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")
