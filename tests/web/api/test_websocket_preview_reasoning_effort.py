"""The build-preview message carries ``reasoning_effort`` into the task."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.orm import Session

# Imported up front so ``chat`` binds the real ``get_db`` rather than the one
# the test patches below.
from xagent.web.api import chat as _chat_api  # noqa: F401
from xagent.web.api.websocket import handle_build_preview_execution
from xagent.web.models.user import User


@pytest.mark.asyncio
async def test_handle_build_preview_execution_carries_reasoning_effort():
    message_data = {
        "agent_id": 41,
        "instructions": "i",
        "execution_mode": "graph",
        "models": {"general": 1},
        "tool_categories": [],
        "message": "m",
        "tool_choice": "auto",
        "reasoning_effort": "low",
    }
    with (
        patch(
            "xagent.web.models.database.get_db",
            return_value=iter([MagicMock(spec=Session)]),
        ),
        patch(
            "xagent.web.api.chat.create_task",
            new=AsyncMock(return_value=MagicMock(task_id=123)),
        ) as mock_create_task,
        patch("xagent.web.api.websocket.handle_chat_message", new=AsyncMock()),
        patch("xagent.web.api.websocket.manager.register_connection"),
        patch("xagent.web.api.websocket.manager.connect", new=AsyncMock()),
    ):
        await handle_build_preview_execution(
            AsyncMock(), message_data, MagicMock(spec=User, id=1, is_admin=False)
        )

    agent_config = mock_create_task.await_args.args[0].agent_config
    assert agent_config["reasoning_effort"] == "low"
