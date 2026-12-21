"""Test builder chat WebSocket endpoint with agent-based implementation."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import WebSocketDisconnect

from xagent.core.agent.budget import ExecutionBudgetPolicy
from xagent.web.api import websocket as websocket_api
from xagent.web.api.websocket import (
    handle_builder_chat,
    websocket_builder_chat_endpoint,
)
from xagent.web.models.user import User
from xagent.web.services.builder_chat_runtime import BuilderChatRuntimeInputs
from xagent.web.services.client_error_messages import CLIENT_SAFE_AUTO_MODEL_UNAVAILABLE
from xagent.web.services.llm_utils import AutoModelUnavailableError


@pytest.mark.asyncio
async def test_builder_endpoint_drains_replaced_and_disconnected_chat_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replacement never overlaps cleanup owned by the previous handler."""

    first_started = asyncio.Event()
    first_cleanup_started = asyncio.Event()
    release_first_cleanup = asyncio.Event()
    second_started = asyncio.Event()
    second_cleanup_started = asyncio.Event()
    release_second_cleanup = asyncio.Event()
    allow_disconnect = asyncio.Event()
    handler_calls = 0

    class FakeWebSocket:
        def __init__(self) -> None:
            self.state = SimpleNamespace()
            self.receive_count = 0

        async def accept(self) -> None:
            return None

        async def close(self, **_kwargs: object) -> None:
            return None

        async def receive_text(self) -> str:
            self.receive_count += 1
            if self.receive_count == 1:
                return '{"messages":[{"role":"user","content":"first"}]}'
            if self.receive_count == 2:
                await first_started.wait()
                return '{"messages":[{"role":"user","content":"second"}]}'
            await allow_disconnect.wait()
            raise WebSocketDisconnect()

    async def controlled_handler(
        _websocket: object,
        _message_data: dict,
        _user: object,
    ) -> None:
        nonlocal handler_calls
        handler_calls += 1
        if handler_calls == 1:
            first_started.set()
            try:
                await asyncio.Future()
            finally:
                first_cleanup_started.set()
                await release_first_cleanup.wait()
        else:
            second_started.set()
            try:
                await asyncio.Future()
            finally:
                second_cleanup_started.set()
                await release_second_cleanup.wait()

    principal = SimpleNamespace(id=1, is_admin=False)
    monkeypatch.setattr(
        websocket_api,
        "get_authenticated_user",
        AsyncMock(return_value=principal),
    )
    monkeypatch.setattr(websocket_api, "handle_builder_chat", controlled_handler)

    endpoint_task = asyncio.create_task(
        websocket_builder_chat_endpoint(FakeWebSocket(), token="token")  # type: ignore[arg-type]
    )
    try:
        await first_cleanup_started.wait()
        await asyncio.sleep(0)
        assert not second_started.is_set()

        release_first_cleanup.set()
        await second_started.wait()
        allow_disconnect.set()
        await second_cleanup_started.wait()
        await asyncio.sleep(0)
        assert not endpoint_task.done()

        release_second_cleanup.set()
        await endpoint_task
    finally:
        release_first_cleanup.set()
        release_second_cleanup.set()
        allow_disconnect.set()
        if not endpoint_task.done():
            endpoint_task.cancel()
        await asyncio.gather(endpoint_task, return_exceptions=True)
    assert handler_calls == 2


@pytest.mark.asyncio
async def test_handle_builder_chat_basic() -> None:
    """Test that handle_builder_chat creates an agent with only create_agent tool."""
    # Arrange
    mock_websocket = AsyncMock()
    mock_user = MagicMock(spec=User)
    mock_user.id = 1
    mock_user.is_admin = False

    message_data = {
        "messages": [
            {
                "role": "user",
                "content": "Create an agent for data analysis",
            }
        ],
        "current_config": {
            "name": "TestAgent",
            "description": "A test agent",
        },
        "available_options": {
            "models": [{"id": 1, "name": "gpt-4"}],
            "knowledgeBases": [],
            "skills": [],
            "toolCategories": [],
        },
        "files": [
            {"file_id": "owned-file"},
            {"file_id": "another-user-file"},
        ],
    }

    mock_llm = AsyncMock()
    mock_compact_llm = AsyncMock()
    runtime_loader = AsyncMock(
        return_value=BuilderChatRuntimeInputs(
            authorized_file_ids=("owned-file",),
            llm=mock_llm,
            compact_llm=mock_compact_llm,
            embedding_model_id="user-default-embedding",
        )
    )

    # Mock dependencies
    with (
        patch(
            "xagent.web.services.builder_chat_runtime.load_builder_chat_runtime_inputs",
            runtime_loader,
        ),
        patch("xagent.web.api.websocket.get_session_local", return_value=MagicMock()),
        patch("xagent.core.agent.service.AgentService") as MockAgentService,
        patch("xagent.core.agent.trace.Tracer"),
        patch("xagent.core.memory.in_memory.InMemoryMemoryStore"),
        patch("xagent.web.user_isolated_memory.UserContext"),
        patch(
            "xagent.core.tools.adapters.vibe.agent_tool.CreateAgentTool"
        ) as MockCreateAgentTool,
        patch(
            "xagent.core.tools.adapters.vibe.agent_tool.UpdateAgentTool"
        ) as MockUpdateAgentTool,
    ):
        mock_llm.stream_chat = AsyncMock()

        # Mock agent service
        mock_agent_service = MockAgentService.return_value
        mock_agent_service.execute_task = AsyncMock(
            return_value={"output": "Agent created successfully", "status": "completed"}
        )

        # Mock websocket state
        mock_websocket.state = MagicMock()
        mock_memory = MagicMock()
        mock_websocket.state.builder_memory = mock_memory
        # Don't set builder_task_id, so the function will create a new one
        del mock_websocket.state.builder_task_id
        # Don't set builder_agent_service, so the function will create a new one
        del mock_websocket.state.builder_agent_service

        # Act
        await handle_builder_chat(mock_websocket, message_data, mock_user)

        # Assert
        # Verify AgentService was created with v2 ReAct so builder chat can use
        # native ask_user_question/send_message control tools without Auto's
        # extra pattern-selection tool calls.
        assert MockAgentService.called
        call_kwargs = MockAgentService.call_args[1]
        with patch(
            "xagent.web.services.execution_budget.resolve_execution_budget_policy",
            new_callable=AsyncMock,
            return_value=ExecutionBudgetPolicy(max_tokens=123),
        ) as resolve_budget:
            assert (await call_kwargs["budget_policy_provider"]()).max_tokens == 123
        request = resolve_budget.await_args.args[0]
        assert request.user_id == 1
        assert request.task_id == mock_websocket.state.builder_task_id
        assert request.scope is None
        assert call_kwargs["pattern"] == "react"
        assert call_kwargs["name"] == "builder_chat_agent"
        assert call_kwargs["compact_llm"] is mock_compact_llm
        # After #2219 the builder chat is the only place the knowledge-base
        # authoring tools are mounted, so pin the wiring here rather than
        # only the tool classes.
        mounted_tool_names = {
            getattr(tool, "name", None) for tool in call_kwargs["tools"]
        }
        assert {
            "create_knowledge_base_from_file",
            "create_knowledge_base_from_url",
        } <= mounted_tool_names
        assert {
            tool.embedding_model_id
            for tool in call_kwargs["tools"]
            if getattr(tool, "name", None)
            in {"create_knowledge_base_from_file", "create_knowledge_base_from_url"}
        } == {"user-default-embedding"}
        mock_agent_service.set_allowed_skills.assert_called_once_with(["agent-builder"])
        mock_agent_service.set_recovered_skill_context.assert_called_once()
        mock_agent_service.set_outbound_message_handler.assert_called_once()
        skill_context = mock_agent_service.set_recovered_skill_context.call_args.args[0]
        assert "## Available Skill: agent-builder" in skill_context

        # Verify CreateAgentTool was created (direct tool creation, not via WebToolConfig)
        assert MockCreateAgentTool.called
        assert MockUpdateAgentTool.called
        runtime_loader.assert_awaited_once_with(
            user_id=1,
            requested_file_ids=["owned-file", "another-user-file"],
            model_name=None,
            compact_model_name=None,
        )

        # Verify agent service execute_task was called
        mock_agent_service.execute_task.assert_awaited_once()
        executed_message = mock_agent_service.execute_task.await_args.kwargs["task"]
        assert "owned-file" in executed_message
        assert "another-user-file" not in executed_message


@pytest.mark.asyncio
async def test_handle_builder_chat_uses_payload_compact_model() -> None:
    mock_websocket = AsyncMock()
    mock_user = MagicMock(spec=User)
    mock_user.id = 1
    mock_user.is_admin = False

    message_data = {
        "messages": [
            {
                "role": "user",
                "content": "Create an agent for data analysis",
            }
        ],
        "models": {"general": 10, "compact": 20},
        "selectedSkills": [],
        "selectedKbs": [],
        "tool_categories": [],
        "executionMode": "balanced",
    }
    mock_llm = AsyncMock()
    mock_compact_llm = AsyncMock()
    runtime_loader = AsyncMock(
        return_value=BuilderChatRuntimeInputs(
            authorized_file_ids=(),
            llm=mock_llm,
            compact_llm=mock_compact_llm,
        )
    )

    with (
        patch(
            "xagent.web.services.builder_chat_runtime.load_builder_chat_runtime_inputs",
            runtime_loader,
        ),
        patch("xagent.web.api.websocket.get_session_local", return_value=MagicMock()),
        patch("xagent.core.agent.service.AgentService") as MockAgentService,
        patch("xagent.core.memory.in_memory.InMemoryMemoryStore"),
        patch("xagent.web.user_isolated_memory.UserContext"),
        patch("xagent.core.tools.adapters.vibe.agent_tool.CreateAgentTool"),
        patch("xagent.core.tools.adapters.vibe.agent_tool.UpdateAgentTool"),
    ):
        mock_agent_service = MockAgentService.return_value
        mock_agent_service.execute_task = AsyncMock(
            return_value={"output": "Agent created successfully", "status": "completed"}
        )

        mock_websocket.state = MagicMock()
        mock_websocket.state.builder_memory = MagicMock()
        del mock_websocket.state.builder_task_id
        del mock_websocket.state.builder_agent_service

        await handle_builder_chat(mock_websocket, message_data, mock_user)

    call_kwargs = MockAgentService.call_args[1]
    assert call_kwargs["llm"] is mock_llm
    assert call_kwargs["compact_llm"] is mock_compact_llm
    runtime_loader.assert_awaited_once_with(
        user_id=1,
        requested_file_ids=[],
        model_name=10,
        compact_model_name=20,
    )


@pytest.mark.asyncio
async def test_handle_builder_chat_waiting_for_user_sends_chat_response() -> None:
    """Builder chat should surface v2 ask_user_question as structured UI."""
    mock_websocket = AsyncMock()
    mock_user = MagicMock(spec=User)
    mock_user.id = 1
    mock_user.is_admin = False

    message_data = {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Create an agent grounded to the connected KB Velvet Enterprise FAQ"
                ),
            }
        ],
        "models": {"general": 1},
        "selectedSkills": [],
        "selectedKbs": [],
        "tool_categories": [],
        "executionMode": "balanced",
    }

    mock_llm = AsyncMock()
    runtime_loader = AsyncMock(
        return_value=BuilderChatRuntimeInputs(
            authorized_file_ids=(),
            llm=mock_llm,
            compact_llm=None,
        )
    )

    with (
        patch(
            "xagent.web.services.builder_chat_runtime.load_builder_chat_runtime_inputs",
            runtime_loader,
        ),
        patch("xagent.web.api.websocket.get_session_local", return_value=MagicMock()),
        patch("xagent.core.agent.service.AgentService") as MockAgentService,
        patch("xagent.core.memory.in_memory.InMemoryMemoryStore"),
        patch("xagent.web.user_isolated_memory.UserContext"),
    ):
        mock_agent_service = MockAgentService.return_value
        mock_agent_service.execute_task = AsyncMock(
            return_value={
                "success": False,
                "status": "waiting_for_user",
                "message": "Choose a method to provide FAQ content:",
                "interactions": [
                    {
                        "type": "action_cards",
                        "field": "kb_source",
                        "label": "Choose a method",
                        "options": [
                            {
                                "label": "Upload FAQ Documents",
                                "value": "upload",
                                "action_type": "upload",
                            }
                        ],
                    }
                ],
            }
        )

        mock_websocket.state = MagicMock()
        mock_websocket.state.builder_memory = MagicMock()
        del mock_websocket.state.builder_task_id
        del mock_websocket.state.builder_agent_service

        await handle_builder_chat(mock_websocket, message_data, mock_user)

    sent_events = [
        json.loads(call.args[0]) for call in mock_websocket.send_text.call_args_list
    ]
    task_completed = next(
        event for event in sent_events if event.get("type") == "task_completed"
    )
    chat_response = task_completed["result"]["chat_response"]
    assert chat_response["message"] == "Choose a method to provide FAQ content:"
    assert chat_response["interactions"][0]["type"] == "action_cards"
    mock_agent_service.set_allowed_skills.assert_called_once_with(["agent-builder"])
    mock_agent_service.set_recovered_skill_context.assert_called_once()
    mock_agent_service.set_outbound_message_handler.assert_called_once()


@pytest.mark.asyncio
async def test_handle_builder_chat_applies_voice_preference() -> None:
    """The builder chat's own meta-assistant must honor the user's onboarding
    voice preference the same way a saved agent's real conversation does
    (see apply_user_voice's call sites in chat.py) - before this fix, only
    agents the user created got voice injection, not this platform-owned
    assistant itself."""
    mock_websocket = AsyncMock()
    mock_user = SimpleNamespace(id=1, is_admin=False, voice="concise")

    message_data = {
        "messages": [{"role": "user", "content": "Create an agent"}],
        "models": {"general": 1},
        "selectedSkills": [],
        "selectedKbs": [],
        "tool_categories": [],
        "executionMode": "balanced",
    }

    mock_llm = AsyncMock()
    runtime_loader = AsyncMock(
        return_value=BuilderChatRuntimeInputs(
            authorized_file_ids=(),
            llm=mock_llm,
            compact_llm=None,
        )
    )

    with (
        patch(
            "xagent.web.services.builder_chat_runtime.load_builder_chat_runtime_inputs",
            runtime_loader,
        ),
        patch("xagent.web.api.websocket.get_session_local", return_value=MagicMock()),
        patch("xagent.core.agent.service.AgentService") as MockAgentService,
        patch("xagent.core.memory.in_memory.InMemoryMemoryStore"),
        patch("xagent.web.user_isolated_memory.UserContext"),
    ):
        mock_agent_service = MockAgentService.return_value
        mock_agent_service.execute_task = AsyncMock(
            return_value={"output": "Agent created successfully", "status": "completed"}
        )

        mock_websocket.state = MagicMock()
        mock_websocket.state.builder_memory = MagicMock()
        del mock_websocket.state.builder_task_id
        del mock_websocket.state.builder_agent_service

        await handle_builder_chat(mock_websocket, message_data, mock_user)

    execution_context = mock_agent_service.execute_task.await_args.kwargs["context"]
    system_prompt = execution_context["system_prompt"]
    assert "\n\n## OUTPUT VOICE\n" in system_prompt
    assert "As short as possible" in system_prompt
    # The voice tone must not bleed into create_agent/update_agent's
    # persisted name/description/instructions arguments - apply_user_voice
    # (apply_output_voice under the hood) always pairs the tone with this
    # scoping caveat, so this call site doesn't need its own.
    assert "persisted as configuration" in system_prompt
    assert "final natural-language reply" in system_prompt


@pytest.mark.asyncio
async def test_handle_builder_chat_without_voice_leaves_prompt_unchanged() -> None:
    """No voice preference means apply_user_voice is a no-op - no OUTPUT
    VOICE section, and no scoping caveat riding along with a tone that
    was never applied."""
    mock_websocket = AsyncMock()
    mock_user = SimpleNamespace(id=1, is_admin=False, voice=None)

    message_data = {
        "messages": [{"role": "user", "content": "Create an agent"}],
        "models": {"general": 1},
        "selectedSkills": [],
        "selectedKbs": [],
        "tool_categories": [],
        "executionMode": "balanced",
    }

    mock_llm = AsyncMock()
    runtime_loader = AsyncMock(
        return_value=BuilderChatRuntimeInputs(
            authorized_file_ids=(),
            llm=mock_llm,
            compact_llm=None,
        )
    )

    with (
        patch(
            "xagent.web.services.builder_chat_runtime.load_builder_chat_runtime_inputs",
            runtime_loader,
        ),
        patch("xagent.web.api.websocket.get_session_local", return_value=MagicMock()),
        patch("xagent.core.agent.service.AgentService") as MockAgentService,
        patch("xagent.core.memory.in_memory.InMemoryMemoryStore"),
        patch("xagent.web.user_isolated_memory.UserContext"),
    ):
        mock_agent_service = MockAgentService.return_value
        mock_agent_service.execute_task = AsyncMock(
            return_value={"output": "Agent created successfully", "status": "completed"}
        )

        mock_websocket.state = MagicMock()
        mock_websocket.state.builder_memory = MagicMock()
        del mock_websocket.state.builder_task_id
        del mock_websocket.state.builder_agent_service

        await handle_builder_chat(mock_websocket, message_data, mock_user)

    execution_context = mock_agent_service.execute_task.await_args.kwargs["context"]
    system_prompt = execution_context["system_prompt"]
    assert "## OUTPUT VOICE" not in system_prompt
    assert "persisted as configuration" not in system_prompt


@pytest.mark.asyncio
async def test_handle_builder_chat_hides_connectors_from_current_config() -> None:
    mock_websocket = AsyncMock()
    message_data = {
        "messages": [{"role": "user", "content": "Add web search"}],
        "models": {"general": 1},
        "tool_categories": ["file", "mcp", "mcp:github"],
    }
    runtime_loader = AsyncMock(
        return_value=BuilderChatRuntimeInputs(
            authorized_file_ids=(), llm=AsyncMock(), compact_llm=None
        )
    )

    with (
        patch(
            "xagent.web.services.builder_chat_runtime.load_builder_chat_runtime_inputs",
            runtime_loader,
        ),
        patch("xagent.web.api.websocket.get_session_local", return_value=MagicMock()),
        patch("xagent.core.agent.service.AgentService") as MockAgentService,
        patch("xagent.core.memory.in_memory.InMemoryMemoryStore"),
        patch("xagent.web.user_isolated_memory.UserContext"),
    ):
        mock_agent_service = MockAgentService.return_value
        mock_agent_service.execute_task = AsyncMock(
            return_value={"output": "done", "status": "completed"}
        )
        mock_websocket.state = MagicMock()
        del mock_websocket.state.builder_task_id
        del mock_websocket.state.builder_agent_service

        await handle_builder_chat(
            mock_websocket,
            message_data,
            SimpleNamespace(id=1, is_admin=False, voice=None),
        )

    system_prompt = mock_agent_service.execute_task.await_args.kwargs["context"][
        "system_prompt"
    ]
    assert "'tool_categories': ['file']" in system_prompt


async def test_builder_chat_tools_share_the_page_agent_and_reset_it_per_message() -> (
    None
):
    mock_websocket = AsyncMock()
    runtime_loader = AsyncMock(
        return_value=BuilderChatRuntimeInputs(
            authorized_file_ids=(), llm=AsyncMock(), compact_llm=None
        )
    )
    seen_while_running: list[int | None] = []
    prompts: list[str] = []

    with (
        patch(
            "xagent.web.services.builder_chat_runtime.load_builder_chat_runtime_inputs",
            runtime_loader,
        ),
        patch("xagent.web.api.websocket.get_session_local", return_value=MagicMock()),
        patch("xagent.core.agent.service.AgentService") as MockAgentService,
        patch("xagent.core.memory.in_memory.InMemoryMemoryStore"),
        patch("xagent.web.user_isolated_memory.UserContext"),
        patch(
            "xagent.core.tools.adapters.vibe.agent_tool.CreateAgentTool"
        ) as MockCreateAgentTool,
        patch(
            "xagent.core.tools.adapters.vibe.agent_tool.UpdateAgentTool"
        ) as MockUpdateAgentTool,
    ):
        mock_agent_service = MockAgentService.return_value

        async def execute_task(**kwargs):
            prompts.append(kwargs["context"]["system_prompt"])
            seen_while_running.append(mock_websocket.state.builder_page_agent.agent_id)
            return {"output": "done", "status": "completed"}

        mock_agent_service.execute_task = AsyncMock(side_effect=execute_task)
        mock_websocket.state = MagicMock()
        del mock_websocket.state.builder_task_id
        del mock_websocket.state.builder_agent_service
        del mock_websocket.state.builder_page_agent
        user = SimpleNamespace(id=1, is_admin=False, voice=None)

        for page_id in (5, None):
            await handle_builder_chat(
                mock_websocket,
                {"messages": [{"role": "user", "content": "hi"}], "id": page_id},
                user,
            )

    create_page = MockCreateAgentTool.call_args.kwargs["page_agent"]
    update_page = MockUpdateAgentTool.call_args.kwargs["page_agent"]
    assert create_page is update_page is mock_websocket.state.builder_page_agent
    assert seen_while_running == [5, None]
    assert "status `proposed`" in prompts[0]


@pytest.mark.asyncio
async def test_builder_review_refusal_is_visible_but_not_replayed() -> None:
    approved_history = [{"role": "assistant", "content": "An earlier answer"}]
    service = MagicMock()
    service.execute_task = AsyncMock(
        side_effect=[
            {"success": True, "input_review_rejected": True, "output": "Declined"},
            {"success": True, "output": "Next answer"},
        ]
    )
    websocket = AsyncMock()
    websocket.state = SimpleNamespace(
        builder_task_id="builder-review",
        builder_agent_service=service,
        builder_chat_history=approved_history.copy(),
    )
    user = SimpleNamespace(id=1, is_admin=False, voice=None)
    with (
        patch(
            "xagent.web.services.builder_chat_runtime.load_builder_chat_runtime_inputs",
            new_callable=AsyncMock,
            return_value=BuilderChatRuntimeInputs(
                authorized_file_ids=(), llm=AsyncMock(), compact_llm=None
            ),
        ),
        patch("xagent.web.user_isolated_memory.UserContext"),
    ):
        await handle_builder_chat(websocket, {"message": "Declined prompt"}, user)
        assert websocket.state.builder_chat_history == approved_history
        assert any(
            json.loads(call.args[0]).get("result", {}).get("content") == "Declined"
            for call in websocket.send_text.await_args_list
        )
        await handle_builder_chat(websocket, {"message": "Next question"}, user)

    assert service.execute_task.await_count == 2
    assert websocket.state.builder_chat_history == [
        *approved_history,
        {"role": "user", "content": "Next question"},
        {"role": "assistant", "content": "Next answer"},
    ]


@pytest.mark.asyncio
async def test_handle_builder_chat_no_llm() -> None:
    """
    Test that handle_builder_chat handles missing LLM gracefully.
    """
    # Arrange
    mock_websocket = AsyncMock()
    mock_user = MagicMock(spec=User)
    mock_user.id = 1
    mock_user.is_admin = False

    message_data = {
        "messages": [{"role": "user", "content": "Create an agent"}],
        "current_config": {},
        "available_options": {},
    }

    runtime_loader = AsyncMock(
        return_value=BuilderChatRuntimeInputs(
            authorized_file_ids=(),
            llm=None,
            compact_llm=None,
        )
    )

    # Mock dependencies
    with (
        patch(
            "xagent.web.services.builder_chat_runtime.load_builder_chat_runtime_inputs",
            runtime_loader,
        ),
    ):
        # Act
        await handle_builder_chat(mock_websocket, message_data, mock_user)

        # Assert
        # Verify error message was sent
        mock_websocket.send_text.assert_called()
        sent_data = json.loads(mock_websocket.send_text.call_args[0][0])
        assert sent_data["type"] == "error"
        assert "No LLM configured" in sent_data["message"]


@pytest.mark.asyncio
async def test_builder_auto_unavailable_has_safe_message_and_code():
    websocket = AsyncMock()
    user = SimpleNamespace(id=1, is_admin=False)
    with patch(
        "xagent.web.services.builder_chat_runtime.load_builder_chat_runtime_inputs",
        AsyncMock(side_effect=AutoModelUnavailableError("private model details")),
    ):
        await handle_builder_chat(websocket, {"message": "Create an agent"}, user)
    payload = json.loads(websocket.send_text.call_args.args[0])
    assert payload == {
        "type": "error",
        "message": CLIENT_SAFE_AUTO_MODEL_UNAVAILABLE,
        "error_code": "auto_model_unavailable",
    }


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
