"""Models that do not act on an agent's reasoning effort never send it on."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from xagent.core.model.chat.basic.bedrock import BedrockLLM
from xagent.core.model.chat.basic.claude import ClaudeLLM
from xagent.core.model.chat.basic.xinference import XinferenceLLM
from xagent.core.model.chat.basic.zhipu import ZhipuLLM

MESSAGES = [{"role": "user", "content": "hello"}]


async def _claude() -> dict[str, Any]:
    llm = ClaudeLLM(model_name="claude-sonnet-4-5", api_key="k")
    client = AsyncMock()
    client.messages.create.return_value = SimpleNamespace(
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text="ok")],
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
    )
    llm._client = client
    await llm.chat(MESSAGES, agent_reasoning_effort="high")
    return dict(client.messages.create.call_args.kwargs)


async def _zhipu() -> dict[str, Any]:
    client = MagicMock()
    message = SimpleNamespace(content="ok", tool_calls=None)
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=None,
    )
    with patch("xagent.core.model.chat.basic.zhipu.ZhipuAiClient", return_value=client):
        llm = ZhipuLLM(api_key="k")
    llm._client = client
    await llm.chat(MESSAGES, agent_reasoning_effort="high")
    return dict(client.chat.completions.create.call_args.kwargs)


async def _xinference() -> dict[str, Any]:
    handle = SimpleNamespace(
        chat=AsyncMock(return_value={"content": "ok"}), close=AsyncMock()
    )
    client = SimpleNamespace(
        get_chat_model=AsyncMock(return_value=(handle, False)),
        supports_agent_cache_lifecycle=lambda _: False,
        close=AsyncMock(),
    )
    llm = XinferenceLLM(model_name="model")
    llm._client = client
    await llm.chat(MESSAGES, agent_reasoning_effort="high")
    return dict(handle.chat.call_args.kwargs["generate_config"])


async def _bedrock() -> dict[str, Any]:
    llm = BedrockLLM("us.anthropic.claude-sonnet-4-6")
    return llm._request(
        MESSAGES,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        {"agent_reasoning_effort": "high"},
    )


_CASES: list[Callable[[], Any]] = [_claude, _zhipu, _xinference, _bedrock]


@pytest.mark.asyncio
@pytest.mark.parametrize("build", _CASES, ids=lambda f: f.__name__.lstrip("_"))
async def test_the_agent_value_never_reaches_the_request(build) -> None:
    params = await build()

    assert "agent_reasoning_effort" not in str(params)
    assert "reasoning_effort" not in params
