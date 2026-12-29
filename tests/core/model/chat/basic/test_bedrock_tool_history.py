"""Tool-only assistant turns with null content must survive Bedrock conversion."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import boto3
import pytest
from botocore.stub import Stubber

from xagent.core.model.chat.basic.bedrock import BedrockLLM
from xagent.core.model.chat.types import PROVIDER_STATE_METADATA_KEY, ChunkType


def _tool_call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _history(
    content_kind: str, *, include_reasoning: bool = False
) -> list[dict[str, Any]]:
    assistant: dict[str, Any] = {
        "role": "assistant",
        "tool_calls": [
            _tool_call("call_weather", "weather", '{"city":"Pokhara"}'),
            _tool_call("call_clock", "clock", "{}"),
        ],
    }
    if content_kind != "missing":
        assistant["content"] = {"null": None, "empty": "", "list": []}[content_kind]
    if include_reasoning:
        assistant[PROVIDER_STATE_METADATA_KEY] = {
            "bedrock": {
                "reasoning_content_blocks": [
                    {
                        "index": 0,
                        "reasoningContent": {
                            "reasoningText": {
                                "text": "Need weather and time.",
                                "signature": "sig-1",
                            }
                        },
                    }
                ]
            }
        }
    return [
        {"role": "user", "content": "Check the weather and time."},
        assistant,
        {"role": "tool", "tool_call_id": "call_weather", "content": "Sunny"},
        {"role": "tool", "tool_call_id": "call_clock", "content": "12:00"},
    ]


def _assert_history(
    messages: list[dict[str, Any]], *, include_reasoning: bool = False
) -> None:
    assert messages[0] == {
        "role": "user",
        "content": [{"text": "Check the weather and time."}],
    }
    expected_assistant_content: list[dict[str, Any]] = [
        {
            "toolUse": {
                "toolUseId": "call_weather",
                "name": "weather",
                "input": {"city": "Pokhara"},
            }
        },
        {
            "toolUse": {
                "toolUseId": "call_clock",
                "name": "clock",
                "input": {},
            }
        },
    ]
    if include_reasoning:
        expected_assistant_content.insert(
            0,
            {
                "reasoningContent": {
                    "reasoningText": {
                        "text": "Need weather and time.",
                        "signature": "sig-1",
                    }
                }
            },
        )
    assert messages[1] == {
        "role": "assistant",
        "content": expected_assistant_content,
    }
    assert messages[2] == {
        "role": "user",
        "content": [
            {
                "toolResult": {
                    "toolUseId": "call_weather",
                    "content": [{"text": "Sunny"}],
                }
            },
            {
                "toolResult": {
                    "toolUseId": "call_clock",
                    "content": [{"text": "12:00"}],
                }
            },
        ],
    }


def _runtime_client() -> Any:
    return boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )


@pytest.mark.parametrize("content_kind", ["null", "missing", "empty", "list"])
def test_tool_only_assistant_history_is_preserved(content_kind: str) -> None:
    history = _history(content_kind)
    original = deepcopy(history)

    system, messages = BedrockLLM._convert_messages(history)

    assert system == []
    _assert_history(messages)
    assert history == original


def test_null_tool_only_assistant_history_preserves_reasoning_blocks() -> None:
    history = _history("null", include_reasoning=True)
    original = deepcopy(history)

    _, messages = BedrockLLM._convert_messages(history)

    _assert_history(messages, include_reasoning=True)
    assert history == original


class _FakeStreamClient:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._events = events
        self.request: dict[str, Any] | None = None

    def converse_stream(self, **request: Any) -> dict[str, Any]:
        self.request = request
        return {"stream": iter(self._events)}


def _tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "weather",
                "description": "Look up weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "clock",
                "description": "Return the current local time.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]


@pytest.mark.parametrize("content_kind", ["null", "missing"])
@pytest.mark.parametrize("method", ["chat", "stream_chat", "vision_chat"])
@pytest.mark.asyncio
async def test_tool_only_history_reaches_bedrock_converse(
    content_kind: str, method: str
) -> None:
    history = _history(content_kind)
    tools = _tools()
    _, expected_messages = BedrockLLM._convert_messages(_history("empty"))
    expected_params = {
        "modelId": "us.anthropic.claude-sonnet-4-6",
        "messages": expected_messages,
        "inferenceConfig": {"maxTokens": 4096},
        "toolConfig": {
            "tools": [
                {
                    "toolSpec": {
                        "name": "weather",
                        "description": "Look up weather for a city.",
                        "inputSchema": {
                            "json": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            }
                        },
                    }
                },
                {
                    "toolSpec": {
                        "name": "clock",
                        "description": "Return the current local time.",
                        "inputSchema": {"json": {"type": "object", "properties": {}}},
                    }
                },
            ],
            "toolChoice": {"auto": {}},
        },
    }
    if method == "stream_chat":
        stream_client = _FakeStreamClient(
            [
                {"messageStart": {"role": "assistant"}},
                {
                    "contentBlockDelta": {
                        "contentBlockIndex": 0,
                        "delta": {"text": "Sunny, 12:00"},
                    }
                },
                {"messageStop": {"stopReason": "end_turn"}},
            ]
        )
        llm = BedrockLLM("us.anthropic.claude-sonnet-4-6", client=stream_client)
        chunks = [chunk async for chunk in llm.stream_chat(history, tools=tools)]
        assert any(
            chunk.type == ChunkType.TOKEN and chunk.content == "Sunny, 12:00"
            for chunk in chunks
        )
        assert chunks[-1].finish_reason == "end_turn"
        assert stream_client.request == expected_params
        return

    client = _runtime_client()
    stubber = Stubber(client)
    stubber.add_response(
        "converse",
        {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "Sunny, 12:00"}],
                }
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
            "metrics": {"latencyMs": 1},
        },
        expected_params,
    )

    llm = BedrockLLM("us.anthropic.claude-sonnet-4-6", client=client)
    with stubber:
        result = await getattr(llm, method)(history, tools=tools)
        assert isinstance(result, dict)
        assert result["content"] == "Sunny, 12:00"
    stubber.assert_no_pending_responses()


@pytest.mark.parametrize(
    "assistant",
    [
        {"role": "assistant", "content": None},
        {"role": "assistant", "content": None, "tool_calls": []},
    ],
)
def test_null_assistant_content_without_tool_calls_still_raises(
    assistant: dict[str, Any],
) -> None:
    with pytest.raises(
        ValueError, match="Bedrock message content must be text or a content list"
    ):
        BedrockLLM._convert_messages(
            [
                {"role": "user", "content": "Hello"},
                assistant,
            ]
        )


def test_text_and_tool_calls_are_preserved_together() -> None:
    _, messages = BedrockLLM._convert_messages(
        [
            {
                "role": "assistant",
                "content": "Looking this up.",
                "tool_calls": [_tool_call("call_clock", "clock", "{}")],
            }
        ]
    )
    assert messages == [
        {
            "role": "assistant",
            "content": [
                {"text": "Looking this up."},
                {
                    "toolUse": {
                        "toolUseId": "call_clock",
                        "name": "clock",
                        "input": {},
                    }
                },
            ],
        }
    ]
