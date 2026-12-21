"""Tool-only assistant turns must survive conversion to Anthropic messages."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from xagent.core.model.chat.basic.claude import ClaudeLLM


def _tool_call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _history(content_kind):
    assistant = {
        "role": "assistant",
        "tool_calls": [
            _tool_call("call_weather", "weather", '{"city":"Pokhara"}'),
            _tool_call("call_clock", "clock", "{}"),
        ],
    }
    if content_kind != "missing":
        assistant["content"] = {"null": None, "empty": "", "list": []}[content_kind]
    return [
        {"role": "user", "content": "Check the weather and time."},
        assistant,
        {"role": "tool", "tool_call_id": "call_weather", "content": "Sunny"},
        {"role": "tool", "tool_call_id": "call_clock", "content": "12:00"},
    ]


def _assert_history(messages):
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == [
        {
            "type": "tool_use",
            "id": "call_weather",
            "name": "weather",
            "input": {"city": "Pokhara"},
        },
        {"type": "tool_use", "id": "call_clock", "name": "clock", "input": {}},
    ]
    result_messages = messages[2:]
    assert all(message["role"] == "user" for message in result_messages)
    result_ids = [
        block["tool_use_id"]
        for message in result_messages
        for block in message["content"]
        if block["type"] == "tool_result"
    ]
    assert sorted(result_ids) == ["call_clock", "call_weather"]


@pytest.mark.parametrize("content_kind", ["null", "missing", "empty", "list"])
def test_tool_only_assistant_history_is_preserved(content_kind):
    llm = ClaudeLLM(api_key="mock-key")
    history = _history(content_kind)
    original = deepcopy(history)

    system, messages = llm._convert_messages_to_anthropic_format(history)

    assert system is None
    _assert_history(messages)
    assert history == original


@pytest.mark.parametrize("content_kind", ["null", "missing"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_tool_only_history_reaches_provider(content_kind, streaming):
    llm = ClaudeLLM(api_key="mock-key")
    create = AsyncMock()
    llm._client = SimpleNamespace(messages=SimpleNamespace(create=create))
    if streaming:

        async def events():
            yield SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="end_turn"),
            )

        create.return_value = events()
        chunks = [chunk async for chunk in llm.stream_chat(_history(content_kind))]
        assert chunks[-1].finish_reason == "end_turn"
    else:
        create.return_value = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Sunny, 12:00")],
            stop_reason="end_turn",
        )
        assert await llm.chat(_history(content_kind)) == "Sunny, 12:00"

    create.assert_awaited_once()
    _assert_history(create.call_args.kwargs["messages"])


def test_null_turn_without_tools_keeps_existing_conversion_behavior():
    llm = ClaudeLLM(api_key="mock-key")
    system, messages = llm._convert_messages_to_anthropic_format(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "assistant", "content": None},
            {"role": "user", "content": "Hello"},
        ]
    )
    assert system == "Be concise."
    assert messages == [{"role": "user", "content": "Hello"}]


@pytest.mark.parametrize(
    "content", ["Looking this up.", [{"type": "text", "text": "Looking this up."}]]
)
def test_text_and_tool_calls_are_preserved_together(content):
    llm = ClaudeLLM(api_key="mock-key")
    _, messages = llm._convert_messages_to_anthropic_format(
        [
            {
                "role": "assistant",
                "content": content,
                "tool_calls": [_tool_call("call_clock", "clock", "{}")],
            }
        ]
    )
    assert messages == [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Looking this up."},
                {"type": "tool_use", "id": "call_clock", "name": "clock", "input": {}},
            ],
        }
    ]


def test_null_history_does_not_mutate_tool_arguments():
    llm = ClaudeLLM(api_key="mock-key")
    history = _history("null")
    original = deepcopy(history)
    _, messages = llm._convert_messages_to_anthropic_format(history)
    messages[1]["content"][0]["input"]["city"] = "Kathmandu"
    assert history == original
