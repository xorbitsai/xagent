"""Tool-only assistant turns must survive conversion to Anthropic messages."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from anthropic import AsyncAnthropic

from xagent.core.model.chat.basic.claude import ClaudeLLM


def _tool_call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _tools():
    return [
        {
            "type": "function",
            "function": {
                "name": "weather",
                "description": "Look up weather.",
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
                "description": "Look up current time.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]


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
    assert messages == [
        {"role": "user", "content": "Check the weather and time."},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "call_weather",
                    "name": "weather",
                    "input": {"city": "Pokhara"},
                },
                {
                    "type": "tool_use",
                    "id": "call_clock",
                    "name": "clock",
                    "input": {},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_weather",
                    "content": "Sunny",
                },
                {
                    "type": "tool_result",
                    "tool_use_id": "call_clock",
                    "content": "12:00",
                },
            ],
        },
    ]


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


def test_consecutive_tool_results_are_batched_before_following_turn():
    llm = ClaudeLLM(api_key="mock-key")
    history = [
        *_history("empty"),
        {"role": "assistant", "content": "It is sunny and 12:00."},
        {"role": "user", "content": "Thanks!"},
    ]
    _, messages = llm._convert_messages_to_anthropic_format(history)
    _assert_history(messages[:3])
    assert messages[3:] == [
        {"role": "assistant", "content": "It is sunny and 12:00."},
        {"role": "user", "content": "Thanks!"},
    ]


def test_system_message_does_not_split_adjacent_tool_results():
    llm = ClaudeLLM(api_key="mock-key")
    history = _history("empty")
    history.insert(3, {"role": "system", "content": "Be concise."})
    system, messages = llm._convert_messages_to_anthropic_format(history)
    assert system == "Be concise."
    _assert_history(messages)


def test_missing_tool_call_id_flushes_pending_results_in_order():
    llm = ClaudeLLM(api_key="mock-key")
    history = [
        {"role": "user", "content": "Run three tools."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tool_call("call_1", "weather", "{}"),
                _tool_call("call_2", "clock", "{}"),
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
        {"role": "tool", "content": "Untracked output"},
        {"role": "tool", "tool_call_id": "call_2", "content": "12:00"},
    ]
    _, messages = llm._convert_messages_to_anthropic_format(history)
    assert messages[2:] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": "Sunny",
                }
            ],
        },
        {"role": "user", "content": "Untracked output"},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_2",
                    "content": "12:00",
                }
            ],
        },
    ]


def test_tool_result_flushes_before_null_assistant_turn():
    llm = ClaudeLLM(api_key="mock-key")
    history = [
        *_history("empty"),
        {"role": "assistant", "content": None},
        {"role": "user", "content": "Continue."},
    ]
    _, messages = llm._convert_messages_to_anthropic_format(history)
    _assert_history(messages[:3])
    assert messages[3:] == [{"role": "user", "content": "Continue."}]


@pytest.mark.parametrize("method", ["chat", "stream_chat", "vision_chat"])
@pytest.mark.asyncio
async def test_parallel_tool_results_are_batched_on_the_wire(method):
    captured_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content))
        if method == "stream_chat":
            sse = (
                "event: message_start\n"
                'data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-3-5-sonnet-20241022","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":0}}}\n\n'
                "event: content_block_start\n"
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
                "event: content_block_delta\n"
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Sunny, 12:00"}}\n\n'
                "event: content_block_stop\n"
                'data: {"type":"content_block_stop","index":0}\n\n'
                "event: message_delta\n"
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":5}}\n\n'
                "event: message_stop\n"
                'data: {"type":"message_stop"}\n\n'
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=sse,
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-sonnet-20241022",
                "content": [{"type": "text", "text": "Sunny, 12:00"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = AsyncAnthropic(
            api_key="mock-key",
            http_client=http_client,
            max_retries=0,
        )
        llm = ClaudeLLM(api_key="mock-key")
        llm._client = client

        if method == "stream_chat":
            chunks = [
                chunk
                async for chunk in llm.stream_chat(_history("null"), tools=_tools())
            ]
            assert chunks[-1].finish_reason == "end_turn"
        elif method == "vision_chat":
            assert (
                await llm.vision_chat(_history("null"), tools=_tools())
                == "Sunny, 12:00"
            )
        else:
            assert await llm.chat(_history("null"), tools=_tools()) == "Sunny, 12:00"

    assert len(captured_payloads) == 1
    payload = captured_payloads[0]
    assert [tool["name"] for tool in payload["tools"]] == ["weather", "clock"]
    _assert_history(payload["messages"])
