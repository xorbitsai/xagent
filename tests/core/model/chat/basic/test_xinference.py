import asyncio
import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from xinference_client.client.restful.async_restful_client import (
    AsyncRESTfulChatModelHandle,
)

from xagent.core.agent.runtime import PatternRuntime
from xagent.core.model import public_xinference as native
from xagent.core.model.chat.basic.xinference import XinferenceLLM, _create_async_client
from xagent.core.model.chat.error import retry_on
from xagent.core.model.chat.exceptions import LLMTimeoutError
from xagent.core.model.chat.routing_context import (
    xinference_interactive_requests,
    xinference_routing_key,
)
from xagent.core.model.chat.timeout_config import TimeoutConfig
from xagent.core.model.chat.types import ChunkType


class TestXinferenceLLM:
    @pytest.mark.asyncio
    async def test_reused_handles_recover_and_drop_native_hints(self, monkeypatch):
        from xagent.core.model.chat.cache_lifecycle import AgentCacheSession

        now = 100.0
        monkeypatch.setattr(native, "monotonic", lambda: now)
        plain = {"model_type": "LLM", "model_ability": ["chat"]}
        enabled = dict(
            plain,
            supports_chat_session_affinity=True,
            supports_agent_cache_lifecycle=True,
            supports_chat_priority=True,
        )
        describe = AsyncMock(side_effect=[plain, enabled, plain])
        monkeypatch.setattr(
            native.PublicAsyncXinferenceClient, "describe_model", describe
        )
        requests = []

        async def chunks():
            yield {"choices": [{"delta": {"content": "OK"}}]}

        async def chat(handle, *, generate_config, **kwargs):
            requests.append(generate_config)
            return chunks() if generate_config.get("stream") else {"content": "OK"}

        monkeypatch.setattr(AsyncRESTfulChatModelHandle, "chat", chat)
        first, second = [
            XinferenceLLM("model", base_url="https://xinference.example")
            for _ in range(2)
        ]
        session = AgentCacheSession()
        messages = [{"role": "user", "content": "Reply OK"}]
        hints = {"routing_key", "cache_session", "priority_hint"}
        token = xinference_routing_key.set("task-key")
        try:
            with xinference_interactive_requests(True):
                await session.create_task(first.chat(messages))
                now += native._DISCOVERY_TTL - 1
                await session.create_task(second.chat(messages))
                assert all(hints.isdisjoint(req) for req in requests)
                assert describe.await_count == 1
                handles = first._model_handle, second._model_handle

                # Both clients should honor the original expiry, even the late joiner.
                now += 1

                async def stream():
                    return [c.delta async for c in second.stream_chat(messages)]

                _, deltas = await asyncio.gather(
                    session.create_task(first.chat(messages)),
                    session.create_task(stream()),
                )
                assert deltas == ["OK"]
                assert describe.await_count == 2
                for req in requests[-2:]:
                    assert req["routing_key"] == "task-key"
                    assert req["priority_hint"] == -1
                    assert req["cache_session"]["id"] == session.id

                now += native._DISCOVERY_TTL
                await session.create_task(second.chat(messages))
                await session.create_task(first.chat(messages))
                assert describe.await_count == 3
                assert all(hints.isdisjoint(req) for req in requests[-2:])
                assert (first._model_handle, second._model_handle) == handles
                # A running session can still hold the earlier notification callback.
                notify = AsyncMock()
                monkeypatch.setattr(first._client, "update_cache_session", notify)
                await first._update_cache_session({"phase": "waiting"})
                notify.assert_not_awaited()
        finally:
            xinference_routing_key.reset(token)
            await first.close()
            await second.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["502", "timeout"])
    async def test_refresh_failure_keeps_chat_usable_and_retries(
        self, monkeypatch, failure
    ):
        now = 0.0
        monkeypatch.setattr(native, "monotonic", lambda: now)
        description = dict(
            model_type="LLM", model_ability=["chat"], supports_chat_priority=True
        )

        async def describe(uid):
            if now == native._DISCOVERY_TTL:
                if failure == "502":
                    raise native.XinferenceAPIError("gateway", status_code=502)
                await asyncio.Event().wait()
            return description

        discover = AsyncMock(side_effect=describe)
        monkeypatch.setattr(
            native.PublicAsyncXinferenceClient, "describe_model", discover
        )
        chat = AsyncMock(return_value={"content": "OK"})
        monkeypatch.setattr(AsyncRESTfulChatModelHandle, "chat", chat)
        messages = [{"role": "user", "content": "Reply OK"}]
        async with XinferenceLLM(
            "model", base_url="https://xinference.example", timeout=1
        ) as llm:
            with xinference_interactive_requests(True):
                await llm.chat(messages)
                now += native._DISCOVERY_TTL
                await asyncio.gather(*(llm.chat(messages) for _ in range(8)))
                assert discover.await_count == 2
                now += native._REFRESH_RETRY_DELAY
                await llm.chat(messages)
                assert discover.await_count == 3
        priorities = [
            call.kwargs["generate_config"].get("priority_hint")
            for call in chat.await_args_list
        ]
        assert priorities == [-1] + [None] * 8 + [-1]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("supports_priority", [False, True])
    async def test_only_interactive_requests_get_supported_chat_priority(
        self, monkeypatch, stream, supports_priority
    ):
        description = {"model_type": "LLM", "model_ability": ["chat"]}
        if supports_priority:
            description["supports_chat_priority"] = True
        describe = AsyncMock(return_value=description)
        monkeypatch.setattr(
            "xagent.core.model.public_xinference.PublicAsyncXinferenceClient.describe_model",
            describe,
        )
        requests = []

        async def chat(self, **kwargs):
            requests.append(kwargs["generate_config"].copy())
            if stream:

                async def result():
                    yield {"choices": [{"delta": {"content": "OK"}}]}

                return result()
            return {"content": "OK"}

        monkeypatch.setattr(
            "xagent.core.model.public_xinference.AsyncRESTfulChatModelHandle.chat",
            chat,
        )
        llm = XinferenceLLM(model_name="model", base_url="https://xinference.example")

        async def call(**kwargs):
            messages = [{"role": "user", "content": "Reply OK"}]
            if stream:
                assert [
                    c.delta async for c in llm.stream_chat(messages=messages, **kwargs)
                ] == ["OK"]
            else:
                await llm.chat(messages=messages, **kwargs)

        try:
            with xinference_interactive_requests(True):
                await call()
                await call(priority=0)
            await call()
        finally:
            await llm.close()
        describe.assert_awaited_once_with("model")
        assert requests[0].get("priority_hint") == (-1 if supports_priority else None)
        assert requests[1]["priority"] == 0
        assert "priority_hint" not in requests[1]
        assert "priority_hint" not in requests[2]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("supports_affinity", [False, True])
    async def test_chat_uses_discovered_session_affinity(
        self, monkeypatch, supports_affinity: bool
    ) -> None:
        description = {"model_type": "LLM", "model_ability": ["chat"]}
        if supports_affinity:
            description["supports_chat_session_affinity"] = True

        def response(body):
            return MagicMock(
                status=200,
                json=AsyncMock(return_value=body),
                wait_for_close=AsyncMock(),
            )

        get = AsyncMock(return_value=response(description))
        post = AsyncMock(return_value=response({"content": "OK"}))
        monkeypatch.setattr(aiohttp.ClientSession, "get", get)
        monkeypatch.setattr(aiohttp.ClientSession, "post", post)
        llm = XinferenceLLM(model_name="model", base_url="https://xinference.example")
        token = xinference_routing_key.set("task-key")
        try:
            for _ in range(2):
                await llm.chat(messages=[{"role": "user", "content": "Reply OK"}])
        finally:
            xinference_routing_key.reset(token)
            await llm.close()
        get.assert_awaited_once()
        assert get.await_args.args == ("https://xinference.example/v1/models/model",)
        assert post.await_count == 2
        for call in post.await_args_list:
            if supports_affinity:
                assert call.kwargs["json"]["routing_key"] == "task-key"
            else:
                assert "routing_key" not in call.kwargs["json"]

    @pytest.mark.asyncio
    async def test_stream_chat_does_not_block_event_loop_before_first_token(
        self,
    ) -> None:
        release_stream = asyncio.Event()

        class BlockingModelHandle:
            async def chat(self, **kwargs: object):
                async def generate():
                    await release_stream.wait()
                    yield {
                        "choices": [
                            {
                                "delta": {"content": "ok"},
                                "finish_reason": None,
                            }
                        ]
                    }

                return generate()

        llm = XinferenceLLM(
            model_name="qwen3.8",
            timeout_config=TimeoutConfig(
                first_token_timeout=1,
                token_interval_timeout=1,
            ),
        )
        llm._client = MagicMock()
        llm._model_handle = BlockingModelHandle()

        heartbeat_completed = asyncio.Event()

        async def heartbeat() -> None:
            await asyncio.sleep(0)
            heartbeat_completed.set()

        heartbeat_task = asyncio.create_task(heartbeat())

        async def release_later() -> None:
            await asyncio.wait_for(heartbeat_completed.wait(), timeout=0.5)
            release_stream.set()

        release_task = asyncio.create_task(release_later())
        try:
            chunks = [
                chunk
                async for chunk in llm.stream_chat(
                    messages=[{"role": "user", "content": "hello"}]
                )
            ]
        finally:
            release_stream.set()
            await release_task

        await heartbeat_task
        assert heartbeat_completed.is_set()
        assert [chunk.delta for chunk in chunks] == ["ok"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("separate_usage_chunk", [False, True])
    async def test_stream_chat_requests_and_surfaces_usage(
        self, separate_usage_chunk: bool
    ) -> None:
        captured_generate_config: dict[str, object] = {}
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "prompt_tokens_details": {"cached_tokens": 60},
        }

        class ModelHandle:
            async def chat(self, **kwargs: object):
                generate_config = kwargs["generate_config"]
                assert isinstance(generate_config, dict)
                captured_generate_config.update(generate_config)

                async def generate():
                    yield {
                        "choices": [
                            {
                                "delta": {"content": ""},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": usage,
                    }
                    if separate_usage_chunk:
                        yield {
                            "choices": [],
                            "usage": usage,
                        }

                return generate()

        llm = XinferenceLLM(model_name="qwen3.8")
        llm._client = MagicMock()
        llm._model_handle = ModelHandle()

        with patch(
            "xagent.core.model.chat.basic.xinference.add_token_usage"
        ) as add_usage:
            chunks = [
                chunk
                async for chunk in llm.stream_chat(
                    messages=[{"role": "user", "content": "hello"}]
                )
            ]

        assert captured_generate_config["stream_options"] == {"include_usage": True}
        assert [chunk.type for chunk in chunks] == [ChunkType.END, ChunkType.USAGE]
        assert chunks[-1].usage == usage
        add_usage.assert_called_once_with(
            input_tokens=100,
            output_tokens=5,
            model="qwen3.8",
            model_id="",
            call_type="stream_chat",
            cached_input_tokens=60,
        )

    @pytest.mark.asyncio
    async def test_stream_chat_yields_every_part_of_one_chunk(self) -> None:
        function = {"name": "save", "arguments": "{}"}

        class ModelHandle:
            async def chat(self, **kwargs: object):
                async def generate():
                    yield {"choices": [{"delta": None, "finish_reason": None}]}
                    yield {
                        "choices": [
                            {
                                "delta": {
                                    "content": "Saving.",
                                    "tool_calls": [{"index": 0, "function": function}],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }

                return generate()

        llm = XinferenceLLM(model_name="qwen3.8")
        llm._client = MagicMock()
        llm._model_handle = ModelHandle()

        text, call = [
            chunk
            async for chunk in llm.stream_chat(
                messages=[{"role": "user", "content": "hello"}]
            )
        ]

        assert (text.type, text.content) == (ChunkType.TOKEN, "Saving.")
        assert call.type == ChunkType.TOOL_CALL
        assert call.tool_calls[0]["function"] == function
        assert call.finish_reason == "tool_calls"

    @pytest.mark.asyncio
    async def test_stream_chat_enforces_timeout_while_waiting_for_first_token(
        self,
    ) -> None:
        release_stream = asyncio.Event()

        class BlockingModelHandle:
            async def chat(self, **kwargs: object):
                async def generate():
                    await release_stream.wait()
                    yield {
                        "choices": [
                            {
                                "delta": {"content": "late"},
                                "finish_reason": None,
                            }
                        ]
                    }

                return generate()

        llm = XinferenceLLM(
            model_name="qwen3.8",
            timeout_config=TimeoutConfig(
                first_token_timeout=0.02,
                token_interval_timeout=0.02,
            ),
        )
        llm._client = MagicMock()
        llm._model_handle = BlockingModelHandle()

        try:
            with pytest.raises(LLMTimeoutError, match="First token timeout"):
                async for _ in llm.stream_chat(
                    messages=[{"role": "user", "content": "hello"}]
                ):
                    pass
        finally:
            release_stream.set()

    @pytest.mark.asyncio
    async def test_chat_timeout_is_retryable(self) -> None:
        class BlockingModelHandle:
            async def chat(self, **kwargs: object):
                await asyncio.Event().wait()

        llm = XinferenceLLM(model_name="qwen3.8", timeout=0.02)
        llm._client = MagicMock()
        llm._model_handle = BlockingModelHandle()

        with pytest.raises(LLMTimeoutError, match="Xinference chat timeout") as exc:
            await llm.chat(messages=[{"role": "user", "content": "hello"}])

        assert retry_on(exc.value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("blocking_phase", ["get_model", "chat"])
    async def test_stream_first_token_timeout_bounds_request_initiation(
        self, blocking_phase: str
    ) -> None:
        class BlockingClient:
            async def get_chat_model(self, model_uid: str):
                await asyncio.Event().wait()

        class BlockingModelHandle:
            async def chat(self, **kwargs: object):
                await asyncio.Event().wait()

        llm = XinferenceLLM(
            model_name="qwen3.8",
            timeout_config=TimeoutConfig(
                first_token_timeout=0.02,
                token_interval_timeout=1,
            ),
        )
        if blocking_phase == "get_model":
            llm._client = BlockingClient()
        else:
            llm._client = MagicMock()
            llm._model_handle = BlockingModelHandle()

        with pytest.raises(LLMTimeoutError, match="First token timeout"):
            async for _ in llm.stream_chat(
                messages=[{"role": "user", "content": "hello"}]
            ):
                pass

    @pytest.mark.asyncio
    async def test_stream_chat_enforces_token_interval_timeout_and_closes_stream(
        self,
    ) -> None:
        class TrackingStream:
            def __init__(self) -> None:
                self._first = True
                self.closed = False

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self._first:
                    self._first = False
                    return {
                        "choices": [
                            {
                                "delta": {"content": "first"},
                                "finish_reason": None,
                            }
                        ]
                    }
                await asyncio.Event().wait()

            async def aclose(self) -> None:
                self.closed = True

        stream = TrackingStream()

        class ModelHandle:
            async def chat(self, **kwargs: object):
                return stream

        llm = XinferenceLLM(
            model_name="qwen3.8",
            timeout_config=TimeoutConfig(
                first_token_timeout=1,
                token_interval_timeout=0.02,
            ),
        )
        llm._client = MagicMock()
        llm._model_handle = ModelHandle()

        chunks = []
        with pytest.raises(LLMTimeoutError, match="Token interval timeout"):
            async for chunk in llm.stream_chat(
                messages=[{"role": "user", "content": "hello"}]
            ):
                chunks.append(chunk)

        assert [chunk.delta for chunk in chunks] == ["first"]
        assert stream.closed

    @pytest.mark.asyncio
    async def test_stream_chat_keeps_first_deadline_until_payload(self) -> None:
        class DelayedPayloadStream:
            def __init__(self) -> None:
                self._index = 0

            def __aiter__(self):
                return self

            async def __anext__(self):
                self._index += 1
                if self._index == 1:
                    return {
                        "choices": [
                            {
                                "delta": {"role": "assistant", "content": ""},
                                "finish_reason": None,
                            }
                        ]
                    }
                if self._index == 2:
                    await asyncio.sleep(0.05)
                    return {
                        "choices": [
                            {
                                "delta": {"content": "first payload"},
                                "finish_reason": None,
                            }
                        ]
                    }
                raise StopAsyncIteration

            async def aclose(self) -> None:
                pass

        class ModelHandle:
            async def chat(self, **kwargs: object):
                return DelayedPayloadStream()

        llm = XinferenceLLM(
            model_name="qwen3.8",
            timeout_config=TimeoutConfig(
                first_token_timeout=0.2,
                token_interval_timeout=0.02,
            ),
        )
        llm._client = MagicMock()
        llm._model_handle = ModelHandle()

        chunks = [
            chunk
            async for chunk in llm.stream_chat(
                messages=[{"role": "user", "content": "hello"}]
            )
        ]

        assert [chunk.delta for chunk in chunks] == ["first payload"]

    @pytest.mark.asyncio
    async def test_stream_chat_preserves_transport_timeout_cause(self) -> None:
        transport_error = asyncio.TimeoutError("SDK read timed out")

        class TransportTimeoutStream:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise transport_error

            async def aclose(self) -> None:
                pass

        class ModelHandle:
            async def chat(self, **kwargs: object):
                return TransportTimeoutStream()

        llm = XinferenceLLM(
            model_name="qwen3.8",
            timeout_config=TimeoutConfig(
                first_token_timeout=1,
                token_interval_timeout=1,
            ),
        )
        llm._client = MagicMock()
        llm._model_handle = ModelHandle()

        with pytest.raises(LLMTimeoutError, match="transport timeout") as exc:
            async for _ in llm.stream_chat(
                messages=[{"role": "user", "content": "hello"}]
            ):
                pass

        assert exc.value.__cause__ is transport_error

    @pytest.mark.asyncio
    async def test_stream_chat_outer_close_closes_inner_iterator(self) -> None:
        class TrackingStream:
            def __init__(self) -> None:
                self.closed = 0

            def __aiter__(self):
                return self

            async def __anext__(self):
                return {
                    "choices": [
                        {
                            "delta": {"content": "first"},
                            "finish_reason": None,
                        }
                    ]
                }

            async def aclose(self) -> None:
                self.closed += 1

        stream = TrackingStream()

        class ModelHandle:
            async def chat(self, **kwargs: object):
                return stream

        llm = XinferenceLLM(model_name="qwen3.8")
        llm._client = MagicMock()
        llm._model_handle = ModelHandle()
        outer = llm.stream_chat(messages=[{"role": "user", "content": "hello"}])

        chunk = await outer.__anext__()
        await outer.aclose()

        assert chunk.delta == "first"
        assert stream.closed == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("api_key", "expected_authorization"),
        [(None, None), ("secret", "Bearer secret")],
    )
    async def test_async_client_skips_sync_auth_probe(
        self, api_key: str | None, expected_authorization: str | None
    ) -> None:
        with patch(
            "requests.Session.get",
            side_effect=AssertionError("synchronous auth probe must not run"),
        ):
            client = _create_async_client("https://xinference.example.com", api_key)

        try:
            assert client._headers.get("Authorization") == expected_authorization
        finally:
            await client.close()

    def test_parse_stream_chunks_accumulates_tool_arguments_by_index(self) -> None:
        llm = XinferenceLLM(model_name="qwen3.5")
        accumulated_tool_calls: list = []

        [first_chunk] = llm._parse_stream_chunks(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "auto_decision",
                                        "arguments": "{",
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            },
            accumulated_tool_calls,
        )
        [second_chunk] = llm._parse_stream_chunks(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": '"action":"react"}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            },
            accumulated_tool_calls,
        )
        [final_chunk] = llm._parse_stream_chunks(
            {
                "choices": [
                    {
                        "delta": {"content": ""},
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            accumulated_tool_calls,
        )

        assert first_chunk.type == ChunkType.TOOL_CALL
        assert second_chunk.tool_calls[0]["function"]["arguments"] == (
            '{"action":"react"}'
        )
        assert final_chunk.finish_reason == "tool_calls"
        assert final_chunk.tool_calls == [
            {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "auto_decision",
                    "arguments": '{"action":"react"}',
                },
            }
        ]

    def test_parse_stream_chunks_does_not_merge_mismatched_tool_call_index(
        self,
    ) -> None:
        llm = XinferenceLLM(model_name="qwen3.5")
        accumulated_tool_calls: list = []

        llm._parse_stream_chunks(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "auto_decision",
                                        "arguments": "{",
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            },
            accumulated_tool_calls,
        )

        [chunk] = llm._parse_stream_chunks(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 1,
                                    "function": {
                                        "arguments": '"action":"react"}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            },
            accumulated_tool_calls,
        )

        assert chunk.tool_calls == [
            {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "auto_decision",
                    "arguments": "{",
                },
            }
        ]

    def test_parse_stream_chunks_handles_null_tool_call_function(self) -> None:
        llm = XinferenceLLM(model_name="qwen3.5")
        accumulated_tool_calls: list = []

        [chunk] = llm._parse_stream_chunks(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": None,
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            },
            accumulated_tool_calls,
        )

        assert chunk.tool_calls == [
            {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "",
                    "arguments": "",
                },
            }
        ]

    @pytest.mark.parametrize("finish_reason", [None, "tool_calls"])
    def test_parse_stream_chunks_keeps_a_tool_call_sent_with_text(
        self, finish_reason: str | None
    ) -> None:
        tool_call = {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": "save", "arguments": "{}"},
        }

        text, call = XinferenceLLM(model_name="qwen3.5")._parse_stream_chunks(
            {
                "choices": [
                    {
                        "delta": {"content": "Saving.", "tool_calls": [tool_call]},
                        "finish_reason": finish_reason,
                    }
                ]
            },
            [],
        )

        assert (text.type, text.content) == (ChunkType.TOKEN, "Saving.")
        assert not text.finish_reason
        assert (call.type, call.tool_calls) == (ChunkType.TOOL_CALL, [tool_call])
        assert (call.finish_reason or None) == finish_reason

    @pytest.mark.parametrize(
        ("delta", "chunk_type"),
        [
            ({"content": "half an"}, ChunkType.TOKEN),
            (
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "function": {"name": "save", "arguments": '{"te'},
                        }
                    ]
                },
                ChunkType.TOOL_CALL,
            ),
            (None, ChunkType.END),
        ],
    )
    def test_parse_stream_chunks_keeps_the_finish_reason(
        self, delta: dict | None, chunk_type: ChunkType
    ) -> None:
        [chunk] = XinferenceLLM(model_name="qwen3.5")._parse_stream_chunks(
            {"choices": [{"delta": delta, "finish_reason": "length"}]}, []
        )

        assert (chunk.type, chunk.finish_reason) == (chunk_type, "length")

    def test_parse_stream_chunks_keeps_tool_calls_without_ids(self) -> None:
        llm = XinferenceLLM(model_name="qwen3.5")
        accumulated_tool_calls: list = []

        for fragments in (
            [(0, {"name": "read", "arguments": '{"a"'})],
            [(0, {"arguments": ":1}"}), (1, {"name": "save", "arguments": "{}"})],
        ):
            [chunk] = llm._parse_stream_chunks(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": index, "id": None, "function": function}
                                    for index, function in fragments
                                ]
                            }
                        }
                    ]
                },
                accumulated_tool_calls,
            )

        assert [c["function"] for c in chunk.tool_calls] == [
            {"name": "read", "arguments": '{"a":1}'},
            {"name": "save", "arguments": "{}"},
        ]
        first_id, second_id = (c["id"] for c in chunk.tool_calls)
        assert first_id and second_id and first_id != second_id

    def test_parse_stream_chunks_skips_a_call_without_id_and_index(self) -> None:
        tool_call = {"function": {"name": "read", "arguments": "{}"}}

        assert not XinferenceLLM(model_name="qwen3.5")._parse_stream_chunks(
            {"choices": [{"delta": {"tool_calls": [tool_call]}}]}, []
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("fragments", "expected"),
        [
            pytest.param(
                [
                    (0, None, "read", '{"x":1}'),
                    (1, "tool_call_0", "save", '{"y":2}'),
                ],
                [(None, "read", '{"x":1}'), ("tool_call_0", "save", '{"y":2}')],
                id="missing_id_then_provider_id",
            ),
            pytest.param(
                [
                    (0, "tool_call_1", "read", '{"x":1}'),
                    (1, None, "save", '{"y":2}'),
                ],
                [("tool_call_1", "read", '{"x":1}'), (None, "save", '{"y":2}')],
                id="provider_id_then_missing_id",
            ),
            pytest.param(
                [
                    (0, None, "read", '{"x"'),
                    (0, "call_real", None, ":1"),
                    (0, None, None, "}"),
                ],
                [("call_real", "read", '{"x":1}')],
                id="late_provider_id",
            ),
            pytest.param(
                [(0, "same", "read", '{"x":1}'), (1, "same", "save", '{"y":2}')],
                [("same", "read", '{"x":1}'), (None, "save", '{"y":2}')],
                id="one_provider_id_on_two_indexes",
            ),
            pytest.param(
                [(0, "call_1", "read", '{"x"'), (1, "call_1", None, ":1}")],
                [("call_1", "read", '{"x":1}')],
                id="index_changes_within_a_call",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", '{"x":1}'),
                    (1, None, "save", '{"y"'),
                    (1, "call_1", None, ":2}"),
                ],
                [("call_1", "read", '{"x":1}'), (None, "save", '{"y":2}')],
                id="late_id_of_another_call",
            ),
            pytest.param(
                [(None, "call_1", "read", '{"x"'), (None, None, None, ":1}")],
                [("call_1", "read", '{"x":1}')],
                id="no_index_and_no_id_on_the_only_call",
            ),
            pytest.param(
                [
                    (None, "call_1", "read", '{"x"'),
                    (0, "call_1", None, ":1"),
                    (0, None, None, "}"),
                ],
                [("call_1", "read", '{"x":1}')],
                id="late_index",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", "{}"),
                    (0, "call_2", "read", "{}"),
                    (1, "call_3", "save", '{"y":2}'),
                ],
                [
                    ("call_1", "read", "{}"),
                    ("call_2", "read", "{}"),
                    ("call_3", "save", '{"y":2}'),
                ],
                id="index_restarts_for_whole_calls",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", ""),
                    (0, "call_2", "read", '{"x"'),
                    (0, "call_3", "read", ":1}"),
                ],
                [("call_3", "read", '{"x":1}')],
                id="new_id_on_every_fragment",
            ),
            pytest.param(
                [(0, "call_1", "read", '{"x":1}'), (0, "call_1", "read", "\n")],
                [("call_1", "read", '{"x":1}\n')],
                id="id_and_name_on_every_fragment",
            ),
            pytest.param(
                [(0, None, "read", '{"x":1}'), (0, None, "read", "\n")],
                [(None, "read", '{"x":1}\n')],
                id="name_on_every_fragment",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", "{}"),
                    (1, "call_2", "read", "{}"),
                    (0, "call_3", "save", "{}"),
                ],
                [
                    ("call_1", "read", "{}"),
                    ("call_2", "read", "{}"),
                    ("call_3", "save", "{}"),
                ],
                id="index_restarts_after_two_calls",
            ),
            pytest.param(
                [(0, None, "read", '{"x":1}'), (0, "call_1", "read", "")],
                [("call_1", "read", '{"x":1}')],
                id="late_id_without_arguments",
            ),
            pytest.param(
                [(0, None, "read", '{"x":1}'), (0, "call_1", None, "\n")],
                [("call_1", "read", '{"x":1}\n')],
                id="late_id_without_a_name",
            ),
            pytest.param(
                [
                    (0, None, "read", '{"x":1}'),
                    (0, "call_2", "save", '{"y":'),
                    (0, "call_2", None, "2}"),
                ],
                [(None, "read", '{"x":1}'), ("call_2", "save", '{"y":2}')],
                id="index_restarts_before_split_arguments",
            ),
            pytest.param(
                [
                    (0, None, "read", '{"x":1}'),
                    (0, "call_2", "save", ""),
                    (0, "call_2", None, '{"y":2}'),
                ],
                [(None, "read", '{"x":1}'), ("call_2", "save", '{"y":2}')],
                id="index_restarts_before_an_empty_first_fragment",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", '{"x":1}'),
                    (0, "call_2", "read", '{"x":'),
                    (0, None, None, "2}"),
                ],
                [("call_1", "read", '{"x":1}'), ("call_2", "read", '{"x":2}')],
                id="index_restarts_before_fragments_without_ids",
            ),
            pytest.param(
                [(0, "call_1", "read", ""), (0, "call_2", "save", '{"y":2}')],
                [("call_1", "read", ""), ("call_2", "save", '{"y":2}')],
                id="index_restarts_after_a_call_without_arguments",
            ),
            pytest.param(
                [(0, None, "read", '{"x":1}'), (0, None, "read", '{"x":2}')],
                [(None, "read", '{"x":1}'), (None, "read", '{"x":2}')],
                id="index_restarts_without_ids",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", '{"x":1}'),
                    (0, "call_2", "save", '{"y":'),
                    (0, "call_1", None, "\n"),
                    (0, "call_2", None, "2}"),
                ],
                [("call_1", "read", '{"x":1}\n'), ("call_2", "save", '{"y":2}')],
                id="known_id_after_the_index_restarts",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", '{"x":1}'),
                    (0, "call_2", "save", '{"y":2}'),
                    (1, "call_3", "read", '{"x":'),
                    (1, None, None, "3}"),
                ],
                [
                    ("call_1", "read", '{"x":1}'),
                    ("call_2", "save", '{"y":2}'),
                    ("call_3", "read", '{"x":3}'),
                ],
                id="next_index_after_the_index_restarts",
            ),
            pytest.param(
                [(None, "call_1", "read", '{"x":1}'), (0, "call_2", "save", '{"y":2}')],
                [("call_1", "read", '{"x":1}'), ("call_2", "save", '{"y":2}')],
                id="index_missing_on_the_first_call_only",
            ),
            pytest.param(
                [(0, "call_1", "read", '{"x":1}'), (0, "call_2", "read", "\n")],
                [("call_2", "read", '{"x":1}\n')],
                id="whitespace_with_a_changed_id",
            ),
            pytest.param(
                [(0, None, "read", '{"x":1}'), (0, "call_1", "read", "\n")],
                [("call_1", "read", '{"x":1}\n')],
                id="whitespace_with_a_late_id",
            ),
            pytest.param(
                [(0, "call_1", "read", ""), (0, "call_1", "read_file", '{"x":1}')],
                [("call_1", "read_file", '{"x":1}')],
                id="name_grows_within_a_call",
            ),
            pytest.param(
                [(0, "call_1", "read", ""), (0, None, "read_file", '{"x":1}')],
                [("call_1", "read_file", '{"x":1}')],
                id="name_grows_without_an_id",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", '{"x":1}'),
                    (0, None, "read_file", ""),
                    (0, None, None, '{"y":2}'),
                ],
                [("call_1", "read", '{"x":1}'), (None, "read_file", '{"y":2}')],
                id="longer_name_after_complete_arguments",
            ),
            pytest.param(
                [(0, "call_1", "read", ""), (0, "call_2", "read_file", "{}")],
                [("call_1", "read", ""), ("call_2", "read_file", "{}")],
                id="longer_name_with_a_new_id",
            ),
            pytest.param(
                [(0, "call_1", "read", ""), (0, None, "save", "{}")],
                [("call_1", "read", ""), (None, "save", "{}")],
                id="other_name_without_an_id",
            ),
            pytest.param(
                [(None, "call_1", "read", '{"x":1}'), (None, "call_2", "read", "{}")],
                [("call_1", "read", '{"x":1}'), ("call_2", "read", "{}")],
                id="whole_calls_without_indexes",
            ),
            pytest.param(
                [(0, "call_1", None, ""), (0, "call_2", "read", '{"x":1}')],
                [("call_2", "read", '{"x":1}')],
                id="late_name",
            ),
            pytest.param(
                [(None, "call_1", "read", '{"x"'), (0, "call_1", "read", ":1}")],
                [("call_1", "read", '{"x":1}')],
                id="late_index_with_a_name",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", '{"x":1}'),
                    (0, "call_2", "read", ""),
                    (0, "call_2", None, '{"x":'),
                    (0, None, None, "2}"),
                ],
                [
                    ("call_1", "read", '{"x":1}'),
                    ("call_2", "read", '{"x":2}'),
                ],
                id="same_name_and_an_empty_first_fragment",
            ),
            pytest.param(
                [
                    (0, None, "read", "{}"),
                    (0, "call_2", "read", ""),
                    (0, None, None, "{}"),
                ],
                [
                    (None, "read", "{}"),
                    ("call_2", "read", "{}"),
                ],
                id="same_name_and_an_empty_first_fragment_after_a_missing_id",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", '{"x":1}'),
                    (0, None, "read", ""),
                    (0, None, None, '{"x":2}'),
                ],
                [
                    ("call_1", "read", '{"x":1}'),
                    (None, "read", '{"x":2}'),
                ],
                id="same_name_and_an_empty_first_fragment_without_an_id",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", '{"x":1}'),
                    (0, "call_2", "read", "\n"),
                    (0, "call_2", None, " "),
                ],
                [
                    ("call_2", "read", '{"x":1}\n '),
                ],
                id="whitespace_twice_with_a_changed_id",
            ),
            pytest.param(
                [
                    (1, "call_2", "save", "{}"),
                    (0, "call_1", "read", '{"x":1}'),
                    (0, "call_2", "read", ""),
                    (0, None, None, '{"x":2}'),
                ],
                [
                    ("call_2", "save", "{}"),
                    ("call_1", "read", '{"x":1}'),
                    (None, "read", '{"x":2}'),
                ],
                id="empty_first_fragment_with_the_id_of_another_call",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", '{"x":1}'),
                    (0, "call_2", "read", ""),
                    (1, "call_1", "save", "{}"),
                    (0, "call_2", None, '{"x":2}'),
                ],
                [
                    (None, "read", '{"x":1}'),
                    ("call_1", "save", "{}"),
                    ("call_2", "read", '{"x":2}'),
                ],
                id="replaced_id_is_used_by_another_call",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", '{"x":1}'),
                    (0, "call_2", "read", ""),
                    (None, "call_2", None, '{"x":'),
                    (0, None, None, "2}"),
                ],
                [("call_1", "read", '{"x":1}'), ("call_2", "read", '{"x":2}')],
                id="same_name_and_later_arguments_without_an_index",
            ),
            pytest.param(
                [
                    (0, "call_1", "read", '{"x":1}'),
                    (0, "call_2", "read", ""),
                    (0, "call_2", None, '{"x":2}'),
                    (0, "call_1", None, "}"),
                ],
                [("call_1", "read", '{"x":1}}'), ("call_2", "read", '{"x":2}')],
                id="a_repeated_name_starts_one_call_only",
            ),
            pytest.param(
                [(0, "call_1", None, "{}"), (0, None, "read", '{"x":1}')],
                [("call_1", "", "{}"), (None, "read", '{"x":1}')],
                id="late_name_after_complete_arguments",
            ),
            pytest.param(
                [(0, "call_1", "read", '{"x"'), (None, "call_1", "read", ":1}")],
                [("call_1", "read", '{"x":1}')],
                id="index_missing_on_a_later_fragment",
            ),
        ],
    )
    async def test_streamed_tool_calls_are_rebuilt_as_sent(
        self,
        fragments: list[tuple[int | None, str | None, str | None, str]],
        expected: list[tuple[str | None, str, str]],
    ) -> None:
        """``None`` as an expected id stands for a generated one."""

        async def stream():
            for index, call_id, name, arguments in fragments:
                function = {"name": name, "arguments": arguments}
                tool_call = {"index": index, "id": call_id, "function": function}
                yield {"choices": [{"delta": {"tool_calls": [tool_call]}}]}
            yield {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}

        llm = XinferenceLLM(model_name="qwen3.5")
        llm._ensure_client = AsyncMock(
            return_value=SimpleNamespace(chat=AsyncMock(return_value=stream()))
        )

        response = await PatternRuntime().run_streaming_llm_call(llm, messages=[])

        calls = response["tool_calls"]
        sent_ids = {call_id for _, call_id, _, _ in fragments}
        assert [
            (
                call["id"] if call["id"] in sent_ids else None,
                call["function"].get("name", ""),
                call["function"]["arguments"],
            )
            for call in calls
        ] == expected
        assert all(call["id"] for call in calls)
        assert len({call["id"] for call in calls}) == len(calls)

    @pytest.mark.asyncio
    @patch("xagent.core.model.chat.basic.xinference._create_async_client")
    async def test_list_available_models_handles_dict_response(
        self, mock_client_factory: MagicMock
    ) -> None:
        mock_client = MagicMock()
        mock_client.list_models = AsyncMock(
            return_value={
                "qwen-chat-uid": {
                    "model_name": "Qwen3-8B-Instruct",
                    "model_type": "LLM",
                    "model_ability": ["chat", "vision", "tool_calling"],
                    "model_description": "Qwen chat model",
                },
                "whisper-uid": {
                    "model_name": "whisper-large-v3",
                    "model_type": "audio",
                    "model_ability": ["audio2text"],
                    "model_description": "ASR model",
                },
            }
        )
        mock_client.close = AsyncMock()
        mock_client_factory.return_value = mock_client

        models = await XinferenceLLM.list_available_models(
            base_url="http://localhost:9997", api_key="test-key"
        )

        assert len(models) == 2
        assert models[0] == {
            "id": "Qwen3-8B-Instruct",
            "model_uid": "qwen-chat-uid",
            "model_type": "LLM",
            "model_ability": ["chat", "vision", "tool_calling"],
            "abilities": ["chat", "vision", "tool_calling"],
            "description": "Qwen chat model",
        }
        assert models[1] == {
            "id": "whisper-large-v3",
            "model_uid": "whisper-uid",
            "model_type": "audio",
            "model_ability": ["asr"],
            "abilities": ["asr"],
            "description": "ASR model",
        }
        mock_client.close.assert_awaited_once()

    @pytest.mark.asyncio
    @patch("xagent.core.model.chat.basic.xinference._create_async_client")
    async def test_list_available_models_preserves_embedding_ability(
        self, mock_client_factory: MagicMock
    ) -> None:
        mock_client = MagicMock()
        mock_client.list_models = AsyncMock(
            return_value={
                "embedding-uid": {
                    "model_name": "Qwen3-Embedding-8B",
                    "model_type": "embedding",
                    "model_ability": ["embedding"],
                    "model_description": "Embedding model",
                }
            }
        )
        mock_client.close = AsyncMock()
        mock_client_factory.return_value = mock_client

        models = await XinferenceLLM.list_available_models(
            base_url="http://localhost:9997", api_key="test-key"
        )

        assert models == [
            {
                "id": "Qwen3-Embedding-8B",
                "model_uid": "embedding-uid",
                "model_type": "embedding",
                "model_ability": ["embedding"],
                "abilities": ["embedding"],
                "description": "Embedding model",
            }
        ]

    @pytest.mark.asyncio
    @patch("xagent.core.model.chat.basic.xinference._create_async_client")
    async def test_list_available_models_handles_legacy_list_response(
        self, mock_client_factory: MagicMock
    ) -> None:
        mock_client = MagicMock()
        mock_client.list_models = AsyncMock(
            return_value=[
                {
                    "id": "legacy-chat-uid",
                    "model_name": "legacy-chat",
                    "model_type": "LLM",
                    "model_ability": ["chat"],
                    "model_description": "Legacy chat model",
                }
            ]
        )
        mock_client.close = AsyncMock()
        mock_client_factory.return_value = mock_client

        models = await XinferenceLLM.list_available_models(
            base_url="http://localhost:9997", api_key="test-key"
        )

        assert models == [
            {
                "id": "legacy-chat",
                "model_uid": "legacy-chat-uid",
                "model_type": "LLM",
                "model_ability": ["chat"],
                "abilities": ["chat"],
                "description": "Legacy chat model",
            }
        ]

    @pytest.mark.asyncio
    @patch("xagent.core.model.chat.basic.xinference._create_async_client")
    async def test_list_available_models_remains_responsive_and_closes_client(
        self, mock_client_factory: MagicMock
    ) -> None:
        discovery_started = asyncio.Event()
        release_discovery = asyncio.Event()

        async def list_models():
            discovery_started.set()
            await release_discovery.wait()
            return {}

        mock_client = MagicMock()
        mock_client.list_models = list_models
        mock_client.close = AsyncMock()
        mock_client_factory.return_value = mock_client

        discovery_task = asyncio.create_task(
            XinferenceLLM.list_available_models("http://localhost:9997")
        )
        try:
            # These guards bound a hang, not model-discovery latency.
            await asyncio.wait_for(discovery_started.wait(), timeout=30)
            heartbeat = asyncio.create_task(asyncio.sleep(0))
            await asyncio.wait_for(heartbeat, timeout=30)
            assert not discovery_task.done()
        finally:
            release_discovery.set()
            models = await asyncio.wait_for(discovery_task, timeout=30)

        assert models == []
        mock_client.close.assert_awaited_once()

    @pytest.mark.asyncio
    @patch(
        "xagent.core.model.chat.basic.xinference.asyncio.sleep", new_callable=AsyncMock
    )
    @patch("xagent.core.model.chat.basic.xinference._create_async_client")
    async def test_list_available_models_closes_client_after_errors(
        self, mock_client_factory: MagicMock, _mock_sleep: AsyncMock
    ) -> None:
        mock_client = MagicMock()
        mock_client.list_models = AsyncMock(side_effect=RuntimeError("boom"))
        mock_client.close = AsyncMock()
        mock_client_factory.return_value = mock_client

        with pytest.raises(RuntimeError, match="Cannot connect to Xinference"):
            await XinferenceLLM.list_available_models("http://localhost:9997")

        assert mock_client_factory.call_count == 3
        assert mock_client.close.await_count == 3

    @pytest.mark.asyncio
    @patch(
        "xagent.core.model.chat.basic.xinference._MODEL_DISCOVERY_TIMEOUT_SECONDS",
        0.01,
    )
    @patch(
        "xagent.core.model.chat.basic.xinference.asyncio.sleep", new_callable=AsyncMock
    )
    @patch("xagent.core.model.chat.basic.xinference._create_async_client")
    async def test_list_available_models_bounds_and_cleans_up_slow_discovery(
        self, mock_client_factory: MagicMock, _mock_sleep: AsyncMock
    ) -> None:
        async def list_models():
            await asyncio.Event().wait()

        mock_client = MagicMock()
        mock_client.list_models = list_models
        mock_client.close = AsyncMock()
        mock_client_factory.return_value = mock_client

        with pytest.raises(RuntimeError, match="Cannot connect to Xinference") as exc:
            await XinferenceLLM.list_available_models("http://localhost:9997")

        assert isinstance(exc.value.__cause__, LLMTimeoutError)
        assert mock_client_factory.call_count == 3
        assert mock_client.close.await_count == 3


_TOOLS = [{"type": "function", "function": {"name": "submit", "parameters": {}}}]
_NAMED_TOOL = {"type": "function", "function": {"name": "submit"}}
_SWITCHES_OFF = {"thinking": False, "enable_thinking": False}


def _template_setting(name: str, value: object) -> list:
    """One chat-template setting, passed as a dict and as JSON text."""
    settings = {name: value, "other": 1}
    return [
        pytest.param({"chat_template_kwargs": settings}, id=f"dict-{name}"),
        pytest.param({"chat_template_kwargs": json.dumps(settings)}, id=f"json-{name}"),
    ]


_THINKING_AMOUNT_REQUESTS = [
    pytest.param({"thinking_budget": 1024}, id="top-thinking_budget"),
    pytest.param({"reasoning_effort": "high"}, id="top-reasoning_effort"),
    *_template_setting("thinking_budget", 1024),
    *_template_setting("reasoning_effort", "high"),
]
_THINKING_REQUESTS = [
    *_template_setting("thinking", True),
    *_template_setting("enable_thinking", True),
    *_THINKING_AMOUNT_REQUESTS,
]


class TestXinferenceToolChoiceAndThinking:
    """The request body the SDK posts for tool choice and thinking settings."""

    async def _request_body(
        self,
        method: str = "stream_chat",
        *,
        model: str = "qwen3.8",
        abilities: list[str] | None = None,
        **call: object,
    ) -> dict:
        bodies: list[dict] = []

        class Content:
            async def __aiter__(self):
                yield b'data: {"choices": [{"delta": {"content": "ok"}}]}'
                yield b"data: [DONE]"

        class Response:
            status = 200
            content = Content()

            async def json(self) -> dict:
                return {"choices": [{"message": {"content": "ok"}}]}

            def release(self) -> None:
                pass

            async def wait_for_close(self) -> None:
                pass

        class Session:
            async def post(self, url: str, *, json: dict, headers: dict) -> Response:
                bodies.append(json)
                return Response()

            async def close(self) -> None:
                pass

        handle = AsyncRESTfulChatModelHandle.__new__(AsyncRESTfulChatModelHandle)
        handle._model_uid = model
        handle._base_url = "http://xinference.test"
        handle.auth_headers = {}
        handle.session = Session()

        llm = XinferenceLLM(model_name=model, abilities=abilities or ["chat", "vision"])
        llm._client = MagicMock()
        llm._model_handle = handle
        messages = [{"role": "user", "content": "hello"}]
        if method == "stream_chat":
            async for _ in llm.stream_chat(messages=messages, **call):
                pass
        else:
            await getattr(llm, method)(messages=messages, **call)
        handle.session = None  # nothing left for its finalizer to close
        assert len(bodies) == 1
        return bodies[0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["chat", "stream_chat", "vision_chat"])
    @pytest.mark.parametrize("choice", ["required", "auto", "none", _NAMED_TOOL])
    async def test_tool_choice_is_sent_with_tools(
        self, method: str, choice: object
    ) -> None:
        body = await self._request_body(method, tools=_TOOLS, tool_choice=choice)

        assert body["tool_choice"] == choice
        assert body["tools"] == _TOOLS

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["chat", "stream_chat"])
    @pytest.mark.parametrize("tools", [None, []])
    async def test_tool_choice_is_not_sent_without_tools(
        self, method: str, tools: object
    ) -> None:
        body = await self._request_body(method, tools=tools, tool_choice="required")

        assert "tool_choice" not in body

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["chat", "stream_chat"])
    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("deepseek-v4.1-flash", False),
            ("deepseek-ai/DeepSeek-V3", False),
            ("deepseek-r1-0528", None),
            ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", None),
            ("tngtech/DeepSeek-R1T2-Chimera", None),
            ("deepseek-reasoner", None),
            ("deepseek-prover-v2", None),
            ("glm-5.3", None),
            ("qwen3.8", None),
        ],
    )
    async def test_thinking_is_off_by_default_only_for_switchable_deepseek(
        self, method: str, model: str, expected: bool | None
    ) -> None:
        body = await self._request_body(method, model=model)

        switches = body.get("chat_template_kwargs", {})
        assert switches.get("enable_thinking") is expected
        assert switches.get("thinking") is expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["chat", "stream_chat"])
    @pytest.mark.parametrize(
        "wants_thinking",
        [
            {"abilities": ["chat", "thinking_mode"]},
            {"thinking": {"type": "enabled"}},
            {"thinking": {"enable": True}},
        ],
    )
    @pytest.mark.parametrize(
        ("model", "choice", "expected"),
        [
            ("deepseek-v4.1-flash", "required", None),
            ("deepseek-v4.1-flash", _NAMED_TOOL, None),
            ("deepseek-v4.1-flash", "auto", True),
            ("deepseek-v4.1-flash", "none", True),
            ("deepseek-v4.1-flash", None, True),
            ("qwen3.8", "required", True),
            ("qwen3.8", _NAMED_TOOL, True),
        ],
    )
    async def test_deepseek_never_gets_thinking_with_a_forced_tool(
        self,
        method: str,
        wants_thinking: dict,
        model: str,
        choice: object,
        expected: bool | None,
    ) -> None:
        body = await self._request_body(
            method, model=model, tools=_TOOLS, tool_choice=choice, **wants_thinking
        )

        switches = body.get("chat_template_kwargs", {})
        assert switches.get("enable_thinking") is expected

    @pytest.mark.asyncio
    async def test_required_without_tools_keeps_thinking_on(self) -> None:
        body = await self._request_body(
            model="deepseek-v4.1-flash",
            abilities=["chat", "thinking_mode"],
            tool_choice="required",
        )

        assert body["chat_template_kwargs"]["enable_thinking"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["deepseek-v4.1-flash", "qwen3.8"])
    async def test_explicitly_disabled_thinking_is_sent(self, model: str) -> None:
        body = await self._request_body(
            model=model,
            abilities=["chat", "thinking_mode"],
            tools=_TOOLS,
            tool_choice="required",
            thinking={"type": "disabled", "enable": False},
        )

        assert body["chat_template_kwargs"]["enable_thinking"] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["chat", "stream_chat"])
    @pytest.mark.parametrize("choice", ["required", _NAMED_TOOL])
    @pytest.mark.parametrize("thinking_mode", [False, True])
    @pytest.mark.parametrize("setting", _THINKING_REQUESTS)
    async def test_forced_tool_removes_the_callers_thinking_requests(
        self, method: str, choice: object, thinking_mode: bool, setting: dict
    ) -> None:
        original = copy.deepcopy(setting)

        body = await self._request_body(
            method,
            model="deepseek-v4.1-flash",
            abilities=["chat", "thinking_mode"] if thinking_mode else ["chat"],
            tools=_TOOLS,
            tool_choice=choice,
            **setting,
        )

        assert body["tool_choice"] == choice
        assert "thinking_budget" not in body
        assert "reasoning_effort" not in body
        expected = {"other": 1} if "chat_template_kwargs" in setting else {}
        if not thinking_mode:
            expected.update(_SWITCHES_OFF)
        assert body.get("chat_template_kwargs", {}) == expected
        assert setting == original

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["chat", "stream_chat"])
    @pytest.mark.parametrize(
        "setting",
        [
            {"chat_template_kwargs": {"thinking": False, "other": 1}},
            {"chat_template_kwargs": '{"enable_thinking": false, "other": 1}'},
            {"reasoning_effort": "none"},
        ],
    )
    async def test_forced_tool_keeps_the_callers_disabled_thinking(
        self, method: str, setting: dict
    ) -> None:
        body = await self._request_body(
            method,
            model="deepseek-v4.1-flash",
            abilities=["chat", "thinking_mode"],
            tools=_TOOLS,
            tool_choice="required",
            **setting,
        )

        assert setting.items() <= body.items()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["chat", "stream_chat"])
    async def test_forced_tool_keeps_thinking_requests_for_other_models(
        self, method: str
    ) -> None:
        template_kwargs = {"thinking": True, "thinking_budget": 1024}

        body = await self._request_body(
            method,
            tools=_TOOLS,
            tool_choice="required",
            chat_template_kwargs=template_kwargs,
        )

        assert body["chat_template_kwargs"] == template_kwargs

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["chat", "stream_chat"])
    @pytest.mark.parametrize(
        "setting",
        [
            pytest.param(
                {"chat_template_kwargs": {"thinking": True}}, id="dict-thinking"
            ),
            pytest.param(
                {"chat_template_kwargs": '{"enable_thinking": true}'},
                id="json-enable_thinking",
            ),
            *_THINKING_AMOUNT_REQUESTS,
        ],
    )
    async def test_default_leaves_the_callers_thinking_settings_alone(
        self, method: str, setting: dict
    ) -> None:
        body = await self._request_body(method, model="deepseek-v4.1-flash", **setting)

        assert setting.items() <= body.items()
        if "chat_template_kwargs" not in setting:
            assert "chat_template_kwargs" not in body

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["chat", "stream_chat"])
    @pytest.mark.parametrize(
        ("template_kwargs", "kept"),
        [({"other": 1}, {"other": 1}), ("not json", {})],
    )
    async def test_default_adds_switches_beside_unrelated_template_settings(
        self, method: str, template_kwargs: object, kept: dict
    ) -> None:
        body = await self._request_body(
            method,
            model="deepseek-v4.1-flash",
            chat_template_kwargs=template_kwargs,
        )

        assert body["chat_template_kwargs"] == {**kept, **_SWITCHES_OFF}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["chat", "stream_chat"])
    @pytest.mark.parametrize(
        "forced_call",
        [{}, {"tools": _TOOLS, "tool_choice": "required"}],
        ids=["no-tools", "forced-tool"],
    )
    @pytest.mark.parametrize("in_template", [False, True])
    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("thinking_budget", 0),
            ("thinking_budget", -5),
            ("thinking_budget", True),
            ("thinking_budget", "1024"),
            ("thinking_budget", None),
            ("reasoning_effort", "none"),
            ("reasoning_effort", None),
        ],
    )
    async def test_values_that_do_not_ask_for_thinking_are_sent_with_the_default(
        self,
        method: str,
        forced_call: dict,
        in_template: bool,
        name: str,
        value: object,
    ) -> None:
        setting = {name: value}
        call = {"chat_template_kwargs": setting} if in_template else setting

        body = await self._request_body(
            method, model="deepseek-v4.1-flash", **forced_call, **call
        )

        sent = body["chat_template_kwargs"] if in_template else body
        assert sent[name] is value
        assert body["chat_template_kwargs"].items() >= _SWITCHES_OFF.items()


class TestXinferenceReasoningTimeouts:
    """Reasoning-only stream chunks count as progress but are not emitted."""

    @staticmethod
    def _llm(stream: object, *, first: float, interval: float) -> XinferenceLLM:
        class ModelHandle:
            async def chat(self, **kwargs: object):
                return stream

        llm = XinferenceLLM(
            model_name="qwen3.8",
            timeout_config=TimeoutConfig(
                first_token_timeout=first, token_interval_timeout=interval
            ),
        )
        llm._client = MagicMock()
        llm._model_handle = ModelHandle()
        return llm

    async def _run_on_fake_clock(
        self,
        monkeypatch: pytest.MonkeyPatch,
        steps: list[tuple[float, dict]],
        *,
        first: float,
        interval: float,
    ) -> tuple[list[str], list[float], str | None]:
        """Stream ``steps``, each a (seconds, delta) pair, without waiting.

        Returns the emitted text, the deadline of each wait for a stream item in
        seconds from the start, and the timeout message if one was raised.
        """
        start = 1000.0
        now = start
        deadlines: list[float] = []

        async def stream():
            nonlocal now
            for seconds, delta in steps:
                now += seconds
                yield {"choices": [{"delta": delta, "finish_reason": None}]}

        async def await_before_deadline(
            awaitable, *, deadline: float, timeout_message: str
        ):
            deadlines.append(round(deadline - start, 6))
            result = await awaitable
            if now >= deadline:
                raise LLMTimeoutError(timeout_message)
            return result

        llm = self._llm(stream(), first=first, interval=interval)
        chunks: list[str] = []
        error = None
        with monkeypatch.context() as patched:
            patched.setattr(asyncio.get_running_loop(), "time", lambda: now)
            patched.setattr(
                "xagent.core.model.chat.basic.xinference._await_before_deadline",
                await_before_deadline,
            )
            try:
                async for chunk in llm.stream_chat(
                    messages=[{"role": "user", "content": "hello"}]
                ):
                    chunks.append(chunk.content)
            except LLMTimeoutError as exc:
                error = str(exc)
        # The first two waits are for the model handle and the stream itself.
        return chunks, deadlines[2:], error

    @pytest.mark.asyncio
    @pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
    async def test_long_reasoning_does_not_hit_the_first_token_limit(
        self,
        field: str,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        steps = [(60, {field: "private thought"})] * 3 + [(60, {"content": "answer"})]

        with caplog.at_level("DEBUG"):
            chunks, deadlines, error = await self._run_on_fake_clock(
                monkeypatch, steps, first=100, interval=5
            )

        assert (chunks, error) == (["answer"], None)
        assert deadlines == [100, 160, 220, 280, 245]
        assert "private thought" not in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("steps", "expected_chunks", "expected_deadlines", "expected_error"),
        [
            pytest.param(
                [(60, {"reasoning_content": "thought"}), (101, {"content": "late"})],
                [],
                [100, 160],
                "First token timeout: exceeded 100s",
                id="silence-after-reasoning",
            ),
            *[
                pytest.param(
                    [(40, delta)] * 3,
                    [],
                    [100, 100, 100],
                    "First token timeout: exceeded 100s",
                    id=f"no-text-{delta}",
                )
                for delta in (
                    {"role": "assistant"},
                    {"content": ""},
                    {"reasoning_content": ""},
                    {"reasoning_content": None},
                )
            ],
            pytest.param(
                [
                    (0, {"content": "a"}),
                    (4, {"reasoning_content": "thought"}),
                    (4, {"content": "b"}),
                ],
                ["a", "b"],
                [100, 5, 9, 13],
                None,
                id="reasoning-after-first-payload",
            ),
            pytest.param(
                [
                    (0, {"content": "a"}),
                    (0, {"reasoning_content": "thought"}),
                    (6, {"content": "late"}),
                ],
                ["a"],
                [100, 5, 5],
                "Token interval timeout: exceeded 5s",
                id="silence-after-later-reasoning",
            ),
        ],
    )
    async def test_stream_deadlines(
        self,
        monkeypatch: pytest.MonkeyPatch,
        steps: list[tuple[float, dict]],
        expected_chunks: list[str],
        expected_deadlines: list[float],
        expected_error: str | None,
    ) -> None:
        chunks, deadlines, error = await self._run_on_fake_clock(
            monkeypatch, steps, first=100, interval=5
        )

        assert chunks == expected_chunks
        assert deadlines == expected_deadlines
        assert error == expected_error

    @pytest.mark.asyncio
    async def test_silence_after_reasoning_cancels_and_closes_the_stream(
        self,
    ) -> None:
        closed = False

        async def stream():
            nonlocal closed
            try:
                delta = {"reasoning_content": "thought"}
                yield {"choices": [{"delta": delta, "finish_reason": None}]}
                await asyncio.sleep(60)
            finally:
                closed = True

        llm = self._llm(stream(), first=0.1, interval=0.1)

        with pytest.raises(LLMTimeoutError, match="First token timeout"):
            async for _ in llm.stream_chat(
                messages=[{"role": "user", "content": "hello"}]
            ):
                pass

        assert closed


class TestProcessChatResponse:
    """Tests for ``XinferenceLLM._process_chat_response``.

    Reasoning-capable models served via Xinference (``qwen3-thinking``,
    ``deepseek-r1``, etc.) can return a response whose ``content`` is empty
    while ``reasoning_content`` carries the partial answer — most commonly
    when ``max_tokens`` truncates the generation before the final answer is
    produced. The adapter must surface those responses as text instead of
    raising ``Invalid Xinference response``.
    """

    def _make_llm(self) -> XinferenceLLM:
        return XinferenceLLM(model_name="qwen3-thinking")

    def test_plain_text_response_is_returned_as_text(self) -> None:
        llm = self._make_llm()
        result = llm._process_chat_response(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Hello there",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2},
            }
        )

        assert result["type"] == "text"
        assert result["content"] == "Hello there"
        assert "reasoning_content" not in result

    def test_text_response_with_reasoning_content_attaches_reasoning(self) -> None:
        llm = self._make_llm()
        result = llm._process_chat_response(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "42",
                            "reasoning_content": "Need to compute 6 * 7",
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        )

        assert result["type"] == "text"
        assert result["content"] == "42"
        assert result["reasoning_content"] == "Need to compute 6 * 7"
        assert result["reasoning"] == "Need to compute 6 * 7"

    def test_empty_content_with_reasoning_falls_back_to_reasoning(self) -> None:
        """Reproduces the bug where ``max_tokens`` truncates a reasoning
        model: ``content=""`` but ``reasoning_content`` is populated and
        ``finish_reason="length"``. The adapter must NOT raise; it should
        treat the reasoning text as the response content.
        """
        llm = self._make_llm()
        result = llm._process_chat_response(
            {
                "id": "chat-1",
                "object": "chat.completion",
                "model": "qwen3-thinking",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "Here",
                        },
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 1},
            }
        )

        assert result["type"] == "text"
        assert result["content"] == "Here"
        assert result["reasoning_content"] == "Here"
        assert result["reasoning"] == "Here"

    def test_tool_call_response_attaches_reasoning_when_present(self) -> None:
        llm = self._make_llm()
        tool_calls = [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "do_thing", "arguments": "{}"},
            }
        ]
        result = llm._process_chat_response(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": tool_calls,
                            "reasoning_content": "I should call do_thing",
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        )

        assert result["type"] == "tool_call"
        assert result["tool_calls"] == tool_calls
        assert result["reasoning_content"] == "I should call do_thing"

    @pytest.mark.parametrize(
        "message",
        [
            {"content": "half an"},
            {"content": "", "reasoning_content": "Here"},
            {
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "save", "arguments": '{"te'},
                    }
                ]
            },
        ],
    )
    def test_finish_reason_is_kept(self, message: dict) -> None:
        result = self._make_llm()._process_chat_response(
            {"choices": [{"message": message, "finish_reason": "length"}]}
        )

        assert result["finish_reason"] == "length"

    def test_empty_response_without_reasoning_still_raises(self) -> None:
        """If the response has neither ``content``, ``tool_calls`` nor
        ``reasoning_content``, the adapter must keep raising so callers
        can surface the underlying provider issue.
        """
        llm = self._make_llm()

        with pytest.raises(RuntimeError, match="Invalid Xinference response"):
            llm._process_chat_response(
                {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": ""},
                            "finish_reason": "stop",
                        }
                    ]
                }
            )

    def test_null_message_raises_the_same_error(self) -> None:
        with pytest.raises(RuntimeError, match="Invalid Xinference response"):
            self._make_llm()._process_chat_response(
                {"choices": [{"message": None, "finish_reason": "stop"}]}
            )

    def test_finish_reason_stop_with_only_reasoning_still_raises(self) -> None:
        """The reasoning-content fallback is scoped to truncated responses
        (``finish_reason="length"``) only.

        If a provider returns ``finish_reason="stop"`` with empty content
        and a populated reasoning trace, the model is claiming to be done
        without producing a final answer -- that is a real model failure
        and the adapter must surface it instead of silently promoting the
        scratchpad to the assistant message.
        """
        llm = self._make_llm()

        with pytest.raises(RuntimeError, match="Invalid Xinference response"):
            llm._process_chat_response(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "I should answer the user.",
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
            )

    def test_whitespace_only_reasoning_with_length_finish_still_raises(
        self,
    ) -> None:
        """A whitespace-only reasoning trace must NOT be treated as a
        usable answer even when ``finish_reason="length"``.

        Otherwise a provider returning ``reasoning_content="   "`` would
        surface a blank string as the assistant message.
        """
        llm = self._make_llm()

        with pytest.raises(RuntimeError, match="Invalid Xinference response"):
            llm._process_chat_response(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "   \n  ",
                            },
                            "finish_reason": "length",
                        }
                    ]
                }
            )


class TestXinferencePromptCacheUsage:
    """Dict-shaped usage payloads surface cached input tokens."""

    def test_process_chat_response_records_cached_tokens(self) -> None:
        from xagent.core.model.chat.token_context import TokenContextManager

        llm = XinferenceLLM(model_name="qwen3-thinking")

        with TokenContextManager() as manager:
            llm._process_chat_response(
                {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 5,
                        "prompt_tokens_details": {"cached_tokens": 60},
                    },
                }
            )
            usage = manager.get_usage()

        assert usage.input_tokens == 100
        inp = next(d for d in usage.details if d["type"] == "input")
        assert inp["cached_tokens"] == 60
