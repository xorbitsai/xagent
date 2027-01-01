"""Test cases for Zhipu LLM implementation."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from zai import ZhipuAiClient

from xagent.core.agent import PatternRuntime
from xagent.core.agent.pattern.react.tool_call_observation import (
    observe_tool_call_batch,
)
from xagent.core.model.chat.basic.base import ChatRequestIdentity
from xagent.core.model.chat.basic.zhipu import ZhipuLLM
from xagent.core.model.chat.types import ChunkType


class TestZhipuLLM:
    """Test cases for ZhipuLLM class."""

    @pytest.fixture
    def mock_zhipu_client(self):
        """Create a mock Zhipu client."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock()
        return mock_client

    @pytest.fixture
    def zhipu_llm(self, mock_zhipu_client):
        """Create a ZhipuLLM instance with mocked client."""
        with patch(
            "xagent.core.model.chat.basic.zhipu.ZhipuAiClient",
            return_value=mock_zhipu_client,
        ):
            llm = ZhipuLLM(api_key="test_key")
            llm._client = mock_zhipu_client
            return llm

    @pytest.mark.parametrize("model_name", ["glm-4.5v", "glm-4.6v-flash"])
    def test_native_video_capability(self, model_name):
        llm = ZhipuLLM(
            model_name=model_name,
            api_key="test-key",
            abilities=["vision"],
        )

        assert llm.supports_native_video_input is True

    def test_native_video_content_uses_raw_base64(self):
        llm = ZhipuLLM(
            model_name="glm-4.6v",
            api_key="test-key",
            abilities=["vision"],
        )

        assert llm.build_native_video_content("data:video/mp4;base64,ZmFrZQ==") == {
            "type": "video_url",
            "video_url": {"url": "ZmFrZQ=="},
        }

    @pytest.mark.asyncio
    async def test_normal_text_response(self, zhipu_llm, mock_zhipu_client):
        """Test normal text response handling."""
        # Mock response with text content
        mock_choice = MagicMock()
        mock_choice.finish_reason = "stop"
        mock_message = MagicMock()
        mock_message.content = "Hello, world!"
        mock_message.tool_calls = None
        mock_choice.message = mock_message

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]

        mock_zhipu_client.chat.completions.create.return_value = mock_response

        result = await zhipu_llm.chat([{"role": "user", "content": "Hello"}])

        assert result == "Hello, world!"

    @pytest.mark.asyncio
    async def test_none_content_response(self, zhipu_llm, mock_zhipu_client):
        """Test handling of None content response."""
        # Mock response with None content
        mock_choice = MagicMock()
        mock_choice.finish_reason = "stop"
        mock_message = MagicMock()
        mock_message.content = None
        mock_message.tool_calls = None
        mock_choice.message = mock_message

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]

        mock_zhipu_client.chat.completions.create.return_value = mock_response

        # Should raise RuntimeError when content is None and no tool calls
        with pytest.raises(
            RuntimeError, match="LLM returned None content and no tool calls"
        ):
            await zhipu_llm.chat([{"role": "user", "content": "Hello"}])

    @pytest.mark.asyncio
    async def test_empty_content_response(self, zhipu_llm, mock_zhipu_client):
        """Test handling of empty string content response."""
        # Mock response with empty string content
        mock_choice = MagicMock()
        mock_choice.finish_reason = "stop"
        mock_message = MagicMock()
        mock_message.content = ""
        mock_message.tool_calls = None
        mock_choice.message = mock_message

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]

        mock_zhipu_client.chat.completions.create.return_value = mock_response

        # Should raise RuntimeError when content is empty and no tool calls
        with pytest.raises(
            RuntimeError, match="LLM returned empty content and no tool calls"
        ):
            await zhipu_llm.chat([{"role": "user", "content": "Hello"}])

    @pytest.mark.asyncio
    async def test_tool_call_response(self, zhipu_llm, mock_zhipu_client):
        """Test tool call response handling."""
        # Mock tool call
        mock_tool_call = MagicMock()
        mock_tool_call.id = "call_123"
        mock_tool_call.function.name = "calculator"
        mock_tool_call.function.arguments = '{"expression": "2+2"}'

        mock_choice = MagicMock()
        mock_choice.finish_reason = "tool_calls"
        mock_message = MagicMock()
        mock_message.content = None
        mock_message.tool_calls = [mock_tool_call]
        mock_choice.message = mock_message

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]

        mock_zhipu_client.chat.completions.create.return_value = mock_response

        result = await zhipu_llm.chat(
            [{"role": "user", "content": "Calculate 2+2"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "description": "Calculate mathematical expressions",
                        "parameters": {
                            "type": "object",
                            "properties": {"expression": {"type": "string"}},
                            "required": ["expression"],
                        },
                    },
                }
            ],
        )

        assert result["type"] == "tool_call"
        assert len(result["tool_calls"]) == 1
        assert result["tool_calls"][0]["function"]["name"] == "calculator"

    @pytest.mark.asyncio
    async def test_stream_chat_yields_tool_call_argument_deltas(
        self, zhipu_llm, mock_zhipu_client
    ):
        """Zhipu stream_chat should consume the producer queue while it streams."""
        mock_zhipu_client.chat.completions.create.return_value = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_1",
                                    index=0,
                                    function=SimpleNamespace(
                                        name="final_answer",
                                        arguments='{"answer":"Hel',
                                    ),
                                )
                            ],
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id=None,
                                    index=0,
                                    function=SimpleNamespace(
                                        name=None,
                                        arguments='lo"}',
                                    ),
                                )
                            ],
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=None, tool_calls=None),
                        finish_reason="tool_calls",
                    )
                ],
                usage=None,
            ),
        ]

        chunks = [
            chunk
            async for chunk in zhipu_llm.stream_chat(
                [{"role": "user", "content": "answer"}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "final_answer",
                            "description": "Return final answer",
                            "parameters": {
                                "type": "object",
                                "properties": {"answer": {"type": "string"}},
                                "required": ["answer"],
                            },
                        },
                    }
                ],
            )
        ]

        tool_chunks = [chunk for chunk in chunks if chunk.type == ChunkType.TOOL_CALL]
        assert [
            chunk.tool_calls[0]["function"]["arguments"] for chunk in tool_chunks
        ] == ['{"answer":"Hel', '{"answer":"Hello"}', '{"answer":"Hello"}']
        assert tool_chunks[-1].finish_reason == "tool_calls"

    @pytest.mark.asyncio
    async def test_none_api_response(self, zhipu_llm, mock_zhipu_client):
        """Test handling of None API response."""
        mock_zhipu_client.chat.completions.create.return_value = None

        with pytest.raises(RuntimeError) as exc_info:
            await zhipu_llm.chat([{"role": "user", "content": "Hello"}])

        assert "Zhipu API returned None response" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_response_missing_choices(self, zhipu_llm, mock_zhipu_client):
        """Test handling of response missing choices."""
        mock_response = MagicMock()
        mock_response.choices = None

        mock_zhipu_client.chat.completions.create.return_value = mock_response

        with pytest.raises(RuntimeError) as exc_info:
            await zhipu_llm.chat([{"role": "user", "content": "Hello"}])

        assert "Zhipu API response missing choices" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_thinking_mode_disabled(self, zhipu_llm, mock_zhipu_client):
        """Test thinking mode configuration."""
        mock_choice = MagicMock()
        mock_choice.finish_reason = "stop"
        mock_message = MagicMock()
        mock_message.content = "Response with thinking disabled"
        mock_message.tool_calls = None
        mock_choice.message = mock_message

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]

        mock_zhipu_client.chat.completions.create.return_value = mock_response

        result = await zhipu_llm.chat(
            [{"role": "user", "content": "Hello"}], thinking={"type": "disabled"}
        )

        # Verify thinking mode was passed to API
        call_args = mock_zhipu_client.chat.completions.create.call_args
        assert "thinking" in call_args.kwargs
        assert call_args.kwargs["thinking"]["type"] == "disabled"

        assert result == "Response with thinking disabled"

    @pytest.mark.asyncio
    async def test_empty_string_api_key_fallback(self, monkeypatch):
        """Test that empty string API key falls back to environment variable (Zhipu uses 'or' operator)."""
        # Set environment variable
        env_api_key = "env-api-key-for-zhipu"
        monkeypatch.setenv("ZHIPU_API_KEY", env_api_key)

        # Create Zhipu LLM with empty string API key
        # Note: Zhipu uses 'or' operator, so empty string is falsy and should fallback
        with patch("xagent.core.model.chat.basic.zhipu.ZhipuAiClient"):
            llm = ZhipuLLM(api_key="")  # Empty string

        # Verify that the API key is from environment variable (not empty string)
        assert llm.api_key == env_api_key
        print(
            f"Zhipu empty string API key test: API key = '{llm.api_key}' (fell back to env var)"
        )

    @pytest.mark.asyncio
    async def test_none_api_key_with_env_fallback(self, monkeypatch):
        """Test None API key with environment variable fallback for Zhipu."""
        # Set environment variable
        env_api_key = "env-api-key-for-zhipu"
        monkeypatch.setenv("ZHIPU_API_KEY", env_api_key)

        # Create Zhipu LLM with None API key
        with patch("xagent.core.model.chat.basic.zhipu.ZhipuAiClient"):
            llm = ZhipuLLM(api_key=None)

        # Verify that the API key is from environment variable
        assert llm.api_key == env_api_key
        print(f"Zhipu None API key test: API key = '{llm.api_key}'")

    @pytest.mark.asyncio
    async def test_none_api_key_with_openai_env_fallback(self, monkeypatch):
        """Test None API key falls back to OPENAI_API_KEY when ZHIPU_API_KEY is not set."""
        # Set OPENAI_API_KEY environment variable (but not ZHIPU_API_KEY)
        openai_env_api_key = "openai-env-api-key"
        monkeypatch.setenv("OPENAI_API_KEY", openai_env_api_key)
        monkeypatch.delenv("ZHIPU_API_KEY", raising=False)

        # Create Zhipu LLM with None API key
        with patch("xagent.core.model.chat.basic.zhipu.ZhipuAiClient"):
            llm = ZhipuLLM(api_key=None)

        # Verify that the API key is from OPENAI_API_KEY environment variable
        assert llm.api_key == openai_env_api_key
        print(
            f"Zhipu None API key with OPENAI_API_KEY fallback test: API key = '{llm.api_key}'"
        )

    @pytest.mark.asyncio
    async def test_missing_api_key_initialization(self, monkeypatch):
        """Test Zhipu initialization when API key is completely missing."""
        # Remove all API key environment variables
        monkeypatch.delenv("ZHIPU_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        # Create Zhipu LLM with None API key and no environment variable
        with patch("xagent.core.model.chat.basic.zhipu.ZhipuAiClient"):
            llm = ZhipuLLM(api_key=None)

        # Zhipu uses 'or' operator, so when api_key is None and no env vars, it should be None
        assert llm.api_key is None
        print(
            f"Zhipu missing API key test: LLM initialized with API key = {llm.api_key}"
        )

    @pytest.mark.asyncio
    async def test_explicit_api_key_not_overridden(self, monkeypatch):
        """Test that explicit API key is not overridden by environment variable."""
        # Set environment variable
        env_api_key = "env-api-key-should-not-be-used"
        monkeypatch.setenv("ZHIPU_API_KEY", env_api_key)

        # Create Zhipu LLM with explicit API key
        explicit_api_key = "explicit-api-key"
        with patch("xagent.core.model.chat.basic.zhipu.ZhipuAiClient"):
            llm = ZhipuLLM(api_key=explicit_api_key)

        # Verify that the explicit API key is used, not the environment variable
        assert llm.api_key == explicit_api_key
        assert llm.api_key != env_api_key
        print(
            f"Zhipu explicit API key test: API key = '{llm.api_key}' (not using env var)"
        )

    @pytest.mark.asyncio
    async def test_list_available_models_with_default_base_url(self, mocker):
        """Test listing available models using default base URL (official API)."""
        # Catalogs use HTTP directly; constructing an unused SDK is a regression.
        sdk = mocker.patch(
            "xagent.core.model.chat.basic.zhipu.ZhipuAiClient",
            side_effect=AssertionError("unused SDK"),
        )

        # Mock httpx response for HTTP fallback
        mock_response = mocker.MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "object": "list",
            "data": [
                {
                    "id": "glm-4",
                    "created": 1234567890,
                    "owned_by": "zhipu",
                },
                {
                    "id": "glm-4-flash",
                    "created": 1234567891,
                    "owned_by": "zhipu",
                },
            ],
        }

        mock_async_client = mocker.AsyncMock()
        mock_async_client.get.return_value = mock_response
        mock_async_client.__aenter__.return_value = mock_async_client
        mock_async_client.__aexit__.return_value = None

        mocker.patch("httpx.AsyncClient", return_value=mock_async_client)

        # Call without base_url - should use official API
        models = await ZhipuLLM.list_available_models("test-api-key")

        # Verify results
        assert len(models) == 2
        # Models are sorted by created date (newest first)
        assert models[0]["id"] == "glm-4-flash"
        assert models[1]["id"] == "glm-4"

        # Verify the guarded HTTP catalog endpoint was called directly.
        mock_async_client.get.assert_called_once()
        call_args = mock_async_client.get.call_args
        assert "open.bigmodel.cn/v1/models" in call_args[0][0]
        sdk.assert_not_called()

    @pytest.mark.asyncio
    async def test_list_available_models_with_custom_base_url(self, mocker):
        """Test listing available models using custom base URL."""
        # Mock the HTTP catalog response.
        mock_response = mocker.MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "object": "list",
            "data": [
                {
                    "id": "custom-glm-model",
                    "created": 1234567890,
                    "owned_by": "custom",
                },
            ],
        }

        mock_async_client = mocker.AsyncMock()
        mock_async_client.get.return_value = mock_response
        mock_async_client.__aenter__.return_value = mock_async_client
        mock_async_client.__aexit__.return_value = None

        mocker.patch("httpx.AsyncClient", return_value=mock_async_client)

        # Call the custom HTTP catalog endpoint.
        custom_base_url = "https://custom-proxy.com/v1"
        models = await ZhipuLLM.list_available_models(
            "test-api-key", base_url=custom_base_url
        )

        # Verify results
        assert len(models) == 1
        assert models[0]["id"] == "custom-glm-model"

        # Verify the API was called with custom base URL
        mock_async_client.get.assert_called_once()
        call_args = mock_async_client.get.call_args
        assert "custom-proxy.com/v1/models" in call_args[0][0]

    @pytest.mark.asyncio
    async def test_list_available_models_unauthorized(self, mocker):
        """Test listing models with invalid API key."""
        import httpx

        # Mock httpx to raise 401 error
        mock_response = mocker.MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"

        error = httpx.HTTPStatusError(
            "Unauthorized", request=mocker.MagicMock(), response=mock_response
        )

        mock_async_client = mocker.AsyncMock()
        mock_async_client.get.side_effect = error
        mock_async_client.__aenter__.return_value = mock_async_client
        mock_async_client.__aexit__.return_value = None

        # Patch httpx module (top-level import, not in zhipu module)
        mocker.patch("httpx.AsyncClient", return_value=mock_async_client)

        # Should raise ValueError for invalid API key
        with pytest.raises(ValueError, match="Invalid API key"):
            await ZhipuLLM.list_available_models("invalid-key")


class TestZhipuPromptCacheUsage:
    """prompt_tokens_details.cached_tokens is recorded as cached input tokens."""

    @pytest.fixture
    def mock_zhipu_client(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock()
        return mock_client

    @pytest.fixture
    def zhipu_llm(self, mock_zhipu_client):
        with patch(
            "xagent.core.model.chat.basic.zhipu.ZhipuAiClient",
            return_value=mock_zhipu_client,
        ):
            llm = ZhipuLLM(api_key="test_key")
            llm._client = mock_zhipu_client
            return llm

    @pytest.mark.asyncio
    async def test_chat_records_cached_tokens(self, zhipu_llm, mock_zhipu_client):
        from xagent.core.model.chat.token_context import TokenContextManager

        mock_choice = MagicMock()
        mock_choice.finish_reason = "stop"
        mock_message = MagicMock()
        mock_message.content = "ok"
        mock_message.tool_calls = None
        mock_choice.message = mock_message

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=5,
            prompt_tokens_details=SimpleNamespace(cached_tokens=60),
        )

        mock_zhipu_client.chat.completions.create.return_value = mock_response

        with TokenContextManager() as manager:
            await zhipu_llm.chat([{"role": "user", "content": "hi"}])
            usage = manager.get_usage()

        assert usage.input_tokens == 100
        inp = next(d for d in usage.details if d["type"] == "input")
        assert inp["cached_tokens"] == 60

    @pytest.mark.asyncio
    async def test_stream_chat_usage_chunk_carries_cached_tokens(
        self, zhipu_llm, mock_zhipu_client
    ):
        from xagent.core.model.chat.token_context import TokenContextManager

        mock_zhipu_client.chat.completions.create.return_value = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="ok", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=5,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=60),
                ),
            ),
        ]

        with TokenContextManager() as manager:
            chunks = [
                chunk
                async for chunk in zhipu_llm.stream_chat(
                    [{"role": "user", "content": "hi"}]
                )
            ]
            usage = manager.get_usage()

        inp = next(d for d in usage.details if d["type"] == "input")
        assert inp["cached_tokens"] == 60

        usage_payloads = [
            c.usage for c in chunks if c.type == ChunkType.USAGE and c.usage
        ]
        assert usage_payloads and usage_payloads[0]["cached_input_tokens"] == 60


@pytest.mark.asyncio
async def test_chat_and_stream_preserve_the_same_complete_tool_batch():
    llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
    llm._request_identity = ChatRequestIdentity("zhipu", "glm-5", "test", "zhipu")
    client = MagicMock()
    llm._client = client
    messages = [{"role": "user", "content": "Read and list files"}]
    tools = [
        {
            "type": "function",
            "function": {"name": name, "parameters": {"type": "object"}},
        }
        for name in ("read_file", "list_files")
    ]

    def call(index, name, arguments, call_id=None):
        return SimpleNamespace(
            id=call_id,
            index=index,
            function=SimpleNamespace(name=name, arguments=arguments),
        )

    def event(calls, finish_reason=None):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None, tool_calls=calls),
                    finish_reason=finish_reason,
                )
            ],
            usage=None,
        )

    complete = [
        call(0, "read_file", '{"path":', "call-read"),
        call(1, "list_files", "", "call-list"),
    ]
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=complete),
                finish_reason="tool_calls",
            )
        ]
    )
    nonstreamed = await llm.chat(messages, tools=tools)
    client.chat.completions.create.return_value = [
        event([call(0, "read_file", '{"pa', "call-read")]),
        event([call(0, None, 'th":'), call(1, "list_files", "", "call-list")]),
        event(None, "tool_calls"),
    ]
    streamed = await PatternRuntime().run_streaming_llm_call(
        llm, messages=messages, tools=tools
    )

    for response in (nonstreamed, streamed):
        assert [tool_call["id"] for tool_call in response["tool_calls"]] == [
            "call-read",
            "call-list",
        ]
        assert [
            tool_call["function"]["arguments"] for tool_call in response["tool_calls"]
        ] == ['{"path":', ""]
    expected = observe_tool_call_batch(llm, nonstreamed, tools)
    assert expected["tool_call_observation"]["findings"] == [
        {"call_index": 0, "reason": "invalid_json"}
    ]
    assert observe_tool_call_batch(llm, streamed, tools) == expected


@pytest.mark.asyncio
async def test_stream_chat_keeps_distinct_index_when_second_call_omits_id():
    llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
    client = MagicMock()
    llm._client = client

    def call(index, name, arguments, call_id=None):
        return SimpleNamespace(
            id=call_id,
            index=index,
            function=SimpleNamespace(name=name, arguments=arguments),
        )

    def event(calls, finish_reason=None):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None, tool_calls=calls),
                    finish_reason=finish_reason,
                )
            ],
            usage=None,
        )

    client.chat.completions.create.return_value = [
        event([call(0, "weather", '{"city":"', "call_1")]),
        event([call(1, "clock", '{"tz":"', None)]),
        event([call(0, None, 'Pokhara"}', None), call(1, None, 'UTC"}', "")]),
        event(None, "tool_calls"),
    ]

    chunks = [
        chunk async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])
    ]
    assert chunks[-1].tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "index": 0,
            "function": {"name": "weather", "arguments": '{"city":"Pokhara"}'},
        },
        {
            "id": "tool_call_1",
            "type": "function",
            "index": 1,
            "function": {"name": "clock", "arguments": '{"tz":"UTC"}'},
        },
    ]


@pytest.mark.asyncio
async def test_stream_chat_keeps_first_call_without_id_and_skips_empty_placeholder():
    llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
    client = MagicMock()
    llm._client = client

    def call(index, name, arguments, call_id=None):
        return SimpleNamespace(
            id=call_id,
            index=index,
            function=SimpleNamespace(name=name, arguments=arguments),
        )

    def event(calls, finish_reason=None):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None, tool_calls=calls),
                    finish_reason=finish_reason,
                )
            ],
            usage=None,
        )

    client.chat.completions.create.return_value = [
        event([call(0, "weather", '{"city":"', "")]),
        event([call(1, None, None, None)]),
        event([call(0, None, 'Paris"}', None)]),
        event(None, "tool_calls"),
    ]

    chunks = [
        chunk async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])
    ]
    tool_chunks = [chunk for chunk in chunks if chunk.type == ChunkType.TOOL_CALL]
    assert len(tool_chunks) == 3
    assert tool_chunks[-1].tool_calls == [
        {
            "id": "tool_call_0",
            "type": "function",
            "index": 0,
            "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
        }
    ]


@pytest.mark.asyncio
async def test_stream_chat_avoids_synthetic_id_collision_with_existing_call():
    llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
    client = MagicMock()
    llm._client = client

    def call(index, name, arguments, call_id=None):
        return SimpleNamespace(
            id=call_id,
            index=index,
            function=SimpleNamespace(name=name, arguments=arguments),
        )

    def event(calls, finish_reason=None):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None, tool_calls=calls),
                    finish_reason=finish_reason,
                )
            ],
            usage=None,
        )

    client.chat.completions.create.return_value = [
        event([call(0, "weather", "{}", "tool_call_1")]),
        event([call(1, "clock", "{}", None)]),
        event(None, "tool_calls"),
    ]

    chunks = [
        chunk async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])
    ]
    final_calls = chunks[-1].tool_calls
    assert len(final_calls) == 2
    assert final_calls[0]["id"] == "tool_call_1"
    assert final_calls[0]["function"] == {"name": "weather", "arguments": "{}"}
    assert final_calls[1]["id"] != "tool_call_1"
    assert final_calls[1]["index"] == 1
    assert final_calls[1]["function"] == {"name": "clock", "arguments": "{}"}


@pytest.mark.asyncio
async def test_stream_chat_keeps_index_none_single_call_fallback():
    llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
    client = MagicMock()
    llm._client = client

    def call(index, name, arguments, call_id=None):
        return SimpleNamespace(
            id=call_id,
            index=index,
            function=SimpleNamespace(name=name, arguments=arguments),
        )

    def event(calls, finish_reason=None):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None, tool_calls=calls),
                    finish_reason=finish_reason,
                )
            ],
            usage=None,
        )

    client.chat.completions.create.return_value = [
        event([call(0, "weather", '{"city":"', "call_1")]),
        event([call(None, None, 'Oslo"}', None)]),
        event(None, "tool_calls"),
    ]

    chunks = [
        chunk async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])
    ]
    assert chunks[-1].tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "index": 0,
            "function": {"name": "weather", "arguments": '{"city":"Oslo"}'},
        }
    ]


@pytest.mark.asyncio
async def test_stream_chat_ignores_bool_index_for_distinct_call_matching():
    llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
    client = MagicMock()
    llm._client = client

    def call(index, name, arguments, call_id=None):
        return SimpleNamespace(
            id=call_id,
            index=index,
            function=SimpleNamespace(name=name, arguments=arguments),
        )

    def event(calls, finish_reason=None):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None, tool_calls=calls),
                    finish_reason=finish_reason,
                )
            ],
            usage=None,
        )

    client.chat.completions.create.return_value = [
        event([call(0, "weather", "{}", "call_1")]),
        event([call(False, None, '{"extra":1}', None)]),
        event(None, "tool_calls"),
    ]

    chunks = [
        chunk async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])
    ]
    # Only covers boolean values that reach the adapter unchanged (such as
    # SimpleNamespace inputs): zai-sdk decodes JSON `index: false` to int 0
    # before `_is_stream_index` runs (see the SDK-level test below).
    assert chunks[-1].tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "index": 0,
            "function": {"name": "weather", "arguments": '{}{"extra":1}'},
        }
    ]

    client.chat.completions.create.return_value = [
        event([call(0, "weather", "{}", "call_1"), call(1, "clock", "{}", "call_2")]),
        event([call(False, None, '{"extra":1}', None)]),
        event(None, "tool_calls"),
    ]

    chunks = [
        chunk async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])
    ]
    assert chunks[-1].tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "index": 0,
            "function": {"name": "weather", "arguments": "{}"},
        },
        {
            "id": "call_2",
            "type": "function",
            "index": 1,
            "function": {"name": "clock", "arguments": "{}"},
        },
    ]


@pytest.mark.asyncio
async def test_stream_chat_separates_distinct_index_when_first_call_has_no_index():
    llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
    client = MagicMock()
    llm._client = client

    def call(index, name, arguments, call_id=None):
        return SimpleNamespace(
            id=call_id,
            index=index,
            function=SimpleNamespace(name=name, arguments=arguments),
        )

    def event(calls, finish_reason=None):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None, tool_calls=calls),
                    finish_reason=finish_reason,
                )
            ],
            usage=None,
        )

    client.chat.completions.create.return_value = [
        event([call(None, "weather", "{}", "call_1")]),
        event([call(1, "clock", "{}", None)]),
        event(None, "tool_calls"),
    ]

    chunks = [
        chunk async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])
    ]
    assert chunks[-1].tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "index": 0,
            "function": {"name": "weather", "arguments": "{}"},
        },
        {
            "id": "tool_call_1",
            "type": "function",
            "index": 1,
            "function": {"name": "clock", "arguments": "{}"},
        },
    ]


@pytest.mark.parametrize(
    ("fragments", "expected_id"),
    [
        (
            [
                (None, "call_1", "weather", '{"city":'),
                (0, None, None, '"Paris"}'),
            ],
            "call_1",
        ),
        (
            [
                (None, "call_1", "weather", '{"city":'),
                (0, None, "weather", '"Paris"}'),
            ],
            "call_1",
        ),
        (
            [
                (0, None, "weather", '{"city":'),
                (0, "call_real", None, '"Paris"}'),
            ],
            "call_real",
        ),
        (
            [
                (0, None, "weather", '{"city":'),
                (None, "call_1", None, '"Paris"'),
                (0, "call_1", None, "}"),
            ],
            "call_1",
        ),
    ],
)
@pytest.mark.asyncio
async def test_stream_chat_keeps_single_call_when_index_or_id_arrives_late(
    fragments, expected_id
):
    llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
    llm._request_identity = ChatRequestIdentity("zhipu", "glm-5", "test", "zhipu")
    client = MagicMock()
    llm._client = client

    def make_events():
        return [
            *[
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id=call_id,
                                        index=index,
                                        function=SimpleNamespace(
                                            name=name, arguments=arguments
                                        ),
                                    )
                                ],
                            ),
                            finish_reason=None,
                        )
                    ],
                    usage=None,
                )
                for index, call_id, name, arguments in fragments
            ],
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=None, tool_calls=None),
                        finish_reason="tool_calls",
                    )
                ],
                usage=None,
            ),
        ]

    expected = [
        {
            "id": expected_id,
            "type": "function",
            "index": 0,
            "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
        }
    ]
    client.chat.completions.create.return_value = make_events()
    chunks = [
        chunk async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])
    ]
    assert chunks[-1].tool_calls == expected

    client.chat.completions.create.return_value = make_events()
    streamed = await PatternRuntime().run_streaming_llm_call(
        llm, messages=[{"role": "user", "content": "hi"}]
    )
    assert streamed["tool_calls"] == expected


@pytest.mark.asyncio
async def test_stream_chat_handles_reverse_provisional_id_collision():
    llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
    llm._request_identity = ChatRequestIdentity("zhipu", "glm-5", "test", "zhipu")
    client = MagicMock()
    llm._client = client

    def call(index, name, arguments, call_id=None):
        return SimpleNamespace(
            id=call_id,
            index=index,
            function=SimpleNamespace(name=name, arguments=arguments),
        )

    def make_events():
        return [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[call(0, "weather", '{"city":"', None)],
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[call(1, "clock", '{"tz":"', "tool_call_0")],
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                call(0, None, 'Pokhara"}', None),
                                call(1, None, 'UTC"}', "tool_call_0"),
                            ],
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=None, tool_calls=None),
                        finish_reason="tool_calls",
                    )
                ],
                usage=None,
            ),
        ]

    client.chat.completions.create.return_value = make_events()
    chunks = [
        chunk async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])
    ]
    client.chat.completions.create.return_value = make_events()
    streamed = await PatternRuntime().run_streaming_llm_call(
        llm, messages=[{"role": "user", "content": "hi"}]
    )

    for tool_calls in (chunks[-1].tool_calls, streamed["tool_calls"]):
        assert len(tool_calls) == 2
        assert tool_calls[0]["id"] != tool_calls[1]["id"]
        assert tool_calls[0]["index"] == 0
        assert tool_calls[0]["function"] == {
            "name": "weather",
            "arguments": '{"city":"Pokhara"}',
        }
        assert tool_calls[1]["id"] == "tool_call_0"
        assert tool_calls[1]["index"] == 1
        assert tool_calls[1]["function"] == {
            "name": "clock",
            "arguments": '{"tz":"UTC"}',
        }


@pytest.mark.asyncio
async def test_stream_chat_sdk_decodes_bool_index_false_to_zero():
    sse = (
        "\n\n".join(
            [
                "data: "
                + json.dumps(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "index": 0,
                                            "type": "function",
                                            "function": {
                                                "name": "weather",
                                                "arguments": "{}",
                                            },
                                        },
                                        {
                                            "id": "call_2",
                                            "index": 1,
                                            "type": "function",
                                            "function": {
                                                "name": "clock",
                                                "arguments": "{}",
                                            },
                                        },
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ]
                    }
                ),
                "data: "
                + json.dumps(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "id": None,
                                            "index": False,
                                            "type": "function",
                                            "function": {
                                                "name": None,
                                                "arguments": '{"extra":1}',
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ]
                    }
                ),
                "data: "
                + json.dumps(
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}
                ),
                "data: [DONE]",
            ]
        )
        + "\n\n"
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
        llm._client = ZhipuAiClient(
            api_key="test-key", http_client=http_client, max_retries=0
        )
        chunks = [
            chunk
            async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])
        ]

    # zai-sdk decodes JSON `index: false` into integer `0` before the adapter
    # sees it, so the fragment appends to call_1 rather than being ignored.
    assert chunks[-1].tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "index": 0,
            "function": {"name": "weather", "arguments": '{}{"extra":1}'},
        },
        {
            "id": "call_2",
            "type": "function",
            "index": 1,
            "function": {"name": "clock", "arguments": "{}"},
        },
    ]


def _make_zhipu_sse(fragments, *, include_finish=True):
    events = [
        "data: "
        + json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "id": call_id,
                                    "index": index,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": arguments,
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            }
        )
        for index, call_id, name, arguments in fragments
    ]
    if include_finish:
        events.append(
            "data: "
            + json.dumps({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
        )
    events.append("data: [DONE]")
    return "\n\n".join(events) + "\n\n"


async def _replay_via_sdk(fragments, *, include_finish=True):
    sse = _make_zhipu_sse(fragments, include_finish=include_finish)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
        llm._request_identity = ChatRequestIdentity("zhipu", "glm-5", "test", "zhipu")
        llm._client = ZhipuAiClient(
            api_key="test-key", http_client=http_client, max_retries=0
        )
        chunks = [
            chunk
            async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])
        ]

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
        llm._request_identity = ChatRequestIdentity("zhipu", "glm-5", "test", "zhipu")
        llm._client = ZhipuAiClient(
            api_key="test-key", http_client=http_client, max_retries=0
        )
        runtime_result = await PatternRuntime().run_streaming_llm_call(
            llm, messages=[{"role": "user", "content": "hi"}]
        )

    return chunks, runtime_result["tool_calls"]


@pytest.mark.parametrize(
    ("fragments", "second_args"),
    [
        (
            [
                (0, None, "weather", '{"city":"Paris"}'),
                (None, "call_clock", None, None),
                (1, "call_clock", "clock", '{"tz":"UTC"}'),
            ],
            '{"tz":"UTC"}',
        ),
        (
            [
                (0, None, "weather", '{"city":"Paris"}'),
                (None, "call_clock", None, '{"tz":'),
                (1, "call_clock", "clock", '"UTC"}'),
            ],
            '{"tz":"UTC"}',
        ),
        (
            [
                (0, None, "weather", '{"city":"Paris"}'),
                (None, "tool_call_0", None, None),
                (1, "tool_call_0", "clock", '{"tz":"UTC"}'),
            ],
            '{"tz":"UTC"}',
        ),
        (
            [
                (0, None, "weather", '{"city":"Paris"}'),
                (None, "call_clock", None, None),
                (None, "call_clock", "clock", '{"tz":"UTC"}'),
            ],
            '{"tz":"UTC"}',
        ),
    ],
)
@pytest.mark.asyncio
async def test_stream_chat_defers_ambiguous_id_fragment_until_disambiguated(
    fragments, second_args
):
    chunks, runtime_calls = await _replay_via_sdk(fragments)
    expected_second_id = fragments[1][1]
    for tool_calls in (chunks[-1].tool_calls, runtime_calls):
        assert len(tool_calls) == 2
        assert tool_calls[0]["index"] == 0
        assert tool_calls[0]["id"] != expected_second_id
        assert tool_calls[0]["function"] == {
            "name": "weather",
            "arguments": '{"city":"Paris"}',
        }
        assert tool_calls[1]["index"] == 1
        assert tool_calls[1]["id"] == expected_second_id
        assert tool_calls[1]["function"] == {
            "name": "clock",
            "arguments": second_args,
        }


@pytest.mark.parametrize(
    ("fragments", "include_finish", "expected_args"),
    [
        (
            [
                (0, None, "weather", '{"city":"Paris"}'),
                (None, "call_1", None, None),
                (0, "call_1", None, ""),
            ],
            True,
            '{"city":"Paris"}',
        ),
        (
            [
                (0, None, "weather", '{"city":'),
                (None, "call_1", None, '"Paris"}'),
            ],
            True,
            '{"city":"Paris"}',
        ),
        (
            [
                (0, None, "weather", '{"city":"Paris"}'),
                (None, "call_1", None, None),
            ],
            True,
            '{"city":"Paris"}',
        ),
        (
            [
                (0, None, "weather", '{"city":"Paris"}'),
                (None, "call_1", None, None),
            ],
            False,
            '{"city":"Paris"}',
        ),
        (
            [
                (0, None, "weather", '{"city":"Paris"}'),
                (None, "call_1", None, None),
                (None, "call_2", None, None),
                (1, "call_2", "clock", '{"tz":"UTC"}'),
            ],
            True,
            '{"city":"Paris"}',
        ),
    ],
)
@pytest.mark.asyncio
async def test_stream_chat_upgrades_sole_provisional_call_when_confirmed_or_ended(
    fragments, include_finish, expected_args
):
    chunks, runtime_calls = await _replay_via_sdk(
        fragments, include_finish=include_finish
    )
    has_clock = any(f[2] == "clock" for f in fragments)
    for tool_calls in (chunks[-1].tool_calls, runtime_calls):
        assert len(tool_calls) == (2 if has_clock else 1)
        assert tool_calls[0] == {
            "id": "call_1",
            "type": "function",
            "index": 0,
            "function": {"name": "weather", "arguments": expected_args},
        }
        if has_clock:
            assert tool_calls[1] == {
                "id": "call_2",
                "type": "function",
                "index": 1,
                "function": {"name": "clock", "arguments": '{"tz":"UTC"}'},
            }


@pytest.mark.asyncio
async def test_stream_chat_does_not_merge_complete_json_on_deferred_flush():
    chunks, runtime_calls = await _replay_via_sdk(
        [
            (0, None, "weather", '{"city":"Paris"}'),
            (None, "call_1", None, '{"tz":"UTC"}'),
        ]
    )
    for tool_calls in (chunks[-1].tool_calls, runtime_calls):
        assert len(tool_calls) == 2
        assert tool_calls[0]["index"] == 0
        assert tool_calls[0]["id"] != "call_1"
        assert tool_calls[0]["function"] == {
            "name": "weather",
            "arguments": '{"city":"Paris"}',
        }
        expected_func = (
            {"name": "", "arguments": '{"tz":"UTC"}'}
            if tool_calls is chunks[-1].tool_calls
            else {"arguments": '{"tz":"UTC"}'}
        )
        assert tool_calls[1] == {
            "id": "call_1",
            "type": "function",
            "index": 1,
            "function": expected_func,
        }


@pytest.mark.asyncio
async def test_stream_chat_keeps_provisional_call_when_multiple_ids_remain_ambiguous():
    chunks, runtime_calls = await _replay_via_sdk(
        [
            (0, None, "weather", '{"city":'),
            (None, "call_1", None, '"Paris"}'),
            (None, "call_2", None, '{"tz":"UTC"}'),
        ]
    )
    for tool_calls in (chunks[-1].tool_calls, runtime_calls):
        assert len(tool_calls) == 3
        assert tool_calls[0]["index"] == 0
        assert tool_calls[0]["id"] not in {"call_1", "call_2"}
        assert tool_calls[0]["function"] == {
            "name": "weather",
            "arguments": '{"city":',
        }
        expected_fn1 = (
            {"name": "", "arguments": '"Paris"}'}
            if tool_calls is chunks[-1].tool_calls
            else {"arguments": '"Paris"}'}
        )
        expected_fn2 = (
            {"name": "", "arguments": '{"tz":"UTC"}'}
            if tool_calls is chunks[-1].tool_calls
            else {"arguments": '{"tz":"UTC"}'}
        )
        assert tool_calls[1] == {
            "id": "call_1",
            "type": "function",
            "index": 1,
            "function": expected_fn1,
        }
        assert tool_calls[2] == {
            "id": "call_2",
            "type": "function",
            "index": 2,
            "function": expected_fn2,
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", [True, False])
@pytest.mark.parametrize(
    "parts",
    [
        [
            (0, None, "weather", '{"city":"'),
            (None, "w", None, "Par"),
            (0, None, None, "is"),
            (0, "w", None, '"}'),
        ],
        [
            (0, None, "weather", '{"city":"'),
            (None, "w", None, "Par"),
            (0, None, None, 'is"}'),
        ],
        [
            (None, "w", None, None),
            (None, None, "weather", '{"city":'),
            (None, "w", None, '"Paris"}'),
        ],
        [
            (0, None, "weather", '{"city":'),
            (None, "w", "weather", '"Paris"'),
            (0, "w", None, "}"),
        ],
    ],
)
async def test_zhipu_ordered_fragments(parts, finish):
    chunks, runtime = await _replay_via_sdk(parts, include_finish=finish)
    args = '{"city":"Paris"}'
    for calls in (chunks[-1].tool_calls, runtime):
        assert len(calls) == 1
        assert calls[0]["id"] == "w"
        assert calls[0]["function"] == {"name": "weather", "arguments": args}
    for chunk in chunks:
        for call in chunk.tool_calls or []:
            assert args.startswith(call["function"].get("arguments") or "")


@pytest.mark.asyncio
async def test_zhipu_leading_id_does_not_create_ghost_call_for_indexed_other():
    chunks, runtime = await _replay_via_sdk(
        [
            (None, "w", None, None),
            (1, "clock_id", "clock", '{"tz":"UTC"}'),
        ]
    )
    for calls in (chunks[-1].tool_calls, runtime):
        assert calls == [
            {
                "id": "clock_id",
                "type": "function",
                "index": 1,
                "function": {"name": "clock", "arguments": '{"tz":"UTC"}'},
            }
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("clock_fragment", "expected_clock_id"),
    [
        ((1, "clock_id", "clock", '{"tz":"UTC"}'), "clock_id"),
        ((1, None, "clock", '{"tz":"UTC"}'), None),
    ],
)
@pytest.mark.parametrize("insert_at", [0, 1, 2, 3, 4])
async def test_zhipu_ordered_fragments_with_interleaved_clock(
    clock_fragment, expected_clock_id, insert_at
):
    parts = [
        (0, None, "weather", '{"city":"'),
        (None, "w", None, "Par"),
        (0, None, None, "is"),
        (0, "w", None, '"}'),
    ]
    parts.insert(insert_at, clock_fragment)
    chunks, runtime = await _replay_via_sdk(parts)
    tool_chunks = [chunk for chunk in chunks if chunk.type == ChunkType.TOOL_CALL]
    final_calls = tool_chunks[-1].tool_calls
    for calls in (final_calls, runtime):
        assert len(calls) == 2
        by_name = {call["function"].get("name", ""): call for call in calls}
        assert by_name["weather"]["id"] == "w"
        assert by_name["weather"]["function"]["arguments"] == '{"city":"Paris"}'
        assert by_name["clock"]["function"]["arguments"] == '{"tz":"UTC"}'
        if expected_clock_id is not None:
            assert by_name["clock"]["id"] == expected_clock_id
    final_args_by_idx = {
        call.get("index", pos): call["function"]["arguments"]
        for pos, call in enumerate(final_calls)
    }
    for chunk in tool_chunks:
        tcs = chunk.tool_calls or []
        effective_indexes = [call.get("index", pos) for pos, call in enumerate(tcs)]
        ids = [call["id"] for call in tcs]
        assert len(set(effective_indexes)) == len(effective_indexes)
        assert len(set(ids)) == len(ids)
        for pos, call in enumerate(tcs):
            idx = call.get("index", pos)
            if idx in final_args_by_idx:
                assert final_args_by_idx[idx].startswith(
                    call["function"].get("arguments") or ""
                )


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", [True, False])
@pytest.mark.parametrize("clock_at", range(4))
async def test_zhipu_delayed_provider_index_preserves_fragment_order(finish, clock_at):
    parts = [
        (None, "w", "weather", '{"city":"'),
        (1, None, None, "Par"),
        (1, "w", None, 'is"}'),
    ]
    parts.insert(clock_at, (0, "c", "clock", '{"tz":"UTC"}'))
    chunks, runtime = await _replay_via_sdk(parts, include_finish=finish)

    expected = {
        "w": ("weather", '{"city":"Paris"}'),
        "c": ("clock", '{"tz":"UTC"}'),
    }
    tool_chunks = [chunk for chunk in chunks if chunk.type == ChunkType.TOOL_CALL]
    final_calls = tool_chunks[-1].tool_calls
    for calls in (final_calls, runtime):
        assert len(calls) == 2
        assert {
            call["id"]: (
                call["function"]["name"],
                call["function"]["arguments"],
            )
            for call in calls
        } == expected

    final_args_by_index = {
        call["index"]: call["function"]["arguments"] for call in final_calls
    }
    for chunk in tool_chunks:
        calls = chunk.tool_calls or []
        indexes = [call["index"] for call in calls]
        assert len(set(indexes)) == len(indexes)
        for call in calls:
            assert final_args_by_index[call["index"]].startswith(
                call["function"].get("arguments") or ""
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", [True, False])
@pytest.mark.parametrize("placeholder", [False, True])
async def test_zhipu_unconfirmed_output_slot_does_not_claim_provider_index(
    finish, placeholder
):
    parts = [
        (None, "a", "weather", '{"city":"'),
        (None, "b", "weather", '{"city":"'),
        (0, None, None, "New "),
        (0, "b", None, 'York"}'),
        (1, "a", None, 'Paris"}'),
    ]
    if placeholder:
        parts.insert(2, (0, None, None, ""))
    chunks, runtime = await _replay_via_sdk(parts, include_finish=finish)

    expected = {
        "a": '{"city":"Paris"}',
        "b": '{"city":"New York"}',
    }
    for calls in (chunks[-1].tool_calls, runtime):
        assert len(calls) == 2
        assert {call["id"]: call["function"]["arguments"] for call in calls} == expected
    for chunk in chunks:
        for call in chunk.tool_calls or []:
            assert expected[call["id"]].startswith(
                call["function"].get("arguments") or ""
            )


@pytest.mark.asyncio
async def test_zhipu_two_leading_ids_preserve_unindexed_payload_order():
    chunks, runtime = await _replay_via_sdk(
        [
            (None, "w", None, None),
            (None, "c", None, None),
            (None, None, "weather", '{"city":'),
            (0, "w", None, '"Paris"}'),
        ]
    )
    for calls in (chunks[-1].tool_calls, runtime):
        assert calls == [
            {
                "id": "w",
                "type": "function",
                "index": 0,
                "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
            }
        ]

    # When the competing ID carries its own payload, keep IDs and indexes unique
    # instead of duplicating `w` on flush.
    chunks, runtime = await _replay_via_sdk(
        [
            (None, "c1", None, '{"tz":"UTC"}'),
            (None, "c2", None, None),
            (None, None, "weather", '{"city":'),
            (0, "w", None, '"Paris"}'),
        ]
    )
    for calls in (chunks[-1].tool_calls, runtime):
        effective_indexes = [call.get("index", pos) for pos, call in enumerate(calls)]
        ids = [call["id"] for call in calls]
        assert len(set(effective_indexes)) == len(effective_indexes)
        assert len(set(ids)) == len(ids)


@pytest.mark.asyncio
async def test_stream_chat_keeps_conflicting_name_at_same_unindexed_slot_separate():
    llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
    llm._request_identity = ChatRequestIdentity("zhipu", "glm-5", "test", "zhipu")
    client = MagicMock()
    llm._client = client

    def make_events():
        return [
            *[
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id=call_id,
                                        index=index,
                                        function=SimpleNamespace(
                                            name=name, arguments=arguments
                                        ),
                                    )
                                ],
                            ),
                            finish_reason=None,
                        )
                    ],
                    usage=None,
                )
                for index, call_id, name, arguments in [
                    (None, "call_1", "weather", "{}"),
                    (0, None, "clock", "{}"),
                ]
            ],
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=None, tool_calls=None),
                        finish_reason="tool_calls",
                    )
                ],
                usage=None,
            ),
        ]

    client.chat.completions.create.return_value = make_events()
    chunks = [
        chunk async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])
    ]
    client.chat.completions.create.return_value = make_events()
    streamed = await PatternRuntime().run_streaming_llm_call(
        llm, messages=[{"role": "user", "content": "hi"}]
    )

    for tool_calls in (chunks[-1].tool_calls, streamed["tool_calls"]):
        assert len(tool_calls) == 2
        assert [tc["index"] for tc in tool_calls] == [0, 1]
        assert [tc["function"]["name"] for tc in tool_calls] == ["weather", "clock"]
        assert tool_calls[0]["id"] == "call_1"
        assert tool_calls[1]["id"] == "tool_call_0"


@pytest.mark.parametrize(
    "fragments",
    [
        [
            (1, None, "clock", '{"tz":"UTC"}'),
            (None, "call_1", "weather", '{"city":"Paris"}'),
        ],
        [
            (1, None, "clock", '{"tz":"UTC"}'),
            (None, "call_1", "weather", '{"city":"'),
            (0, "call_1", None, 'Paris"}'),
        ],
    ],
)
@pytest.mark.asyncio
async def test_stream_chat_keeps_output_index_unique_and_stable(fragments):
    llm = ZhipuLLM(model_name="glm-5", api_key="test-key")
    llm._request_identity = ChatRequestIdentity("zhipu", "glm-5", "test", "zhipu")
    client = MagicMock()
    llm._client = client

    def make_events():
        return [
            *[
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id=call_id,
                                        index=index,
                                        function=SimpleNamespace(
                                            name=name, arguments=arguments
                                        ),
                                    )
                                ],
                            ),
                            finish_reason=None,
                        )
                    ],
                    usage=None,
                )
                for index, call_id, name, arguments in fragments
            ],
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=None, tool_calls=None),
                        finish_reason="tool_calls",
                    )
                ],
                usage=None,
            ),
        ]

    client.chat.completions.create.return_value = make_events()
    chunks = [
        chunk async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])
    ]
    tool_chunks = [chunk for chunk in chunks if chunk.type == ChunkType.TOOL_CALL]
    seen_index_by_id = {}
    for chunk in tool_chunks:
        effective = [
            tc.get("index", pos) for pos, tc in enumerate(chunk.tool_calls or [])
        ]
        assert len(effective) == len(set(effective))
        for tc in chunk.tool_calls or []:
            assert tc["id"] not in seen_index_by_id or (
                seen_index_by_id[tc["id"]] == tc["index"]
            )
            seen_index_by_id[tc["id"]] = tc["index"]

    client.chat.completions.create.return_value = make_events()
    streamed = await PatternRuntime().run_streaming_llm_call(
        llm, messages=[{"role": "user", "content": "hi"}]
    )
    by_id = {tc["id"]: tc for tc in streamed["tool_calls"]}
    assert set(by_id) == {"call_1", "tool_call_1"}
    assert by_id["call_1"]["index"] == 0
    assert by_id["call_1"]["function"] == {
        "name": "weather",
        "arguments": '{"city":"Paris"}',
    }
    assert by_id["tool_call_1"]["index"] == 1
    assert by_id["tool_call_1"]["function"] == {
        "name": "clock",
        "arguments": '{"tz":"UTC"}',
    }
