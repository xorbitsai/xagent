"""Xinference LLM provider implementation."""

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple, Union
from uuid import uuid4

from ...public_http import is_model_network_policy_error
from ...public_xinference import (
    PublicAsyncXinferenceClient,
    XinferenceAPIError,
    native_provider_key,
    stream_event_error,
)
from ..cache_lifecycle import CacheUpdate, agent_cache_session
from ..error import provider_vetoed_retry
from ..exceptions import LLMRetryableError, LLMTimeoutError
from ..routing_context import xinference_interactive, xinference_routing_key
from ..timeout_config import TimeoutConfig
from ..token_context import add_token_usage, extract_cached_input_tokens
from ..types import ChunkType, StreamChunk
from ..xinference_compat import cache_lifecycle_host_allowed
from .base import BaseLLM
from .call_boundary import (
    PROVIDER_UNAVAILABLE,
    RATE_LIMITED,
    TIMEOUT,
    classify_provider_failure,
)
from .reasoning_effort import is_deepseek_model_name, pop_agent_reasoning_effort

logger = logging.getLogger(__name__)

_MODEL_DISCOVERY_TIMEOUT_SECONDS = 30.0
# Xinference schedules lower priority values first.
_INTERACTIVE_PRIORITY_HINT = -1
# DeepSeek models that always reason. Asking a server to turn their reasoning
# off only stops it from separating the reasoning from the answer.
_ALWAYS_REASONING_DEEPSEEK = re.compile(
    r"(?<![a-z0-9])(?:r1(?!\d)|reasoner|prover)", re.IGNORECASE
)


def _is_switchable_deepseek(model_name: str) -> bool:
    """Whether the name is a DeepSeek model whose reasoning can be turned off."""
    return is_deepseek_model_name(model_name) and not (
        _ALWAYS_REASONING_DEEPSEEK.search(model_name)
    )


_THINKING_SWITCHES = ("thinking", "enable_thinking")
_THINKING_AMOUNTS = ("thinking_budget", "reasoning_effort")


def _template_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    """The caller's chat-template settings, given as a dict or as JSON text."""
    template_kwargs = config.get("chat_template_kwargs")
    if isinstance(template_kwargs, str):
        try:
            template_kwargs = json.loads(template_kwargs)
        except json.JSONDecodeError:
            return {}
    return template_kwargs if isinstance(template_kwargs, dict) else {}


def _asks_to_think(name: str, value: Any) -> bool:
    """Whether one request setting asks the model to think."""
    if name in _THINKING_SWITCHES:
        return bool(value)
    if name == "thinking_budget":
        return type(value) is int and value > 0
    if name == "reasoning_effort":
        return value is not None and value != "none"
    return False


def _caller_set_thinking(config: Dict[str, Any]) -> bool:
    """Whether the caller switched thinking on or off, or asked for some of it."""
    template_kwargs = _template_kwargs(config)
    return any(name in template_kwargs for name in _THINKING_SWITCHES) or any(
        _asks_to_think(name, settings.get(name))
        for settings in (config, template_kwargs)
        for name in _THINKING_AMOUNTS
    )


def _drop_thinking_requests(config: Dict[str, Any]) -> None:
    """Remove every setting that asks for thinking; keep the ones turning it off."""
    template_kwargs = _template_kwargs(config)
    kept = {
        name: value
        for name, value in template_kwargs.items()
        if not _asks_to_think(name, value)
    }
    if len(kept) != len(template_kwargs):
        config["chat_template_kwargs"] = kept
    for name in _THINKING_AMOUNTS:
        if _asks_to_think(name, config.get(name)):
            del config[name]


def _has_reasoning_text(raw_chunk: Any) -> bool:
    """Whether a stream chunk carries reasoning text."""
    chunk = raw_chunk if isinstance(raw_chunk, dict) else dict(raw_chunk)
    choices = chunk.get("choices")
    if not choices:
        return False
    delta = choices[0].get("delta") or {}
    return any(
        isinstance(delta.get(field), str) and delta[field]
        for field in ("reasoning_content", "reasoning")
    )


async def _await_with_timeout(
    awaitable: Any, *, timeout: float, timeout_message: str
) -> Any:
    if timeout <= 0:
        close = getattr(awaitable, "close", None)
        if callable(close):
            close()
        logger.error(timeout_message)
        raise LLMTimeoutError(timeout_message) from asyncio.TimeoutError()

    async def preserve_transport_timeout() -> Any:
        try:
            return await awaitable
        except asyncio.TimeoutError as exc:
            logger.error("Xinference transport timeout: %s", exc)
            raise LLMTimeoutError("Xinference transport timeout") from exc

    try:
        return await asyncio.wait_for(preserve_transport_timeout(), timeout=timeout)
    except asyncio.TimeoutError as exc:
        logger.error(timeout_message)
        raise LLMTimeoutError(timeout_message) from exc


async def _await_before_deadline(
    awaitable: Any, *, deadline: float, timeout_message: str
) -> Any:
    remaining = deadline - asyncio.get_running_loop().time()
    return await _await_with_timeout(
        awaitable,
        timeout=remaining,
        timeout_message=timeout_message,
    )


# Server failures that the same request may get past later.
_TRANSIENT_FAILURE_CODES = frozenset({RATE_LIMITED, TIMEOUT, PROVIDER_UNAVAILABLE})


def _call_error(prefix: str, error: Exception) -> RuntimeError:
    """The error to raise for a failed call, retryable when the server's was.

    Raise it from ``error``, or from the :func:`stream_event_error` it stands
    for, so the status and the server's code stay readable on the cause.
    """
    text = f"{prefix}: {error}"
    if (
        isinstance(error, XinferenceAPIError)
        and classify_provider_failure(error) in _TRANSIENT_FAILURE_CODES
        and not provider_vetoed_retry(error)
    ):
        return LLMRetryableError(text)
    return RuntimeError(text)


def _create_async_client(base_url: str, api_key: Optional[str]) -> Any:
    return PublicAsyncXinferenceClient(base_url, api_key)


def _normalize_model_list_response(
    model_list: Any,
) -> List[tuple[str, dict[str, Any]]]:
    if isinstance(model_list, dict):
        return [
            (str(model_uid), model_info)
            for model_uid, model_info in model_list.items()
            if isinstance(model_info, dict)
        ]

    if isinstance(model_list, list):
        normalized: List[tuple[str, dict[str, Any]]] = []
        for model_info in model_list:
            if not isinstance(model_info, dict):
                continue
            model_uid = str(
                model_info.get("model_uid")
                or model_info.get("id")
                or model_info.get("model_name")
                or ""
            )
            normalized.append((model_uid, model_info))
        return normalized

    return []


@dataclass(eq=False)
class _StreamedToolCall:
    """A tool call being received, with the index the server uses for it.

    ``repeated`` is set when a fragment names the function again after the
    arguments are complete. More arguments then belong to another call. It holds
    the id this call had before that fragment, and the fragment's own.
    """

    server_index: Optional[int]
    payload: Dict[str, Any]
    repeated: Optional[Tuple[str, Optional[str]]] = None


def _unused_id(call_id: Optional[str], calls: List[_StreamedToolCall]) -> str:
    """Return ``call_id``, or a random id if it is missing or another call has it."""
    if call_id and all(c.payload["id"] != call_id for c in calls):
        return call_id
    return f"call_{uuid4().hex}"


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


class XinferenceLLM(BaseLLM):
    """
    Xinference LLM client using the xinference-client SDK.
    Supports chat, streaming, tool calling, and vision capabilities.
    """

    def __init__(
        self,
        model_name: str = "llama-3-8b-instruct",
        model_uid: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        default_temperature: Optional[float] = None,
        default_max_tokens: Optional[int] = None,
        timeout: float = 180.0,
        abilities: Optional[List[str]] = None,
        timeout_config: Optional[TimeoutConfig] = None,
    ):
        """
        Initialize Xinference LLM client.

        Args:
            model_name: Name of the model (e.g., "llama-3-8b-instruct")
            model_uid: Unique model UID in Xinference (if model is already launched)
            base_url: Xinference server base URL (e.g., "http://localhost:9997")
            api_key: Optional API key for authentication
            default_temperature: Default sampling temperature
            default_max_tokens: Default max tokens for generation
            timeout: Request timeout in seconds
            abilities: List of model abilities (chat, vision, tool_calling, etc.)
            timeout_config: Timeout configuration for streaming
        """
        self._model_name = model_name
        self._model_uid = model_uid or model_name
        self.base_url = (base_url or "http://localhost:9997").rstrip("/")
        self.api_key = api_key
        self._cache_provider = native_provider_key(
            self.base_url, self._model_uid, api_key
        )
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self.timeout = timeout
        self.timeout_config = timeout_config or TimeoutConfig()

        # Use explicitly configured abilities
        if abilities:
            self._abilities = abilities
        else:
            self._abilities = ["chat", "tool_calling"]

        # Initialize the Xinference client (lazy initialization)
        self._client: Optional[Any] = None
        self._model_handle: Optional[Any] = None
        self._supports_session_affinity = False
        self._supports_cache_lifecycle = False
        self._supports_chat_priority = False
        self._client_lock = asyncio.Lock()

    @property
    def model_name(self) -> str:
        """Get the model name/identifier."""
        return self._model_name

    @property
    def abilities(self) -> List[str]:
        """Get the list of abilities supported by this LLM implementation."""
        return self._abilities

    async def _ensure_client(self) -> Any:
        """Ensure the Xinference client and model handle are initialized."""
        async with self._client_lock:
            if self._client is None:
                self._client = _create_async_client(self.base_url, self.api_key)

            client = self._client
            if client is None:
                raise RuntimeError("Failed to initialize Xinference client")

            if self._model_handle is None:
                (
                    self._model_handle,
                    self._supports_session_affinity,
                ) = await client.get_chat_model(self._model_uid)
                supports = getattr(client, "supports_agent_cache_lifecycle", None)
                self._supports_cache_lifecycle = (
                    callable(supports) and supports(self._model_uid) is True
                )
                supports_priority = getattr(client, "supports_chat_priority", None)
                self._supports_chat_priority = (
                    callable(supports_priority)
                    and supports_priority(self._model_uid) is True
                )
            elif isinstance(client, PublicAsyncXinferenceClient):
                # Leave most of a short chat or first-token deadline for generation.
                budget = min(self.timeout, self.timeout_config.first_token_timeout)
                (
                    self._supports_session_affinity,
                    self._supports_cache_lifecycle,
                    self._supports_chat_priority,
                ) = await client.get_chat_capabilities(
                    self._model_uid, refresh_timeout=min(2.5, budget / 10)
                )

            return self._model_handle

    def _build_generate_config(
        self,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Build the generate_config dictionary for Xinference API.

        Args:
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            **kwargs: Additional parameters

        Returns:
            generate_config dictionary
        """
        # This model has no use for the agent's reasoning effort; never send it on.
        pop_agent_reasoning_effort(kwargs)

        config: Dict[str, Any] = {"stream": stream}

        if temperature is not None:
            config["temperature"] = temperature
        elif self.default_temperature is not None:
            config["temperature"] = self.default_temperature

        if max_tokens is not None:
            config["max_tokens"] = max_tokens
        elif self.default_max_tokens is not None:
            config["max_tokens"] = self.default_max_tokens

        # Add any additional kwargs to the config
        config.update(kwargs)

        return config

    def _apply_tool_choice_and_thinking(
        self,
        config: dict[str, Any],
        tools: Optional[List[Dict[str, Any]]],
        tool_choice: Optional[Union[str, Dict[str, Any]]],
        thinking: Optional[Dict[str, Any]],
    ) -> Optional[bool]:
        """Put ``tool_choice`` in ``config`` and return the thinking switch.

        ``tool_choice`` is sent only with tools: servers reject a forced choice
        that has none to pick from. The returned switch is ``None`` when the
        request should leave thinking to the server. A forced call on a DeepSeek
        model that can switch thinking also removes the caller's own thinking
        requests from ``config``.
        """
        if tools and tool_choice:
            config["tool_choice"] = tool_choice
        forces_tool = "tool_choice" in config and tool_choice not in ("auto", "none")
        switchable_deepseek = _is_switchable_deepseek(self._model_name)
        drops_thinking = forces_tool and switchable_deepseek
        if drops_thinking:
            # Not every Xinference release accepts DeepSeek thinking together
            # with a forced tool call, so the forced call wins.
            _drop_thinking_requests(config)

        if thinking is not None:
            wants_thinking = thinking.get("type") == "enabled" or bool(
                thinking.get("enable", False)
            )
            if not wants_thinking:
                return False
        elif not self.supports_thinking_mode:
            # DeepSeek servers may reason by default, which costs time and
            # tokens on a model that was not set up for thinking.
            if switchable_deepseek and not _caller_set_thinking(config):
                return False
            return None

        if drops_thinking:
            return None
        return True

    def _apply_session_affinity(self, config: dict[str, Any]) -> None:
        key = xinference_routing_key.get()
        if self._supports_session_affinity and key is not None:
            config.setdefault("routing_key", key)

    def _apply_chat_priority(self, config: dict[str, Any]) -> None:
        if (
            self._supports_chat_priority
            and xinference_interactive.get()
            and "priority" not in config
        ):
            config.setdefault("priority_hint", _INTERACTIVE_PRIORITY_HINT)

    def _apply_cache_lifecycle(self, config: dict[str, Any]) -> None:
        session = agent_cache_session.get()
        if self._supports_cache_lifecycle and session is not None:
            metadata = session.register(
                self._cache_provider, self._update_cache_session, native_chat=True
            )
            if metadata is not None:
                config["cache_session"] = metadata

    def _chat_returned(self, config: dict[str, Any], *, success: bool = True) -> None:
        session = agent_cache_session.get()
        tag = config.get("cache_session")
        if (
            self._supports_cache_lifecycle
            and session is not None
            and isinstance(tag, dict)
        ):
            session.chat_returned(self._cache_provider, tag, success=success)

    async def _update_cache_session(
        self, session: dict[str, Any]
    ) -> CacheUpdate | bool:
        if self._client is not None and self._supports_cache_lifecycle:
            # Native endpoints may be registered by a user. Only an approved
            # API root may receive deployment-wide timings. Explicit per-run
            # overrides carry an estimate alone and remain available.
            if "wait_window_ms" in session and not cache_lifecycle_host_allowed(
                self._client.base_url.rstrip("/") + "/v1"
            ):
                session = {
                    k: v
                    for k, v in session.items()
                    if k not in ("expected_wait_ms", "wait_window_ms")
                }
            accepted = await self._client.update_cache_session(self._model_uid, session)
            return CacheUpdate(accepted, "wait_window_ms" in session)
        return False

    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        thinking: Optional[Dict[str, Any]] = None,
        output_config: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """
        Perform a chat completion or trigger tool call.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum number of tokens to generate
            tools: List of tool definitions for function calling
            tool_choice: Tool choice strategy
            response_format: Response format specification (not fully supported by Xinference)
            thinking: Thinking mode configuration (for models that support it)
            **kwargs: Additional parameters to pass to the Xinference API

        Returns:
            - If normal text reply: return dict with type "text" and content
            - If tool call triggered: return dict with type "tool_call" and tool_calls list

        Raises:
            LLMRetryableError: If the server is rate limiting or unavailable
            RuntimeError: If the API call fails otherwise
            LLMTimeoutError: If the request times out
        """
        # Sanitize messages
        sanitized_messages = self._sanitize_unicode_content(
            self._strip_internal_message_keys(messages)
        )

        # Build generate config
        generate_config = self._build_generate_config(
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
            **kwargs,
        )

        enable_thinking = self._apply_tool_choice_and_thinking(
            generate_config, tools, tool_choice, thinking
        )

        async def call_model() -> Any:
            model_handle = await self._ensure_client()
            self._apply_session_affinity(generate_config)
            self._apply_cache_lifecycle(generate_config)
            self._apply_chat_priority(generate_config)
            return await model_handle.chat(
                messages=sanitized_messages,
                tools=tools,
                enable_thinking=enable_thinking,
                generate_config=generate_config,
            )

        success = False
        try:
            response = await _await_with_timeout(
                call_model(),
                timeout=self.timeout,
                timeout_message=f"Xinference chat timeout: exceeded {self.timeout}s",
            )

            result = self._process_chat_response(response)
            success = True
            return result

        except LLMTimeoutError:
            raise

        except Exception as e:
            logger.error(f"Xinference chat failed: {e}")
            raise _call_error("Xinference chat failed", e) from e
        finally:
            self._chat_returned(generate_config, success=success)

    def _process_chat_response(self, response: Any) -> Dict[str, Any]:
        """Process the chat response from Xinference.

        Args:
            response: Raw response from Xinference

        Returns:
            Processed response dict
        """
        # Xinference returns a dict-like object with various fields
        response_dict = dict(response) if not isinstance(response, dict) else response

        # Record token usage if available
        usage = response_dict.get("usage", {})
        if usage:
            add_token_usage(
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                model=self._model_name,
                model_id=self.model_id,
                call_type="chat",
                cached_input_tokens=extract_cached_input_tokens(usage),
            )

        # Check for tool calls
        choices = response_dict.get("choices", [])
        if choices:
            choice = choices[0]
            message = choice.get("message") or {}
            reasoning_content = message.get("reasoning_content") or ""
            finish_reason = choice.get("finish_reason")
            finish_entry = (
                {"finish_reason": finish_reason}
                if isinstance(finish_reason, str) and finish_reason
                else {}
            )

            # Check for tool calls
            tool_calls = message.get("tool_calls")
            if tool_calls:
                result: Dict[str, Any] = {
                    "type": "tool_call",
                    "tool_calls": tool_calls,
                    "raw": response_dict,
                    **finish_entry,
                }
                if reasoning_content:
                    result["reasoning_content"] = reasoning_content
                    result["reasoning"] = reasoning_content
                return result

            # Handle text content
            content = message.get("content", "")
            if content:
                result = {
                    "type": "text",
                    "content": content,
                    "raw": response_dict,
                    **finish_entry,
                }
                if reasoning_content:
                    result["reasoning_content"] = reasoning_content
                    result["reasoning"] = reasoning_content
                return result

            # Reasoning models (e.g. qwen3-thinking, deepseek-r1) may emit
            # only ``reasoning_content`` and an empty ``content`` when the
            # generation is truncated by ``max_tokens`` (finish_reason="length")
            # before the final answer is produced. Surface the reasoning text
            # as content so callers (notably the model connection test) do
            # not treat a truncated-but-otherwise-healthy response as invalid.
            #
            # Gate strictly on ``finish_reason == "length"`` and require a
            # non-whitespace reasoning trace: any other terminal reason
            # (``"stop"``, ``"content_filter"``, ``None`` …) means the model
            # claims to be done but produced no final answer, which is a
            # real failure that callers must see -- promoting the reasoning
            # trace would silently hide the bug.
            if (
                finish_reason == "length"
                and reasoning_content
                and reasoning_content.strip()
            ):
                return {
                    "type": "text",
                    "content": reasoning_content,
                    "reasoning_content": reasoning_content,
                    "reasoning": reasoning_content,
                    "raw": response_dict,
                    **finish_entry,
                }

        # Fallback: try to get content directly from response
        content = response_dict.get("content", "")
        if content:
            return {
                "type": "text",
                "content": content,
                "raw": response_dict,
            }

        raise RuntimeError(f"Invalid Xinference response: {response_dict}")

    async def vision_chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        thinking: Optional[Dict[str, Any]] = None,
        output_config: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """
        Perform a vision-aware chat completion for Xinference models that support vision.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
                      Content can be a string or list of multimodal content items
            temperature: Sampling temperature
            max_tokens: Maximum number of tokens to generate
            tools: List of tool definitions for function calling
            tool_choice: Tool choice strategy
            response_format: Response format specification
            thinking: Thinking mode configuration
            **kwargs: Additional parameters

        Returns:
            - If normal text reply: return dict with type "text" and content
            - If tool call triggered: return dict with type "tool_call" and tool_calls list

        Raises:
            RuntimeError: If the model doesn't support vision or the API call fails
        """
        if not self.has_ability("vision"):
            raise RuntimeError(
                f"Model {self._model_name} does not support vision capabilities"
            )

        # Xinference handles vision through the same chat method
        # Just delegate to the regular chat method
        return await self.chat(
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            thinking=thinking,
            **kwargs,
        )

    async def stream_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        thinking: Optional[Dict[str, Any]] = None,
        output_config: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream chat completion from Xinference.

        Args:
            messages: List of message dictionaries
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            tools: Tool definitions
            tool_choice: Tool choice strategy
            response_format: Response format specification
            thinking: Thinking mode configuration
            **kwargs: Additional parameters

        Yields:
            StreamChunk: Stream chunks

        Raises:
            LLMRetryableError: If the server is rate limiting or unavailable
            RuntimeError: If API call fails otherwise
            LLMTimeoutError: If timeout occurs
        """
        # Sanitize messages
        sanitized_messages = self._sanitize_unicode_content(
            self._strip_internal_message_keys(messages)
        )

        # Build generate config with streaming enabled
        stream_options = dict(kwargs.pop("stream_options", {}) or {})
        stream_options["include_usage"] = True
        generate_config = self._build_generate_config(
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            stream_options=stream_options,
            **kwargs,
        )

        enable_thinking = self._apply_tool_choice_and_thinking(
            generate_config, tools, tool_choice, thinking
        )

        iterator: Optional[AsyncIterator[Any]] = None
        first_payload_seen = False
        try:
            loop = asyncio.get_running_loop()
            first_timeout = self.timeout_config.first_token_timeout
            first_deadline = loop.time() + first_timeout
            first_timeout_message = f"First token timeout: exceeded {first_timeout}s"
            model_handle = await _await_before_deadline(
                self._ensure_client(),
                deadline=first_deadline,
                timeout_message=first_timeout_message,
            )
            self._apply_session_affinity(generate_config)
            self._apply_cache_lifecycle(generate_config)
            self._apply_chat_priority(generate_config)
            stream = await _await_before_deadline(
                model_handle.chat(
                    messages=sanitized_messages,
                    tools=tools,
                    enable_thinking=enable_thinking,
                    generate_config=generate_config,
                ),
                deadline=first_deadline,
                timeout_message=first_timeout_message,
            )
            if not hasattr(stream, "__aiter__"):
                raise RuntimeError(
                    "Xinference streaming response is not an async iterator"
                )
            iterator = stream.__aiter__()

            # Accumulated tool calls across chunks
            accumulated_tool_calls: List[_StreamedToolCall] = []
            last_usage: Optional[Dict[str, Any]] = None
            usage_emitted = False
            next_payload_deadline = first_deadline

            def parse_item(item: Any) -> List[StreamChunk]:
                nonlocal last_usage, usage_emitted
                item_dict = dict(item) if not isinstance(item, dict) else item
                usage = item_dict.get("usage")
                if usage:
                    last_usage = dict(usage)
                chunks = self._parse_stream_chunks(item_dict, accumulated_tool_calls)
                if any(chunk.is_usage() for chunk in chunks):
                    usage_emitted = True
                return chunks

            while True:
                if first_payload_seen:
                    timeout = self.timeout_config.token_interval_timeout
                    timeout_message = f"Token interval timeout: exceeded {timeout}s"
                else:
                    timeout = first_timeout
                    timeout_message = first_timeout_message
                try:
                    item = await _await_before_deadline(
                        iterator.__anext__(),
                        deadline=next_payload_deadline,
                        timeout_message=timeout_message,
                    )
                except StopAsyncIteration:
                    break

                parsed_chunks = parse_item(item)
                for parsed_chunk in parsed_chunks:
                    if parsed_chunk.type in {
                        ChunkType.TOKEN,
                        ChunkType.TOOL_CALL,
                        ChunkType.END,
                    }:
                        if not first_payload_seen:
                            self._chat_returned(generate_config)
                        first_payload_seen = True
                        next_payload_deadline = (
                            loop.time() + self.timeout_config.token_interval_timeout
                        )
                    yield parsed_chunk
                if not parsed_chunks and _has_reasoning_text(item):
                    # Reasoning is progress, so it restarts the running limit.
                    # Before the first payload that stays the first-token limit:
                    # a server may go quiet while it builds the whole tool call.
                    next_payload_deadline = loop.time() + timeout

            if last_usage and not usage_emitted:
                self._record_stream_usage(last_usage)
                yield StreamChunk(
                    type=ChunkType.USAGE,
                    usage=last_usage,
                    raw={"choices": [], "usage": last_usage},
                )
        except LLMTimeoutError:
            raise

        except Exception as e:
            cause = stream_event_error(e) or e
            logger.error(f"Xinference stream chat failed: {cause}")
            raise _call_error("Xinference stream chat failed", cause) from cause

        finally:
            if not first_payload_seen:
                self._chat_returned(generate_config, success=False)
            if iterator is not None:
                close_stream = getattr(iterator, "aclose", None)
                if callable(close_stream):
                    await close_stream()

    def _parse_stream_chunks(
        self, raw_chunk: Any, accumulated_tool_calls: List[_StreamedToolCall]
    ) -> List[StreamChunk]:
        """
        Parse a Xinference stream chunk.

        Args:
            raw_chunk: Raw chunk from Xinference
            accumulated_tool_calls: Accumulated tool calls across chunks

        Returns:
            The chunks this one expands to, in emission order, empty when there
            is nothing to emit. Text and tool-call fragments in the same delta
            become a TOKEN and then a TOOL_CALL, and a finish reason sent with
            them is carried by the last of the two.
        """
        chunk_dict = dict(raw_chunk) if not isinstance(raw_chunk, dict) else raw_chunk

        # Check for usage information
        usage = chunk_dict.get("usage")

        # Check choices
        choices = chunk_dict.get("choices") or []
        if not choices:
            if usage:
                self._record_stream_usage(usage)
                return [
                    StreamChunk(
                        type=ChunkType.USAGE,
                        usage=dict(usage),
                        raw=chunk_dict,
                    )
                ]
            # No choices, might be a metadata chunk
            return []

        choice = choices[0]
        delta = choice.get("delta") or {}
        finish_reason = choice.get("finish_reason")
        chunks: List[StreamChunk] = []

        # Handle token content
        content = delta.get("content", "")
        if content:
            chunks.append(
                StreamChunk(
                    type=ChunkType.TOKEN,
                    content=content,
                    delta=content,
                    raw=chunk_dict,
                )
            )

        # Handle tool calls
        tool_calls = delta.get("tool_calls")
        if tool_calls:
            for tool_call in tool_calls:
                call = self._stream_tool_call_entry(tool_call, accumulated_tool_calls)
                if call is None:
                    continue
                if tool_call.get("type"):
                    call["type"] = tool_call["type"]
                function = tool_call.get("function") or {}
                if function.get("name"):
                    call["function"]["name"] = function["name"]
                call["function"]["arguments"] += function.get("arguments") or ""

            # Return accumulated tool calls
            tool_calls_list = [c.payload for c in accumulated_tool_calls]
            if tool_calls_list:
                chunks.append(
                    StreamChunk(
                        type=ChunkType.TOOL_CALL,
                        tool_calls=tool_calls_list,
                        raw=chunk_dict,
                    )
                )

        # Handle finish reason
        if finish_reason:
            if chunks:
                chunks[-1].finish_reason = finish_reason
            elif accumulated_tool_calls:
                chunks.append(
                    StreamChunk(
                        type=ChunkType.TOOL_CALL,
                        tool_calls=[c.payload for c in accumulated_tool_calls],
                        finish_reason=finish_reason,
                        raw=chunk_dict,
                    )
                )
            else:
                chunks.append(
                    StreamChunk(
                        type=ChunkType.END,
                        finish_reason=finish_reason,
                        raw=chunk_dict,
                    )
                )

        return chunks

    @staticmethod
    def _stream_tool_call_entry(
        tool_call: Dict[str, Any], calls: List[_StreamedToolCall]
    ) -> Optional[Dict[str, Any]]:
        """Return the accumulated call a fragment belongs to, creating it if new.

        A fragment continues the call with its id at its index, or else the
        latest call there. Some servers restart the index in every chunk, so a
        fragment that names a function without a known id may start another call:

        - If the function differs, it does. A longer name without an id does not
          differ while the arguments are incomplete: it may be the rest of the
          same name.
        - If the function is the same and the call's arguments are complete, it
          does once more arguments arrive, in that fragment or a later one.
          Whitespace alone stays with the call.

        An id is used across indexes only when the index is missing on either
        side, or is new on a fragment without a function name. A fragment with
        neither belongs to the only call there is.

        A fragment that matches nothing starts a call when it has an id, or an
        index and a name; otherwise there is nothing to run and None is returned.
        """
        call_id = tool_call.get("id")
        index = tool_call.get("index")
        if not isinstance(index, int):
            index = None
        function = tool_call.get("function") or {}
        name = function.get("name")
        arguments = function.get("arguments") or ""
        same_id = next(
            (c for c in calls if call_id and c.payload["id"] == call_id), None
        )
        latest = next(
            (
                c
                for c in reversed(calls)
                if index is not None and c.server_index == index
            ),
            None,
        )
        call = None
        if same_id is not None and (
            index is None
            or same_id.server_index in (None, index)
            or (latest is None and not name)
        ):
            call = same_id
        elif latest is not None:
            received = latest.payload["function"]
            known_name = received["name"]
            # Without an id, a longer name may be the rest of the same name,
            # unless the arguments are already complete.
            if (
                not name
                or not known_name
                or name == known_name
                or (
                    not call_id
                    and name.startswith(known_name)
                    and not _is_json(received["arguments"])
                )
            ):
                call = latest
                if name and _is_json(received["arguments"]):
                    call.repeated = (call.payload["id"], call_id)
        elif index is None and not call_id and len(calls) == 1:
            call = calls[0]

        if call is not None and call.repeated and arguments.strip():
            # The repeated name started another call. Give each its own id.
            previous_id, call_id = call.repeated
            call.repeated = None
            call.payload["id"] = ""
            call.payload["id"] = _unused_id(previous_id, calls)
            name = name or call.payload["function"]["name"]
            index = call.server_index
            call = None

        if call is not None:
            if call_id and same_id is None:
                # An id may arrive after the call's first fragment.
                call.payload["id"] = call_id
            if call.server_index is None:
                call.server_index = index
            return call.payload

        if not call_id and (index is None or not name):
            return None
        payload = {
            # Numbered as they start, because the server may restart its index.
            "index": len(calls),
            "id": _unused_id(call_id, calls),
            "type": "function",
            "function": {"name": name or "", "arguments": ""},
        }
        calls.append(_StreamedToolCall(index, payload))
        return payload

    def _record_stream_usage(self, usage: Dict[str, Any]) -> None:
        add_token_usage(
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            model=self._model_name,
            model_id=self.model_id,
            call_type="stream_chat",
            cached_input_tokens=extract_cached_input_tokens(usage),
        )

    @property
    def supports_thinking_mode(self) -> bool:
        """
        Check if this Xinference LLM supports thinking mode.

        Returns:
            bool: True if the model has thinking_mode ability, False otherwise
        """
        return "thinking_mode" in self.abilities

    async def close(self) -> None:
        """Close the Xinference client and cleanup resources."""
        async with self._client_lock:
            if self._model_handle is not None:
                try:
                    await self._model_handle.close()
                except Exception:
                    pass
                self._model_handle = None

            if self._client is not None:
                try:
                    await self._client.close()
                except Exception:
                    pass
                self._client = None

    async def __aenter__(self) -> "XinferenceLLM":
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit."""
        await self.close()

    @staticmethod
    async def list_available_models(
        base_url: str, api_key: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Fetch available models from Xinference server.

        Args:
            base_url: Xinference server base URL
            api_key: Optional API key for authentication

        Returns:
            List of available models with their information

        Example:
            >>> models = await XinferenceLLM.list_available_models(
            ...     base_url="http://localhost:9997"
            ... )
        """
        # Ensure base_url doesn't have trailing slash
        base_url = base_url.rstrip("/")

        # Map Xinference abilities to Xagent abilities
        ability_mapping = {
            "audio2text": "asr",
            "text2audio": "tts",
            "text2audio_zero_shot": "tts",
            "text2audio_voice_cloning": "tts",
            "chat": "chat",
            "vision": "vision",
            "tool_calling": "tool_calling",
            "embedding": "embedding",
        }

        # Retry logic for transient network issues
        max_retries = 3
        retry_delay = 1.0  # seconds

        for attempt in range(max_retries):
            try:
                logger.debug(
                    f"Fetching models from Xinference: {base_url} (attempt {attempt + 1}/{max_retries})"
                )

                client = _create_async_client(base_url, api_key)
                try:
                    model_list = await _await_with_timeout(
                        client.list_models(),
                        timeout=_MODEL_DISCOVERY_TIMEOUT_SECONDS,
                        timeout_message=(
                            "Xinference model discovery timeout: exceeded "
                            f"{_MODEL_DISCOVERY_TIMEOUT_SECONDS}s"
                        ),
                    )
                finally:
                    try:
                        await client.close()
                    except Exception:
                        pass
                normalized_models = _normalize_model_list_response(model_list)

                result = []
                for model_uid, model_info in normalized_models:
                    if not model_uid:
                        continue

                    # Map abilities
                    xinference_abilities = model_info.get("model_ability", [])
                    mapped_abilities = []
                    for ability in xinference_abilities:
                        mapped_ability = ability_mapping.get(ability, ability)
                        # Only add core abilities (asr, tts, chat, vision, tool_calling)
                        # Filter out detailed capabilities like text2audio_emotion_control
                        if mapped_ability in [
                            "asr",
                            "tts",
                            "chat",
                            "vision",
                            "tool_calling",
                            "embedding",
                        ]:
                            if mapped_ability not in mapped_abilities:
                                mapped_abilities.append(mapped_ability)

                    result.append(
                        {
                            "id": model_info.get("model_name", model_uid),
                            "model_uid": model_uid,
                            "model_type": model_info.get("model_type", ""),
                            "model_ability": mapped_abilities,
                            "abilities": mapped_abilities,  # Add abilities field for xagent
                            "description": model_info.get("model_description", ""),
                        }
                    )

                logger.info(
                    f"Successfully fetched {len(result)} models from Xinference"
                )
                return result

            except Exception as e:
                if is_model_network_policy_error(e):
                    raise ValueError(
                        "Xinference endpoint is blocked by deployment network policy"
                    ) from e
                # Network or connection error
                if attempt < max_retries - 1:
                    logger.warning(
                        f"Error connecting to Xinference, retrying in {retry_delay}s: {e}"
                    )
                    await asyncio.sleep(retry_delay)
                    continue
                else:
                    logger.error(
                        f"Failed to connect to Xinference after {max_retries} attempts: {e}"
                    )
                    raise RuntimeError(
                        f"Cannot connect to Xinference server at {base_url}: {e}"
                    ) from e

        # This should never be reached, but mypy needs it
        return []
