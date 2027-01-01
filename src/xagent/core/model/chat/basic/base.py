from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, AsyncIterator, List

from ...duplex import DuplexModel
from ..types import ChunkType, StreamChunk


def compatible_tool_choice_for_llm(
    llm: Any, tool_choice: str | dict[str, Any] | None
) -> str | dict[str, Any] | None:
    """Return the strongest tool choice supported by an arbitrary LLM object."""

    if getattr(llm, "supports_forced_tool_choice", True):
        return tool_choice
    if tool_choice is None or tool_choice in ("auto", "none"):
        return tool_choice
    return "auto"


@dataclass(frozen=True)
class ChatRequestIdentity:
    """Identity of the concrete request target, without credentials or URLs."""

    provider: str
    model_name: str
    configuration_id: str
    protocol: str


class BaseLLM(ABC):
    """
    Abstract base class for Large Language Models (LLMs) with ability-based support.
    This interface supports different capabilities like chat, vision, and tool calling.

    Implementations must define the supported abilities and implement corresponding methods.
    """

    # Optional native vision sidecar. Chat token streaming alone does not
    # promise simultaneous desktop image input and live tool decisions.
    desktop_duplex_model: DuplexModel | None = None

    # Total context window in tokens, set from model config by create_base_llm.
    # None means unknown; consumers fall back to their own default.
    context_window: int | None = None

    # Unique model id, set from model config by create_base_llm. Threaded into
    # token-usage details so identically-named models can be told apart.
    _model_id: str | None = None
    _request_identity: ChatRequestIdentity | None = None

    @property
    def request_identity(self) -> ChatRequestIdentity | None:
        return self._request_identity

    @property
    def model_id(self) -> str:
        """Unique model id (``""`` when unset), for token-usage attribution."""
        return self._model_id or ""

    @property
    @abstractmethod
    def abilities(self) -> List[str]:
        """
        Get the list of abilities supported by this LLM implementation.
        Possible abilities: ["chat", "vision", "video", "thinking_mode",
        "tool_calling", "auto_tool_choice_only"]. The last ability marks opaque
        model identifiers whose provider accepts automatic but not forced tool
        choice.

        Returns:
            List[str]: List of supported abilities
        """
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """
        Get the model name/identifier.

        Returns:
            str: The model name or identifier
        """
        pass

    @property
    @abstractmethod
    def supports_thinking_mode(self) -> bool:
        """
        Check if this LLM implementation supports thinking mode.

        Returns:
            bool: True if the model supports thinking mode, False otherwise
        """
        pass

    @property
    def supports_json_schema_response_format(self) -> bool:
        """
        Check if this LLM supports OpenAI-style json_schema response_format.

        Defaults to True to preserve existing provider behavior. Providers that
        are OpenAI-compatible at the transport layer but do not support
        json_schema, such as DeepSeek, should override this.
        """
        return True

    @property
    def supports_json_object_response_format(self) -> bool:
        """
        Check if this LLM supports JSON object response_format mode.

        Defaults to True to preserve existing structured-output routing.
        """
        return True

    @property
    def supports_forced_tool_choice(self) -> bool:
        """Whether the model accepts a request that requires a tool call.

        Tool calling and forced tool selection are separate capabilities: a
        model can accept tool schemas with ``tool_choice=auto`` while rejecting
        ``required`` or a named tool. Most providers support both, so the
        default preserves their existing behavior. Wrappers that do not use
        the generic retry delegator must explicitly forward this property.
        """
        return True

    @property
    def supports_reasoning_effort(self) -> bool:
        """Whether the model turns the agent's ``agent_reasoning_effort``
        into a request setting.

        A model that does not drops the value instead of sending it.
        Wrappers that do not use the generic retry delegator must explicitly
        forward this property.
        """
        return False

    def compatible_tool_choice(
        self, tool_choice: str | dict[str, Any] | None
    ) -> str | dict[str, Any] | None:
        """Return the strongest tool choice this model can accept."""
        return compatible_tool_choice_for_llm(self, tool_choice)

    @property
    def supports_native_video_input(self) -> bool:
        """Whether this model accepts a video as one multimodal input.

        Provider adapters override this when their public API has a known video
        contract.  OpenAI-compatible or self-hosted models can opt in explicitly
        by adding ``video`` to their configured abilities.
        """
        return self.has_ability("video")

    @property
    def supports_native_video_with_images(self) -> bool:
        """Whether native video and image parts may share one model request."""
        return False

    @property
    def supports_native_video_time_range(self) -> bool:
        """Whether native video input enforces start/end offsets."""
        return False

    def build_native_video_content(
        self,
        video_url: str,
        *,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> dict[str, Any]:
        """Build the provider-ready content part for one native video input.

        The default is the OpenAI-compatible ``video_url`` shape used by a
        number of third-party providers.  Provider adapters can translate or
        enrich it without leaking provider checks into the vision tool.
        """
        _ = start_time, end_time
        return {"type": "video_url", "video_url": {"url": video_url}}

    def has_ability(self, ability: str) -> bool:
        """
        Check if this LLM implementation supports a specific ability.

        Args:
            ability: The ability to check

        Returns:
            bool: True if the ability is supported, False otherwise
        """
        return ability in self.abilities

    def _strip_internal_message_keys(
        self, messages: List[dict[str, Any]]
    ) -> List[dict[str, Any]]:
        """Remove Xagent-only message metadata before sending provider calls.

        Every provider that forwards a message dict's keys through to its SDK
        call largely unchanged (as opposed to rebuilding a provider-shaped
        message field-by-field) must call this before the request leaves the
        process, or an internal marker like ``_xagent_provider_state`` leaks
        onto the wire.
        """
        sanitized: List[dict[str, Any]] = []
        for message in messages:
            sanitized.append(
                {
                    key: value
                    for key, value in message.items()
                    if not key.startswith("_xagent_")
                }
            )
        return sanitized

    def _sanitize_unicode_content(self, content: Any) -> Any:
        """
        Sanitize content by removing or replacing invalid Unicode characters.

        Args:
            content: Content to sanitize (string, dict, or list)

        Returns:
            Sanitized content with invalid Unicode characters handled
        """
        if isinstance(content, str):
            # Remove or replace invalid Unicode surrogate pairs
            # This handles cases like \ud83d that can't be encoded in UTF-8
            try:
                # First try to encode/decode to catch any encoding issues
                content.encode("utf-8").decode("utf-8")
                return content
            except UnicodeEncodeError:
                # If encoding fails, remove invalid surrogate pairs
                # Pattern matches surrogate pairs: \ud800-\udfff
                sanitized = re.sub(r"[\ud800-\udfff]", "", content)
                return sanitized
            except UnicodeDecodeError:
                # If decoding fails, replace invalid characters
                sanitized = content.encode("utf-8", errors="replace").decode("utf-8")
                return sanitized
        elif isinstance(content, dict):
            # Recursively sanitize dictionary values
            return {
                key: self._sanitize_unicode_content(value)
                for key, value in content.items()
            }
        elif isinstance(content, list):
            # Recursively sanitize list items
            return [self._sanitize_unicode_content(item) for item in content]
        else:
            # Return as-is for other types
            return content

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        thinking: dict[str, Any] | None = None,
        output_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str | dict[str, Any]:
        """
        Generate a chat completion from the model given the conversation history.

        Args:
            messages: A list of chat messages in the OpenAI format.
                      Each message must have a "role" ("user", "system", "assistant") and "content".
            temperature: Sampling temperature for generation (e.g. 0.7).
            max_tokens: Maximum number of tokens to generate.
            tools: Optional list of tools (functions) described in OpenAI function calling format.
            tool_choice: Specifies which tool to use.
                         - "auto": let the model decide.
                         - "none": disable tool calling.
                         - string: enforce a specific tool name.
                         - dict: force a structured tool_call selection.
            response_format: Optional response format specification (e.g., {"type": "json_object"}).
            thinking: Optional thinking mode configuration (e.g., {"type": "disabled"}).
            output_config: Optional output configuration for structured outputs (e.g., {"format": {"type": "json_schema", "schema": {...}}}).
            **kwargs: Additional parameters specific to the underlying model (e.g. top_p, user, stop).

        Returns:
            The return type is a union; the concrete shape depends on the
            implementation:
                -> str: some implementations (e.g. Zhipu, Claude, Gemini)
                   return the assistant reply content as a bare string.
                -> dict: other implementations (e.g. the OpenAI family --
                   OpenAI, OpenRouter, DashScope -- and Xinference) wrap
                   the reply in an envelope instead:
                     - {"type": "text", "content": <str>, ...} for a
                       natural language response
                     - {"type": "tool_call", "tool_calls": [...], ...} for a
                       tool call
                   A "raw" key carrying the provider's full response is
                   present on some implementations' envelopes and absent on
                   others, so callers must not require it. Neither list is
                   exhaustive, and an implementation listed above as
                   returning a bare string for ordinary replies can still
                   return a tool-call envelope -- Gemini does exactly that.
                   Callers that must accept more than one implementation need
                   to branch on the shape rather than assume a bare string.

        Raises:
            RuntimeError if the model call fails or returns an unexpected format.
        """
        pass

    async def vision_chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        thinking: dict[str, Any] | None = None,
        output_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str | dict[str, Any]:
        """
        Generate a vision-aware chat completion from the model given the conversation history.
        This method supports multimodal inputs including images.

        Args:
            messages: A list of chat messages in the OpenAI format.
                      Each message must have a "role" ("user", "system", "assistant") and "content".
                      For vision support, content can be a list containing text and image objects.
            temperature: Sampling temperature for generation (e.g. 0.7).
            max_tokens: Maximum number of tokens to generate.
            tools: Optional list of tools (functions) described in OpenAI function calling format.
            tool_choice: Specifies which tool to use.
            response_format: Optional response format specification (e.g., {"type": "json_object"}).
            thinking: Optional thinking mode configuration.
            output_config: Optional output configuration for structured outputs.
            **kwargs: Additional parameters specific to the underlying model.

        Returns:
            The return type is a union; the concrete shape depends on the
            implementation:
                -> str: some implementations (e.g. Zhipu, Claude, Gemini)
                   return the assistant reply content as a bare string.
                -> dict: other implementations (e.g. the OpenAI family --
                   OpenAI, OpenRouter, DashScope -- and Xinference) wrap
                   the reply in an envelope instead:
                     - {"type": "text", "content": <str>, ...} for a
                       natural language response
                     - {"type": "tool_call", "tool_calls": [...], ...} for a
                       tool call
                   A "raw" key carrying the provider's full response is
                   present on some implementations' envelopes and absent on
                   others, so callers must not require it. Neither list is
                   exhaustive, and an implementation listed above as
                   returning a bare string for ordinary replies can still
                   return a tool-call envelope -- Gemini does exactly that.
                   Callers that must accept more than one implementation need
                   to branch on the shape rather than assume a bare string.

        Raises:
            RuntimeError if the model doesn't support vision or the call fails.
        """
        if not self.has_ability("vision"):
            raise RuntimeError(
                f"Model {self.__class__.__name__} does not support vision capabilities"
            )

        # Default implementation delegates to chat method
        # Override in vision-capable implementations
        return await self.chat(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            thinking=thinking,
            output_config=output_config,
            **kwargs,
        )

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        thinking: dict[str, Any] | None = None,
        output_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream LLM calls (optional implementation)

        Default implementation: uses chat() to return a single chunk
        Subclasses can override this method to provide true streaming response, supporting:
        - Real-time token output
        - More flexible timeout control (first token timeout, token interval timeout)
        - Precise token statistics

        Args:
            messages: Chat message list
            temperature: Sampling temperature
            max_tokens: Maximum number of tokens to generate
            tools: Tool list
            tool_choice: Tool selection strategy
            response_format: Response format
            thinking: Thinking mode configuration
            output_config: Output configuration for structured outputs
            **kwargs: Other parameters

        Yields:
            StreamChunk: Streaming response chunk

        Raises:
            RuntimeError: If call fails
        """
        # Default implementation: uses non-streaming chat and returns single chunk
        # Subclasses can override this method to provide true streaming response
        result = await self.chat(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            thinking=thinking,
            output_config=output_config,
            **kwargs,
        )

        if result is None:
            # None response - treat as error
            yield StreamChunk(
                type=ChunkType.ERROR,
                content="LLM returned None response",
            )
        elif isinstance(result, str):
            yield StreamChunk(
                type=ChunkType.TOKEN,
                content=result,
                delta=result,
            )
        else:
            # tool_call format
            yield StreamChunk(
                type=ChunkType.TOOL_CALL,
                tool_calls=result.get("tool_calls", []),
                raw=result,
            )
