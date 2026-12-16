"""Tests for the log line an Auto candidate's failed call leaves behind.

Each failed candidate call is logged once, with the task it was made for, the
candidate and the model behind it, the failure code and the error.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any, AsyncIterator

import httpx
import openai
import pytest

from xagent.core.model.chat.basic import router as router_module
from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.basic.call_boundary import ProviderCallError
from xagent.core.model.chat.basic.router import RouterLLM
from xagent.core.model.chat.task_context import model_call_task_id
from xagent.core.model.chat.types import ChunkType, StreamChunk

PRIMARY = "candidate:11"
FALLBACK = "candidate:12"
MESSAGES = [{"role": "user", "content": "summarize the report"}]

_REQUEST = httpx.Request("POST", "https://provider.example/v1/chat/completions")
_ROUTER_LOGGER = router_module.logger.name


class _FakeLLM(BaseLLM):
    def __init__(
        self,
        model_name: str,
        *,
        error: BaseException | None = None,
        error_after_chunks: bool = False,
        error_chunk: BaseException | None = None,
    ) -> None:
        self._model_id = model_name
        self._model_name = model_name
        self.error = error
        self.error_after_chunks = error_after_chunks
        self.error_chunk = error_chunk
        self.calls = 0

    @property
    def abilities(self) -> list[str]:
        return ["chat", "tool_calling"]

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def supports_thinking_mode(self) -> bool:
        return False

    async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        del messages, kwargs
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self._model_name

    async def vision_chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return await self.chat(messages, **kwargs)

    async def stream_chat(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AsyncIterator[StreamChunk]:
        del messages, kwargs
        self.calls += 1
        if self.error is not None and not self.error_after_chunks:
            raise self.error
        if self.error_chunk is not None:
            yield StreamChunk(type=ChunkType.ERROR, raw=self.error_chunk)
            return
        yield StreamChunk(
            type=ChunkType.TOKEN, content=self._model_name, delta=self._model_name
        )
        if self.error is not None:
            raise self.error


@pytest.fixture(autouse=True)
def _fresh_cooldowns() -> Iterator[None]:
    router_module._CANDIDATE_COOLDOWNS.clear()
    yield
    router_module._CANDIDATE_COOLDOWNS.clear()


@pytest.fixture
def task_42() -> Iterator[None]:
    token = model_call_task_id.set("42")
    yield
    model_call_task_id.reset(token)


def _sequential_router(models: dict[str, _FakeLLM]) -> RouterLLM:
    return RouterLLM(
        downstream_resolver=lambda candidate, **_kwargs: models[candidate],
        mode="sequential_failover",
        candidate_models=list(models),
        use_environment_fallback=False,
    )


def _router_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _ROUTER_LOGGER and record.levelno == logging.WARNING
    ]


def _failure_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [line for line in _router_lines(caplog) if " failed: task_id=" in line]


def _status_error(cls: type[openai.APIStatusError], status: int) -> Exception:
    return cls(
        "provider said no",
        response=httpx.Response(status, request=_REQUEST),
        body=None,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("task_42")
async def test_a_candidate_that_fails_over_is_logged_with_task_model_and_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    models = {
        PRIMARY: _FakeLLM(
            "deepseek-v4.1-flash", error=openai.APIConnectionError(request=_REQUEST)
        ),
        FALLBACK: _FakeLLM("claude-haiku-5-5"),
    }
    prepared = await _sequential_router(models).prepare_for_call(MESSAGES)

    with caplog.at_level(logging.WARNING, logger=_ROUTER_LOGGER):
        assert await prepared.chat(MESSAGES) == "claude-haiku-5-5"

    assert _failure_lines(caplog) == [
        f"Auto candidate {PRIMARY} failed: task_id=42 model=deepseek-v4.1-flash "
        "code=provider_unavailable error=Connection error."
    ]
    assert (
        f"Auto candidate {PRIMARY} failed (provider_unavailable); sending the "
        f"call to fallback {FALLBACK} (task_id=42)"
    ) in _router_lines(caplog)


@pytest.mark.asyncio
@pytest.mark.usefixtures("task_42")
async def test_a_failure_that_does_not_fail_over_is_still_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = _status_error(openai.BadRequestError, 400)
    models = {
        PRIMARY: _FakeLLM("deepseek-v4.1-flash", error=error),
        FALLBACK: _FakeLLM("claude-haiku-5-5"),
    }
    prepared = await _sequential_router(models).prepare_for_call(MESSAGES)

    with caplog.at_level(logging.WARNING, logger=_ROUTER_LOGGER):
        with pytest.raises(openai.BadRequestError):
            await prepared.chat(MESSAGES)

    assert models[FALLBACK].calls == 0
    assert _failure_lines(caplog) == [
        f"Auto candidate {PRIMARY} failed: task_id=42 model=deepseek-v4.1-flash "
        "code=invalid_request error=provider said no"
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("task_42")
async def test_the_last_candidate_is_logged_when_every_candidate_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    models = {
        PRIMARY: _FakeLLM(
            "deepseek-v4.1-flash", error=openai.APIConnectionError(request=_REQUEST)
        ),
        FALLBACK: _FakeLLM(
            "claude-haiku-5-5", error=openai.APIConnectionError(request=_REQUEST)
        ),
    }
    prepared = await _sequential_router(models).prepare_for_call(MESSAGES)

    with caplog.at_level(logging.WARNING, logger=_ROUTER_LOGGER):
        with pytest.raises(openai.APIConnectionError):
            await prepared.chat(MESSAGES)

    assert _failure_lines(caplog) == [
        f"Auto candidate {PRIMARY} failed: task_id=42 model=deepseek-v4.1-flash "
        "code=provider_unavailable error=Connection error.",
        f"Auto candidate {FALLBACK} failed: task_id=42 model=claude-haiku-5-5 "
        "code=provider_unavailable error=Connection error.",
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("task_42")
async def test_a_stream_that_fails_after_output_is_logged_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    models = {
        PRIMARY: _FakeLLM(
            "deepseek-v4.1-flash",
            error=openai.APIConnectionError(request=_REQUEST),
            error_after_chunks=True,
        ),
        FALLBACK: _FakeLLM("claude-haiku-5-5"),
    }
    prepared = await _sequential_router(models).prepare_for_call(MESSAGES)

    with caplog.at_level(logging.WARNING, logger=_ROUTER_LOGGER):
        with pytest.raises(openai.APIConnectionError):
            async for _chunk in prepared.stream_chat(MESSAGES):
                pass

    assert models[FALLBACK].calls == 0
    assert _failure_lines(caplog) == [
        f"Auto candidate {PRIMARY} failed: task_id=42 model=deepseek-v4.1-flash "
        "code=provider_unavailable error=Connection error."
    ]


@pytest.mark.asyncio
async def test_a_failure_outside_a_run_names_no_task(
    caplog: pytest.LogCaptureFixture,
) -> None:
    models = {
        PRIMARY: _FakeLLM(
            "deepseek-v4.1-flash", error=openai.APIConnectionError(request=_REQUEST)
        ),
        FALLBACK: _FakeLLM("claude-haiku-5-5"),
    }
    prepared = await _sequential_router(models).prepare_for_call(MESSAGES)

    with caplog.at_level(logging.WARNING, logger=_ROUTER_LOGGER):
        await prepared.chat(MESSAGES)

    assert _failure_lines(caplog) == [
        f"Auto candidate {PRIMARY} failed: task_id=- model=deepseek-v4.1-flash "
        "code=provider_unavailable error=Connection error."
    ]
    assert (
        f"Auto candidate {PRIMARY} failed (provider_unavailable); sending the "
        f"call to fallback {FALLBACK} (task_id=-)"
    ) in _router_lines(caplog)


@pytest.mark.asyncio
@pytest.mark.usefixtures("task_42")
async def test_a_classified_failure_logs_the_code_it_was_given(
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = ProviderCallError("rate_limited")
    models = {
        PRIMARY: _FakeLLM("deepseek-v4.1-flash", error=error),
        FALLBACK: _FakeLLM("claude-haiku-5-5"),
    }
    prepared = await _sequential_router(models).prepare_for_call(MESSAGES)

    with caplog.at_level(logging.WARNING, logger=_ROUTER_LOGGER):
        assert await prepared.chat(MESSAGES) == "claude-haiku-5-5"

    [line] = _failure_lines(caplog)
    assert " code=rate_limited " in line


@pytest.mark.asyncio
@pytest.mark.usefixtures("task_42")
async def test_the_logged_error_is_redacted_whole_and_capped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk-live-0123456789abcdef0123456789"
    error = RuntimeError(f"upstream refused api_key={secret} " + "x" * 2000)
    models = {
        PRIMARY: _FakeLLM("deepseek-v4.1-flash", error=error),
        FALLBACK: _FakeLLM("claude-haiku-5-5"),
    }
    prepared = await _sequential_router(models).prepare_for_call(MESSAGES)

    with caplog.at_level(logging.WARNING, logger=_ROUTER_LOGGER):
        with pytest.raises(RuntimeError):
            await prepared.chat(MESSAGES)

    [line] = _failure_lines(caplog)
    logged_error = line.split(" error=", 1)[1]
    # Not even the short suffix a masked value keeps elsewhere.
    assert secret[-4:] not in line
    assert logged_error.startswith("upstream refused api_key=[REDACTED] x")
    assert len(logged_error) == router_module._LOGGED_ERROR_LIMIT


@pytest.mark.asyncio
@pytest.mark.usefixtures("task_42")
async def test_the_error_is_redacted_before_it_is_capped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Cut first, the token would end mid-value and the tail would be lost;
    # redacted first, the token shrinks and the tail fits under the cap.
    token = "sk-" + "a" * 600
    error = RuntimeError(f"api_key={token} tail-marker")
    models = {
        PRIMARY: _FakeLLM("deepseek-v4.1-flash", error=error),
        FALLBACK: _FakeLLM("claude-haiku-5-5"),
    }
    prepared = await _sequential_router(models).prepare_for_call(MESSAGES)

    with caplog.at_level(logging.WARNING, logger=_ROUTER_LOGGER):
        with pytest.raises(RuntimeError):
            await prepared.chat(MESSAGES)

    [line] = _failure_lines(caplog)
    assert line.endswith(" error=api_key=[REDACTED] tail-marker")


@pytest.mark.asyncio
@pytest.mark.usefixtures("task_42")
async def test_a_classifier_failure_neither_masks_the_error_nor_drops_the_line(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_classifier(_error: BaseException) -> str:
        raise ValueError("classifier bug")

    monkeypatch.setattr(router_module, "classify_provider_failure", broken_classifier)
    models = {
        PRIMARY: _FakeLLM(
            "deepseek-v4.1-flash", error=openai.APIConnectionError(request=_REQUEST)
        ),
        FALLBACK: _FakeLLM("claude-haiku-5-5"),
    }
    prepared = await _sequential_router(models).prepare_for_call(MESSAGES)

    with caplog.at_level(logging.WARNING, logger=_ROUTER_LOGGER):
        with pytest.raises(openai.APIConnectionError):
            await prepared.chat(MESSAGES)

    assert _failure_lines(caplog) == [
        f"Auto candidate {PRIMARY} failed: task_id=42 model=deepseek-v4.1-flash "
        "code=unclassified error=Connection error."
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("task_42")
async def test_a_failure_to_log_neither_masks_the_error_nor_stops_the_move(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_redactor(_text: str) -> str:
        raise ValueError("redactor bug")

    monkeypatch.setattr(router_module, "redact_log_text", broken_redactor)
    models = {
        PRIMARY: _FakeLLM(
            "deepseek-v4.1-flash", error=openai.APIConnectionError(request=_REQUEST)
        ),
        FALLBACK: _FakeLLM("claude-haiku-5-5"),
    }
    prepared = await _sequential_router(models).prepare_for_call(MESSAGES)

    with caplog.at_level(logging.WARNING, logger=_ROUTER_LOGGER):
        assert await prepared.chat(MESSAGES) == "claude-haiku-5-5"

    assert _failure_lines(caplog) == []
    assert (
        f"Auto candidate {PRIMARY} failed (provider_unavailable); sending the "
        f"call to fallback {FALLBACK} (task_id=42)"
    ) in _router_lines(caplog)


@pytest.mark.asyncio
async def test_a_log_filter_that_raises_neither_stops_the_move_nor_the_cooldown() -> (
    None
):
    """A filter runs in the caller, outside logging's own error handling."""

    def broken_filter(record: logging.LogRecord) -> bool:
        if "failed: task_id=" in record.getMessage():
            raise ValueError("filter bug")
        return True

    primary = _FakeLLM(
        "deepseek-v4.1-flash", error=openai.APIConnectionError(request=_REQUEST)
    )
    router = _sequential_router(
        {PRIMARY: primary, FALLBACK: _FakeLLM("claude-haiku-5-5")}
    )
    prepared = await router.prepare_for_call(MESSAGES)
    router_logger = logging.getLogger(_ROUTER_LOGGER)
    router_logger.addFilter(broken_filter)
    try:
        assert await prepared.chat(MESSAGES) == "claude-haiku-5-5"
    finally:
        router_logger.removeFilter(broken_filter)

    assert router._cooling_down(primary)


@pytest.mark.asyncio
@pytest.mark.usefixtures("task_42")
@pytest.mark.parametrize("as_error_chunk", [False, True])
async def test_a_stream_that_fails_before_output_is_logged_once(
    caplog: pytest.LogCaptureFixture,
    as_error_chunk: bool,
) -> None:
    error = openai.APIConnectionError(request=_REQUEST)
    primary = (
        _FakeLLM("deepseek-v4.1-flash", error_chunk=error)
        if as_error_chunk
        else _FakeLLM("deepseek-v4.1-flash", error=error)
    )
    models = {PRIMARY: primary, FALLBACK: _FakeLLM("claude-haiku-5-5")}
    prepared = await _sequential_router(models).prepare_for_call(MESSAGES)

    with caplog.at_level(logging.WARNING, logger=_ROUTER_LOGGER):
        chunks = [chunk async for chunk in prepared.stream_chat(MESSAGES)]

    assert [chunk.content for chunk in chunks] == ["claude-haiku-5-5"]
    assert _failure_lines(caplog) == [
        f"Auto candidate {PRIMARY} failed: task_id=42 model=deepseek-v4.1-flash "
        "code=provider_unavailable error=Connection error."
    ]
