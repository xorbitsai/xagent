"""Retry classification for Xinference/gateway SSE stream failures."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
from collections.abc import Callable
from typing import Any

import httpx
import openai
import pytest

from xagent.core.agent.interruption import InterruptionReason, classify_run_failure
from xagent.core.model import ChatModelConfig
from xagent.core.model.chat.basic.adapter import (
    attach_chat_retry_wrapper,
    create_base_llm,
)
from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.basic.call_boundary import (
    INVALID_REQUEST,
    PROVIDER_UNAVAILABLE,
    RATE_LIMITED,
    TIMEOUT,
    ProviderCallError,
    classify_provider_failure,
    guard_llm_calls,
)
from xagent.core.model.chat.basic.openai import OpenAILLM, _model_provider_error
from xagent.core.model.chat.error import (
    is_retryable_stream_error_frame,
    is_transient_stream_error_frame,
    mark_provider_retry_vetoed,
    retry_on,
    xinference_stream_frame_status,
)
from xagent.core.model.chat.exceptions import (
    LLMRetryableError,
    LLMTimeoutError,
    ModelProviderError,
    ModelProviderRetryableError,
)
from xagent.core.model.chat.timeout_config import TimeoutConfig
from xagent.core.retry import wrapper as retry_wrapper_module

_REQUEST = httpx.Request("POST", "https://gateway.example/v1/chat/completions")
MESSAGES = [{"role": "user", "content": "hi"}]


def _gateway_frame(code: str, **extra: Any) -> dict[str, Any]:
    return {
        "message": "The upstream model stream failed.",
        "type": "upstream_error",
        "code": code,
        "param": None,
        **extra,
    }


def _api_error_from_frame(
    frame: dict[str, Any], *, headers: dict[str, str] | None = None
) -> openai.APIError:
    body = _gateway_frame("upstream_error")
    body.update(frame)
    error = openai.APIError(body["message"], _REQUEST, body=body)
    if headers is not None:
        error.response = httpx.Response(200, request=_REQUEST, headers=headers)  # type: ignore[attr-defined]
    return error


@pytest.mark.parametrize(
    "frame",
    [
        {"code": "upstream_error", "financial_state": "not_charged"},
        {"code": "upstream_rate_limited", "financial_state": "released"},
    ],
)
def test_retry_on_accepts_affirmatively_safe_stream_frames(
    frame: dict[str, Any],
) -> None:
    error = _api_error_from_frame(frame)

    assert is_transient_stream_error_frame(error) is True
    assert is_retryable_stream_error_frame(error) is True
    assert retry_on(error) is True
    retryable = _model_provider_error("OpenAI API error", error, retryable=True)
    assert isinstance(retryable, ModelProviderRetryableError)
    assert retry_on(retryable) is True
    wrapped = _model_provider_error("OpenAI API error", error)
    wrapped.__cause__ = error
    assert retry_on(wrapped) is True


def test_retry_on_accepts_a_header_affirmed_stream_frame() -> None:
    error = _api_error_from_frame(
        {"code": "upstream_error"}, headers={"x-should-retry": "true"}
    )

    assert is_retryable_stream_error_frame(error) is True
    assert retry_on(error) is True


@pytest.mark.parametrize(
    "frame",
    [
        {"code": "upstream_error"},
        {"code": "upstream_rate_limited"},
        {"code": "upstream_error", "financial_state": "usage_unknown"},
    ],
)
def test_retry_on_requires_affirmative_replay_safety(
    frame: dict[str, Any],
) -> None:
    error = _api_error_from_frame(frame)

    assert is_transient_stream_error_frame(error) is True
    assert is_retryable_stream_error_frame(error) is False
    assert retry_on(error) is False
    assert retry_on(error, honor_stream_veto=False) is True


@pytest.mark.parametrize(
    "frame",
    [
        {"code": "upstream_rejected", "status": 400},
        {"code": "upstream_rejected", "status": 404},
        {"code": "upstream_rejected", "status": 409},
        {"code": "upstream_rejected", "status": 413},
        {"code": "upstream_rejected", "status": 415},
        {"code": "upstream_rejected", "status": 422},
        {"code": "upstream_rejected"},
        {"code": "upstream_error", "type": "api_error"},
    ],
)
def test_retry_on_rejects_permanent_or_non_gateway_frames(
    frame: dict[str, Any],
) -> None:
    error = _api_error_from_frame(frame)

    assert is_transient_stream_error_frame(error) is False
    assert retry_on(error) is False
    wrapped = _model_provider_error("OpenAI API error", error)
    wrapped.__cause__ = error
    assert retry_on(wrapped) is False


def test_retry_on_honours_the_provider_header_veto_on_a_statusless_frame() -> None:
    error = _api_error_from_frame(
        {"code": "upstream_error"}, headers={"x-should-retry": "false"}
    )

    assert is_transient_stream_error_frame(error) is True
    assert is_retryable_stream_error_frame(error) is False
    assert retry_on(error) is False
    assert retry_on(error, honor_stream_veto=False) is True


def test_a_marked_statusless_frame_stays_transient_for_checkpoint_recovery() -> None:
    error = _api_error_from_frame({"code": "upstream_error"})
    mark_provider_retry_vetoed(error)

    wrapped = _model_provider_error("OpenAI API error", error)
    wrapped.__cause__ = error
    assert retry_on(wrapped) is False
    assert retry_on(wrapped, honor_stream_veto=False) is True
    assert classify_run_failure(wrapped) == InterruptionReason.LLM_UNAVAILABLE


class _FrameRaisingLLM(BaseLLM):
    def __init__(self, error: BaseException) -> None:
        self._error = error

    @property
    def abilities(self) -> list[str]:
        return ["chat"]

    @property
    def model_name(self) -> str:
        return "frame-raising"

    @property
    def supports_thinking_mode(self) -> bool:
        return False

    async def chat(self, *args: Any, **kwargs: Any) -> str | dict[str, Any]:
        raise self._error


@pytest.mark.asyncio
async def test_a_vetoed_guarded_gateway_frame_still_pauses_the_run() -> None:
    error = _api_error_from_frame({"code": "upstream_error"})
    mark_provider_retry_vetoed(error)
    llm = guard_llm_calls(
        _FrameRaisingLLM(error), call_scope=lambda: contextlib.nullcontext()
    )

    with pytest.raises(ProviderCallError) as caught:
        await llm.chat(MESSAGES)

    assert caught.value.code == PROVIDER_UNAVAILABLE
    assert caught.value.transient is True
    assert classify_run_failure(caught.value) == InterruptionReason.LLM_UNAVAILABLE


def test_an_http_status_error_keeps_its_own_status_over_a_stream_frame_body() -> None:
    error = openai.BadRequestError(
        "rejected",
        response=httpx.Response(400, request=_REQUEST),
        body=_gateway_frame("upstream_error"),
    )

    assert is_transient_stream_error_frame(error) is False
    assert retry_on(error) is False


@pytest.mark.asyncio
async def test_an_ordinary_vetoed_http_409_stays_terminal() -> None:
    error = openai.ConflictError(
        "conflict",
        response=httpx.Response(
            409, request=_REQUEST, headers={"x-should-retry": "false"}
        ),
        body=None,
    )

    assert retry_on(error) is False
    assert retry_on(error, honor_stream_veto=False) is False
    assert classify_run_failure(error) is None

    llm = guard_llm_calls(
        _FrameRaisingLLM(error), call_scope=lambda: contextlib.nullcontext()
    )

    with pytest.raises(ProviderCallError) as caught:
        await llm.chat(MESSAGES)

    assert caught.value.code == INVALID_REQUEST
    assert caught.value.transient is False
    assert classify_run_failure(caught.value) is None


@pytest.mark.parametrize(
    ("frame", "status"),
    [
        ({"code": "upstream_error"}, 502),
        ({"code": "upstream_rate_limited"}, 429),
        ({"code": "upstream_rejected", "status": 409}, 409),
        ({"code": "upstream_rejected", "status": 400}, 400),
        ({"code": "upstream_rejected", "status": 503}, None),
        ({"code": "upstream_rejected", "status": True}, None),
        ({"code": "unknown"}, None),
        ({"code": "upstream_error", "type": "api_error"}, None),
    ],
)
def test_shared_stream_frame_status_contract(
    frame: dict[str, Any], status: int | None
) -> None:
    assert xinference_stream_frame_status(_api_error_from_frame(frame)) == status


def _sse_chunk(
    delta: dict[str, Any],
    *,
    finish_reason: str | None = None,
    top_level: dict[str, Any] | None = None,
    **choice_extra: Any,
) -> str:
    payload = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
                **choice_extra,
            }
        ],
    }
    payload.update(top_level or {})
    return f"data: {json.dumps(payload)}\n\n"


def _sse_error(frame: dict[str, Any]) -> str:
    return f"event: error\ndata: {json.dumps({'error': frame})}\n\n"


_SUCCESS_BODY = (
    _sse_chunk({"role": "assistant", "content": "recovered"})
    + _sse_chunk({}, finish_reason="stop")
    + "data: [DONE]\n\n"
)
_REASONING_THEN_FAILURE = _sse_chunk(
    {"role": "assistant", "reasoning_content": "thinking..."}
) + _sse_error(_gateway_frame("upstream_error"))
_TOKEN_IDS_THEN_FAILURE = _sse_chunk({}, token_ids=[101, 202]) + _sse_error(
    _gateway_frame("upstream_error")
)
_LOGPROBS_THEN_FAILURE = _sse_chunk(
    {},
    logprobs={"content": [{"token": "Rec", "logprob": -0.1, "top_logprobs": []}]},
) + _sse_error(_gateway_frame("upstream_error"))
_PROMPT_TOKEN_IDS_THEN_FAILURE = _sse_chunk(
    {"role": "assistant", "content": ""},
    top_level={"prompt_token_ids": [11, 22, 33]},
) + _sse_error(_gateway_frame("upstream_error"))
_ROLE_ONLY_ACK_THEN_FAILURE = _sse_chunk(
    {"role": "assistant", "content": ""}
) + _sse_error(_gateway_frame("upstream_error"))


def _install_transport(
    monkeypatch: pytest.MonkeyPatch,
    respond: Callable[[httpx.Request, int], httpx.Response],
) -> list[str]:
    requests: list[str] = []

    async def handle_async_request(
        _self: Any, request: httpx.Request
    ) -> httpx.Response:
        await request.aread()
        index = len(requests)
        requests.append(str(request.url))
        response = respond(request, index)
        response.request = request
        return response

    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", handle_async_request
    )
    monkeypatch.setattr(
        "xagent.core.model.network_policy.socket.getaddrinfo",
        lambda *args: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("XAGENT_LLM_RETRY_DEADLINE_SECONDS", raising=False)
    return requests


def _install_sse_transport(
    monkeypatch: pytest.MonkeyPatch,
    bodies: list[str],
    *,
    headers: dict[str, str] | None = None,
) -> list[str]:
    def respond(_request: httpx.Request, index: int) -> httpx.Response:
        body = bodies[min(index, len(bodies) - 1)]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", **(headers or {})},
            content=body.encode(),
        )

    return _install_transport(monkeypatch, respond)


class _FakeClock:
    """The retry wrapper's clock, advanced only by its own sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class _FakeAsyncio:
    """Stands in for the wrapper's ``asyncio`` so its retry sleep is simulated."""

    def __init__(self, clock: _FakeClock) -> None:
        self.clock = clock

    async def sleep(self, seconds: float) -> None:
        self.clock.sleep(seconds)


@pytest.fixture
def retry_clock(monkeypatch: pytest.MonkeyPatch) -> _FakeClock:
    clock = _FakeClock()
    monkeypatch.setattr(retry_wrapper_module, "time", clock)
    monkeypatch.setattr(retry_wrapper_module, "asyncio", _FakeAsyncio(clock))
    return clock


def _install_timed_sse_transport(
    monkeypatch: pytest.MonkeyPatch,
    clock: _FakeClock,
    bodies: list[str],
    *,
    headers: dict[str, str] | None = None,
) -> tuple[list[str], list[float]]:
    """Like ``_install_sse_transport``, recording each POST's clock time."""
    posted_at: list[float] = []

    def respond(_request: httpx.Request, index: int) -> httpx.Response:
        posted_at.append(clock.now)
        body = bodies[min(index, len(bodies) - 1)]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", **(headers or {})},
            content=body.encode(),
        )

    return _install_transport(monkeypatch, respond), posted_at


def _model(max_retries: int = 2) -> BaseLLM:
    return create_base_llm(
        ChatModelConfig(
            id="gpt-4o-mini",
            model_provider="openai",
            model_name="gpt-4o-mini",
            api_key="test-key",
            max_retries=max_retries,
        )
    )


async def _assert_one_post_and_recovery_signal(
    monkeypatch: pytest.MonkeyPatch,
    failure_body: str,
    *,
    headers: dict[str, str] | None,
    max_retries: int,
    expected_code: str,
) -> None:
    """Pin one POST, a vetoed replay, and the guarded recovery classification."""
    requests = _install_sse_transport(
        monkeypatch, [failure_body, _SUCCESS_BODY], headers=headers
    )

    with pytest.raises(ModelProviderError) as caught:
        async for _ in _model(max_retries=max_retries).stream_chat(messages=MESSAGES):
            pass

    assert len(requests) == 1
    assert retry_on(caught.value) is False
    assert retry_on(caught.value, honor_stream_veto=False) is True
    assert classify_run_failure(caught.value) == InterruptionReason.LLM_UNAVAILABLE

    guarded = guard_llm_calls(
        _FrameRaisingLLM(caught.value), call_scope=lambda: contextlib.nullcontext()
    )

    with pytest.raises(ProviderCallError) as service:
        await guarded.chat(MESSAGES)

    assert service.value.code == expected_code
    assert service.value.transient is True


@pytest.mark.asyncio
async def test_gateway_stream_failure_before_any_delta_retries_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure_body = _sse_error(_gateway_frame("upstream_rate_limited", status=429))
    requests = _install_sse_transport(
        monkeypatch,
        [failure_body, _SUCCESS_BODY],
        headers={"x-should-retry": "true"},
    )

    chunks = [chunk async for chunk in _model().stream_chat(messages=MESSAGES)]

    assert len(requests) == 2
    assert "".join(chunk.content for chunk in chunks if chunk.is_token()) == (
        "recovered"
    )


@pytest.mark.parametrize(
    ("frame", "headers"),
    [
        (
            _gateway_frame("upstream_error", financial_state="not_charged"),
            None,
        ),
        (
            _gateway_frame("upstream_rate_limited", financial_state="released"),
            None,
        ),
        (
            _gateway_frame("upstream_error", financial_state="not_charged"),
            {"x-should-retry": "true"},
        ),
    ],
)
@pytest.mark.asyncio
async def test_affirmatively_safe_gateway_frame_before_any_delta_retries(
    monkeypatch: pytest.MonkeyPatch,
    frame: dict[str, Any],
    headers: dict[str, str] | None,
) -> None:
    requests = _install_sse_transport(
        monkeypatch, [_sse_error(frame), _SUCCESS_BODY], headers=headers
    )

    chunks = [
        chunk async for chunk in _model(max_retries=3).stream_chat(messages=MESSAGES)
    ]

    assert len(requests) == 2
    assert "".join(chunk.content for chunk in chunks if chunk.is_token()) == (
        "recovered"
    )


@pytest.mark.asyncio
async def test_a_live_retry_after_hint_paces_the_sse_replay(
    monkeypatch: pytest.MonkeyPatch, retry_clock: _FakeClock
) -> None:
    failure_body = _sse_error(_gateway_frame("upstream_rate_limited", status=429))
    requests, posted_at = _install_timed_sse_transport(
        monkeypatch,
        retry_clock,
        [failure_body, _SUCCESS_BODY],
        headers={"x-should-retry": "true", "Retry-After": "7"},
    )

    chunks = [
        chunk async for chunk in _model(max_retries=3).stream_chat(messages=MESSAGES)
    ]

    assert len(requests) == 2
    assert posted_at[1] - posted_at[0] >= 7
    assert "".join(chunk.content for chunk in chunks if chunk.is_token()) == (
        "recovered"
    )


@pytest.mark.asyncio
async def test_a_retry_after_hint_past_the_deadline_is_not_replayed(
    monkeypatch: pytest.MonkeyPatch, retry_clock: _FakeClock
) -> None:
    failure_body = _sse_error(_gateway_frame("upstream_rate_limited", status=429))
    requests, posted_at = _install_timed_sse_transport(
        monkeypatch,
        retry_clock,
        [failure_body, _SUCCESS_BODY],
        headers={"x-should-retry": "true", "Retry-After": "7"},
    )
    monkeypatch.setenv("XAGENT_LLM_RETRY_DEADLINE_SECONDS", "3")

    with pytest.raises(ModelProviderError):
        async for _ in _model(max_retries=3).stream_chat(messages=MESSAGES):
            pass

    assert len(requests) == 1
    assert posted_at == [0.0]


@pytest.mark.parametrize(
    ("frame", "expected_code"),
    [
        (_gateway_frame("upstream_error"), PROVIDER_UNAVAILABLE),
        (_gateway_frame("upstream_rate_limited"), RATE_LIMITED),
    ],
)
@pytest.mark.asyncio
async def test_an_unmarked_gateway_frame_is_not_replayed(
    monkeypatch: pytest.MonkeyPatch,
    frame: dict[str, Any],
    expected_code: str,
) -> None:
    await _assert_one_post_and_recovery_signal(
        monkeypatch,
        _sse_error(frame),
        headers=None,
        max_retries=3,
        expected_code=expected_code,
    )


@pytest.mark.asyncio
async def test_an_affirmed_header_does_not_override_observed_upstream_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _install_sse_transport(
        monkeypatch,
        [_REASONING_THEN_FAILURE, _SUCCESS_BODY],
        headers={"x-should-retry": "true"},
    )

    with pytest.raises(ModelProviderError) as caught:
        async for _ in _model(max_retries=3).stream_chat(messages=MESSAGES):
            pass

    assert len(requests) == 1
    assert retry_on(caught.value) is False
    assert retry_on(caught.value, honor_stream_veto=False) is True
    assert classify_run_failure(caught.value) == InterruptionReason.LLM_UNAVAILABLE


@pytest.mark.parametrize(
    "work_then_failure",
    [
        _TOKEN_IDS_THEN_FAILURE,
        _LOGPROBS_THEN_FAILURE,
        _PROMPT_TOKEN_IDS_THEN_FAILURE,
    ],
    ids=["token-ids", "logprobs", "prompt-token-ids"],
)
@pytest.mark.asyncio
async def test_an_affirmed_header_does_not_override_generated_output(
    monkeypatch: pytest.MonkeyPatch,
    work_then_failure: str,
) -> None:
    requests = _install_sse_transport(
        monkeypatch,
        [work_then_failure, _SUCCESS_BODY],
        headers={"x-should-retry": "true"},
    )

    with pytest.raises(ModelProviderError) as caught:
        async for _ in _model(max_retries=3).stream_chat(messages=MESSAGES):
            pass

    assert len(requests) == 1
    assert retry_on(caught.value) is False
    assert retry_on(caught.value, honor_stream_veto=False) is True
    assert classify_run_failure(caught.value) == InterruptionReason.LLM_UNAVAILABLE


@pytest.mark.asyncio
async def test_a_bare_role_ack_does_not_veto_an_affirmed_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _install_sse_transport(
        monkeypatch,
        [_ROLE_ONLY_ACK_THEN_FAILURE, _SUCCESS_BODY],
        headers={"x-should-retry": "true"},
    )

    chunks = [
        chunk async for chunk in _model(max_retries=3).stream_chat(messages=MESSAGES)
    ]

    assert len(requests) == 2
    assert "".join(chunk.content for chunk in chunks if chunk.is_token()) == (
        "recovered"
    )


@pytest.mark.asyncio
async def test_gateway_frame_after_hidden_upstream_work_is_not_replayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _install_sse_transport(
        monkeypatch, [_REASONING_THEN_FAILURE, _SUCCESS_BODY]
    )

    with pytest.raises(ModelProviderError) as caught:
        async for _ in _model().stream_chat(messages=MESSAGES):
            pass

    assert len(requests) == 1
    assert retry_on(caught.value) is False
    assert retry_on(caught.value, honor_stream_veto=False) is True
    assert classify_run_failure(caught.value) == InterruptionReason.LLM_UNAVAILABLE


@pytest.mark.parametrize(
    ("frame", "expected_code"),
    [
        (
            _gateway_frame("upstream_error", financial_state="usage_unknown"),
            PROVIDER_UNAVAILABLE,
        ),
        (
            _gateway_frame("upstream_rate_limited", financial_state="usage_unknown"),
            RATE_LIMITED,
        ),
        (_gateway_frame("upstream_error", usage_unknown=True), PROVIDER_UNAVAILABLE),
    ],
)
@pytest.mark.asyncio
async def test_gateway_frame_reporting_unknown_usage_is_not_replayed(
    monkeypatch: pytest.MonkeyPatch,
    frame: dict[str, Any],
    expected_code: str,
) -> None:
    await _assert_one_post_and_recovery_signal(
        monkeypatch,
        _sse_error(frame),
        headers={"x-should-retry": "true"},
        max_retries=2,
        expected_code=expected_code,
    )


@pytest.mark.asyncio
async def test_live_stream_retry_veto_prevents_replay_without_masking_the_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure_body = _sse_error(
        _gateway_frame("upstream_error", financial_state="released")
    )
    requests = _install_sse_transport(
        monkeypatch,
        [failure_body, _SUCCESS_BODY],
        headers={"x-should-retry": "false"},
    )
    model = _model(max_retries=3)

    with pytest.raises(ModelProviderError) as caught:
        async for _ in model.stream_chat(messages=MESSAGES):
            pass

    assert len(requests) == 1
    assert retry_on(caught.value) is False
    assert retry_on(caught.value, honor_stream_veto=False) is True
    assert classify_provider_failure(caught.value) == PROVIDER_UNAVAILABLE
    assert classify_run_failure(caught.value) == InterruptionReason.LLM_UNAVAILABLE


@pytest.mark.parametrize(
    "error",
    [
        openai.APIConnectionError(request=_REQUEST),
        openai.APITimeoutError(request=_REQUEST),
        openai.RateLimitError(
            "rate limited",
            response=httpx.Response(429, request=_REQUEST),
            body=None,
        ),
        LLMRetryableError("retryable"),
    ],
    ids=["connection", "timeout", "rate-limit", "llm-retryable"],
)
def test_retry_on_rejects_a_marked_live_stream_veto_for_every_error_type(
    error: Exception,
) -> None:
    mark_provider_retry_vetoed(error)

    assert retry_on(error) is False
    wrapped = RuntimeError("wrapped")
    wrapped.__cause__ = error
    assert retry_on(wrapped) is False
    assert retry_on(wrapped, honor_stream_veto=False) is True


def test_a_stream_veto_blocks_replay_but_keeps_checkpoint_recovery() -> None:
    error = LLMTimeoutError("first token timeout")
    mark_provider_retry_vetoed(error)

    assert retry_on(error) is False
    assert classify_run_failure(error) == InterruptionReason.LLM_UNAVAILABLE


class _BodyReadTimeoutSSEStream(httpx.AsyncByteStream):
    """Sends part of an SSE frame, then times out reading the body."""

    async def __aiter__(self):
        yield (
            b'data: {"id":"c1","object":"chat.completion.chunk",'
            b'"choices":[{"index":0,"delta":{"content":"Rec'
        )
        raise httpx.ReadTimeout("timed out reading the SSE body")

    async def aclose(self) -> None:
        return None


class _DisconnectingSSEStream(httpx.AsyncByteStream):
    """Sends part of an SSE frame, then drops the connection."""

    async def __aiter__(self):
        yield (
            b'data: {"id":"c1","object":"chat.completion.chunk",'
            b'"choices":[{"index":0,"delta":{"content":"Rec'
        )
        raise httpx.RemoteProtocolError(
            "peer closed connection without sending complete message body "
            "(incomplete chunked read)"
        )

    async def aclose(self) -> None:
        return None


def _install_broken_stream(
    monkeypatch: pytest.MonkeyPatch,
    stream: httpx.AsyncByteStream,
    *,
    veto_header: bool = True,
) -> list[str]:
    headers = {"content-type": "text/event-stream"}
    if veto_header:
        headers["x-should-retry"] = "false"

    def respond(_request: httpx.Request, _index: int) -> httpx.Response:
        return httpx.Response(200, headers=headers, stream=stream)

    return _install_transport(monkeypatch, respond)


@pytest.mark.asyncio
async def test_vetoed_midstream_body_read_timeout_still_pauses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _install_broken_stream(monkeypatch, _BodyReadTimeoutSSEStream())
    model = _model(max_retries=3)

    with pytest.raises(Exception) as caught:
        async for _ in model.stream_chat(messages=MESSAGES):
            pass

    assert len(requests) == 1
    assert retry_on(caught.value) is False
    assert retry_on(caught.value, honor_stream_veto=False) is True
    assert classify_provider_failure(caught.value) == TIMEOUT
    assert classify_run_failure(caught.value) == InterruptionReason.LLM_UNAVAILABLE


@pytest.mark.asyncio
async def test_vetoed_midstream_disconnect_keeps_retryable_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _install_broken_stream(monkeypatch, _DisconnectingSSEStream())
    model = _model(max_retries=3)

    with pytest.raises(LLMRetryableError) as caught:
        async for _ in model.stream_chat(messages=MESSAGES):
            pass

    assert len(requests) == 1
    assert isinstance(caught.value, LLMRetryableError)
    assert retry_on(caught.value) is False
    assert retry_on(caught.value, honor_stream_veto=False) is True
    assert classify_provider_failure(caught.value) == PROVIDER_UNAVAILABLE
    assert classify_run_failure(caught.value) == InterruptionReason.LLM_UNAVAILABLE


class _ReasoningThenDisconnectSSEStream(httpx.AsyncByteStream):
    """Emits a reasoning-only delta, then drops the connection."""

    async def __aiter__(self):
        yield _sse_chunk(
            {"role": "assistant", "reasoning_content": "thinking..."}
        ).encode()
        raise httpx.RemoteProtocolError(
            "peer closed connection without sending complete message body "
            "(incomplete chunked read)"
        )

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_a_midstream_disconnect_after_hidden_work_is_not_replayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _install_broken_stream(
        monkeypatch, _ReasoningThenDisconnectSSEStream(), veto_header=False
    )
    model = _model(max_retries=3)

    with pytest.raises(LLMRetryableError) as caught:
        async for _ in model.stream_chat(messages=MESSAGES):
            pass

    assert len(requests) == 1
    assert retry_on(caught.value) is False
    assert retry_on(caught.value, honor_stream_veto=False) is True
    assert classify_run_failure(caught.value) == InterruptionReason.LLM_UNAVAILABLE


class _KeepaliveOnlySSEStream(httpx.AsyncByteStream):
    """An SSE body that only sends comment keepalives, never an event."""

    async def __aiter__(self):
        while True:
            yield b": keepalive\n\n"
            await asyncio.sleep(0.02)

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_adapter_vetoes_a_silent_vetoed_stream_at_its_first_token_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(_request: httpx.Request, _index: int) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "x-should-retry": "false"},
            stream=_KeepaliveOnlySSEStream(),
        )

    requests = _install_transport(monkeypatch, respond)
    model = attach_chat_retry_wrapper(
        OpenAILLM(
            "gpt-4o-mini",
            base_url="https://api.example.test/v1",
            api_key="k",
            timeout_config=TimeoutConfig(
                first_token_timeout=0.2, token_interval_timeout=0.2
            ),
        ),
        max_retries=2,
    )

    with pytest.raises(LLMTimeoutError) as caught:
        async for _ in model.stream_chat(messages=MESSAGES):
            pass

    assert len(requests) == 1
    assert retry_on(caught.value) is False
    assert retry_on(caught.value, honor_stream_veto=False) is True
    assert classify_run_failure(caught.value) == InterruptionReason.LLM_UNAVAILABLE


@pytest.mark.asyncio
async def test_permanent_gateway_rejection_does_not_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _gateway_frame("upstream_rejected", status=400)
    requests = _install_sse_transport(monkeypatch, [_sse_error(frame)])

    with pytest.raises(ModelProviderError) as caught:
        async for _ in _model(max_retries=3).stream_chat(messages=MESSAGES):
            pass

    assert len(requests) == 1
    assert not isinstance(caught.value, ModelProviderRetryableError)
    assert caught.value.status_code is None
    assert caught.value.provider_code == "upstream_rejected"


@pytest.mark.asyncio
async def test_a_gateway_upstream_rejected_409_frame_is_never_replayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _gateway_frame("upstream_rejected", status=409)
    requests = _install_sse_transport(monkeypatch, [_sse_error(frame), _SUCCESS_BODY])

    with pytest.raises(ModelProviderError) as caught:
        async for _ in _model(max_retries=3).stream_chat(messages=MESSAGES):
            pass

    assert len(requests) == 1
    assert retry_on(caught.value) is False
    assert retry_on(caught.value, honor_stream_veto=False) is False
    assert classify_run_failure(caught.value) is None

    llm = guard_llm_calls(
        _FrameRaisingLLM(_api_error_from_frame(frame)),
        call_scope=lambda: contextlib.nullcontext(),
    )

    with pytest.raises(ProviderCallError) as guarded:
        await llm.chat(MESSAGES)

    assert guarded.value.code == INVALID_REQUEST
    assert guarded.value.transient is False
    assert classify_run_failure(guarded.value) is None
