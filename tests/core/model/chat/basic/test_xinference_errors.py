"""Server failures keep their meaning through the real Xinference SDK.

A local HTTP server answers the SDK, so these tests also fail if an SDK release
changes how it reports an error.
"""

import contextlib
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

from xagent.core.agent.interruption import InterruptionReason, classify_run_failure
from xagent.core.model.chat.basic import router as router_module
from xagent.core.model.chat.basic.adapter import attach_chat_retry_wrapper
from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.basic.call_boundary import (
    CONTEXT_LENGTH,
    CREDENTIAL_REJECTED,
    INVALID_REQUEST,
    MODEL_NOT_AVAILABLE,
    PROVIDER_ERROR,
    PROVIDER_QUOTA,
    PROVIDER_UNAVAILABLE,
    RATE_LIMITED,
    classify_provider_failure,
    guard_llm_calls,
)
from xagent.core.model.chat.basic.router import RouterLLM
from xagent.core.model.chat.basic.xinference import XinferenceLLM
from xagent.core.model.chat.error import retry_on
from xagent.core.model.chat.types import ChunkType
from xagent.core.model.public_xinference import PublicAsyncXinferenceClient
from xagent.core.retry import strategy
from xagent.core.retry.policy import retry_after_seconds
from xagent.core.tools.core import media_errors
from xagent.web.services.task_auto_recovery import settlement_interruption_for_failure

MESSAGES = [{"role": "user", "content": "hi"}]
DESCRIBE = "/v1/models/{uid}"
CHAT = "/v1/chat/completions"
ANSWER = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
TOKEN = {"choices": [{"delta": {"content": "ok"}}]}
END = {"choices": [{"delta": {}, "finish_reason": "stop"}]}

Reply = Callable[[], web.Response]


def _refusal(
    status: int,
    code: str | None = None,
    error_type: str = "api_error",
    headers: dict[str, str] | None = None,
    message: str = "refused",
) -> Reply:
    error = {"message": message, "type": error_type, "param": None, "code": code}
    return lambda: web.json_response(
        {"error": error, "detail": message}, status=status, headers=headers
    )


def _events(*events: dict[str, Any]) -> Reply:
    text = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return lambda: web.Response(text=text, content_type="text/event-stream")


RATE_LIMIT = _refusal(429, "API_KEY_RATE_LIMIT_EXCEEDED", "rate_limit_error")


class _Server:
    def __init__(self) -> None:
        self.url = ""
        self.calls: list[str] = []
        # Replies served before the healthy one, per route.
        self.describe: list[Reply] = []
        self.chat: list[Reply] = []

    async def _describe(self, _request: web.Request) -> web.Response:
        self.calls.append("describe")
        if self.describe:
            return self.describe.pop(0)()
        return web.json_response({"model_type": "LLM", "model_ability": ["chat"]})

    async def _chat(self, request: web.Request) -> web.Response:
        self.calls.append("chat")
        stream = (await request.json()).get("stream")
        if self.chat:
            return self.chat.pop(0)()
        return _events(TOKEN, END)() if stream else web.json_response(ANSWER)


@pytest_asyncio.fixture
async def server(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Server]:
    state = _Server()
    app = web.Application()
    app.router.add_get(DESCRIBE, state._describe)
    app.router.add_post(CHAT, state._chat)
    async with TestServer(app) as running:
        state.url = str(running.make_url("")).rstrip("/")
        monkeypatch.setenv("XAGENT_MODEL_PRIVATE_ENDPOINTS", state.url)
        monkeypatch.setenv("XAGENT_MODEL_PRIVATE_CIDRS", "127.0.0.0/8")
        yield state


@pytest_asyncio.fixture
async def llm(server: _Server) -> AsyncIterator[XinferenceLLM]:
    async with XinferenceLLM(
        model_name="deepseek", base_url=server.url, api_key="test-key"
    ) as model:
        yield model


async def _run(llm: BaseLLM, stream: bool) -> str:
    if not stream:
        return (await llm.chat(MESSAGES))["content"]
    chunks = [chunk async for chunk in llm.stream_chat(MESSAGES)]
    return "".join(c.content for c in chunks if c.type == ChunkType.TOKEN)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("route", ["describe", "chat"])
@pytest.mark.parametrize(
    ("reply", "code", "retryable", "interruption"),
    [
        (RATE_LIMIT, RATE_LIMITED, True, InterruptionReason.LLM_UNAVAILABLE),
        (
            _refusal(500),
            PROVIDER_UNAVAILABLE,
            True,
            InterruptionReason.LLM_UNAVAILABLE,
        ),
        (
            _refusal(502, "upstream_error"),
            PROVIDER_UNAVAILABLE,
            True,
            InterruptionReason.LLM_UNAVAILABLE,
        ),
        (
            _refusal(503, "service_unavailable"),
            PROVIDER_UNAVAILABLE,
            True,
            InterruptionReason.LLM_UNAVAILABLE,
        ),
        (
            _refusal(
                503,
                "model_unavailable",
                "invalid_request_error",
                {"x-should-retry": "false"},
            ),
            PROVIDER_UNAVAILABLE,
            False,
            None,
        ),
        (
            _refusal(
                429,
                "API_KEY_TOKEN_BUDGET_EXCEEDED",
                "insufficient_quota",
                {"x-should-retry": "false"},
            ),
            PROVIDER_QUOTA,
            False,
            None,
        ),
        (
            _refusal(402, "credit_insufficient_balance", "insufficient_quota"),
            PROVIDER_QUOTA,
            False,
            None,
        ),
        (
            _refusal(401, "AUTH_INVALID_API_KEY", "authentication_error"),
            CREDENTIAL_REJECTED,
            False,
            None,
        ),
        (
            _refusal(404, "model_unavailable", "invalid_request_error"),
            MODEL_NOT_AVAILABLE,
            False,
            None,
        ),
        (
            _refusal(400, "invalid_request", "invalid_request_error"),
            INVALID_REQUEST,
            False,
            None,
        ),
        (
            _refusal(400, message="This model's maximum context length is 8192"),
            CONTEXT_LENGTH,
            False,
            None,
        ),
        # A self-hosted server sends only ``detail``.
        (
            lambda: web.json_response({"detail": "input is too long"}, status=400),
            CONTEXT_LENGTH,
            False,
            None,
        ),
        # A proxy in between answers with no JSON at all.
        (
            lambda: web.Response(status=504, text="<html>Gateway Timeout</html>"),
            PROVIDER_UNAVAILABLE,
            True,
            InterruptionReason.LLM_UNAVAILABLE,
        ),
        # Nested too deeply for the JSON parser.
        (
            lambda: web.Response(status=429, text="[" * 200_000),
            RATE_LIMITED,
            True,
            InterruptionReason.LLM_UNAVAILABLE,
        ),
    ],
    ids=[
        "rate_limited",
        "500",
        "502",
        "503",
        "503_do_not_retry",
        "token_budget_spent",
        "no_credit",
        "bad_key",
        "no_model",
        "bad_request",
        "context_length",
        "context_length_detail_only",
        "not_json",
        "unparsable_json",
    ],
)
async def test_http_failure_keeps_its_meaning(
    server, llm, stream, route, reply, code, retryable, interruption
) -> None:
    getattr(server, route).append(reply)

    with pytest.raises(RuntimeError) as raised:
        await _run(llm, stream)

    assert classify_provider_failure(raised.value) == code
    assert retry_on(raised.value) is retryable
    assert classify_run_failure(raised.value) is interruption
    # The model is usable again as soon as the server is.
    assert await _run(llm, stream) == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frame", "code", "retryable"),
    [
        ({"code": "upstream_error"}, PROVIDER_UNAVAILABLE, True),
        ({"code": "upstream_rate_limited", "status": 429}, RATE_LIMITED, True),
        ({"code": "upstream_rejected", "status": 400}, INVALID_REQUEST, False),
        ({"code": "something_new"}, PROVIDER_ERROR, False),
    ],
)
async def test_stream_error_event_keeps_its_meaning(
    server, llm, frame, code, retryable
) -> None:
    error = {"message": "The model's stream failed.", "type": "upstream_error", **frame}
    server.chat.append(_events({"error": error}))

    with pytest.raises(RuntimeError, match="The model's stream failed") as raised:
        await _run(llm, True)

    assert classify_provider_failure(raised.value) == code
    assert retry_on(raised.value) is retryable


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoned", [False, True])
async def test_stream_error_is_retried_then_interrupts_the_run(
    server, llm, reasoned, monkeypatch
) -> None:
    monkeypatch.setattr(strategy.ExponentialBackoff, "get_delay", lambda *_: 0)
    error = {"message": "failed", "type": "upstream_error", "code": "upstream_error"}
    reasoning = {"choices": [{"delta": {"reasoning_content": "let me think"}}]}
    events = [reasoning, {"error": error}] if reasoned else [{"error": error}]
    server.chat.extend([_events(*events)] * 3)

    with pytest.raises(RuntimeError) as raised:
        await _run(attach_chat_retry_wrapper(llm, 3), True)

    assert server.calls.count("chat") == 3
    assert classify_provider_failure(raised.value) == PROVIDER_UNAVAILABLE
    assert classify_run_failure(raised.value) is InterruptionReason.LLM_UNAVAILABLE


@pytest.mark.asyncio
async def test_validation_error_does_not_repeat_the_request(server, llm) -> None:
    problem = {
        "type": "missing",
        "loc": ["body", "messages", 0, "role"],
        "msg": "Field required",
        "input": {"content": "private words"},
    }
    server.chat.append(lambda: web.json_response({"detail": [problem]}, status=422))

    with pytest.raises(RuntimeError) as raised:
        await _run(llm, False)

    assert "body.messages.0.role: Field required" in str(raised.value)
    assert "private words" not in str(raised.value)


@pytest.mark.asyncio
async def test_unusual_error_detail_keeps_the_status(server, llm) -> None:
    server.chat.append(
        lambda: web.json_response({"detail": [{"loc": 5, "msg": "busy"}]}, status=503)
    )

    with pytest.raises(RuntimeError, match=r"\(503\): busy") as raised:
        await _run(llm, False)

    assert classify_provider_failure(raised.value) == PROVIDER_UNAVAILABLE


@pytest.mark.asyncio
async def test_model_that_is_not_running_is_a_media_outage(server) -> None:
    server.describe.append(_refusal(503, "model_unavailable", "invalid_request_error"))
    client = PublicAsyncXinferenceClient(server.url)
    try:
        with pytest.raises(RuntimeError) as raised:
            await client.get_model("speech")
    finally:
        await client.close()

    assert (
        media_errors.classify_media_failure(raised.value)
        == media_errors.PROVIDER_UNAVAILABLE
    )


@pytest.mark.asyncio
async def test_plain_text_stream_error_is_still_reported(server, llm) -> None:
    server.chat.append(_events({"error": "out of memory"}))

    with pytest.raises(RuntimeError, match="out of memory") as raised:
        await _run(llm, True)

    assert classify_provider_failure(raised.value) == PROVIDER_ERROR
    assert retry_on(raised.value) is False


@pytest.mark.asyncio
async def test_retry_after_is_readable_and_secrets_are_not(server, llm) -> None:
    server.chat.append(
        _refusal(
            429,
            "API_KEY_RATE_LIMIT_EXCEEDED",
            headers={"Retry-After": "7"},
            message="slow down, api_key=sk-abcdefghijklmnopqrstuvwxyz123456",
        )
    )

    with pytest.raises(RuntimeError) as raised:
        await _run(llm, False)

    assert retry_after_seconds(raised.value) == 7
    assert "slow down" in str(raised.value)
    assert "abcdefghijklmnopqrstuvwxyz" not in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("route", ["describe", "chat"])
async def test_rate_limited_call_is_retried(
    server, llm, stream, route, monkeypatch
) -> None:
    monkeypatch.setattr(strategy.ExponentialBackoff, "get_delay", lambda *_: 0)
    getattr(server, route).extend([RATE_LIMIT, RATE_LIMIT])

    assert await _run(attach_chat_retry_wrapper(llm, 10), stream) == "ok"

    assert server.calls.count(route) == 3


def _auto(monkeypatch: pytest.MonkeyPatch, *models: BaseLLM) -> RouterLLM:
    """Auto trying ``models`` in order, each with its production retry layer."""
    monkeypatch.setattr(strategy.ExponentialBackoff, "get_delay", lambda *_: 0)
    monkeypatch.setattr(
        router_module, "_CANDIDATE_COOLDOWNS", router_module._CandidateCooldowns()
    )
    candidates = {
        f"candidate-{index}": attach_chat_retry_wrapper(
            model, 3, failover_max_attempts=2 if model is not models[-1] else None
        )
        for index, model in enumerate(models)
    }
    router = RouterLLM(
        downstream_resolver=lambda profile, **_: candidates[profile],
        mode="sequential_failover",
        candidate_models=list(candidates),
        fallback_model=None,
        use_environment_fallback=False,
    )
    monkeypatch.setattr(router, "_profile_context_window", lambda _model: None)
    return router


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_rate_limited_auto_candidate_moves_to_the_next_one(
    server, llm, stream, monkeypatch
) -> None:
    server.describe.extend([RATE_LIMIT, RATE_LIMIT])
    async with XinferenceLLM(model_name="other", base_url=server.url) as other:
        router = _auto(monkeypatch, llm, other)
        assert await _run(await router.prepare_for_call(MESSAGES), stream) == "ok"

    # Two refused attempts on the first model, then the second one answers.
    assert server.calls == ["describe", "describe", "describe", "chat"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_every_auto_candidate_rate_limited_interrupts_the_run(
    server, llm, stream, monkeypatch
) -> None:
    server.describe.extend([RATE_LIMIT] * 5)
    async with XinferenceLLM(model_name="other", base_url=server.url) as other:
        router = _auto(monkeypatch, llm, other)
        with pytest.raises(RuntimeError) as raised:
            await _run(await router.prepare_for_call(MESSAGES), stream)

    # Two attempts on the first model, all three on the last one.
    assert server.calls == ["describe"] * 5
    # This reason is what pauses the task for a later automatic resume.
    assert classify_run_failure(raised.value) is InterruptionReason.LLM_UNAVAILABLE


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("guards", [0, 1, 2])
@pytest.mark.parametrize("vetoed", [False, True])
@pytest.mark.parametrize(
    ("status", "message"),
    [(429, "refused"), (503, "refused"), (503, "Model is overloaded")],
)
async def test_retry_veto_decides_whether_the_task_resumes(
    server, llm, stream, guards, vetoed, status, message, monkeypatch
) -> None:
    monkeypatch.setattr(strategy.ExponentialBackoff, "get_delay", lambda *_: 0)
    headers = {"x-should-retry": "false"} if vetoed else None
    server.chat.extend([_refusal(status, headers=headers, message=message)] * 3)
    model = attach_chat_retry_wrapper(llm, 2)
    for _ in range(guards):
        model = guard_llm_calls(model, call_scope=contextlib.nullcontext)

    with pytest.raises(RuntimeError) as raised:
        await _run(model, stream)

    assert server.calls.count("chat") == (1 if vetoed else 2)
    assert settlement_interruption_for_failure(raised.value) is (
        None if vetoed else InterruptionReason.LLM_UNAVAILABLE
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("event", [False, True])
@pytest.mark.parametrize(
    "code",
    [
        "api_key=sk-abcdefghijklmnopqrstuvwxyz123456",
        "x" * 3000 + " api_key=sk-abcdefghijklmnopqrstuvwxyz123456",
        # The length limit falls inside the password.
        "x" * 1945 + " https://user:abcdefghijklmnopqrstuvwxyz123456@host",
    ],
    ids=["short", "long", "cut_in_secret"],
)
async def test_error_code_is_redacted_and_capped(server, llm, event, code) -> None:
    error = {"message": "bad", "type": "upstream_error", "code": code}
    server.chat.append(
        _events({"error": error}) if event else _refusal(400, code, message="bad")
    )

    with pytest.raises(RuntimeError) as raised:
        await _run(llm, event)

    cause = raised.value.__cause__
    assert cause.code == code
    assert "abcdefgh" not in str(raised.value)
    assert len(str(cause)) <= 2000
