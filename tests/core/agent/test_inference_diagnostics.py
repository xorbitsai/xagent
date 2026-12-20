import asyncio
import hashlib
import json
import logging
from types import SimpleNamespace

import pytest

from xagent.core.agent import ExecutionContext, PatternRuntime
from xagent.core.agent import inference_diagnostics as diag
from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.error import retry_on
from xagent.core.model.chat.exceptions import LLMRetryableError
from xagent.core.model.chat.types import ChunkType, StreamChunk
from xagent.core.retry.strategy import FixedDelay
from xagent.core.retry.wrapper import create_retry_wrapper


def records(caplog):
    return [
        json.loads(r.getMessage().split(" ", 1)[1])
        for r in caplog.records
        if r.getMessage().startswith("agent_inference ")
    ]


@pytest.mark.asyncio
async def test_log_only_numbers_and_hashes_and_keep_stream_result(monkeypatch, caplog):
    monkeypatch.setenv("XAGENT_INFERENCE_DIAGNOSTICS", "1")
    caplog.set_level(logging.INFO, logger=diag.__name__)
    token = diag.start_run()
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 0},
    }

    class Model:
        async def stream_chat(self, **kwargs):
            yield StreamChunk(
                type=ChunkType.TOKEN, delta="secret", raw={"id": "chatsaas-unique"}
            )
            yield StreamChunk(type=ChunkType.USAGE, usage=usage)

        async def chat(self, **kwargs):
            return {"raw": {"id": "chatcmpl-private", "usage": {"prompt_tokens": 5}}}

    runtime = PatternRuntime()
    ctx = ExecutionContext()
    try:
        for prompt in ("hello", "changed"):
            await runtime.on_llm_start(
                context=ctx, messages=[{"role": "user", "content": prompt}]
            )
            result = await runtime.run_streaming_llm_call(Model())
            assert result["content"] == "secret"
            assert "inference_id" not in result
        await runtime.run_llm_call(Model())
        assert (
            await runtime.run_tool_call(lambda: asyncio.sleep(0, result="tool-secret"))
            == "tool-secret"
        )
    finally:
        diag.finish_run(token)
    assert diag.run_id() is None
    a, b, c, tool, run = records(caplog)
    assert a["inference_id"] == hashlib.sha256(b"chatsaas-unique").hexdigest()[:32]
    assert a["cached_tokens"] == 0 and a["input_tokens"] == 10
    assert 0 <= a["first_delta_ms"] <= a["duration_ms"]
    assert a["prefix_change"] == "initial"
    assert (
        b["prefix_change"] == "messages_changed"
        and b["first_changed_message_index"] == 0
    )
    assert "cached_tokens" not in c and c["input_tokens"] == 5
    assert tool["stage"] == "tool" and run["stage"] == "run"
    assert all(row["run_id"] == run["run_id"] for row in records(caplog))
    for private in ("chatsaas", "secret", "chatcmpl", "hello"):
        assert private not in json.dumps(records(caplog))


@pytest.mark.asyncio
async def test_opt_out_and_default_parallel_runs(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=diag.__name__)

    async def run():
        token = diag.start_run()
        try:
            await PatternRuntime().run_tool_call(lambda: asyncio.sleep(0))
        finally:
            diag.finish_run(token)

    monkeypatch.setenv("XAGENT_INFERENCE_DIAGNOSTICS", "false")
    await run()
    assert not records(caplog)
    monkeypatch.delenv("XAGENT_INFERENCE_DIAGNOSTICS", raising=False)
    await asyncio.gather(run(), run())
    rows = records(caplog)
    assert len(rows) == 4 and len({row["run_id"] for row in rows}) == 2


@pytest.mark.asyncio
async def test_empty_stream_and_failures_are_counted_once(monkeypatch, caplog):
    monkeypatch.setenv("XAGENT_INFERENCE_DIAGNOSTICS", "1")
    caplog.set_level(logging.INFO, logger=diag.__name__)

    class Model:
        async def stream_chat(self, **kwargs):
            yield StreamChunk(type=ChunkType.USAGE, usage={"prompt_tokens": 12})

        async def chat(self, **kwargs):
            return {"content": "fallback", "raw": {"id": "chat-retry"}}

    def failed():
        raise ValueError("private error")

    async def cancelled():
        raise asyncio.CancelledError

    token = diag.start_run()
    try:
        rt = PatternRuntime()
        response = await rt.run_streaming_llm_call(Model())
        assert response["content"] == "fallback"
        with pytest.raises(ValueError, match="private error"):
            await rt.run_tool_call(failed)
        with pytest.raises(asyncio.CancelledError):
            await rt.run_tool_call(cancelled)
    finally:
        diag.finish_run(token)

    stream, retry, error, cancel, run = records(caplog)
    assert stream["status"] == "empty_stream" and stream["input_tokens"] == 12
    assert retry["status"] == "ok" and "inference_id" in retry
    assert error["status"] == "error" and cancel["status"] == "cancelled"
    assert run["stage"] == "run"
    assert "private error" not in json.dumps(records(caplog))


@pytest.mark.asyncio
async def test_discarded_attempt_does_not_keep_its_diagnostics(
    monkeypatch, caplog
) -> None:
    monkeypatch.setenv("XAGENT_INFERENCE_DIAGNOSTICS", "1")
    caplog.set_level(logging.INFO, logger=diag.__name__)

    class Model(BaseLLM):
        def __init__(self) -> None:
            self.calls = 0

        @property
        def abilities(self) -> list[str]:
            return ["chat", "tool_calling"]

        @property
        def model_name(self) -> str:
            return "two-attempt"

        @property
        def supports_thinking_mode(self) -> bool:
            return False

        async def chat(self, *args, **kwargs):
            raise AssertionError("streaming path expected")

        async def stream_chat(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                yield StreamChunk(
                    type=ChunkType.TOOL_CALL,
                    tool_calls=[
                        {
                            "id": "call_1",
                            "function": {
                                "name": "final_answer",
                                "arguments": '{"answer":"partial',
                            },
                        }
                    ],
                    raw={"id": "attempt-a"},
                )
                raise LLMRetryableError("stream dropped")
            yield StreamChunk(
                type=ChunkType.TOKEN, delta="final", raw={"id": "attempt-b"}
            )

    model = Model()
    wrapped = create_retry_wrapper(
        model,
        BaseLLM,  # type: ignore[type-abstract]
        retry_methods={"stream_chat"},
        strategy=FixedDelay(delay_ms=0),
        max_retries=2,
        retry_on=retry_on,
    )
    clock = iter([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    monkeypatch.setattr(diag, "time", SimpleNamespace(perf_counter=lambda: next(clock)))

    token = diag.start_run()
    try:
        result = await PatternRuntime().run_streaming_llm_call(
            wrapped, can_discard_stream=lambda: True
        )
    finally:
        diag.finish_run(token)

    assert result == "final"
    assert model.calls == 2
    row = next(record for record in records(caplog) if record["stage"] == "llm")
    assert row["inference_id"] == hashlib.sha256(b"attempt-b").hexdigest()[:32]
    assert row["first_delta_ms"] == 2000.0
