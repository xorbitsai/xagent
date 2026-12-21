import asyncio
import hashlib
import json
import logging

import pytest

from xagent.core.agent import ExecutionContext, PatternRuntime
from xagent.core.agent import inference_diagnostics as diag
from xagent.core.model.chat.types import ChunkType, StreamChunk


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
