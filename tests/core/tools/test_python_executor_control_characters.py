"""Tests for opt-in rejection of raw C0 control characters in Python source."""

import asyncio
import json

import pytest
from openai.types.chat import ChatCompletion

from xagent.core.agent import ExecutionContext, PatternRuntime, ReActPattern
from xagent.core.model.chat.types import ChunkType, StreamChunk
from xagent.core.tools.adapters.vibe.config import ToolConfig
from xagent.core.tools.adapters.vibe.factory import ToolFactory
from xagent.core.tools.adapters.vibe.function import FunctionTool
from xagent.core.tools.adapters.vibe.output_filter_wrapper import (
    OutputFilteredToolWrapper,
)
from xagent.core.tools.adapters.vibe.python_executor import (
    RAW_PYTHON_CONTROLS_REJECTED_KEY,
    PythonExecutorArgs,
    PythonExecutorTool,
    PythonExecutorToolForBasic,
    RawPythonControlCharacterError,
    get_python_executor_tool,
    reject_raw_python_controls,
)
from xagent.core.tools.adapters.vibe.sandboxed_tool.sandboxed_tool_wrapper import (
    SandboxedToolWrapper,
)
from xagent.core.workspace import TaskWorkspace
from xagent.web.services.trace_handlers import DatabaseTraceHandler

from ..agent.test_react import FakeLLM, final_answer_response
from ..agent.test_runtime import CheckpointTracer

_PYTHON_TOOL_NAMES = ("python_executor", "execute_python_code")


def _tool_call_response(
    name: str, arguments: object, call_id: str = "call_python"
) -> dict[str, object]:
    return {
        "content": "",
        "tool_calls": [
            {"id": call_id, "function": {"name": name, "arguments": arguments}}
        ],
    }


def _assert_not_leaked(error: BaseException, payload: str) -> None:
    message = str(error)
    assert payload not in message
    assert "\x19" not in message


@pytest.mark.asyncio
async def test_react_rejects_raw_python_control_in_truncated_tool_arguments_without_leaking_source():
    sentinel = "PY_EXEC_TRUNCATED_SENTINEL_7F3A9C"
    malformed_arguments = '{"code": "print(1)","note": "' + sentinel + "\x19"
    first = _tool_call_response("python_executor", malformed_arguments, "call_bad")
    first["finish_reason"] = "length"
    second = _tool_call_response("python_executor", malformed_arguments, "call_bad")
    second["finish_reason"] = "length"
    llm = FakeLLM([first, second])

    context = ExecutionContext(system_prompt="You are helpful.", execution_id="t")
    context.add_user_message("Run.")
    runtime = PatternRuntime(execution_id="t")

    with reject_raw_python_controls():
        result = await ReActPattern(max_iterations=4).run(
            context=context,
            tools=[PythonExecutorTool()],
            llm=llm,
            runtime=runtime,
        )

    assert result["success"] is False
    assert result["status"] == "invalid_tool_protocol"
    assert result["protocol_code"] == "truncated_tool_arguments"
    assert result["finish_reason"] == "length"
    assert len(llm.calls) == 2
    assert any(
        "smaller" in str(message.get("content", ""))
        for message in llm.calls[1]["messages"]
    )

    serialized_calls = repr(llm.calls)
    serialized_context = repr(vars(context))
    for serialized in (serialized_calls, serialized_context):
        assert sentinel not in serialized
        assert "\x19" not in serialized
        assert "\x19" not in serialized


class TestPythonExecutorArgsControlValidation:
    def test_default_off_keeps_existing_behavior(self):
        code = "value = 'before\x197'"

        assert PythonExecutorArgs.model_validate({"code": code}).code == code

    def test_enabled_rejects_raw_u0019_without_echoing_source(self):
        payload = "CUSTOMER_NAME_9f3a"
        code = f"x = '{payload}\x197'"

        with reject_raw_python_controls():
            with pytest.raises(RawPythonControlCharacterError) as excinfo:
                PythonExecutorArgs.model_validate({"code": code})

        _assert_not_leaked(excinfo.value, payload)
        message = str(excinfo.value)
        assert "json.dumps" in message
        assert "escape sequence" in message
        assert "adjacent digits" in message

    def test_enabled_allows_tabs_line_feeds_carriage_returns(self):
        code = (
            "a = 1\t# a tab before a comment is valid Python\n"
            "b = 2\n"
            "c = 3\r\n"
            "d = '天气'\n"
            "e = '\\x19'\n"
            "f = 0\n"
            "g = 7"
        )
        compile(code, "<control-character-test>", "exec")

        with reject_raw_python_controls():
            parsed = PythonExecutorArgs.model_validate({"code": code})

        assert parsed.code == code

    def test_enabled_allows_normal_unicode_and_literal_escapes(self):
        code = "note = '中文 emoji: 😀'\nraw = r'\\x19\\n'\nprint(0, 7)"
        compile(code, "<control-character-test>", "exec")

        with reject_raw_python_controls():
            PythonExecutorArgs.model_validate({"code": code})

    def test_other_raw_c0_controls_are_rejected(self):
        for character in ("\x00", "\x01", "\x07", "\x0b", "\x1b", "\x1f"):
            with reject_raw_python_controls():
                with pytest.raises(RawPythonControlCharacterError):
                    PythonExecutorArgs.model_validate({"code": f"x = '{character}'"})


class TestContextManagerScope:
    def test_restores_after_normal_exit(self):
        with reject_raw_python_controls():
            with pytest.raises(RawPythonControlCharacterError):
                PythonExecutorArgs.model_validate({"code": "x = '0\x197'"})

        PythonExecutorArgs.model_validate({"code": "x = '0\x197'"})

    def test_restores_after_exception(self):
        with pytest.raises(RuntimeError):
            with reject_raw_python_controls():
                raise RuntimeError("boom")

        PythonExecutorArgs.model_validate({"code": "x = '0\x197'"})

    def test_nested_scope_stays_enabled_until_outer_exit(self):
        with reject_raw_python_controls():
            with reject_raw_python_controls():
                with pytest.raises(RawPythonControlCharacterError):
                    PythonExecutorArgs.model_validate({"code": "x = '0\x197'"})
            with pytest.raises(RawPythonControlCharacterError):
                PythonExecutorArgs.model_validate({"code": "x = '0\x197'"})

        PythonExecutorArgs.model_validate({"code": "x = '0\x197'"})

    @pytest.mark.asyncio
    async def test_concurrent_tasks_are_isolated(self):
        rejecting_entered = asyncio.Event()
        plain_checked = asyncio.Event()

        async def rejecting_task():
            with reject_raw_python_controls():
                rejecting_entered.set()
                await plain_checked.wait()
                with pytest.raises(RawPythonControlCharacterError):
                    PythonExecutorArgs.model_validate({"code": "x = '0\x197'"})

        async def plain_task():
            await rejecting_entered.wait()
            PythonExecutorArgs.model_validate({"code": "x = '0\x197'"})
            plain_checked.set()

        await asyncio.gather(rejecting_task(), plain_task())
        PythonExecutorArgs.model_validate({"code": "x = '0\x197'"})

    @pytest.mark.asyncio
    async def test_async_tool_call_sees_caller_context(self):
        tool = PythonExecutorTool()

        with reject_raw_python_controls():
            with pytest.raises(RawPythonControlCharacterError):
                await tool.run_json_async({"code": "print('1\x197')"})


class TestToolPaths:
    def test_host_tool_rejects_before_execution(self, tmp_path):
        workspace = TaskWorkspace("control_chars", str(tmp_path))
        tool = PythonExecutorTool(workspace=workspace)
        code = (
            "from pathlib import Path\n"
            "Path('ran.txt').write_text('x')\n"
            "print('ran\x197')\n"
        )

        with reject_raw_python_controls():
            with pytest.raises(RawPythonControlCharacterError) as excinfo:
                tool.run_json_sync({"code": code})

        _assert_not_leaked(excinfo.value, "ran.txt")
        assert not workspace.resolve_path("ran.txt").exists()

    def test_function_tool_rejects_in_caller_context(self):
        tool = get_python_executor_tool()

        with reject_raw_python_controls():
            with pytest.raises(RawPythonControlCharacterError):
                tool.run_json_sync({"code": "print('1\x197')"})

    def test_function_tool_async_rejects_in_caller_context(self):
        tool = get_python_executor_tool()

        async def call():
            with reject_raw_python_controls():
                with pytest.raises(RawPythonControlCharacterError):
                    await tool.run_json_async({"code": "print('1\x197')"})

        asyncio.run(call())

    def test_retry_after_correction_succeeds_in_same_scope(self, tmp_path):
        tool = PythonExecutorTool(workspace=TaskWorkspace("retry", str(tmp_path)))
        good_code = "print('good')\nprint(7)"
        compile(good_code, "<control-character-test>", "exec")

        with reject_raw_python_controls():
            with pytest.raises(RawPythonControlCharacterError):
                tool.run_json_sync({"code": "print('bad\x197')"})

            result = tool.run_json_sync({"code": good_code})

        assert result["success"] is True
        assert "good" in result["output"]
        assert "7" in result["output"]

    def test_sandbox_request_rejects_without_rewriting_code(self):
        wrapper = SandboxedToolWrapper(PythonExecutorToolForBasic(), sandbox=object())
        raw = "x = 'a\x197'"

        with reject_raw_python_controls():
            with pytest.raises(RawPythonControlCharacterError):
                wrapper._build_runtime_request({"code": raw, "capture_output": True})

        request = wrapper._build_runtime_request({"code": raw, "capture_output": True})
        assert request["kind"] == "python"
        assert request["arguments"]["code"] == raw

    def test_sandbox_request_rejects_bytes_code(self):
        wrapper = SandboxedToolWrapper(PythonExecutorToolForBasic(), sandbox=object())
        code = bytes("print('a\x197')", "utf-8")

        with reject_raw_python_controls():
            with pytest.raises(RawPythonControlCharacterError):
                wrapper._build_runtime_request({"code": code, "capture_output": True})


class TestFunctionToolCallerContext:
    @pytest.mark.parametrize("code_type", (bytes, bytearray))
    def test_sync_code_is_rejected_after_pydantic_coercion(self, code_type):
        tool = get_python_executor_tool()
        code = code_type(b"print('a\x197')")

        with reject_raw_python_controls():
            with pytest.raises(RawPythonControlCharacterError):
                tool.run_json_sync({"code": code})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("code_type", (bytes, bytearray))
    async def test_async_code_is_rejected_after_pydantic_coercion(self, code_type):
        tool = get_python_executor_tool()
        code = code_type(b"print('a\x197')")

        with reject_raw_python_controls():
            with pytest.raises(RawPythonControlCharacterError):
                await tool.run_json_async({"code": code})


class TestReActNormalization:
    @pytest.mark.parametrize("tool_name", _PYTHON_TOOL_NAMES)
    @pytest.mark.parametrize("wire", ("dict", "json"))
    @pytest.mark.parametrize("control", ("\x00", "\x19"))
    def test_rejects_hidden_controls_before_nul_stripping(
        self, tool_name, wire, control
    ):
        payload = "CUSTOMER_1572"
        code = f"print('{payload}{control}7')"
        arguments: object = (
            {"code": code} if wire == "dict" else json.dumps({"code": code})
        )
        pattern = ReActPattern()

        with reject_raw_python_controls():
            calls = pattern._normalize_tool_calls(
                _tool_call_response(tool_name, arguments)["tool_calls"],
                tools=[PythonExecutorTool(), PythonExecutorToolForBasic()],
            )

        [call] = calls
        assert call["args"] == {}
        assert call[RAW_PYTHON_CONTROLS_REJECTED_KEY] is True
        assert payload not in json.dumps(call, ensure_ascii=False)
        assert control not in json.dumps(call, ensure_ascii=False)

    def test_rejects_nul_cleaned_code_key(self):
        pattern = ReActPattern()

        with reject_raw_python_controls():
            calls = pattern._normalize_tool_calls(
                _tool_call_response("python_executor", {"co\x00de": "print('a\x197')"})[
                    "tool_calls"
                ],
                tools=[PythonExecutorTool()],
            )

        [call] = calls
        assert call["args"] == {}
        assert call[RAW_PYTHON_CONTROLS_REJECTED_KEY] is True

    def test_nul_cleaned_key_last_wins_for_rejection(self):
        pattern = ReActPattern()

        with reject_raw_python_controls():
            calls = pattern._normalize_tool_calls(
                _tool_call_response(
                    "python_executor",
                    {"code": "print('good')", "co\x00de": "print('1\x007')"},
                )["tool_calls"],
                tools=[PythonExecutorTool()],
            )

        [call] = calls
        assert call["args"] == {}
        assert call[RAW_PYTHON_CONTROLS_REJECTED_KEY] is True

    def test_nul_cleaned_key_last_clean_value_is_kept(self):
        pattern = ReActPattern()

        with reject_raw_python_controls():
            calls = pattern._normalize_tool_calls(
                _tool_call_response(
                    "python_executor",
                    {"co\x00de": "print('1\x007')", "code": "print('good')"},
                )["tool_calls"],
                tools=[PythonExecutorTool()],
            )

        [call] = calls
        assert call.get(RAW_PYTHON_CONTROLS_REJECTED_KEY) is None
        assert call["args"] == {"code": "print('good')"}

    def test_clean_sibling_call_is_kept(self):
        pattern = ReActPattern()
        response = _tool_call_response("python_executor", {"code": "print('bad\x197')"})
        response["tool_calls"].append(
            {
                "id": "call_sibling",
                "function": {
                    "name": "python_executor",
                    "arguments": {"code": "print('good', 7)"},
                },
            }
        )

        with reject_raw_python_controls():
            calls = pattern._normalize_tool_calls(
                response["tool_calls"], tools=[PythonExecutorTool()]
            )

        assert calls[0][RAW_PYTHON_CONTROLS_REJECTED_KEY] is True
        assert calls[1].get(RAW_PYTHON_CONTROLS_REJECTED_KEY) is None
        assert calls[1]["args"] == {"code": "print('good', 7)"}

    def test_disabled_keeps_nul_strip_behaviour_without_marker(self):
        pattern = ReActPattern()

        calls = pattern._normalize_tool_calls(
            _tool_call_response("python_executor", {"code": "print('a\x00\x197')"})[
                "tool_calls"
            ],
            tools=[PythonExecutorTool()],
        )

        [call] = calls
        assert call["args"] == {"code": "print('a\x197')"}
        assert RAW_PYTHON_CONTROLS_REJECTED_KEY not in call

    def test_non_python_tool_is_not_marked(self):
        pattern = ReActPattern()

        with reject_raw_python_controls():
            calls = pattern._normalize_tool_calls(
                _tool_call_response("calculator", {"expression": "1\x001"})[
                    "tool_calls"
                ],
                tools=[PythonExecutorTool()],
            )

        [call] = calls
        assert call["args"] == {"expression": "11"}
        assert RAW_PYTHON_CONTROLS_REJECTED_KEY not in call

    def test_model_supplied_marker_inside_args_is_not_trusted(self):
        pattern = ReActPattern()

        with reject_raw_python_controls():
            calls = pattern._normalize_tool_calls(
                _tool_call_response(
                    "python_executor",
                    {
                        "code": "print(7)",
                        RAW_PYTHON_CONTROLS_REJECTED_KEY: True,
                    },
                )["tool_calls"],
                tools=[PythonExecutorTool()],
            )

        [call] = calls
        assert RAW_PYTHON_CONTROLS_REJECTED_KEY not in call
        assert call["args"]["code"] == "print(7)"


async def _assert_restored_rejection(restored, call_id, sentinel, tools=None):
    context = ExecutionContext(system_prompt="You are helpful.", execution_id="t")
    context.add_user_message("Continue.")
    result = await restored.run(
        context=context,
        tools=[PythonExecutorTool()] if tools is None else tools,
        llm=FakeLLM([final_answer_response("done")]),
        runtime=PatternRuntime(execution_id="t"),
    )
    assert result["success"] is True
    [message] = [
        m for m in context.messages if m.role == "tool" and m.tool_call_id == call_id
    ]
    content = str(message.content)
    assert "raw c0 control character" in content.lower()
    assert "escape sequence" in content
    assert sentinel not in content
    assert "\x19" not in content


@pytest.mark.asyncio
@pytest.mark.parametrize("prepend", [False, True])
@pytest.mark.parametrize("case", ["dict", "json", "raw", "script", "input", "nested"])
async def test_rejected_raw_python_controls_restore(case, prepend):
    SECRET = "TRACE_SECRET1\x197"
    if case == "dict":
        arguments = {"code": SECRET}
    elif case == "json":
        arguments = json.dumps({"code": SECRET})
    elif case == "raw":
        arguments = json.dumps({"code": SECRET}).replace("\\u0019", "\x19")
    elif case == "script":
        arguments = {"script": SECRET}
    elif case == "input":
        arguments = {"input": SECRET}
    else:
        arguments = {"code": [{"nested": SECRET}]}
    response = _tool_call_response("python_executor", arguments, "call_bad")
    llm = FakeLLM(
        ([final_answer_response("")] if prepend else [])
        + [response, final_answer_response("done")]
    )
    tracer = CheckpointTracer()
    runtime = PatternRuntime(tracer=tracer, execution_id="t")
    context = ExecutionContext(system_prompt="You are helpful.", execution_id="t")
    context.add_user_message("Run.")
    with reject_raw_python_controls():
        result = await ReActPattern(max_iterations=4).run(
            context=context, tools=[PythonExecutorTool()], llm=llm, runtime=runtime
        )
    assert result["success"] is True
    bad = [
        e
        for e in tracer.events
        if e.get("event_type") == "action_end_llm"
        and any(
            t.get("id") == "call_bad"
            for t in (e.get("data", {}).get("response", {}).get("tool_calls") or [])
        )
    ]
    assert len(bad) == 1
    event = bad[0]
    args = event["data"]["response"]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args, str)
    assert json.loads(args) == {RAW_PYTHON_CONTROLS_REJECTED_KEY: True}
    if prepend:
        assert event["data"].get("phase") == "empty_final_answer_recovery"
    serialize = DatabaseTraceHandler(1)._serialize_data_for_json
    for data in (tracer.events, tracer.checkpoints):
        assert "TRACE_SECRET" not in json.dumps(data, default=str)
        assert "TRACE_SECRET" not in json.dumps(serialize(data), default=str)
    messages = json.dumps(llm.calls[-1]["messages"], default=str)
    assert "raw C0 control character" in messages
    assert "TRACE_SECRET" not in messages
    assert "input_value" not in messages
    serialized_checkpoints = serialize(tracer.checkpoints)
    checkpoint = next(
        item
        for item in serialized_checkpoints
        if isinstance(item, dict) and item.get("label") == "after_llm"
    )
    state = json.loads(json.dumps(checkpoint["pattern_state"], default=str))
    restored = ReActPattern()
    restored.load_state(state)
    [call] = restored.pending_tool_calls
    assert isinstance(call, dict)
    assert call["args"] == {}
    assert call[RAW_PYTHON_CONTROLS_REJECTED_KEY] is True
    await _assert_restored_rejection(restored, "call_bad", "TRACE_SECRET", tools=[])


async def _factory_python_tools(sandboxed):
    tools = [PythonExecutorToolForBasic()]
    if sandboxed:
        tools = await ToolFactory._wrap_sandbox_tools(tools, sandbox=object())
    tools = ToolFactory._apply_output_filters(tools, ToolConfig({}))
    assert len(tools) == 1
    assert isinstance(tools[0], OutputFilteredToolWrapper)
    assert tools[0].is_sandboxed is sandboxed
    return tools


class TestReActSnapshotAndExecution:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("sandboxed", [False, True])
    async def test_factory_python_tools_clean_and_nul(self, sandboxed):
        tools = await _factory_python_tools(sandboxed)

        with reject_raw_python_controls():
            calls = ReActPattern()._normalize_tool_calls(
                _tool_call_response("execute_python_code", {"code": "print(1)"})[
                    "tool_calls"
                ],
                tools=tools,
            )
        assert len(calls) == 1
        assert calls[0]["args"] == {"code": "print(1)"}
        assert RAW_PYTHON_CONTROLS_REJECTED_KEY not in calls[0]

        calls = ReActPattern()._normalize_tool_calls(
            _tool_call_response("execute_python_code", {"code": "print(1)\x00"})[
                "tool_calls"
            ],
            tools=tools,
        )
        assert len(calls) == 1
        assert calls[0]["args"] == {"code": "print(1)"}
        assert RAW_PYTHON_CONTROLS_REJECTED_KEY not in calls[0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sandboxed", [False, True])
    async def test_factory_wrapped_executor_rejects_split_nul_stream(self, sandboxed):
        sentinel, call_bad, nul = "NUL_SENTINEL", "call_bad", "\x00"
        code = f"print('{sentinel}1{nul}7')"
        raw = json.dumps({"code": code})
        pos = raw.index("\\u0000") + 3
        arg1, arg2 = raw[:pos], raw[pos:]

        class LLM:
            sent = False

            async def chat(self, *args, **kwargs):
                pytest.fail("chat should not be called")

            async def stream_chat(self, *args, **kwargs):
                if self.sent:
                    yield StreamChunk(
                        type=ChunkType.TOOL_CALL,
                        tool_calls=final_answer_response("done")["tool_calls"],
                    )
                    yield StreamChunk(type=ChunkType.END)
                    return

                self.sent = True
                yield StreamChunk(
                    type=ChunkType.TOOL_CALL,
                    tool_calls=[
                        {
                            "index": 0,
                            "id": call_bad,
                            "function": {
                                "name": "execute_python_code",
                                "arguments": arg1,
                            },
                        }
                    ],
                )
                yield StreamChunk(
                    type=ChunkType.TOOL_CALL,
                    tool_calls=[{"index": 0, "function": {"arguments": arg2}}],
                )
                yield StreamChunk(type=ChunkType.END)

        tools = await _factory_python_tools(sandboxed)
        context = ExecutionContext()
        context.add_user_message("Run.")
        runtime = PatternRuntime()
        with reject_raw_python_controls():
            result = await ReActPattern(max_iterations=4).run(
                context=context, tools=tools, llm=LLM(), runtime=runtime
            )
        assert result["success"] is True
        [message] = [
            m
            for m in context.messages
            if m.role == "tool" and m.tool_call_id == call_bad
        ]
        assert "raw C0 control character" in str(message.content)
        assert sentinel not in str(message.content)
        cp = next(c for c in runtime.checkpoints if c.get("label") == "after_llm")
        dumped = json.dumps(
            DatabaseTraceHandler(1)._serialize_data_for_json(cp["pattern_state"]),
            ensure_ascii=False,
        )
        assert sentinel not in dumped
        restored = ReActPattern()
        restored.load_state(json.loads(dumped))
        [call] = restored.pending_tool_calls
        assert call["args"] == {}
        assert call[RAW_PYTHON_CONTROLS_REJECTED_KEY] is True
        await _assert_restored_rejection(restored, "call_bad", sentinel, tools)

    def test_last_response_snapshot_drops_rejected_source(self):
        payload = "CUSTOMER_SNAPSHOT"
        response = _tool_call_response(
            "python_executor", {"code": f"print('{payload}\x197')"}
        )
        response["tool_calls"].append(
            {
                "id": "call_clean",
                "function": {
                    "name": "python_executor",
                    "arguments": {"code": "print('clean', 7)"},
                },
            }
        )
        pattern = ReActPattern()
        pattern.last_response = response
        original_last_response = pattern.last_response

        with reject_raw_python_controls():
            normalized = pattern._normalize_llm_response(
                response, tools=[PythonExecutorTool()]
            )

        assert pattern.last_response is original_last_response
        snapshot = json.dumps(normalized["raw"])
        assert payload not in snapshot
        assert "\x19" not in snapshot
        assert "print('clean', 7)" in snapshot
        assert len(normalized["raw_tool_calls"]) == 2

    @pytest.mark.asyncio
    async def test_pending_rejection_survives_checkpoint_and_still_rejects(self):
        payload = "CUSTOMER_RESUME"
        response = _tool_call_response(
            "python_executor", {"code": f"print('{payload}\x197')"}
        )
        pattern = ReActPattern()

        with reject_raw_python_controls():
            normalized = pattern._normalize_llm_response(
                response, tools=[PythonExecutorTool()]
            )
            pattern.pending_tool_calls = list(normalized["tool_calls"])
            pattern.last_response = normalized["raw"]

        state = json.loads(json.dumps(pattern.get_state()))
        serialized = DatabaseTraceHandler(1)._serialize_data_for_json(state)
        persisted = json.dumps(serialized)
        assert payload not in persisted
        assert "\x19" not in persisted

        restored = ReActPattern()
        restored.load_state(json.loads(persisted))
        assert restored.pending_tool_calls == pattern.pending_tool_calls
        assert restored.last_response == normalized["raw"]
        [call] = restored.pending_tool_calls
        assert call["args"] == {}
        assert call[RAW_PYTHON_CONTROLS_REJECTED_KEY] is True

        await _assert_restored_rejection(restored, call["id"], payload)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("factory_filtered", [False, True])
    async def test_real_same_name_function_tool_preserves_control_character(
        self, factory_filtered
    ):
        for tool_name in _PYTHON_TOOL_NAMES:
            seen = {}

            def custom(code: str):
                seen["code"] = code
                return "ok"

            tool = FunctionTool(custom, name=tool_name)
            tools = [tool]
            if factory_filtered:
                tools = ToolFactory._apply_output_filters(tools, ToolConfig({}))
            code = "print('x\x197')"
            llm = FakeLLM(
                [
                    _tool_call_response(
                        tool_name, {"code": code}, call_id="call_custom"
                    ),
                    final_answer_response("done"),
                ]
            )
            context = ExecutionContext(
                system_prompt="You are helpful.", execution_id=f"t-{tool_name}"
            )
            context.add_user_message("Run it.")

            with reject_raw_python_controls():
                result = await ReActPattern(max_iterations=4).run(
                    context=context,
                    tools=tools,
                    llm=llm,
                    runtime=PatternRuntime(execution_id=f"t-{tool_name}"),
                )

            assert result["success"] is True
            assert seen["code"] == code

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fallback", [False, True])
    async def test_streaming_raw_python_controls_rejected(self, fallback):
        bad = "UNIQUE_REJECT_4333\x197"
        wire = [
            {
                "id": "call_bad",
                "type": "function",
                "function": {
                    "name": "python_executor",
                    "arguments": json.dumps({"code": bad}),
                },
            },
            {
                "id": "call_ok",
                "type": "function",
                "function": {
                    "name": "python_executor",
                    "arguments": json.dumps({"code": "print(7)"}),
                },
            },
        ]
        dump = ChatCompletion.model_validate(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": wire,
                        },
                    }
                ],
            }
        ).model_dump()
        calls = dump["choices"][0]["message"]["tool_calls"]
        response = {
            "type": "tool_call",
            "tool_calls": calls,
            "raw": dump,
            "_xagent_provider_state": {"continuation": "keep"},
        }
        llm = FakeLLM([response])
        if fallback:

            class _NoStream(FakeLLM):
                async def stream_chat(self, *args, **kwargs):
                    for chunk in ():
                        yield chunk

            llm = _NoStream([response])
        result = await PatternRuntime(execution_id="t").run_streaming_llm_call(
            llm, messages=[]
        )
        assert bool(result.get("stream_fallback")) == fallback
        pattern = ReActPattern()
        with reject_raw_python_controls():
            normalized = pattern._normalize_llm_response(
                result, tools=[PythonExecutorTool()]
            )
            pattern.pending_tool_calls = normalized["tool_calls"]
            pattern.last_response = normalized["raw"]
        sentinel = "UNIQUE_REJECT_4333"
        assert sentinel in json.dumps(result["raw"])
        assert sentinel in json.dumps(result["tool_calls"])
        assert sentinel not in json.dumps(normalized)
        assert normalized["tool_calls"][1]["args"] == {"code": "print(7)"}
        assert pattern._provider_state_for_context(normalized) == {
            "_xagent_provider_state": {"continuation": "keep"}
        }
        persisted = json.dumps(
            DatabaseTraceHandler(1)._serialize_data_for_json(pattern.get_state())
        )
        assert sentinel not in persisted

        restored = ReActPattern()
        restored.load_state(json.loads(persisted))
        assert any(
            c["id"] == "call_bad" and c.get(RAW_PYTHON_CONTROLS_REJECTED_KEY) is True
            for c in restored.pending_tool_calls
        )
        await _assert_restored_rejection(restored, "call_bad", sentinel)

    def test_mixed_malformed_batch_rejection(self, caplog):
        raw = [
            None,
            {
                "id": "call_json",
                "function": {"name": "python_executor", "arguments": "{"},
            },
            {
                "function": {
                    "name": "python_executor",
                    "arguments": json.dumps({"code": "UNIQUE_MISSING_2\x197"}),
                }
            },
            {
                "id": "dup",
                "function": {
                    "name": "python_executor",
                    "arguments": json.dumps({"code": "UNIQUE_DUP_3\x197"}),
                },
            },
            {
                "id": "dup",
                "function": {
                    "name": "python_executor",
                    "arguments": json.dumps({"code": "print(7)"}),
                },
            },
        ]
        caplog.set_level("WARNING")
        with reject_raw_python_controls():
            normalized = ReActPattern()._normalize_llm_response(
                {"tool_calls": raw}, tools=[PythonExecutorTool()]
            )
        rejected_arguments = json.dumps({RAW_PYTHON_CONTROLS_REJECTED_KEY: True})
        raw_tool_calls = normalized["raw_tool_calls"]
        assert raw_tool_calls is not raw
        assert len(raw_tool_calls) == 5
        assert raw_tool_calls[0] is None
        assert raw_tool_calls[1] is raw[1]
        assert raw_tool_calls[4] is raw[4]
        for index in (2, 3):
            replacement = raw_tool_calls[index]
            assert replacement is not raw[index]
            assert replacement["function"]["arguments"] == rejected_arguments
        assert raw_tool_calls[2]["id"] == "tool_call_2"
        assert (
            sum("malformed JSON arguments" in message for message in caplog.messages)
            == 1
        )
        assert normalized["tool_calls"][0]["args"] == {"input": "{"}

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: get_python_executor_tool(),
            lambda: SandboxedToolWrapper(
                PythonExecutorToolForBasic(), sandbox=object()
            ),
        ],
    )
    def test_rejects_raw_python_controls_for_executor(self, factory):
        tool = factory()
        assert tool.name == "execute_python_code"
        raw_tool_calls = _tool_call_response(tool.name, {"code": "print(1)\x00"})[
            "tool_calls"
        ]
        with reject_raw_python_controls():
            normalized = ReActPattern()._normalize_tool_calls(
                raw_tool_calls, tools=[tool]
            )
        assert normalized[0]["args"] == {}
        assert normalized[0][RAW_PYTHON_CONTROLS_REJECTED_KEY] is True

    @pytest.mark.asyncio
    async def test_react_run_rejects_then_executes_corrected_retry(self, tmp_path):
        workspace = TaskWorkspace("react_control_retry", str(tmp_path))
        tool = PythonExecutorTool(workspace=workspace)
        rejected = (
            "from pathlib import Path\n"
            "Path('ran.txt').write_text('bad')\n"
            "print('bad\x197')\n"
        )
        sibling = "from pathlib import Path\nPath('sibling.txt').write_text('ok')\n"
        corrected = "print('good', 7)\n"
        compile(sibling, "<control-character-test>", "exec")
        compile(corrected, "<control-character-test>", "exec")
        first = _tool_call_response(
            "python_executor", {"code": rejected}, call_id="call_bad"
        )
        first["tool_calls"].append(
            {
                "id": "call_sibling",
                "function": {"name": "python_executor", "arguments": {"code": sibling}},
            }
        )
        llm = FakeLLM(
            [
                first,
                _tool_call_response(
                    "python_executor", {"code": corrected}, call_id="call_good"
                ),
                final_answer_response("done"),
            ]
        )
        context = ExecutionContext(
            system_prompt="You are helpful.", execution_id="task-1"
        )
        context.add_user_message("Write the report.")

        with reject_raw_python_controls():
            result = await ReActPattern(max_iterations=6).run(
                context=context,
                tools=[tool],
                llm=llm,
                runtime=PatternRuntime(execution_id="task-1"),
            )

        assert result["success"] is True
        assert not workspace.resolve_path("ran.txt").exists()
        assert workspace.resolve_path("sibling.txt").read_text() == "ok"
        assert "good 7" in json.dumps(llm.calls[2])
        retry_round = json.dumps(llm.calls[1])
        assert "raw C0 control character" in retry_round
        assert "ran.txt" not in json.dumps(llm.calls[1]["messages"])
        bad_call = next(
            call
            for message in llm.calls[1]["messages"]
            if message.get("role") == "assistant"
            for call in message.get("tool_calls", [])
            if call["id"] == "call_bad"
        )
        assert json.loads(bad_call["function"]["arguments"]) == {}
