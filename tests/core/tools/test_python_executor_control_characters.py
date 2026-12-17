"""Tests for opt-in rejection of raw C0 control characters in Python source."""

import asyncio

import pytest

from xagent.core.tools.adapters.vibe.python_executor import (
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


def _assert_not_leaked(error: BaseException, payload: str) -> None:
    message = str(error)
    assert payload not in message
    assert "\x19" not in message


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

    def test_rejection_error_does_not_render_input(self):
        payload = "MARKER_62a1"
        code = f"x = '{payload}\x197'"

        with reject_raw_python_controls():
            with pytest.raises(RawPythonControlCharacterError) as excinfo:
                PythonExecutorArgs.model_validate({"code": code})

        _assert_not_leaked(excinfo.value, payload)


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
