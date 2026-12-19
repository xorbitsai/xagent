"""
Python Code Execution Tool for xagent
Framework wrapper around the pure Python executor tool
"""

import asyncio
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Mapping, Optional, Type

from pydantic import BaseModel, Field, field_validator

from .....config import get_python_executor_timeout_seconds, in_sandbox_tool_runner
from ....workspace import TaskWorkspace
from ...artifacts import (
    build_generated_file_metadata,
    changed_generated_artifact_files,
    snapshot_generated_artifact_files,
)
from ...core.python_executor import PythonExecutorCore
from ...core.python_subprocess import run_python_code_in_subprocess
from .base import AbstractBaseTool, ToolCategory, ToolVisibility
from .function import FunctionTool
from .sandboxed_tool.sandbox_config import sandbox_config

logger = logging.getLogger(__name__)

_REJECT_RAW_PYTHON_CONTROLS: ContextVar[bool] = ContextVar(
    "xagent_reject_raw_python_controls", default=False
)
_ALLOWED_PYTHON_CONTROLS = frozenset("\t\r\n")
# Names of the tools that run caller-supplied Python source through this
# executor. Matching the emitted name keeps the check on the exact tools and
# keeps wrapper-forwards (the sandbox wrapper forwards ``name``) covered.
PYTHON_EXECUTOR_TOOL_NAMES = frozenset({"python_executor", "execute_python_code"})
# A pending ReAct call whose source was rejected before NUL stripping. It is
# set only by ``_normalize_tool_calls`` on a freshly built call record, never
# copied from model-supplied arguments, so a model cannot forge it. A plain
# boolean survives ``get_state``/JSON checkpoint round-trips unchanged.
RAW_PYTHON_CONTROLS_REJECTED_KEY = "_xagent_raw_python_controls_rejected"
_RAW_CONTROL_CHARACTER_MESSAGE = (
    "Python source contains a raw C0 control character. Re-read the exact "
    "original value (for example with json.dumps or repr) before retrying. "
    "Do not simply delete the control character or keep the adjacent digits "
    "in its place. If the value must contain a control character, write it "
    'as a Python escape sequence in the source, for example "\\x19". '
    "Tabs, carriage returns, and line feeds are allowed."
)


class RawPythonControlCharacterError(Exception):
    """Raised when enabled control-character rejection finds raw C0 controls.

    Kept outside ``ValueError``/``AssertionError`` on purpose: Pydantic wraps
    those into a ``ValidationError`` whose default rendering echoes the input,
    and the input is the Python source that must not leak.
    """


@contextmanager
def reject_raw_python_controls() -> Iterator[None]:
    """Reject raw C0 control characters in Python source in this context.

    Disabled by default, so existing callers keep their current behavior.
    The setting is scoped to the current context and task, restored on exit
    (including exceptions), and nests safely.
    """
    token = _REJECT_RAW_PYTHON_CONTROLS.set(True)
    try:
        yield
    finally:
        _REJECT_RAW_PYTHON_CONTROLS.reset(token)


def _raw_control_character_or_none(code: str) -> str | None:
    for character in code:
        if character not in _ALLOWED_PYTHON_CONTROLS and ord(character) < 0x20:
            return character
    return None


def _reject_raw_python_controls_in_code(code: str) -> None:
    if not _REJECT_RAW_PYTHON_CONTROLS.get():
        return
    if _raw_control_character_or_none(code) is not None:
        raise RawPythonControlCharacterError(_RAW_CONTROL_CHARACTER_MESSAGE)


def rejection_marker_for_python_tool_call(
    tool_name: Any, arguments: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Return the internal rejection marker for a Python call, if any.

    Runs on the arguments decoded from the model response and before any NUL
    stripping, while rejection is enabled by ``reject_raw_python_controls``.
    Only the exact tools in ``PYTHON_EXECUTOR_TOOL_NAMES`` qualify. The marker
    carries no source, so the caller can drop the arguments without keeping
    either the original or a rewritten ``code`` value.
    """
    if not _REJECT_RAW_PYTHON_CONTROLS.get():
        return None
    if tool_name not in PYTHON_EXECUTOR_TOOL_NAMES:
        return None
    # NUL stripping cleans keys too, so ``co\x00de`` becomes ``code``. Mirror
    # ``_without_nul`` exactly: walk the mapping in order and let the last key
    # that cleans to ``code`` win, so a check cannot diverge from which value
    # the executor would actually receive.
    code: Any = None
    code_found = False
    for key, value in arguments.items():
        if isinstance(key, str) and key.replace("\x00", "") == "code":
            code = value
            code_found = True
    if not code_found:
        return None
    if not isinstance(code, str) or _raw_control_character_or_none(code) is None:
        return None
    return {RAW_PYTHON_CONTROLS_REJECTED_KEY: True}


def raise_if_python_tool_call_rejected(tool_call: Mapping[str, Any]) -> None:
    """Raise the source-free rejection error for a marked pending call."""
    if tool_call.get(RAW_PYTHON_CONTROLS_REJECTED_KEY) is True:
        raise RawPythonControlCharacterError(_RAW_CONTROL_CHARACTER_MESSAGE)


class PythonExecutorFunctionTool(FunctionTool):
    """Python executor tool with CODE_EXECUTION category."""

    category = ToolCategory.CODE_EXECUTION

    def _validate_parsed_args(self, parsed_args: BaseModel) -> None:
        # FunctionTool validates in the caller's context and only then runs the
        # callable in a fresh one, so checking the Pydantic-parsed field here
        # sees bytes/bytearray coerced to ``str`` before that context is lost.
        code = getattr(parsed_args, "code", None)
        if isinstance(code, str):
            _reject_raw_python_controls_in_code(code)


class PythonExecutorArgs(BaseModel):
    code: str = Field(description="Python code to execute")
    capture_output: bool = Field(
        default=True, description="Whether to capture stdout/stderr"
    )

    @field_validator("code")
    @classmethod
    def _reject_hidden_controls(cls, value: str) -> str:
        _reject_raw_python_controls_in_code(value)
        return value


class PythonExecutorResult(BaseModel):
    success: bool = Field(description="Whether the code executed successfully")
    output: str = Field(description="Output from the code execution")
    error: str = Field(default="", description="Error message if execution failed")
    generated_files: list[str] = Field(default_factory=list)
    file_refs: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: list[dict[str, Any]] = Field(default_factory=list)


class PythonExecutorTool(AbstractBaseTool):
    """Framework wrapper for the pure Python executor tool"""

    def __init__(self, workspace: Optional[TaskWorkspace] = None) -> None:
        self._visibility = ToolVisibility.PUBLIC
        self._workspace = workspace

    @property
    def name(self) -> str:
        return "python_executor"

    @property
    def description(self) -> str:
        return """Execute Python code safely and return the output.
        Supports most Python operations including calculations, data processing, and visualization.
        Captures stdout and stderr from the execution."""

    @property
    def tags(self) -> list[str]:
        return ["python", "code", "execution", "computation"]

    def args_type(self) -> Type[BaseModel]:
        return PythonExecutorArgs

    def return_type(self) -> Type[BaseModel]:
        return PythonExecutorResult

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        exec_args = PythonExecutorArgs.model_validate(args)

        # Determine working directory
        working_directory = self._get_working_directory()

        # Add workspace environment variables if workspace is available
        workspace_env = self._get_workspace_env()

        # Add workspace variables to the executor's globals if available
        if workspace_env:
            # Inject workspace variables into the code execution environment
            env_code = "\n".join([f"{k} = {repr(v)}" for k, v in workspace_env.items()])
            full_code = f"{env_code}\n\n{exec_args.code}"
        else:
            full_code = exec_args.code

        # Execute code within auto_register context
        if self._workspace and working_directory:
            files_before = snapshot_generated_artifact_files(working_directory)
            with self._workspace.auto_register_files():
                result = self._execute(
                    full_code, exec_args.capture_output, working_directory
                )
            if result.get("success"):
                files_after = snapshot_generated_artifact_files(working_directory)
                result.update(
                    build_generated_file_metadata(
                        workspace=self._workspace,
                        file_paths=changed_generated_artifact_files(
                            files_before, files_after
                        ),
                    )
                )
        else:
            result = self._execute(
                full_code, exec_args.capture_output, working_directory
            )

        return PythonExecutorResult(**result).model_dump()

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        return await asyncio.to_thread(self.run_json_sync, args)

    @staticmethod
    def _execute(
        code: str, capture_output: bool, working_directory: Optional[str]
    ) -> Dict[str, Any]:
        """Run the code on the host under the configured limit, or in-process
        inside the sandbox runner, which the sandbox wrapper bounds."""
        if in_sandbox_tool_runner():
            # The sandbox wrapper already bounds this runner process; a second
            # interpreter here would only add startup cost.
            return PythonExecutorCore(working_directory).execute_code(
                code, capture_output
            )
        return run_python_code_in_subprocess(
            code,
            capture_output=capture_output,
            working_directory=working_directory,
            timeout_seconds=get_python_executor_timeout_seconds(),
        )

    def _get_working_directory(self) -> Optional[str]:
        """Determine the working directory based on workspace settings"""
        if self._workspace:
            # Use workspace output directory as working directory
            return str(self._workspace.resolve_path(""))
        return None

    def _get_workspace_env(self) -> Optional[Dict[str, str]]:
        """Get workspace environment variables"""
        if not self._workspace:
            return None

        return {
            "WORKSPACE_OUTPUT_DIR": str(self._workspace.resolve_path("")),
            "WORKSPACE_INPUT_DIR": str(self._workspace.resolve_path("", "input")),
            "WORKSPACE_TEMP_DIR": str(self._workspace.resolve_path("", "temp")),
            "WORKSPACE_DIR": str(self._workspace.workspace_dir.resolve()),
        }


@sandbox_config(
    packages=[
        "pandas>=1.3.0",
        "numpy>=1.21.0",
        "matplotlib>=3.5.0",
        "openpyxl>=3.1.0",  # required by the xlsx-financial-report skill
        "python-docx>=1.1.0",  # for .docx generation; skill lands in #1640
    ],
    exec_timeout=get_python_executor_timeout_seconds,
)
class PythonExecutorToolForBasic(PythonExecutorTool):
    """Python executor tool with CODE_EXECUTION category."""

    category = ToolCategory.CODE_EXECUTION

    @property
    def name(self) -> str:
        return "execute_python_code"


def get_python_executor_tool(info: Optional[dict[str, Any]] = None) -> FunctionTool:
    """
    Create a workspace-bound Python executor tool.

    Args:
        info: Dictionary containing workspace information

    Returns:
        A Python executor tool bound to the specified workspace
    """
    # Extract workspace from info if provided
    workspace = None
    if info and "workspace" in info:
        workspace = (
            info["workspace"] if isinstance(info["workspace"], TaskWorkspace) else None
        )

    # Create workspace-bound Python executor
    executor = PythonExecutorTool(workspace=workspace)

    # Wrap as LangChain tool
    def execute_python_code(code: str, capture_output: bool = True) -> Dict[str, Any]:
        result: Dict[str, Any] = executor.run_json_sync(
            {"code": code, "capture_output": capture_output}
        )
        return result

    return PythonExecutorFunctionTool(
        execute_python_code, description=executor.description
    )


def create_python_executor_tool(workspace: TaskWorkspace) -> AbstractBaseTool:
    """Create Python executor tool bound to workspace"""
    return PythonExecutorTool(workspace)
