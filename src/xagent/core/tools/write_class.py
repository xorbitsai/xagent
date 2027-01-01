"""Classify one tool call as a possible external write or a read.

The class is recorded on the call's ``tool_execution_start`` trace event. It
is an observation only: nothing here allows, blocks, orders or retries a call.

"Write" covers every call that is not known to be a read, so a consumer that
needs to know whether a run may have changed external data must treat anything
other than an exact ``read``, including a missing value, as a write. A read
is not a security fact: an MCP tool is a read because its server said so.

Changes to the task's own workspace are not external writes. A browser action
that can change a page is one, whatever the page does with it; opening, reading
and capturing a page is not. By convention, code execution is not an external
write either, even though it can change external data.
"""

from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any

from ..file_ref import WORKSPACE_OUTPUT_FILES_TOOL_NAME
from .adapters.vibe.base import AbstractBaseTool, ToolCategory
from .tool_result_spill import SPILL_READ_TOOL_NAME

logger = logging.getLogger(__name__)

# Recorded beside the class. Raise it whenever the rules or the table below
# change the class of any call, so that stored events stay interpretable.
WRITE_CLASS_VERSION = 1


class WriteClass(str, Enum):
    READ = "read"
    WRITE = "write"
    # The call could not be classified, for example because no tool has its
    # name. Consumers must treat it as a write.
    UNKNOWN = "unknown"


_API_CALL_TOOL_NAME = "api_call"
_API_CALL_READ_METHODS = frozenset({"GET", "HEAD"})

# Tools whose class depends on the file their arguments name, with the argument
# that names it. The edits also accept a file id.
_WORKSPACE_FILE_ARGS = {
    "append_file": "file_path",
    "delete_file": "file_path",
    "edit_file": "file_path",
    "find_and_replace": "file_path",
    "ssh_download": "local_path",
}
# The same, with relative paths taken from the workspace's output directory.
_OUTPUT_FILE_ARGS = {
    "fetch_skill_file": "dest",
    "pack_pptx": "output_path",
}

# The other built-in tools by name, apart from ``api_call``, whose class depends
# on the HTTP method. A built-in tool that is not listed is a write. Names whose
# constants live in ``core.agent`` are spelled out: that package imports this
# module, so importing it here would be circular.
_BUILTIN_TOOL_CLASSES: Mapping[str, WriteClass] = {
    **dict.fromkeys(
        (
            # Browser actions that can change a page. ``computer`` also observes, but
            # is not split by its arguments.
            "browser_click",
            "browser_evaluate",
            "browser_fill",
            "browser_select_option",
            "computer",
            # Takes a directory, like ``unpack_pptx``; not split by it.
            "clean_pptx",
            "clone_tts_voice",
            "create_agent",
            "create_knowledge_base_from_file",
            "create_knowledge_base_from_url",
            "delete_memory",
            "delete_tts_voice",
            "execute_sql_query",
            "forget_all_my_memories",
            "ssh_execute",
            "ssh_upload",
            "store_memory",
            "unpack_pptx",
            "update_agent",
            "update_memory",
        ),
        WriteClass.WRITE,
    ),
    **dict.fromkeys(
        (
            # Web
            "download_web_asset",
            "exa_web_search",
            "fetch_web_content",
            "web_search",
            "zhipu_web_search",
            # Databases, remote hosts, agents and knowledge bases
            "document_parse",
            "find_app_connection",
            "get_database_type",
            "knowledge_search",
            "list_agents",
            "list_available_skills",
            "list_knowledge_bases",
            "list_tool_categories",
            "ssh_list_targets",
            # Media
            "detect_objects",
            "edit_image",
            "generate_image",
            "generate_music",
            "generate_sound_effect",
            "generate_video",
            "list_audio_models",
            "list_image_models",
            "list_tts_voices",
            "list_video_models",
            "synthesize_speech",
            "synthesize_speech_json",
            "transcribe_audio",
            "understand_media",
            # Files in the task's own workspace
            SPILL_READ_TOOL_NAME,
            WORKSPACE_OUTPUT_FILES_TOOL_NAME,
            "analyze_uploaded_file",
            "create_directory",
            "file_exists",
            "get_file_context",
            "get_file_info",
            "list_all_user_files",
            "list_files",
            "list_uploaded_files",
            "prepare_html_asset",
            "read_csv_file",
            "read_file",
            "read_json_file",
            "read_pptx",
            "render_pptx_to_images",
            "write_csv_file",
            "write_file",
            "write_json_file",
            # Skills, the run's own context, and local helpers
            "get_current_time",
            "list_skill_docs",
            "load_skill",
            "load_tools",
            "read_skill_doc",
            "search_memory",
            "show_result_card",
            "show_visualization",
            "translate_json",
            "validate_local_time",
            # Browser
            "browser_close",
            "browser_extract_text",
            "browser_list_sessions",
            "browser_navigate",
            "browser_pdf",
            "browser_screenshot",
            "browser_wait_for_selector",
            # Code execution
            "command_executor",
            "execute_command",
            "execute_javascript_code",
            "execute_python_code",
            "javascript_executor",
            "python_executor",
        ),
        WriteClass.READ,
    ),
}


def classify_tool_call(tool: Any | None, args: Any) -> WriteClass:
    """Return the class of calling ``tool`` with ``args``. Never raises.

    ``tool`` is ``None`` when the called name matches no tool. ``args`` must be
    the arguments the call runs with, not a copy redacted for display.
    """
    if tool is None:
        return WriteClass.UNKNOWN
    try:
        return _classify(tool, args)
    except Exception as exc:  # noqa: BLE001 - an observation must not fail the call
        logger.warning("Could not classify a tool call: %s", type(exc).__name__)
        return WriteClass.UNKNOWN


def _classify(tool: Any, args: Any) -> WriteClass:
    # Tools built for one run, such as ``load_skill``, have no metadata. The
    # static lookup keeps a property that fails from looking like a missing one:
    # connector tools always define metadata, so none of them gets here.
    if inspect.getattr_static(tool, "metadata", None) is None:
        name = str(getattr(tool, "name", ""))
        return _BUILTIN_TOOL_CLASSES.get(name, WriteClass.WRITE)

    # Read through metadata: tool wrappers forward it, but not every attribute
    # of the tool they wrap.
    try:
        metadata = tool.metadata
        name = metadata.name
        category = getattr(metadata, "category", None)
        mcp_write_hint = getattr(metadata, "mcp_write_hint", None)
    except Exception:  # noqa: BLE001 - a tool that cannot describe itself
        return WriteClass.WRITE

    # Connector tools choose their own names, so they are decided before any
    # name is looked up.
    if mcp_write_hint is not None or category == ToolCategory.MCP:
        # Lazy: the MCP adapter is heavy, and only MCP tools need it.
        from .adapters.vibe.mcp_adapter import MCPWriteHint

        if mcp_write_hint == MCPWriteHint.READ_ONLY.value:
            return WriteClass.READ
        return WriteClass.WRITE
    if category == ToolCategory.OTHER:
        # User-defined Custom API tools.
        return WriteClass.WRITE
    if category == ToolCategory.AGENT and _is_delegation_tool(tool):
        # The delegated agent's own calls are recorded as its own events.
        return WriteClass.READ

    if name == _API_CALL_TOOL_NAME:
        method = args.get("method") if isinstance(args, Mapping) else None
        if isinstance(method, str) and method.upper() in _API_CALL_READ_METHODS:
            return WriteClass.READ
        return WriteClass.WRITE
    if name in _WORKSPACE_FILE_ARGS or name in _OUTPUT_FILE_ARGS:
        try:
            inside = _targets_workspace(_unwrapped(tool), name, args)
        except Exception:  # noqa: BLE001 - a target that cannot be read
            inside = False
        return WriteClass.READ if inside else WriteClass.WRITE
    return _BUILTIN_TOOL_CLASSES.get(name, WriteClass.WRITE)


def _targets_workspace(tool: Any, name: str, args: Any) -> bool:
    """Whether the file the call writes is in the task's workspace.

    Decided from the arguments alone, without the file system or a database.
    What they do not settle is answered with False.
    """
    # A function tool wraps a method of the object that holds the workspace.
    owner = getattr(getattr(tool, "func", None), "__self__", tool)
    workspace = getattr(owner, "workspace", None) or getattr(owner, "_workspace", None)
    if workspace is None:
        return False

    if name in _OUTPUT_FILE_ARGS:
        target = args.get(_OUTPUT_FILE_ARGS[name])
        if target is None:
            # A fetched file keeps its own name in the output directory.
            return name == "fetch_skill_file"
        path = Path(os.path.normpath(target))
        return not path.is_absolute() and path.parts[:1] != ("..",)

    target = args[_WORKSPACE_FILE_ARGS[name]].strip()
    path = Path(target)
    return (
        not workspace.allowed_external_dirs
        and not target.startswith("file:")
        # An absolute path is not compared with the workspace.
        and not path.is_absolute()
        # A bare name without an extension may be a file id.
        and (len(path.parts) > 1 or bool(path.suffix))
    )


def _unwrapped(tool: Any) -> Any:
    """The tool under any wrappers, which keep it in ``_target``."""
    while isinstance(target := getattr(tool, "_target", None), AbstractBaseTool):
        tool = target
    return tool


def _is_delegation_tool(tool: Any) -> bool:
    """Whether ``tool``, under any wrappers, delegates to a local agent.

    Other tools of the agent category do not qualify: an external A2A agent
    may write, and its calls are not recorded here.
    """
    # Lazy: the agent tool imports the agent runtime, which imports this module.
    from .adapters.vibe.agent_tool import AgentTool

    return isinstance(_unwrapped(tool), AgentTool)
