"""Tool visibility based on whether a runtime can deliver messages."""

from __future__ import annotations

from typing import Any

from ..visualization import VISUALIZATION_TOOL_NAME


def _tool_name(tool: Any) -> str | None:
    if isinstance(tool, dict):
        function = tool.get("function")
        if isinstance(function, dict) and function.get("name"):
            return str(function["name"])
        if tool.get("name"):
            return str(tool["name"])
        return None
    metadata = getattr(tool, "metadata", None)
    if metadata is not None and getattr(metadata, "name", None):
        return str(metadata.name)
    if getattr(tool, "name", None):
        return str(tool.name)
    if getattr(tool, "__name__", None):
        return str(tool.__name__)
    return None


def filter_tools_for_runtime(tools: list[Any], runtime: Any) -> list[Any]:
    """Return the tools visible to ``runtime`` without mutating ``tools``.

    A runtime that cannot deliver messages (for example a delegated sub-agent)
    must neither advertise nor execute ``show_visualization``: the message it
    emits would never reach the user. When the runtime can deliver, the input
    list is returned unchanged.
    """
    if getattr(runtime, "delivers_messages", False):
        return tools
    return [tool for tool in tools if _tool_name(tool) != VISUALIZATION_TOOL_NAME]
