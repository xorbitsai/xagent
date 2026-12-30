"""``show_visualization``: show user-requested bar/table views of supplied data.

Offered only when the host enabled visualizations. The tool uses the bound
per-call visualization context to send a server-attributed message and never
calls connectors itself.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any, Type

from pydantic import BaseModel, ValidationError

from ....agent.checkpoint import ExecutionEventPersistenceError
from ....agent.visualization import (
    VISUALIZATION_TOOL_NAME,
    VisualizationSpec,
    current_visualization_context,
    visualization_metadata,
)
from .base import AbstractBaseTool, ToolCategory, ToolVisibility
from .config import BaseToolConfig
from .factory import register_tool

_INVALID_ARGUMENTS = (
    "Invalid visualization arguments. Provide only title, columns, rows, and "
    "views matching the visualization schema."
)
_NOT_AVAILABLE = (
    "Visualization is not available in this context. Answer in text instead."
)
_NO_IDENTITY = (
    "Visualization cannot be shown without a stable tool attempt or invocation "
    "identity. Answer in text instead."
)
_BLOCKED = (
    "The visualization was blocked by policy and was not shown. Do not repeat or "
    "retry the blocked content."
)
_NOT_DISPLAYED = (
    "The visualization was not shown because this run cannot display it. "
    "Answer in text instead."
)
_PAYLOAD_TOO_LARGE = (
    "The visualization payload could not be sent because it is invalid or exceeds "
    "32 KiB. Reduce the number of rows or columns and call the tool again."
)
_DELIVERY_FAILED = "The visualization could not be shown. Answer in text instead."
_SAFE_PATH_PARTS = frozenset(
    {"title", "columns", "rows", "views", "key", "label", "type", "x", "y"}
)
_MAX_INVALID_PATHS = 3


def _error(message: str) -> dict[str, Any]:
    return {"success": False, "shown": False, "error": message}


def _safe_error_path(loc: Any) -> str | None:
    if not isinstance(loc, (list, tuple)) or not loc:
        return None
    parts: list[str] = []
    for part in loc:
        if isinstance(part, bool):
            return None
        if isinstance(part, int) and part >= 0:
            parts.append(str(part))
        elif isinstance(part, str) and part in _SAFE_PATH_PARTS:
            parts.append(part)
        else:
            return None
    return ".".join(parts)


def _invalid_arguments(exc: ValidationError) -> dict[str, Any]:
    paths: list[str] = []
    for error in exc.errors():
        path = _safe_error_path(error.get("loc"))
        if path is not None and path not in paths:
            paths.append(path)
            if len(paths) == _MAX_INVALID_PATHS:
                break
    detail = f" Invalid fields: {', '.join(paths)}." if paths else ""
    return _error(f"{_INVALID_ARGUMENTS}{detail}")


def _has_stable_identity(message_source: Mapping[str, Any]) -> bool:
    for key in ("tool_attempt_id", "invocation_id"):
        value = message_source.get(key)
        if isinstance(value, str) and value.strip():
            return True
    return False


def _result_payload(sent: Any) -> dict[str, Any]:
    metadata = visualization_metadata(sent)
    if metadata is None:
        return _error(_BLOCKED)
    if sent.get("shown") is not True:
        return _error(_NOT_DISPLAYED)
    return {
        "success": True,
        "shown": True,
        "id": metadata["visualization"]["id"],
    }


class ShowVisualizationTool(AbstractBaseTool):
    category = ToolCategory.BASIC

    def __init__(self) -> None:
        self._visibility = ToolVisibility.PUBLIC

    @property
    def name(self) -> str:
        return VISUALIZATION_TOOL_NAME

    @property
    def description(self) -> str:
        return (
            "Show the user an in-chat visualization of data the user supplied "
            "or that tools returned. Use a bar view for trends, series over "
            "time (such as values per day), or comparisons by category even "
            "when the user does not call it a chart, and use a table view when "
            "the user asks for row-level detail. Respect the user's requested "
            "format and combine views only when the user asks for them; if the "
            "user asks for text only, do not call this tool. For a bar view, x "
            "must be a string or date column and y an integer or number column; "
            "both are column keys, not labels. Date column values must use "
            "YYYY-MM-DD (use a string column for display labels). Use only "
            "supplied or tool-retrieved data and never invent values. If the "
            "data needed for the requested view is missing, ask the user for it "
            "instead of calling this tool. Only use simulated values for an "
            "explicit demo request, and clearly label them as simulated. Do not "
            "repeat a visualization after it has been shown; this tool only "
            "displays the visualization and does not complete the task."
        )

    def args_type(self) -> Type[BaseModel]:
        return VisualizationSpec

    def return_type(self) -> Type[BaseModel]:
        return BaseModel

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        raise NotImplementedError("show_visualization is async only")

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        try:
            raw_args = args if isinstance(args, dict) else dict(args)
            parsed = VisualizationSpec.model_validate(raw_args)
        except ValidationError as exc:
            return _invalid_arguments(exc)
        except (TypeError, ValueError):
            return _error(_INVALID_ARGUMENTS)
        context = current_visualization_context()
        if context is None or not callable(context.send_visualization):
            return _error(_NOT_AVAILABLE)
        if not isinstance(context.message_source, Mapping) or not _has_stable_identity(
            context.message_source
        ):
            return _error(_NO_IDENTITY)
        try:
            sent = await context.send_visualization(
                parsed,
                message_source=dict(context.message_source),
            )
        except asyncio.CancelledError:
            raise
        except ExecutionEventPersistenceError:
            raise
        except ValidationError:
            return _error(_PAYLOAD_TOO_LARGE)
        except Exception:
            return _error(_DELIVERY_FAILED)
        return _result_payload(sent)


@register_tool(selection_gate="intrinsic")
async def create_visualization_tool(config: BaseToolConfig) -> list[AbstractBaseTool]:
    """Offer the tool only when the host enabled visualizations."""
    get_visualization_enabled = getattr(config, "get_visualization_enabled", None)
    if callable(get_visualization_enabled) and get_visualization_enabled() is True:
        return [ShowVisualizationTool()]
    return []
