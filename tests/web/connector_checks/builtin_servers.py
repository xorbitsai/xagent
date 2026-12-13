"""The in-repo builtin MCP servers and the tools each one registers."""

from __future__ import annotations

import asyncio
import importlib
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import Tool


def module_name(row: dict[str, Any]) -> str | None:
    """The in-repo server module of a ``python -m`` connector, else None."""
    launch = row["launch_config"]
    args = launch.get("args") or []
    if launch.get("command") == "python" and len(args) == 2 and args[0] == "-m":
        return str(args[1])
    return None


def registered_tools(name: str) -> list[Tool]:
    module = importlib.import_module(name)
    server = getattr(module, "mcp", None)
    if server is not None and hasattr(server, "list_tools"):
        tools = list(asyncio.run(server.list_tools()))
    else:
        # The low-level Server modules (linkedin) expose the handler directly.
        tools = list(asyncio.run(module.list_tools()))
    # zoom offers its meeting-write tool only when a deployment switch is on;
    # callers see it whether or not this process does.
    register_gated = getattr(module, "_register_meeting_write_tools", None)
    if register_gated is not None:
        gated = FastMCP(f"{name}-gated")
        register_gated(gated)
        seen = {tool.name for tool in tools}
        tools += [t for t in asyncio.run(gated.list_tools()) if t.name not in seen]
    return tools
