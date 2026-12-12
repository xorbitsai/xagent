"""Shared read/write declarations for the builtin MCP servers' tools."""

from mcp.types import ToolAnnotations

READ_ONLY = ToolAnnotations(readOnlyHint=True)
ADDITIVE_WRITE = ToolAnnotations(destructiveHint=False, idempotentHint=False)
MOVING_WRITE = ToolAnnotations(destructiveHint=True, idempotentHint=False)
OVERWRITING_WRITE = ToolAnnotations(destructiveHint=True, idempotentHint=True)
