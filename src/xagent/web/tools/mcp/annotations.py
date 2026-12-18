"""Shared read/write declarations for the builtin MCP servers' tools.

Pick one per tool by what the provider does when the same call is repeated:

- ``READ_ONLY``: the provider's data does not change. Writing a file into the
  task workspace still counts as read-only.
- ``ADDITIVE_WRITE``: only adds (create, comment, append, upload, send); a
  repeat adds a second record.
- ``OVERWRITING_WRITE``: sets or removes what is there (update, rename, delete);
  a repeat changes nothing further.
- ``MOVING_WRITE``: edits or removes existing content and a repeat compounds
  (status transitions, replace or delete by position, batch edits).

A tool that reads for some arguments and writes for others needs a write
declaration, which suppresses its repeats; split the read into its own tool.

``idempotentHint=False`` (additive, moving) enrolls the tool in the ReAct
same-turn duplicate-write guard, which answers an identical repeat with the
first result instead of running it. A call that returns ``{"status": "error"}``
is reclassified as failed only for ``READ_ONLY`` and ``OVERWRITING_WRITE``
tools, since a non-idempotent write may have gone through before the error.
"""

from mcp.types import ToolAnnotations

READ_ONLY = ToolAnnotations(readOnlyHint=True)
ADDITIVE_WRITE = ToolAnnotations(destructiveHint=False, idempotentHint=False)
MOVING_WRITE = ToolAnnotations(destructiveHint=True, idempotentHint=False)
OVERWRITING_WRITE = ToolAnnotations(destructiveHint=True, idempotentHint=True)
