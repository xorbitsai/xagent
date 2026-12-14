"""Remove NUL characters from a model's tool-call arguments.

Some models emit the JSON escape ``\\u0000`` inside tool-call arguments where
a quote or an underscore belongs (``\\u0000medium\\u0000``,
``assign\\u0000pay\\u0000group``). ``json.loads`` decodes it to a literal NUL
that nothing downstream accepts: an MCP server may reject the call outright,
and a ``final_answer`` carrying one fails the task when its output is saved,
because PostgreSQL text cannot hold NUL (#4178).

The characters are deleted, not replaced with U+FFFD as
``web/utils/json_payload_sanitizer.py`` does for trace payloads. A trace keeps
the mangling visible for whoever reads it later; tool arguments leave this
process, and a replacement character would be written into the tool's own
records. A stray NUL most often stands in for a quote, so deleting it gives
back the value the model meant. Where it stood for an underscore the value
stays wrong either way, and the tool reports it like any other bad argument.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_NUL = "\x00"


def strip_nul_from_tool_arguments(
    arguments: dict[str, Any], *, tool_name: str | None
) -> dict[str, Any]:
    """Return ``arguments`` with NUL removed from every string, keys included.

    Arguments without NUL come back as the same object. When two keys become
    equal once their NUL is removed, the later one wins, as with duplicate keys
    in ``json.loads``. The warning names the tool but never the values, which
    can carry user data.
    """

    try:
        cleaned: dict[str, Any] = _without_nul(arguments)
    except RecursionError:
        # Nesting deep enough to exhaust the stack here is pathological, and
        # failing the whole model turn over it would be worse than passing the
        # arguments on as they came, which is what happened before this check.
        logger.warning(
            "Tool call %s has arguments nested too deeply to check for NUL "
            "characters; passing them on unchecked.",
            tool_name or "<unknown>",
        )
        return arguments
    if cleaned is arguments:
        return arguments
    logger.warning(
        "Tool call %s had NUL characters in its arguments; removed them.",
        tool_name or "<unknown>",
    )
    return cleaned


def _without_nul(value: Any) -> Any:
    """Return ``value`` without NUL, or ``value`` itself when it has none."""

    if isinstance(value, str):
        return value.replace(_NUL, "") if _NUL in value else value
    if isinstance(value, dict):
        items = [(_without_nul(key), _without_nul(item)) for key, item in value.items()]
        if all(
            new_key is key and new_item is item
            for (new_key, new_item), (key, item) in zip(items, value.items())
        ):
            return value
        return dict(items)
    if isinstance(value, list):
        elements = [_without_nul(element) for element in value]
        if all(new is old for new, old in zip(elements, value)):
            return value
        return elements
    return value
