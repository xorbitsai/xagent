"""Shared names of a result turn.

A result turn is a turn whose user message hands the results of background work
to the agent. The message reaches the model but is not displayed. These names
are defined once so that every place that refers to such a turn agrees.
"""

from __future__ import annotations

from typing import Any, Final, Mapping

from .message_metadata import DISPLAY_NONE

RESULT_TURN_PREFIX: Final = "subagent-batch:"
"""Turn id prefix of a result turn.

A client can choose a turn id but not message metadata, so the prefix alone does
not prove that the server opened the turn. :func:`is_result_turn` checks both, and
no user row is stored where they disagree.
"""

RESULT_MESSAGE_METADATA: Final[Mapping[str, str]] = {
    "display": DISPLAY_NONE,
    "kind": "subagent_results",
}
"""Server metadata stored on a result turn's user message."""


class ReservedTurnIdError(ValueError):
    """A turn id and its message metadata disagree on whether it is a result turn."""


def is_result_turn(turn_id: str | None, metadata: Mapping[str, Any] | None) -> bool:
    """Whether a user message with this turn id and metadata opens a result turn.

    Raises :class:`ReservedTurnIdError` when only one of the two says so.
    """
    reserved = turn_id is not None and turn_id.startswith(RESULT_TURN_PREFIX)
    from_server = (metadata or {}).get("kind") == RESULT_MESSAGE_METADATA["kind"]
    if reserved != from_server:
        raise ReservedTurnIdError(
            f"Turn ids starting with '{RESULT_TURN_PREFIX}' are reserved for "
            "result turns"
        )
    return reserved
