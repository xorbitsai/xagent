"""Shared names of a result turn.

A result turn is a turn whose user message hands the results of background work
to the agent. The message reaches the model but is not displayed. These names
are defined once so that every place that refers to such a turn agrees.
"""

from __future__ import annotations

from typing import Final, Mapping

from .message_metadata import DISPLAY_NONE

RESULT_TURN_PREFIX: Final = "subagent-batch:"
"""Turn id prefix of a result turn.

The prefix only says where to look. It does not prove that the server opened
the turn, and whether the message is displayed is decided by the metadata on
the turn's transcript row.
"""

RESULT_MESSAGE_METADATA: Final[Mapping[str, str]] = {
    "display": DISPLAY_NONE,
    "kind": "subagent_results",
}
"""Server metadata stored on a result turn's user message."""
