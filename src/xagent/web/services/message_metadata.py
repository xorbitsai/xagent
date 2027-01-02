"""Server-set metadata attached to one user chat message.

A host settles a waiting interaction by appending a message flagged
``{"display": "none", "kind": ..., "interaction_id": ...}`` (see
``task_interaction_settle``). Clients and server-derived surfaces treat such a
message as plumbing rather than conversation. ``display`` says how a message is
shown (result cards use ``"result_card"``); ``"none"`` means not displayed. It
does not hide the message from the model (``Message.hidden`` is the "not sent to
the model" flag, a different thing): the text still reaches the model, still
passes input review and still resumes the waiting run. It only affects display,
titles, search and the task's last input.

Only server code can set this metadata: a client chat frame cannot carry it.
"""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy import func
from sqlalchemy.sql.elements import ColumnElement

DISPLAY_NONE = "none"
_KIND_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,63}")
_INTERACTION_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")


def is_valid_metadata_kind(kind: Any) -> bool:
    """A lowercase identifier of at most 64 characters."""
    return isinstance(kind, str) and _KIND_PATTERN.fullmatch(kind) is not None


def is_valid_interaction_id(interaction_id: Any) -> bool:
    """At most 64 characters of ``[A-Za-z0-9_-]``."""
    return (
        isinstance(interaction_id, str)
        and _INTERACTION_ID_PATTERN.fullmatch(interaction_id) is not None
    )


def validate_server_message_metadata(raw: Any) -> dict[str, Any] | None:
    """Return ``raw`` if it is well-formed server metadata, ``None`` if absent.

    Raises ``ValueError`` for anything else: this value is set by server code,
    so a malformed one is a bug to surface, not input to clean up.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("message metadata must be an object")
    unknown = set(raw) - {"display", "kind", "interaction_id"}
    if unknown:
        raise ValueError(f"unsupported message metadata keys: {sorted(unknown)}")
    result: dict[str, Any] = {}
    if "kind" in raw:
        if not is_valid_metadata_kind(raw["kind"]):
            raise ValueError("message metadata kind is not a valid identifier")
        result["kind"] = raw["kind"]
    if "interaction_id" in raw:
        if not is_valid_interaction_id(raw["interaction_id"]):
            raise ValueError("message metadata interaction_id is not valid")
        result["interaction_id"] = raw["interaction_id"]
    if "display" in raw:
        if raw["display"] != DISPLAY_NONE or "kind" not in result:
            raise ValueError('display must be "none" and needs a kind')
        result["display"] = DISPLAY_NONE
    return result or None


def new_run_message_metadata(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    """The part of a turn's metadata that the run it starts puts on its message.

    ``interaction_id`` is left out: it says that the message settles an
    interaction the run is waiting for, and a new run is not waiting for one.
    The agent does not take a message that names an interaction as the request
    to work on.
    """
    return {
        key: value
        for key, value in (metadata or {}).items()
        if key in ("display", "kind")
    } or None


def is_display_none_metadata(metadata: Any) -> bool:
    """True only for an explicit ``display: "none"``; ``"result_card"`` is not."""
    return isinstance(metadata, dict) and metadata.get("display") == DISPLAY_NONE


def displayed_message_clause(metadata_column: Any) -> ColumnElement[bool]:
    """SQL predicate: the row's ``message_metadata`` is not ``display: "none"``.

    Compares the JSON value as text, so a malformed stored value cannot break a
    PostgreSQL read. A NULL column, a missing key or any other display value
    (for example ``"result_card"``) counts as displayed.
    """
    display = func.coalesce(metadata_column["display"].as_string(), "")
    return display != DISPLAY_NONE


def is_display_none_user_event(event_type: Any, data: Any) -> bool:
    """True for a ``user_message`` trace event that carries a display-none message."""
    return (
        event_type == "user_message"
        and isinstance(data, dict)
        and is_display_none_metadata(data.get("metadata"))
    )
