"""Agent-level LLM call settings stored as flat columns on ``agents``.

``tool_choice`` is the way an agent asks the model to call tools:

- ``"required"``: the model must call a tool on every turn (the platform's
  default behaviour for ReAct loops).
- ``"auto"``: the model decides; it may answer in plain text.
- ``None`` (SQL NULL): no agent-level preference, which behaves exactly as
  before the column existed.

``"default"`` is the API spelling for "clear the setting"; it is normalized to
``None`` before anything is stored, so it never reaches the database.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

TOOL_CHOICES: tuple[str, ...] = ("required", "auto")

_FIELD_VALUES: dict[str, tuple[str, ...]] = {"tool_choice": TOOL_CHOICES}

# API spelling that restores the default (stored as NULL).
_DEFAULT_SPELLING = "default"


class AgentLLMSettingsError(ValueError):
    """A write supplied a value that is not a valid agent LLM setting."""


def normalize_agent_llm_field(name: str, value: object) -> str | None:
    """Return the value to store for ``name`` on a write path.

    ``"default"`` and ``None`` both mean "no preference" and come back as
    ``None`` (callers that treat ``None`` as "leave unchanged" decide that
    before calling). A valid value is returned as is. Anything else, including
    a different case (``"AUTO"``) or an empty string, raises
    :class:`AgentLLMSettingsError`.
    """
    allowed = _FIELD_VALUES.get(name)
    if allowed is None:
        raise AgentLLMSettingsError(f"Unknown agent LLM setting: {name}")
    if value is None or value == _DEFAULT_SPELLING:
        return None
    if isinstance(value, str) and value in allowed:
        return value
    raise AgentLLMSettingsError(
        f"Invalid {name}: {value!r}; expected one of "
        f"{', '.join(allowed)} or {_DEFAULT_SPELLING!r}"
    )


def read_agent_llm_field(name: str, raw: object, *, agent_id: Any = None) -> str | None:
    """Return the stored value of ``name`` for runtime and response use.

    A valid value is returned as is and ``None`` stays ``None``. A stored
    value outside the allowed set (a hand-edited row) reads as ``None`` so the
    agent behaves as if it had no preference; the bad value is logged with
    the agent id.
    """
    allowed = _FIELD_VALUES.get(name)
    if allowed is None:
        raise AgentLLMSettingsError(f"Unknown agent LLM setting: {name}")
    if raw is None:
        return None
    if isinstance(raw, str) and raw in allowed:
        return raw
    logger.warning("Ignoring invalid %s %r stored on agent %s", name, raw, agent_id)
    return None
