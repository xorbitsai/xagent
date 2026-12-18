"""Agent-level LLM call settings stored as flat columns on ``agents``.

``tool_choice`` is the way an agent asks the model to call tools:

- ``"required"``: the model must call a tool on every turn (the platform's
  default behaviour for ReAct loops).
- ``"auto"``: the model decides; it may answer in plain text.
- ``None`` (SQL NULL): no agent-level preference, which behaves exactly as
  before the column existed.

``reasoning_effort`` is how much the model reasons before it answers:

- ``"off"``: no reasoning.
- ``"low"`` / ``"medium"`` / ``"high"``: that much reasoning. These need
  ``tool_choice="auto"``: a model rejects reasoning together with a required
  tool call (see :func:`check_agent_llm_combination`).
- ``None`` (SQL NULL): no agent-level preference.

``"default"`` is the API spelling for "clear the setting"; it is normalized to
``None`` before anything is stored, so it never reaches the database.
"""

from __future__ import annotations

import logging
from typing import Any

from ..model.chat.basic.reasoning_effort import REASONING_EFFORTS

logger = logging.getLogger(__name__)

TOOL_CHOICES: tuple[str, ...] = ("required", "auto")

_FIELD_VALUES: dict[str, tuple[str, ...]] = {
    "tool_choice": TOOL_CHOICES,
    "reasoning_effort": REASONING_EFFORTS,
}

# The reasoning efforts that cannot be sent on a turn that forces a tool call.
_REASONING_EFFORTS_NEEDING_AUTO: tuple[str, ...] = ("low", "medium", "high")

# API spelling that restores the default (stored as NULL).
_DEFAULT_SPELLING = "default"


class AgentLLMSettingsError(ValueError):
    """A write supplied a value that is not a valid agent LLM setting."""


class AgentLLMSettingsConflictError(ValueError):
    """Two settings that are each valid cannot be used together.

    Deliberately not an :class:`AgentLLMSettingsError`: callers map an invalid
    value and a conflicting pair to different responses.
    """


def check_agent_llm_combination(
    reasoning_effort: str | None, tool_choice: str | None
) -> None:
    """Raise :class:`AgentLLMSettingsConflictError` for a setting pair that
    cannot run.

    ``low`` / ``medium`` / ``high`` reasoning needs ``tool_choice`` ``auto``;
    ``required`` and NULL (which forces tool calls) conflict with it. ``off``
    and NULL reasoning never conflict. Both arguments are already normalized
    values (see :func:`normalize_agent_llm_field`, :func:`read_agent_llm_field`).
    """
    if reasoning_effort in _REASONING_EFFORTS_NEEDING_AUTO and tool_choice != "auto":
        raise AgentLLMSettingsConflictError(
            f"reasoning_effort '{reasoning_effort}' requires tool_choice 'auto'"
        )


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
