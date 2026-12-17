"""The agent-level reasoning effort a model request can carry."""

from __future__ import annotations

from typing import Any, Dict, Optional

# ``off`` asks for no reasoning; the others ask for that much of it.
REASONING_EFFORTS: tuple[str, ...] = ("off", "low", "medium", "high")

# The kwarg that carries the agent's setting to a model. It is separate from
# the provider's own ``reasoning_effort`` kwarg, which callers set and models
# pass through untouched.
AGENT_REASONING_EFFORT_KWARG = "agent_reasoning_effort"


def pop_agent_reasoning_effort(kwargs: Dict[str, Any]) -> Optional[str]:
    """Remove the agent-level effort from ``kwargs`` and return it if valid.

    The key is always removed so it never reaches a provider request. A value
    that is not one of ``REASONING_EFFORTS`` is dropped and ``None`` returned.
    A caller's ``reasoning_effort`` is never read or changed here.
    """
    effort = kwargs.pop(AGENT_REASONING_EFFORT_KWARG, None)
    if isinstance(effort, str) and effort in REASONING_EFFORTS:
        return effort
    return None
