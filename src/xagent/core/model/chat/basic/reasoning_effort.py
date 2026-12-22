"""Reasoning settings shared by the model clients."""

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


def is_deepseek_model_name(model_name: str) -> bool:
    """Whether a model name names a DeepSeek model on any path segment.

    Covers bare names (``deepseek-v4.1-flash``) and vendor-prefixed ones
    (``deepseek-ai/DeepSeek-V3``, ``accounts/x/models/deepseek-v3``).
    """
    slug = model_name.strip().split(":", 1)[0]
    return any(part.lower().startswith("deepseek") for part in slug.split("/"))
