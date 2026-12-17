"""An agent without ``reasoning_effort`` hashes as before; a set value changes
it."""

from __future__ import annotations

from types import SimpleNamespace

from xagent.web.services.workforce_snapshot import (
    compute_workforce_config_fingerprint,
)

from .test_workforce_fingerprint_tool_choice import _BASELINE_DIGEST


def _agent(agent_id: int, effort: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        id=agent_id,
        instructions="Be useful.",
        execution_mode="balanced",
        models={"general": 3},
        knowledge_bases=["b", "a"],
        skills=["s"],
        tool_categories=["web_search"],
        tool_choice=None,
        reasoning_effort=effort,
    )


def _fingerprint(manager_effort: str | None, worker_effort: str | None) -> str:
    workforce = SimpleNamespace(id=5, name="WF")
    worker = SimpleNamespace(
        id=1,
        agent_id=11,
        alias="w",
        assignment_instructions="do",
        agent=_agent(11, worker_effort),
    )
    return compute_workforce_config_fingerprint(
        workforce, _agent(10, manager_effort), [worker]
    )


def test_agents_without_the_setting_hash_as_before() -> None:
    assert _fingerprint(None, None) == _BASELINE_DIGEST


def test_a_set_value_changes_the_fingerprint() -> None:
    assert _fingerprint("off", None) != _BASELINE_DIGEST
    assert _fingerprint(None, "high") != _BASELINE_DIGEST
