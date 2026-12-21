"""An agent without ``tool_choice`` hashes as before; a set value changes it."""

from __future__ import annotations

from types import SimpleNamespace

from xagent.web.services.workforce_snapshot import (
    compute_workforce_config_fingerprint,
)

# Digest from before the setting existed, for the workforce built below.
_BASELINE_DIGEST = "afb57c1b112a47948aaf2472eead35adb24076143d298c54ee577811d9b79b13"


def _agent(agent_id: int, tool_choice: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        id=agent_id,
        instructions="Be useful.",
        execution_mode="balanced",
        models={"general": 3},
        knowledge_bases=["b", "a"],
        skills=["s"],
        tool_categories=["web_search"],
        tool_choice=tool_choice,
        reasoning_effort=None,
    )


def _fingerprint(manager_choice: str | None, worker_choice: str | None) -> str:
    workforce = SimpleNamespace(id=5, name="WF")
    worker = SimpleNamespace(
        id=1,
        agent_id=11,
        alias="w",
        assignment_instructions="do",
        agent=_agent(11, worker_choice),
    )
    return compute_workforce_config_fingerprint(
        workforce, _agent(10, manager_choice), [worker]
    )


def test_agents_without_the_setting_hash_as_before() -> None:
    assert _fingerprint(None, None) == _BASELINE_DIGEST


def test_a_set_value_changes_the_fingerprint() -> None:
    assert _fingerprint("auto", None) != _BASELINE_DIGEST
    assert _fingerprint(None, "auto") != _BASELINE_DIGEST
