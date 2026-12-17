"""A save sent again after its answer was lost is not a conflict with itself."""

from __future__ import annotations

from typing import Any

import pytest

from xagent.web.services.agent_versions import VERSIONED_FIELDS

from .test_agent_save_conflict_api import (  # noqa: F401  (autouse)
    CONFLICT_BODY,
    _detail,
    _owner_with_agent,
    _put,
    _reset_policy_and_scope,
    _versions,
)

pytestmark = pytest.mark.usefixtures("_test_db")

FULL: dict[str, Any] = {
    "instructions": "mine",
    "execution_mode": "balanced",
    "prompt_context_fields": [],
    "suggested_prompts": ["hi"],
    "skills": ["b", "a"],
    "models": {"general": None, "small_fast": None, "visual": None, "compact": None},
    "knowledge_bases": [],
    "tool_categories": ["basic", "agent"],
    "tool_choice": "default",
    "reasoning_effort": "default",
}
DIFFERENT: dict[str, Any] = {
    "instructions": "other",
    "execution_mode": "think",
    "prompt_context_fields": [{"name": "city", "max_length": 20}],
    "suggested_prompts": ["hi", "there"],
    "skills": ["a"],
    "models": {"general": 7},
    "knowledge_bases": ["docs"],
    "tool_categories": ["basic", "agent", "knowledge"],
    "tool_choice": "auto",
    "reasoning_effort": "off",
}


def test_the_tables_cover_every_versioned_field() -> None:
    assert set(FULL) == set(DIFFERENT) == set(VERSIONED_FIELDS)


def test_a_save_sent_twice_succeeds_twice_and_records_one_version() -> None:
    bob, agent_id = _owner_with_agent(3)

    first = _put(bob, agent_id, **FULL, name="Mine", base_version_no=3)
    again = _put(bob, agent_id, **FULL, name="Mine", base_version_no=3)

    assert [first.status_code, again.status_code] == [200, 200], again.text
    assert first.json()["current_version_no"] == 4
    assert again.json()["current_version_no"] == 4
    assert _versions(bob, agent_id)[-1] == (4, "save")
    assert (
        _put(bob, agent_id, **{**FULL, "instructions": "next"}, base_version_no=4)
    ).status_code == 200


def test_a_resend_that_arrives_after_someone_elses_save_is_409() -> None:
    bob, agent_id = _owner_with_agent(3)
    assert _put(bob, agent_id, **FULL, base_version_no=3).status_code == 200
    assert _put(bob, agent_id, instructions="theirs").status_code == 200

    late = _put(bob, agent_id, **FULL, base_version_no=3)

    assert late.status_code == 409
    assert late.json()["detail"] == {**CONFLICT_BODY, "current_version_no": 5}
    assert _detail(bob, agent_id)["instructions"] == "theirs"


@pytest.mark.parametrize("field", VERSIONED_FIELDS)
@pytest.mark.parametrize("how", ["differs", "omitted"])
def test_a_stale_save_must_restate_every_versioned_field(field: str, how: str) -> None:
    bob, agent_id = _owner_with_agent(3)
    assert _put(bob, agent_id, **FULL, base_version_no=3).status_code == 200
    body = dict(FULL)
    if how == "differs":
        body[field] = DIFFERENT[field]
    else:
        del body[field]
    before = _detail(bob, agent_id)

    stale = _put(bob, agent_id, **body, base_version_no=3)

    assert stale.status_code == 409, stale.text
    assert _detail(bob, agent_id) == before


def test_a_base_above_the_newest_version_is_409_even_with_the_current_content() -> None:
    bob, agent_id = _owner_with_agent(3)
    assert _put(bob, agent_id, **FULL, base_version_no=3).status_code == 200

    assert _put(bob, agent_id, **FULL, base_version_no=9).status_code == 409


def test_the_locked_check_accepts_a_resend_that_overlapped_the_first_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.web.services.agent_store import AgentStore

    bob, agent_id = _owner_with_agent(3)
    assert _put(bob, agent_id, **FULL, base_version_no=3).status_code == 200
    # The early check ran before the first save committed.
    monkeypatch.setattr(AgentStore, "check_save_base", lambda *_a, **_k: 3)

    again = _put(bob, agent_id, **FULL, base_version_no=3)

    assert again.status_code == 200, again.text
    assert again.json()["current_version_no"] == 4


def test_a_category_the_save_drops_is_dropped_before_comparing() -> None:
    from xagent.web.services.agent_store import AGENT_CONFIG_UNASSIGNABLE_CATEGORIES

    bob, agent_id = _owner_with_agent(3)
    dropped = sorted(AGENT_CONFIG_UNASSIGNABLE_CATEGORIES)[0]
    body = {**FULL, "tool_categories": ["basic", dropped]}

    codes = [_put(bob, agent_id, **body, base_version_no=3).status_code for _ in "ab"]

    assert codes == [200, 200]
