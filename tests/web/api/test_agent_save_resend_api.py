"""A save sent again after its answer was lost is not a conflict with itself."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import delete

from xagent.web.models.agent import Agent
from xagent.web.models.agent_version import AgentVersion
from xagent.web.services.agent_store import AgentStore
from xagent.web.services.agent_versions import VERSIONED_FIELDS, ConfigActor

from .conftest import _direct_db_session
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
def test_a_stale_save_that_differs_in_one_versioned_field_is_409(field: str) -> None:
    bob, agent_id = _owner_with_agent(3)
    assert _put(bob, agent_id, **FULL, base_version_no=3).status_code == 200
    before = _detail(bob, agent_id)

    stale = _put(bob, agent_id, **{**FULL, field: DIFFERENT[field]}, base_version_no=3)

    assert stale.status_code == 409, stale.text
    assert _detail(bob, agent_id) == before


@pytest.mark.parametrize("field", VERSIONED_FIELDS)
@pytest.mark.parametrize("changed_by_someone_else", [False, True])
def test_a_field_the_save_leaves_out_is_held_to_the_base_version(
    field: str, changed_by_someone_else: bool
) -> None:
    bob, agent_id = _owner_with_agent(3)
    body = {k: v for k, v in FULL.items() if k != field}
    first = _put(bob, agent_id, **body, base_version_no=3)
    assert first.status_code == 200, first.text
    if changed_by_someone_else:
        # Through the store: the API would also check that "docs" exists.
        with _direct_db_session() as db:
            assert AgentStore(db).update_agent_fields(
                first.json()["user_id"],
                agent_id,
                {field: DIFFERENT[field]},
                actor=ConfigActor.system("test"),
            )
    before = _detail(bob, agent_id)
    versions = _versions(bob, agent_id)

    again = _put(bob, agent_id, **body, base_version_no=3)

    assert again.status_code == (409 if changed_by_someone_else else 200), again.text
    assert _detail(bob, agent_id) == before
    assert _versions(bob, agent_id) == versions


@pytest.mark.parametrize("changed_by_someone_else", [False, True])
def test_resending_the_first_save_of_an_agent_without_versions(
    changed_by_someone_else: bool,
) -> None:
    bob, agent_id = _owner_with_agent(1)
    with _direct_db_session() as db:
        db.execute(delete(AgentVersion).where(AgentVersion.agent_id == agent_id))
        db.commit()
    body = {"instructions": "mine", "base_version_no": 0}
    assert _put(bob, agent_id, **body).status_code == 200
    assert _versions(bob, agent_id) == [(1, "initial"), (2, "save")]
    if changed_by_someone_else:
        assert _put(bob, agent_id, tool_choice="auto").status_code == 200

    again = _put(bob, agent_id, **body)

    assert again.status_code == (409 if changed_by_someone_else else 200), again.text
    assert len(_versions(bob, agent_id)) == (3 if changed_by_someone_else else 2)


def test_base_zero_is_409_when_the_agent_started_with_a_version() -> None:
    bob, agent_id = _owner_with_agent(1)

    assert _put(bob, agent_id, description="d", base_version_no=0).status_code == 409


@pytest.mark.parametrize("meanwhile", ["changed back", "deleted"])
def test_an_accepted_save_with_nothing_to_write_answers_with_the_current_row(
    monkeypatch: pytest.MonkeyPatch, meanwhile: str
) -> None:
    """The row and the number in the answer must not be from different times:
    the client's next save would overwrite the newer content unnoticed."""
    bob, agent_id = _owner_with_agent(3)
    theirs = _put(bob, agent_id, instructions="theirs")
    owner_id = theirs.json()["user_id"]
    check = AgentStore.check_save_base

    def change_back_then_check(store: AgentStore, *args: Any) -> int:
        with _direct_db_session() as db:
            AgentStore(db).update_agent_fields(
                owner_id,
                agent_id,
                {"instructions": "v3"},
                actor=ConfigActor.system("test"),
            )
        version_no = check(store, *args)
        if meanwhile == "deleted":
            with _direct_db_session() as db:
                db.execute(
                    delete(AgentVersion).where(AgentVersion.agent_id == agent_id)
                )
                db.execute(delete(Agent).where(Agent.id == agent_id))
                db.commit()
        return version_no

    monkeypatch.setattr(AgentStore, "check_save_base", change_back_then_check)

    answer = _put(bob, agent_id, base_version_no=3)

    if meanwhile == "deleted":
        assert answer.status_code == 404, answer.text
        return
    assert answer.status_code == 200, answer.text
    assert answer.json()["instructions"] == "v3"
    assert answer.json()["current_version_no"] == 5


def test_a_base_above_the_newest_version_is_409_even_with_the_current_content() -> None:
    bob, agent_id = _owner_with_agent(3)
    assert _put(bob, agent_id, **FULL, base_version_no=3).status_code == 200

    assert _put(bob, agent_id, **FULL, base_version_no=9).status_code == 409


def test_the_locked_check_accepts_a_resend_that_overlapped_the_first_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
