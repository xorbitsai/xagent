"""The agent-level ``reasoning_effort`` setting: write entries, the conflict
with ``tool_choice``, readback and versions."""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import patch

import pytest

from xagent.core.agent.llm_settings import (
    AgentLLMSettingsConflictError,
    AgentLLMSettingsError,
    check_agent_llm_combination,
    normalize_agent_llm_field,
)
from xagent.web.models.agent import Agent
from xagent.web.services.agent_store import AgentStore
from xagent.web.services.agent_versions import canonical_text, same_content

from ..conftest import _admin_headers, _direct_db_session, client
from .test_agent_detail import _seed_agent, _user_id
from .test_agent_tool_choice import (  # noqa: F401
    _agent_count,
    _bearer,
    _personal_key,
    _v1,
    _version_count,
    _web,
    template_manager,
)

pytestmark = pytest.mark.usefixtures("_test_db")

_CONFLICT = "reasoning_effort 'high' requires tool_choice 'auto'"


# ===== the normalizer and the combination rule =====


def test_normalize_accepts_a_known_value() -> None:
    assert normalize_agent_llm_field("reasoning_effort", "high") == "high"


def test_normalize_refuses_another_value() -> None:
    with pytest.raises(AgentLLMSettingsError):
        normalize_agent_llm_field("reasoning_effort", "max")


@pytest.mark.parametrize(
    ("effort", "tool_choice"),
    [
        ("low", "required"),
        ("medium", "required"),
        ("high", "required"),
        ("off", "required"),
        ("low", "auto"),
    ],
)
def test_only_reasoning_with_a_forced_tool_call_conflicts(effort, tool_choice) -> None:
    conflicts = effort in ("low", "medium", "high") and tool_choice != "auto"
    if not conflicts:
        check_agent_llm_combination(effort, tool_choice)
        return
    with pytest.raises(AgentLLMSettingsConflictError) as caught:
        check_agent_llm_combination(effort, tool_choice)
    assert not isinstance(caught.value, AgentLLMSettingsError)
    assert str(caught.value) == (
        f"reasoning_effort '{effort}' requires tool_choice 'auto'"
    )


# ===== write entries =====


def _column(agent_id: int, name: str = "reasoning_effort") -> str | None:
    db = _direct_db_session()
    try:
        return getattr(db.get(Agent, agent_id), name)
    finally:
        db.close()


def _post(url: str, **fields: Any) -> Any:
    web = url.startswith("/api")
    headers = _admin_headers() if web else _bearer(_personal_key())
    return client.post(url, headers=headers, json={"name": "n", **fields})


def _created_id(resp: Any) -> int | None:
    if resp.status_code != 200:
        return None
    body = resp.json()
    return int(body.get("agent", body)["id"])


_CREATES = [
    ("/api/agents", {}),
    ("/v1/agents", {}),
    ("/v1/agents/from-template", {"template_id": "qa"}),
]


@pytest.mark.usefixtures("template_manager")
@pytest.mark.parametrize(("url", "extra"), _CREATES)
def test_create_entries_store_a_value(url, extra) -> None:
    agent_id = _created_id(
        _post(url, tool_choice="auto", reasoning_effort="low", **extra)
    )
    assert agent_id is not None
    assert _column(agent_id) == "low"


@pytest.mark.usefixtures("template_manager")
@pytest.mark.parametrize(("url", "extra"), _CREATES)
def test_create_entries_refuse_a_conflicting_pair_and_leave_nothing(url, extra) -> None:
    before = _agent_count()
    fields = {"reasoning_effort": "high", "tool_choice": "required", **extra}

    resp = _post(url, **fields)

    assert resp.status_code == 422, resp.text
    if url.startswith("/v1"):
        error = resp.json()["error"]
        assert error["code"] == "agent_llm_settings_conflict"
        assert error["message"] == _CONFLICT
    else:
        assert resp.json()["detail"] == _CONFLICT
    assert _agent_count() == before
    db = _direct_db_session()
    try:
        from xagent.web.models.agent_api_key import AgentApiKey
        from xagent.web.models.agent_version import AgentVersion

        assert db.query(AgentVersion).count() == db.query(Agent).count()
        assert db.query(AgentApiKey).count() == 0
    finally:
        db.close()


def _seed_with(**columns: Any) -> tuple[int, int]:
    _admin_headers()
    user_id = _user_id("admin")
    return user_id, _seed_agent(user_id, **columns)


def test_v1_patch_stores_and_clears_a_value_and_a_repeat_writes_nothing() -> None:
    _user_id_, agent_id = _seed_with(tool_choice="auto")
    base = _version_count(agent_id)

    assert _v1(agent_id, {"reasoning_effort": "medium"}).status_code == 200
    assert _column(agent_id) == "medium"
    changed = _version_count(agent_id)
    assert _v1(agent_id, {"reasoning_effort": "medium"}).status_code == 200
    assert _version_count(agent_id) == changed
    cleared = _v1(agent_id, {"reasoning_effort": "default"})

    assert changed > base
    assert cleared.status_code == 200 and cleared.json()["reasoning_effort"] is None
    assert _column(agent_id) is None
    assert _v1(agent_id, {"reasoning_effort": None}).status_code == 400


def test_v1_patch_conflict_is_a_422_with_no_write_and_no_error_log(caplog) -> None:
    _user_id_, agent_id = _seed_with(tool_choice="required")
    versions = _version_count(agent_id)

    with caplog.at_level(logging.INFO):
        resp = _v1(agent_id, {"reasoning_effort": "high"})

    assert resp.status_code == 422, resp.text
    assert resp.json()["error"]["code"] == "agent_llm_settings_conflict"
    assert resp.json()["error"]["message"] == _CONFLICT
    assert _column(agent_id) is None
    assert _version_count(agent_id) == versions
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert not [r for r in caplog.records if "outcome unknown" in r.getMessage()]


def test_v1_patch_judges_the_pair_the_agent_would_end_with() -> None:
    _user_id_, agent_id = _seed_with()

    both = _v1(agent_id, {"tool_choice": "auto", "reasoning_effort": "low"})
    assert both.status_code == 200, both.text
    back = _v1(agent_id, {"tool_choice": "required"})

    assert back.status_code == 422
    assert (_column(agent_id), _column(agent_id, "tool_choice")) == ("low", "auto")
    assert _v1(agent_id, {"tool_choice": "required", "reasoning_effort": "off"})
    assert _column(agent_id, "tool_choice") == "required"


def test_an_unrelated_edit_of_a_stored_conflicting_row_still_works() -> None:
    _user_id_, agent_id = _seed_with(tool_choice="required", reasoning_effort="high")

    resp = _v1(agent_id, {"description": "still editable"})

    assert resp.status_code == 200, resp.text
    assert _column(agent_id) == "high"


@pytest.mark.parametrize(
    ("send", "columns", "body", "status"),
    [
        (_v1, {"tool_choice": "bogus"}, {"reasoning_effort": "high"}, 422),
        (_v1, {"reasoning_effort": "bogus"}, {"tool_choice": "required"}, 200),
        (_web, {"reasoning_effort": "bogus"}, {"tool_choice": "required"}, 200),
    ],
    ids=[
        "v1_corrupt_tool_choice_reads_null",
        "v1_corrupt_effort_reads_null",
        "web_corrupt_effort_reads_null",
    ],
)
def test_a_corrupt_stored_value_counts_as_null(send, columns, body, status) -> None:
    _user_id_, agent_id = _seed_with(**columns)

    resp = send(agent_id, body)

    assert resp.status_code == status, resp.text
    if status == 422:
        assert resp.json()["error"]["message"] == _CONFLICT


def test_web_update_conflict_is_a_422_and_runs_before_any_logo_handling() -> None:
    _user_id_, agent_id = _seed_with(tool_choice="required", logo_url="old.png")
    versions = _version_count(agent_id)

    with (
        patch("xagent.web.api.agents._delete_logo") as delete_logo,
        patch("xagent.web.api.agents._write_logo") as write_logo,
    ):
        resp = _web(
            agent_id,
            {"reasoning_effort": "high", "logo_base64": "data:image/png;base64,eA=="},
        )

    assert resp.status_code == 422, resp.text
    assert resp.json()["detail"] == _CONFLICT
    delete_logo.assert_not_called()
    write_logo.assert_not_called()
    assert _column(agent_id) is None and _version_count(agent_id) == versions


def test_web_update_stores_a_value_with_the_tool_choice_that_allows_it() -> None:
    _user_id_, agent_id = _seed_with(tool_choice="auto")

    resp = _web(agent_id, {"reasoning_effort": "low"})

    assert resp.status_code == 200, resp.text
    assert resp.json()["reasoning_effort"] == "low"


def test_store_update_conflict_raises_and_rolls_back_staged_changes() -> None:
    user_id, agent_id = _seed_with(tool_choice="required")
    db = _direct_db_session()
    try:
        agent = db.get(Agent, agent_id)
        original = agent.name
        agent.name = "staged in the same session"
        with pytest.raises(AgentLLMSettingsConflictError):
            AgentStore(db).update_agent_fields(
                user_id, agent_id, {"reasoning_effort": "high"}
            )
        assert db.get(Agent, agent_id).name == original
    finally:
        db.close()
    assert _column(agent_id) is None


def test_store_add_agent_conflict_writes_no_row_and_no_version() -> None:
    _admin_headers()
    user_id = _user_id("admin")
    before = _agent_count()
    db = _direct_db_session()
    try:
        with pytest.raises(AgentLLMSettingsConflictError):
            AgentStore(db).add_agent(
                user_id=user_id,
                name="conflicting",
                description=None,
                instructions=None,
                reasoning_effort="medium",
            )
        db.rollback()
    finally:
        db.close()
    assert _agent_count() == before


# ===== readback and versions =====


def test_every_readback_exit_carries_the_value() -> None:
    _user_id_, agent_id = _seed_with(tool_choice="auto", reasoning_effort="low")
    get_web = client.get(f"/api/agents/{agent_id}", headers=_admin_headers())
    get_v1 = client.get(f"/v1/agents/{agent_id}", headers=_bearer(_personal_key()))
    responses = (get_web, get_v1, _v1(agent_id, {"name": "x"}), _web(agent_id, {}))

    for resp in responses:
        assert resp.json()["reasoning_effort"] == "low"


def test_hand_edited_invalid_column_reads_as_null() -> None:
    _user_id_, agent_id = _seed_with(reasoning_effort="bogus")

    resp = client.get(f"/v1/agents/{agent_id}", headers=_bearer(_personal_key()))

    assert resp.json()["reasoning_effort"] is None


def test_detail_cache_entry_without_the_key_is_stale() -> None:
    user_id, agent_id = _seed_with(tool_choice="auto", reasoning_effort="low")
    stale = {
        "prompt_context_fields": [],
        "tool_choice": "auto",
        "current_version_no": 1,
        "id": agent_id,
    }
    db = _direct_db_session()
    try:
        with (
            patch("xagent.web.services.agent_store.cache_get", return_value=stale),
            patch("xagent.web.services.agent_store.cache_set"),
        ):
            response = AgentStore(db).get_agent_response(user_id, agent_id)
    finally:
        db.close()

    assert response is not None
    assert response["reasoning_effort"] == "low"


def test_a_version_without_the_key_equals_a_null_column() -> None:
    old_content = {"instructions": "", "execution_mode": "balanced"}

    assert same_content(old_content, {**old_content, "reasoning_effort": None})
    assert canonical_text("reasoning_effort", None) == "null"
    assert not same_content(old_content, {**old_content, "reasoning_effort": "off"})
