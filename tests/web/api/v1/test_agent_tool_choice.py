"""The agent-level ``tool_choice`` setting: write entries, readback, versions."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from sqlalchemy import func

from xagent.core.agent.llm_settings import (
    AgentLLMSettingsError,
    normalize_agent_llm_field,
)
from xagent.templates.manager import TemplateManager
from xagent.web.models.agent import Agent
from xagent.web.models.agent_version import AgentVersion
from xagent.web.schemas.v1 import V1AgentTemplateCreateRequest
from xagent.web.services.agent_management import (
    AgentCreateSpec,
    AgentManagementRuntime,
)
from xagent.web.services.agent_store import AgentStore
from xagent.web.services.agent_versions import canonical_text, same_content

from ..conftest import _admin_headers, _direct_db_session, app_for_tests, client
from .test_agent_detail import _seed_agent, _user_id
from .test_management import _bearer, _personal_key, _write_template

pytestmark = pytest.mark.usefixtures("_test_db")


# ===== the normalizer =====


@pytest.mark.parametrize(
    ("value", "expected"),
    [("required", "required"), ("auto", "auto"), ("default", None), (None, None)],
)
def test_normalize_accepts_the_spellings(value: object, expected: str | None) -> None:
    assert normalize_agent_llm_field("tool_choice", value) == expected


def test_normalize_refuses_another_value() -> None:
    with pytest.raises(AgentLLMSettingsError):
        normalize_agent_llm_field("tool_choice", "AUTO")


# ===== write entries =====

_STORED = "required"
_BAD = "AUTO"


def _column(agent_id: int) -> str | None:
    db = _direct_db_session()
    try:
        return db.get(Agent, agent_id).tool_choice
    finally:
        db.close()


def _agent_count() -> int:
    db = _direct_db_session()
    try:
        return int(db.query(func.count(Agent.id)).scalar())
    finally:
        db.close()


def _version_count(agent_id: int) -> int:
    db = _direct_db_session()
    try:
        return int(
            db.query(func.count(AgentVersion.id))
            .filter(AgentVersion.agent_id == agent_id)
            .scalar()
        )
    finally:
        db.close()


@pytest.fixture
def template_manager(tmp_path):
    _write_template(tmp_path)
    manager = TemplateManager(templates_root=tmp_path)
    app_for_tests.state.template_manager = manager
    return manager


def _post(url: str, value, **extra) -> Any:
    web = url.startswith("/api")
    headers = _admin_headers() if web else _bearer(_personal_key())
    return client.post(
        url, headers=headers, json={"name": "n", "tool_choice": value, **extra}
    )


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


@pytest.mark.parametrize(("url", "extra"), _CREATES)
def test_create_entries_store_a_value_and_refuse_an_invalid_one(
    url, extra, template_manager
) -> None:
    agent_id = _created_id(_post(url, "auto", **extra))
    assert agent_id is not None
    assert _column(agent_id) == "auto"
    before = _agent_count()

    assert _created_id(_post(url, _BAD, **extra)) is None
    assert _agent_count() == before


def _seed_stored() -> tuple[int, int]:
    _admin_headers()
    user_id = _user_id("admin")
    return user_id, _seed_agent(user_id, tool_choice=_STORED)


def _v1(agent_id: int, body: dict) -> Any:
    return client.patch(
        f"/v1/agents/{agent_id}", headers=_bearer(_personal_key()), json=body
    )


def _web(agent_id: int, body: dict) -> Any:
    return client.put(f"/api/agents/{agent_id}", headers=_admin_headers(), json=body)


def _web_update(agent_id: int, user_id: int, value):
    return _web(agent_id, {"tool_choice": value}).status_code == 200


def _v1_patch(agent_id: int, user_id: int, value):
    return _v1(agent_id, {"tool_choice": value}).status_code == 200


def _store_update(agent_id: int, user_id: int, value):
    db = _direct_db_session()
    try:
        fields = {"tool_choice": value}
        return AgentStore(db).update_agent_fields(user_id, agent_id, fields)
    except AgentLLMSettingsError:
        return False
    finally:
        db.close()


@pytest.mark.parametrize("entry", [_web_update, _v1_patch, _store_update])
def test_update_entries_store_a_value_and_refuse_an_invalid_one(entry) -> None:
    user_id, agent_id = _seed_stored()
    assert entry(agent_id, user_id, "auto")
    assert _column(agent_id) == "auto"
    versions = _version_count(agent_id)

    assert not entry(agent_id, user_id, _BAD)

    assert _column(agent_id) == "auto"
    assert _version_count(agent_id) == versions


def test_store_update_with_an_invalid_value_rolls_back_staged_changes() -> None:
    user_id, agent_id = _seed_stored()
    db = _direct_db_session()
    try:
        agent = db.get(Agent, agent_id)
        original = agent.name
        agent.name = "staged in the same session"
        with pytest.raises(AgentLLMSettingsError):
            AgentStore(db).update_agent_fields(user_id, agent_id, {"tool_choice": _BAD})
        assert db.get(Agent, agent_id).name == original
    finally:
        db.close()


def test_v1_patch_refuses_null() -> None:
    user_id, agent_id = _seed_stored()

    resp = _v1(agent_id, {"tool_choice": None})

    assert resp.status_code == 400, resp.text
    assert _column(agent_id) == _STORED


def test_v1_patch_default_on_a_null_agent_writes_nothing() -> None:
    _admin_headers()
    agent_id = _seed_agent(_user_id("admin"))
    assert _v1(agent_id, {"description": "d"}).status_code == 200
    versions = _version_count(agent_id)

    resp = _v1(agent_id, {"tool_choice": "default"})

    assert resp.status_code == 200, resp.text
    assert resp.json()["tool_choice"] is None
    assert _version_count(agent_id) == versions


# ===== the create spec and the template entry forward the field =====


def test_spec_from_v1_request_forwards_every_request_field() -> None:
    from xagent.web.schemas.v1 import V1AgentCreateRequest

    # fmt: off
    request = V1AgentCreateRequest.model_validate({
        "name": "n", "description": "d", "instructions": "i",
        "execution_mode": "think", "models": {"general": 3},
        "knowledge_bases": ["kb"], "skills": ["s"], "tool_categories": ["web_search"],
        "suggested_prompts": ["p"], "tool_choice": "auto", "reasoning_effort": "low",
        "prompt_context_fields": [{"name": "a", "max_length": 5}],
        "generate_runtime_key": False,
    })
    # fmt: on

    spec = AgentCreateSpec.from_v1_request(request)

    assert (spec.name, spec.description, spec.instructions) == ("n", "d", "i")
    assert spec.execution_mode == "think"
    assert spec.model_mapping() == {"general": 3}
    assert spec.knowledge_bases == ("kb",) and spec.skills == ("s",)
    assert spec.tool_categories == ("web_search",)
    assert spec.suggested_prompts == ("p",)
    assert spec.prompt_context_fields == (
        {"name": "a", "max_length": 5, "description": None},
    )
    assert (spec.tool_choice, spec.reasoning_effort) == ("auto", "low")
    assert spec.generate_runtime_key is False
    assert len(type(request).model_fields) == 13  # a new field must be forwarded


def test_template_request_entry_forwards_every_request_field(template_manager) -> None:
    _admin_headers()
    request = V1AgentTemplateCreateRequest.model_validate(
        {
            "template_id": "qa",
            "name": "from request",
            "tool_choice": "auto",
            "reasoning_effort": "low",
            "generate_runtime_key": False,
            "suggested_prompts": ["only this"],
        }
    )
    assert len(V1AgentTemplateCreateRequest.model_fields) == 13

    snapshot = asyncio.run(
        AgentManagementRuntime(
            template_manager=template_manager
        ).create_agent_from_template_v1_request(
            request, user_id=_user_id("admin"), is_admin=True
        )
    )

    assert snapshot.api_key is None and snapshot.agent.name == "from request"
    assert snapshot.agent.suggested_prompts == ("only this",)
    assert snapshot.agent.tool_choice == _column(snapshot.agent.id) == "auto"
    assert snapshot.agent.reasoning_effort == "low"


# ===== readback =====


def test_every_readback_exit_carries_the_value() -> None:
    user_id, agent_id = _seed_stored()
    get_web = client.get(f"/api/agents/{agent_id}", headers=_admin_headers())
    get_v1 = client.get(f"/v1/agents/{agent_id}", headers=_bearer(_personal_key()))
    responses = (get_web, get_v1, _v1(agent_id, {"name": "x"}), _web(agent_id, {}))

    for resp in responses:
        assert resp.json()["tool_choice"] == _STORED


def test_hand_edited_invalid_column_reads_as_null() -> None:
    _admin_headers()
    agent_id = _seed_agent(_user_id("admin"), tool_choice="bogus")

    resp = client.get(f"/v1/agents/{agent_id}", headers=_bearer(_personal_key()))

    assert resp.json()["tool_choice"] is None


def test_detail_cache_entry_without_the_key_is_stale() -> None:
    user_id, agent_id = _seed_stored()
    from unittest.mock import patch

    stale = {"prompt_context_fields": [], "current_version_no": 1, "id": agent_id}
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
    assert response["tool_choice"] == _STORED


# ===== versions =====


def test_changing_tool_choice_records_a_version_and_a_repeat_does_not() -> None:
    user_id, agent_id = _seed_stored()
    base = _version_count(agent_id)

    assert _v1(agent_id, {"tool_choice": "auto"}).status_code == 200
    after_change = _version_count(agent_id)
    assert _v1(agent_id, {"tool_choice": "auto"}).status_code == 200

    assert after_change > base
    assert _version_count(agent_id) == after_change


def test_a_version_without_the_key_equals_a_null_column() -> None:
    old_content = {"instructions": "", "execution_mode": "balanced"}

    assert same_content(old_content, {**old_content, "tool_choice": None})
    assert canonical_text("tool_choice", None) == "null"
    assert not same_content(old_content, {**old_content, "tool_choice": "auto"})
