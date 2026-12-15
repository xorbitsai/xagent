"""Rolling an agent back over the API: ``POST .../agents/{id}/rollback`` and
``GET .../agents/{id}/rollback-preview`` on ``/api`` and ``/v1``."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any

import pytest

from xagent.web.models.agent import AgentOrigin
from xagent.web.models.user import User
from xagent.web.services import agent_management, agent_team_scope
from xagent.web.services.agent_team_scope import AgentTeamScope
from xagent.web.services.hot_path_cache import (
    InMemoryTTLCache,
    set_cache_backend_for_testing,
)
from xagent.web.services.workforce_access import WorkforcePolicy, set_workforce_policy

from .conftest import _admin_headers, _direct_db_session, _register_second_user, client

pytestmark = pytest.mark.usefixtures("_test_db")

TEAM = 7
SURFACES = ["web", "v1"]


class _VisibleAgentPolicy(WorkforcePolicy):
    def __init__(self, visible_agent_ids: set[int]) -> None:
        self.visible_agent_ids = visible_agent_ids

    def get_visible_agent_ids(self, db: Any, user: User, purpose: str) -> set[int]:
        del db, user, purpose
        return self.visible_agent_ids


@pytest.fixture(autouse=True)
def _reset_policy_and_scope() -> Iterator[None]:
    set_workforce_policy(WorkforcePolicy())
    agent_team_scope.set_agent_team_scope_hook(None)
    yield
    set_workforce_policy(WorkforcePolicy())
    agent_team_scope.set_agent_team_scope_hook(None)


def _user_id(username: str) -> int:
    db = _direct_db_session()
    try:
        user = db.query(User).filter(User.username == username).first()
        assert user is not None
        return int(user.id)
    finally:
        db.close()


def _key(headers: dict[str, str]) -> dict[str, str]:
    response = client.post("/api/me/personal-keys", headers=headers)
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['full_key']}"}


def _create(headers: dict[str, str], **fields: Any) -> int:
    response = client.post(
        "/api/agents",
        headers=headers,
        json={"name": "Agent", "instructions": "v1", **fields},
    )
    assert response.status_code == 200, response.text
    return int(response.json()["id"])


def _save(headers: dict[str, str], agent_id: int, **fields: Any) -> dict[str, Any]:
    response = client.put(f"/api/agents/{agent_id}", headers=headers, json=fields)
    assert response.status_code == 200, response.text
    return response.json()


def _set_agent(agent_id: int, **values: Any) -> None:
    from xagent.web.models.agent import Agent

    db = _direct_db_session()
    try:
        agent = db.get(Agent, agent_id)
        assert agent is not None
        for name, value in values.items():
            setattr(agent, name, value)
        db.commit()
    finally:
        db.close()


def _prefix(surface: str) -> str:
    return "/api" if surface == "web" else "/v1"


def _rollback(
    surface: str, headers: dict[str, str], agent_id: int, n: int, **extra: Any
) -> Any:
    return client.post(
        f"{_prefix(surface)}/agents/{agent_id}/rollback",
        headers=headers,
        json={"version_no": n, **extra},
    )


def _preview(surface: str, headers: dict[str, str], agent_id: int, n: int) -> Any:
    return client.get(
        f"{_prefix(surface)}/agents/{agent_id}/rollback-preview",
        headers=headers,
        params={"version": n},
    )


def _versions(headers: dict[str, str], agent_id: int) -> list[dict[str, Any]]:
    response = client.get(f"/api/agents/{agent_id}/versions", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()["items"]


def _assert_error(response: Any, surface: str, status: int, v1_code: str) -> None:
    assert response.status_code == status, response.text
    if surface == "v1":
        assert response.json()["error"]["code"] == v1_code


# -- who may roll back ------------------------------------------------------

# (caller, may roll back). Whoever may save the agent; read-only readers of
# its detail get the same 404 as a save.
CALLERS = [
    ("owner", True),
    ("team_member", True),
    ("team_admin", True),
    ("member_reading_admins_only", False),
    ("platform_admin", False),
    ("policy_shared", False),
    ("outsider", False),
    ("workforce_manager_agent", False),
]


# The preview reads through the same check as the rollback
# (``agent_rollback._read_target``); two cells show it is applied there.
CASES = [(caller, allowed, "rollback") for caller, allowed in CALLERS] + [
    ("owner", True, "preview"),
    ("outsider", False, "preview"),
]


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize(
    ("caller", "allowed", "endpoint"), CASES, ids=[f"{c[0]}-{c[2]}" for c in CASES]
)
def test_who_may_roll_back(
    caller: str, allowed: bool, endpoint: str, surface: str
) -> None:
    admin = _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    carol = _register_second_user("carol", "carolpass1")
    dave = _register_second_user("dave", "davepass1")
    erin = _register_second_user("erin", "erinpass1")
    scopes = {
        _user_id("bob"): AgentTeamScope(team_id=TEAM, is_team_admin=False),
        _user_id("carol"): AgentTeamScope(team_id=TEAM, is_team_admin=False),
        _user_id("erin"): AgentTeamScope(team_id=TEAM, is_team_admin=True),
    }
    agent_team_scope.set_agent_team_scope_hook(
        lambda _db, user_id: scopes.get(int(user_id))
    )
    agent_id = _create(bob)
    promoted = client.post(f"/api/agents/{agent_id}/promote-team", headers=bob)
    assert promoted.status_code == 200, promoted.text
    _save(bob, agent_id, instructions="v2")
    headers = {
        "owner": bob,
        "team_member": carol,
        "team_admin": erin,
        "member_reading_admins_only": carol,
        "platform_admin": admin,
        "policy_shared": dave,
        "outsider": dave,
        "workforce_manager_agent": bob,
    }[caller]
    if caller == "member_reading_admins_only":
        _set_agent(agent_id, visibility="admins")
    if caller == "policy_shared":
        set_workforce_policy(_VisibleAgentPolicy({agent_id}))
    if caller == "workforce_manager_agent":
        _set_agent(agent_id, origin=AgentOrigin.WORKFORCE_GENERATED_MANAGER.value)
    request_headers = headers if surface == "web" else _key(headers)

    # A save by the same caller is the reference.
    save = client.put(
        f"/api/agents/{agent_id}", headers=headers, json={"suggested_prompts": []}
    )
    call = _rollback if endpoint == "rollback" else _preview
    response = call(surface, request_headers, agent_id, 1)

    assert save.status_code == (200 if allowed else 404)
    if not allowed:
        _assert_error(response, surface, 404, "agent_not_found")
        return
    assert response.status_code == 200, response.text
    if endpoint == "rollback":
        assert response.json() == {
            "status": "applied",
            "version_no": 3,
            "restored_from_version_no": 1,
        }


# -- versions and bodies ----------------------------------------------------


@pytest.mark.parametrize("surface", SURFACES)
def test_missing_version_is_404(surface: str) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)
    headers = bob if surface == "web" else _key(bob)

    _assert_error(
        _rollback(surface, headers, agent_id, 2), surface, 404, "version_not_found"
    )
    _assert_error(
        _preview(surface, headers, agent_id, 2), surface, 404, "version_not_found"
    )


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("version_no", [0, 2**31])
def test_version_number_outside_the_column_is_422(
    surface: str, version_no: int
) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)
    headers = bob if surface == "web" else _key(bob)

    _assert_error(
        _rollback(surface, headers, agent_id, version_no), surface, 422, "invalid_input"
    )
    _assert_error(
        _preview(surface, headers, agent_id, version_no), surface, 422, "invalid_input"
    )


@pytest.mark.parametrize("surface", SURFACES)
def test_stale_rollback_is_409_with_the_newest_version_number(surface: str) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)
    _save(bob, agent_id, instructions="v2")
    _save(bob, agent_id, instructions="v3")
    headers = bob if surface == "web" else _key(bob)
    before = _versions(bob, agent_id)

    stale = _rollback(surface, headers, agent_id, 1, base_version_no=2)

    assert stale.status_code == 409, stale.text
    if surface == "web":
        assert stale.json()["detail"] == {
            "code": "version_conflict",
            "message": "The agent's latest version is not base_version_no.",
            "current_version_no": 3,
        }
    else:
        assert stale.json() == {
            "error": {
                "code": "version_conflict",
                "message": "The agent's latest version is not base_version_no.",
                "details": {"current_version_no": 3},
            }
        }
    assert _versions(bob, agent_id) == before

    ahead = _rollback(surface, headers, agent_id, 1, base_version_no=4)
    assert ahead.status_code == 409, ahead.text
    body = ahead.json()
    message = (
        body["detail"]["message"] if surface == "web" else body["error"]["message"]
    )
    assert message == "The agent's latest version is not base_version_no."
    assert _versions(bob, agent_id) == before

    current = _rollback(surface, headers, agent_id, 1, base_version_no=3)
    assert current.status_code == 200, current.text
    assert current.json()["version_no"] == 4


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("base", [-1, "3", 3.5, True, 2**31])
def test_rollback_base_version_no_is_validated(surface: str, base: Any) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)
    _save(bob, agent_id, instructions="v2")
    headers = bob if surface == "web" else _key(bob)
    before = _versions(bob, agent_id)

    _assert_error(
        _rollback(surface, headers, agent_id, 1, base_version_no=base),
        surface,
        422,
        "invalid_input",
    )
    assert _versions(bob, agent_id) == before


@pytest.mark.parametrize("surface", SURFACES)
def test_rollback_with_a_null_base_is_not_checked(surface: str) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)
    _save(bob, agent_id, instructions="v2")
    headers = bob if surface == "web" else _key(bob)

    response = _rollback(surface, headers, agent_id, 1, base_version_no=None)

    assert response.status_code == 200, response.text
    newest = _versions(bob, agent_id)[0]
    assert (newest["kind"], newest["restored_from_version_no"]) == ("rollback", 1)


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("caller", ["outsider", "platform_admin", "policy_shared"])
def test_a_caller_who_cannot_edit_gets_404_not_the_version_number(
    surface: str, caller: str
) -> None:
    admin = _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    dave = _register_second_user("dave", "davepass1")
    agent_id = _create(bob)
    _save(bob, agent_id, instructions="v2")
    if caller == "policy_shared":
        set_workforce_policy(_VisibleAgentPolicy({agent_id}))
    headers = {"outsider": dave, "platform_admin": admin, "policy_shared": dave}[caller]
    request_headers = headers if surface == "web" else _key(headers)

    response = _rollback(surface, request_headers, agent_id, 1, base_version_no=1)

    _assert_error(response, surface, 404, "agent_not_found")
    assert "current_version_no" not in response.text


@pytest.mark.parametrize("surface", SURFACES)
def test_rollback_records_the_restored_version(surface: str) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)
    _save(bob, agent_id, instructions="v2")
    headers = bob if surface == "web" else _key(bob)

    preview = _preview(surface, headers, agent_id, 1)
    response = _rollback(surface, headers, agent_id, 1)
    again = _rollback(surface, headers, agent_id, 1)

    assert preview.status_code == 200, preview.text
    assert preview.json() == {
        "version_no": 1,
        "current_version_no": 2,
        "changed_fields": ["instructions"],
        "kept_models": [],
        "problems": [],
        "can_roll_back": True,
    }
    assert response.json()["version_no"] == 3
    assert again.json() == {
        "status": "no_change",
        "version_no": 3,
        "restored_from_version_no": 1,
    }
    # The content is the service tests' concern; here who is recorded.
    newest = _versions(bob, agent_id)[0]
    assert (newest["kind"], newest["restored_from_version_no"]) == ("rollback", 1)
    assert (newest["actor_kind"], newest["actor_source"]) == (
        ("user", "web") if surface == "web" else ("api_key", "v1")
    )


@pytest.mark.parametrize("surface", SURFACES)
def test_a_refused_rollback_is_400_and_lists_the_problems(
    surface: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def nothing_visible(names: list[str], **_kwargs: Any) -> list[str]:
        return list(names)

    async def all_visible(names: list[str], **_kwargs: Any) -> list[str]:
        return []

    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    monkeypatch.setattr(agent_management, "find_missing_knowledge_bases", all_visible)
    agent_id = _create(bob, knowledge_bases=["docs"], tool_categories=["knowledge"])
    _save(bob, agent_id, knowledge_bases=[])
    monkeypatch.setattr(
        agent_management, "find_missing_knowledge_bases", nothing_visible
    )
    headers = bob if surface == "web" else _key(bob)

    preview = _preview(surface, headers, agent_id, 1)
    response = _rollback(surface, headers, agent_id, 1)

    problem = {
        "code": "knowledge_bases_not_visible",
        "message": "Knowledge base(s) not found or not visible to this user: docs",
        "items": ["docs"],
    }
    assert preview.json()["problems"] == [problem]
    assert preview.json()["can_roll_back"] is False
    assert response.status_code == 400, response.text
    if surface == "web":
        assert response.json()["detail"]["problems"] == [problem]
    else:
        error = response.json()["error"]
        assert error["code"] == "invalid_input"
        assert error["details"]["problems"] == [problem]
    assert [v["kind"] for v in _versions(bob, agent_id)] == ["save", "create"]


def _unlinked_model(name: str) -> int:
    """A chat model no user is linked to, so nobody can use it."""
    from sqlalchemy import insert

    from xagent.web.models.model import Model

    db = _direct_db_session()
    try:
        result = db.execute(
            insert(Model.__table__).values(
                model_id=name,
                category="llm",
                model_provider="openai",
                model_name=name,
                _api_key_encrypted="x",
                is_active=True,
            )
        )
        db.commit()
        return int(result.inserted_primary_key[0])
    finally:
        db.close()


@pytest.mark.parametrize("surface", SURFACES)
def test_v1_refuses_a_model_slot_as_patch_does(surface: str) -> None:
    """Version 1's model is one the key holder cannot use. ``/v1`` answers
    what ``PATCH /v1/agents/{id}`` answers for that model and writes
    nothing; the web rollback restores it, as the web save would."""
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    restored = _unlinked_model("restored")
    agent_id = _create(bob, models={"general": restored})
    _save(bob, agent_id, models={"general": _unlinked_model("current")})
    headers = bob if surface == "web" else _key(bob)
    before = _versions(bob, agent_id)

    response = _rollback(surface, headers, agent_id, 1)

    if surface == "web":
        assert response.status_code == 200, response.text
        assert _versions(bob, agent_id)[0]["kind"] == "rollback"
        return
    patch = client.patch(
        f"/v1/agents/{agent_id}",
        headers=headers,
        json={"models": {"general": restored}},
    )
    assert response.status_code == patch.status_code == 400, response.text
    assert response.json() == patch.json()
    assert response.json()["error"]["code"] == "model_not_assignable"
    assert _versions(bob, agent_id) == before


def test_v1_reports_a_stale_base_before_the_model_slot_check() -> None:
    """The agent of ``test_v1_refuses_a_model_slot_as_patch_does``: restoring
    version 1 sets a model the key holder cannot use. With a stale base the
    answer is 409 ``version_conflict``, not 400 ``model_not_assignable``."""
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob, models={"general": _unlinked_model("restored")})
    _save(bob, agent_id, models={"general": _unlinked_model("current")})
    headers = _key(bob)
    before = _versions(bob, agent_id)

    response = _rollback("v1", headers, agent_id, 1, base_version_no=1)

    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "version_conflict"
    assert response.json()["error"]["details"] == {"current_version_no": 2}
    assert _versions(bob, agent_id) == before


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("endpoint", ["rollback", "preview"])
def test_read_failure_is_500(
    surface: str, endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xagent.web.services import agent_rollback

    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)
    headers = bob if surface == "web" else _key(bob)

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(agent_rollback, "version_content", broken)
    call = _rollback if endpoint == "rollback" else _preview
    _assert_error(call(surface, headers, agent_id, 1), surface, 500, "internal_error")


# -- where the steps run ----------------------------------------------------


def _spy_on_worker_sessions(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Count the steps run through ``run_in_worker_session`` and record
    whether each step ran on the event loop's thread.

    On the web, also record whether the request's Session was still in a
    transaction when a step started (it holds a pooled connection then).
    """
    from xagent.web.api import agents as agents_api
    from xagent.web.services import agent_rollback

    seen: dict[str, Any] = {
        "calls": 0,
        "request_in_transaction": [],
        "step_on_loop_thread": [],
    }
    request_sessions: list[Any] = []
    real_release = agents_api.release_db_connection_if_clean
    real_run = agent_rollback.run_in_worker_session

    def release(db: Any) -> bool:
        request_sessions.append(db)
        return real_release(db)

    async def run(step: Any) -> Any:
        seen["calls"] += 1
        seen["request_in_transaction"] += [
            db.in_transaction() for db in request_sessions
        ]
        loop_thread = threading.get_ident()

        def step_off_loop(db: Any) -> Any:
            seen["step_on_loop_thread"].append(threading.get_ident() == loop_thread)
            return step(db)

        return await real_run(step_off_loop)

    monkeypatch.setattr(agents_api, "release_db_connection_if_clean", release)
    monkeypatch.setattr(agent_rollback, "run_in_worker_session", run)
    return seen


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("endpoint", ["rollback", "preview"])
def test_steps_run_in_worker_sessions(
    surface: str, endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)
    _save(bob, agent_id, instructions="v2")
    headers = bob if surface == "web" else _key(bob)
    seen = _spy_on_worker_sessions(monkeypatch)

    call = _rollback if endpoint == "rollback" else _preview
    response = call(surface, headers, agent_id, 1)

    assert response.status_code == 200, response.text
    assert seen["calls"] == 2
    assert seen["step_on_loop_thread"] == [False, False]
    if surface == "web":
        assert seen["request_in_transaction"] == [False, False]


@pytest.mark.parametrize("endpoint", ["rollback", "preview"])
def test_unclean_request_session_is_refused(
    endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xagent.web.api import agents as agents_api
    from xagent.web.services import agent_rollback

    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)
    _save(bob, agent_id, instructions="v2")
    before = _versions(bob, agent_id)
    calls: list[Any] = []

    async def run(step: Any) -> Any:
        calls.append(step)
        raise AssertionError("no step may run")

    monkeypatch.setattr(agents_api, "release_db_connection_if_clean", lambda _db: False)
    monkeypatch.setattr(agent_rollback, "run_in_worker_session", run)

    call = _rollback if endpoint == "rollback" else _preview
    response = call("web", bob, agent_id, 1)

    assert response.status_code == 500, response.text
    assert response.json()["detail"] == (
        "Agent rollback requires a clean request database transaction"
    )
    assert calls == []
    assert _versions(bob, agent_id) == before


# -- the cached detail ------------------------------------------------------


@pytest.mark.parametrize("surface", SURFACES)
def test_rollback_clears_the_cached_detail_of_owner_and_team(surface: str) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    carol = _register_second_user("carol", "carolpass1")
    scopes = {
        _user_id(name): AgentTeamScope(team_id=TEAM, is_team_admin=False)
        for name in ("bob", "carol")
    }
    agent_team_scope.set_agent_team_scope_hook(
        lambda _db, user_id: scopes.get(int(user_id))
    )
    agent_id = _create(bob)
    promoted = client.post(f"/api/agents/{agent_id}/promote-team", headers=bob)
    assert promoted.status_code == 200, promoted.text
    _save(bob, agent_id, instructions="v2")
    request_headers = bob if surface == "web" else _key(bob)
    set_cache_backend_for_testing(InMemoryTTLCache())
    try:

        def current(headers: dict[str, str]) -> tuple[int, str]:
            response = client.get(f"/api/agents/{agent_id}", headers=headers)
            assert response.status_code == 200, response.text
            body = response.json()
            return int(body["current_version_no"]), body["instructions"]

        assert (current(bob), current(carol)) == ((2, "v2"), (2, "v2"))
        response = _rollback(surface, request_headers, agent_id, 1)
        assert response.status_code == 200, response.text

        assert (current(bob), current(carol)) == ((3, "v1"), (3, "v1"))
    finally:
        set_cache_backend_for_testing(None)
