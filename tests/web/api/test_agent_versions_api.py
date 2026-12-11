"""Reading agent versions: ``GET .../agents/{id}/versions`` and
``GET .../agents/{id}/versions/{n}`` on ``/api`` and ``/v1``, and the
``current_version_no`` of the agent detail."""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from xagent.web.api import agents as agents_api
from xagent.web.models.agent import Agent, AgentOrigin
from xagent.web.models.user import User
from xagent.web.services import agent_team_scope, agent_versions
from xagent.web.services.agent_store import AgentStore
from xagent.web.services.agent_team_scope import AgentTeamScope
from xagent.web.services.hot_path_cache import (
    InMemoryTTLCache,
    agent_detail_key,
    cache_get,
    cache_set,
    set_cache_backend_for_testing,
)
from xagent.web.services.workforce_access import WorkforcePolicy, set_workforce_policy

from .conftest import _admin_headers, _direct_db_session, _register_second_user, client

pytestmark = pytest.mark.usefixtures("_test_db")

TEAM = 7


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
    """Bearer header of a new personal key of the user behind ``headers``."""
    response = client.post("/api/me/personal-keys", headers=headers)
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['full_key']}"}


def _create(headers: dict[str, str], name: str = "Agent") -> int:
    response = client.post(
        "/api/agents", headers=headers, json={"name": name, "instructions": "v1"}
    )
    assert response.status_code == 200, response.text
    return int(response.json()["id"])


def _save(headers: dict[str, str], agent_id: int, **fields: Any) -> dict[str, Any]:
    response = client.put(f"/api/agents/{agent_id}", headers=headers, json=fields)
    assert response.status_code == 200, response.text
    return response.json()


def _direct_agent(username: str) -> int:
    """An agent inserted without ``AgentStore.add_agent``: no versions."""
    db = _direct_db_session()
    try:
        agent = Agent(user_id=_user_id(username), name="Direct", instructions="x")
        db.add(agent)
        db.commit()
        return int(agent.id)
    finally:
        db.close()


def _set_agent(agent_id: int, **values: Any) -> None:
    db = _direct_db_session()
    try:
        agent = db.get(Agent, agent_id)
        assert agent is not None
        for name, value in values.items():
            setattr(agent, name, value)
        db.commit()
    finally:
        db.close()


def _url(surface: str, agent_id: int, version_no: int | None = None) -> str:
    prefix = "/api" if surface == "web" else "/v1"
    url = f"{prefix}/agents/{agent_id}/versions"
    return url if version_no is None else f"{url}/{version_no}"


def _assert_error(response: Any, surface: str, status: int, v1_code: str) -> None:
    assert response.status_code == status, response.text
    if surface == "v1":
        assert response.json()["error"]["code"] == v1_code


SURFACES = ["web", "v1"]
ENDPOINTS = ["list", "single"]


# -- who may read ---------------------------------------------------------

# (reader, readable on the web, readable over /v1). The web follows the
# detail (``read_agent_detail``); /v1 follows the other /v1 agent reads
# (owner and team only).
READERS = [
    ("owner", True, True),
    ("team_member", True, True),
    ("team_admin", True, True),
    ("member_reading_admins_only", False, False),
    ("platform_admin", True, False),
    ("policy_shared", True, False),
    ("outsider", False, False),
    ("missing_agent", False, False),
    ("workforce_manager_agent", False, False),
]


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize(
    ("reader", "web_readable", "v1_readable"), READERS, ids=[r[0] for r in READERS]
)
def test_who_may_read_the_versions(
    reader: str, web_readable: bool, v1_readable: bool, endpoint: str, surface: str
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
    headers = {
        "owner": bob,
        "team_member": carol,
        "team_admin": erin,
        "member_reading_admins_only": carol,
        "platform_admin": admin,
        "policy_shared": dave,
        "outsider": dave,
        "missing_agent": bob,
        "workforce_manager_agent": bob,
    }[reader]
    if reader == "member_reading_admins_only":
        _set_agent(agent_id, visibility="admins")
    if reader == "policy_shared":
        set_workforce_policy(_VisibleAgentPolicy({agent_id}))
    if reader == "missing_agent":
        agent_id = 999_999
    if reader == "workforce_manager_agent":
        _set_agent(agent_id, origin=AgentOrigin.WORKFORCE_GENERATED_MANAGER.value)
    readable = web_readable if surface == "web" else v1_readable
    request_headers = headers if surface == "web" else _key(headers)

    detail = client.get(f"/api/agents/{agent_id}", headers=headers)
    response = client.get(
        _url(surface, agent_id, None if endpoint == "list" else 1),
        headers=request_headers,
    )

    assert detail.status_code == (200 if web_readable else 404)
    if not readable:
        _assert_error(response, surface, 404, "agent_not_found")
        return
    assert response.status_code == 200, response.text
    body = response.json()
    if endpoint == "list":
        assert body["current_version_no"] == 1
        assert [item["version_no"] for item in body["items"]] == [1]
    else:
        assert body["version_no"] == 1
        assert body["content"]["instructions"] == "v1"


# -- an agent without versions --------------------------------------------


@pytest.mark.parametrize("surface", SURFACES)
def test_agent_without_versions(surface: str) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _direct_agent("bob")
    headers = bob if surface == "web" else _key(bob)

    listed = client.get(_url(surface, agent_id), headers=headers)
    single = client.get(_url(surface, agent_id, 1), headers=headers)
    detail = client.get(f"/api/agents/{agent_id}", headers=bob)

    assert listed.status_code == 200, listed.text
    assert listed.json() == {"current_version_no": 0, "items": []}
    _assert_error(single, surface, 404, "version_not_found")
    assert detail.json()["current_version_no"] == 0


@pytest.mark.parametrize("surface", SURFACES)
def test_missing_version_of_a_versioned_agent_is_404(surface: str) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)
    headers = bob if surface == "web" else _key(bob)

    _assert_error(
        client.get(_url(surface, agent_id, 2), headers=headers),
        surface,
        404,
        "version_not_found",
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
        client.get(_url(surface, agent_id, version_no), headers=headers),
        surface,
        422,
        "invalid_input",
    )


# -- the list -------------------------------------------------------------


def _four_versions(headers: dict[str, str]) -> int:
    agent_id = _create(headers)
    _save(headers, agent_id, instructions="v2")
    _save(headers, agent_id, instructions="v3", suggested_prompts=["hello"])
    _save(headers, agent_id, execution_mode="flash")
    return agent_id


@pytest.mark.parametrize("surface", SURFACES)
def test_versions_are_paged_newest_first_with_changed_fields(surface: str) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _four_versions(bob)
    headers = bob if surface == "web" else _key(bob)

    first = client.get(_url(surface, agent_id), headers=headers).json()
    second_page = client.get(
        _url(surface, agent_id), headers=headers, params={"page": 2, "size": 1}
    ).json()

    assert first["current_version_no"] == 4
    assert [
        (item["version_no"], item["kind"], item["changed_fields"])
        for item in first["items"]
    ] == [
        (4, "save", ["execution_mode"]),
        (3, "save", ["instructions", "suggested_prompts"]),
        (2, "save", ["instructions"]),
        (1, "create", []),
    ]
    # Version 3's predecessor is not on its page and still counts.
    assert [
        (item["version_no"], item["changed_fields"]) for item in second_page["items"]
    ] == [(3, ["instructions", "suggested_prompts"])]
    assert second_page["current_version_no"] == 4
    item = first["items"][0]
    assert item["actor_kind"] == "user"
    assert item["actor_user_id"] == _user_id("bob")
    assert item["actor_source"] == "web"
    assert "actor_key_prefix" not in item
    assert "content" not in item


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("params", [{"page": 10001}, {"size": 101}, {"size": 0}])
def test_page_beyond_the_limits_is_422(surface: str, params: dict[str, int]) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)
    headers = bob if surface == "web" else _key(bob)

    _assert_error(
        client.get(_url(surface, agent_id), headers=headers, params=params),
        surface,
        422,
        "invalid_input",
    )


# -- one version ----------------------------------------------------------


def test_one_version_carries_its_content_and_both_surfaces_agree() -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _four_versions(bob)

    web = client.get(_url("web", agent_id, 3), headers=bob)
    v1 = client.get(_url("v1", agent_id, 3), headers=_key(bob))

    assert web.status_code == 200, web.text
    assert v1.status_code == 200, v1.text
    assert web.json() == v1.json()
    assert web.json()["content"]["suggested_prompts"] == ["hello"]
    assert list(web.json()["canonical"]) == list(agent_versions.VERSIONED_FIELDS)
    assert web.json()["canonical"]["suggested_prompts"] == '["hello"]'
    assert "actor_key_prefix" not in web.json()


# -- failures -------------------------------------------------------------


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize(
    ("endpoint", "reader"),
    [("list", "list_agent_versions"), ("single", "get_agent_version")],
)
def test_read_failure_is_500(
    monkeypatch: pytest.MonkeyPatch, surface: str, endpoint: str, reader: str
) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)
    headers = bob if surface == "web" else _key(bob)

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(agent_versions, reader, broken)

    response = client.get(
        _url(surface, agent_id, None if endpoint == "list" else 1), headers=headers
    )

    _assert_error(response, surface, 500, "internal_error")


# -- the detail's current_version_no --------------------------------------


def test_detail_reports_the_current_version() -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)

    saved = _save(bob, agent_id, instructions="v2")
    renamed = _save(bob, agent_id, name="Renamed")
    detail = client.get(f"/api/agents/{agent_id}", headers=bob).json()

    assert saved["current_version_no"] == 2
    # A name change is not a version.
    assert renamed["current_version_no"] == 2
    assert detail["current_version_no"] == 2


def test_detail_cache_entry_without_current_version_no_is_reloaded() -> None:
    _admin_headers()
    _register_second_user("bob", "bobpass1")
    bob_id = _user_id("bob")
    set_cache_backend_for_testing(InMemoryTTLCache())
    db = _direct_db_session()
    try:
        store = AgentStore(db)
        agent = store.create_agent(
            user_id=bob_id, name="Cached", description=None, instructions="v1"
        )
        agent_id = int(agent.id)
        stale = store.agent_to_response_dict(agent)
        stale.pop("current_version_no")
        key = agent_detail_key(bob_id, agent_id)
        cache_set(key, stale)

        fresh = store.get_agent_response(bob_id, agent_id)

        assert fresh is not None
        assert fresh["current_version_no"] == 1
        assert cache_get(key)["current_version_no"] == 1
    finally:
        db.close()
        set_cache_backend_for_testing(None)


def test_saving_clears_the_cached_detail_of_owner_and_team() -> None:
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
    set_cache_backend_for_testing(InMemoryTTLCache())
    try:

        def current(headers: dict[str, str]) -> int:
            response = client.get(f"/api/agents/{agent_id}", headers=headers)
            assert response.status_code == 200, response.text
            return int(response.json()["current_version_no"])

        assert (current(bob), current(carol)) == (1, 1)
        _save(bob, agent_id, instructions="v2")

        assert (current(bob), current(carol)) == (2, 2)
    finally:
        set_cache_backend_for_testing(None)


# -- recorded times -------------------------------------------------------


def test_recorded_times_carry_utc_and_match_the_agent() -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)

    agent_time = client.get(f"/api/agents/{agent_id}", headers=bob).json()["created_at"]
    times = [
        client.get(_url("web", agent_id), headers=bob).json()["items"][0]["created_at"],
        client.get(_url("v1", agent_id), headers=_key(bob)).json()["items"][0][
            "created_at"
        ],
        client.get(_url("web", agent_id, 1), headers=bob).json()["created_at"],
        client.get(f"/api/agents/{agent_id}/operations", headers=bob).json()[0][
            "created_at"
        ],
    ]

    # The agent's own time is written without an offset, in local time.
    agent_instant = datetime.fromisoformat(agent_time).astimezone(timezone.utc)
    for value in times:
        recorded = datetime.fromisoformat(value.replace("Z", "+00:00"))
        assert recorded.utcoffset() == timedelta(0), value
        assert abs(recorded - agent_instant) < timedelta(seconds=5), (value, agent_time)


@pytest.mark.parametrize(
    "endpoint", [agents_api.list_agent_versions, agents_api.get_agent_version]
)
def test_web_version_endpoints_run_off_the_event_loop(endpoint: Any) -> None:
    # Their database reads are synchronous; FastAPI runs a plain ``def``
    # endpoint in its thread pool instead of on the event loop.
    assert not inspect.iscoroutinefunction(endpoint)
