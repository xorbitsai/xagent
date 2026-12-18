"""Reading agent operations: ``GET /api/agents/{id}/operations`` and the team
list ``GET /api/agent-operations?scope=team``."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from xagent.web.api import agents as agents_api
from xagent.web.models.agent import Agent
from xagent.web.models.user import User
from xagent.web.services import agent_team_scope
from xagent.web.services.agent_team_scope import AgentTeamScope
from xagent.web.services.workforce_access import WorkforcePolicy, set_workforce_policy

from .conftest import _admin_headers, _direct_db_session, _register_second_user, client

pytestmark = pytest.mark.usefixtures("_test_db")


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


def _create(headers: dict[str, str], name: str) -> int:
    response = client.post(
        "/api/agents", headers=headers, json={"name": name, "instructions": "hi"}
    )
    assert response.status_code == 200, response.text
    return int(response.json()["id"])


def _operations(headers: dict[str, str], agent_id: int) -> Any:
    return client.get(f"/api/agents/{agent_id}/operations", headers=headers)


def _team(headers: dict[str, str], **params: Any) -> Any:
    return client.get(
        "/api/agent-operations", headers=headers, params={"scope": "team", **params}
    )


# -- one agent's operations -----------------------------------------------


@pytest.mark.parametrize("reader", ["owner", "platform_admin", "policy_shared"])
def test_whoever_reads_the_detail_reads_the_operations(reader: str) -> None:
    admin = _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    carol = _register_second_user("carol", "carolpass1")
    agent_id = _create(bob, "Bob Agent")
    renamed = client.put(
        f"/api/agents/{agent_id}", headers=bob, json={"name": "Bob Renamed"}
    )
    assert renamed.status_code == 200, renamed.text
    headers = {"owner": bob, "platform_admin": admin, "policy_shared": carol}[reader]
    if reader == "policy_shared":
        set_workforce_policy(_VisibleAgentPolicy({agent_id}))

    detail = client.get(f"/api/agents/{agent_id}", headers=headers)
    response = _operations(headers, agent_id)

    assert detail.status_code == 200
    assert response.status_code == 200, response.text
    body = response.json()
    assert [row["action"] for row in body] == ["rename", "create"]
    assert body[0]["previous_name"] == "Bob Agent"
    assert body[0]["target_name"] == "Bob Renamed"
    assert body[0]["actor_user_id"] == _user_id("bob")


@pytest.mark.parametrize("agent", ["someone_elses", "missing"])
def test_operations_are_404_wherever_the_detail_is(agent: str) -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    carol = _register_second_user("carol", "carolpass1")
    agent_id = _create(bob, "Bob Agent") if agent == "someone_elses" else 999999

    detail = client.get(f"/api/agents/{agent_id}", headers=carol)
    response = _operations(carol, agent_id)

    assert detail.status_code == 404
    assert response.status_code == 404


def test_agent_without_operations_is_an_empty_list() -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    db = _direct_db_session()
    try:
        agent = Agent(user_id=_user_id("bob"), name="Direct", instructions="x")
        db.add(agent)
        db.commit()
        agent_id = int(agent.id)
    finally:
        db.close()

    response = _operations(bob, agent_id)

    assert response.status_code == 200, response.text
    assert response.json() == []


def test_operations_are_paged_newest_first() -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob, "n0")
    for index in range(1, 4):
        response = client.put(
            f"/api/agents/{agent_id}", headers=bob, json={"name": f"n{index}"}
        )
        assert response.status_code == 200, response.text

    first = _operations(bob, agent_id).json()
    page = client.get(
        f"/api/agents/{agent_id}/operations",
        headers=bob,
        params={"page": 2, "size": 2},
    ).json()

    assert [row["target_name"] for row in first] == ["n3", "n2", "n1", "n0"]
    assert [row["target_name"] for row in page] == ["n1", "n0"]


# -- the team list --------------------------------------------------------

TEAM, OTHER_TEAM = 7, 8


def _install_teams(**members: AgentTeamScope) -> dict[int, AgentTeamScope]:
    """Install a scope hook; the returned mapping can be changed afterwards."""
    scopes = {_user_id(name): scope for name, scope in members.items()}
    agent_team_scope.set_agent_team_scope_hook(
        lambda _db, user_id: scopes.get(int(user_id))
    )
    return scopes


def _team_agent(headers: dict[str, str], name: str) -> int:
    agent_id = _create(headers, name)
    promoted = client.post(f"/api/agents/{agent_id}/promote-team", headers=headers)
    assert promoted.status_code == 200, promoted.text
    return agent_id


def test_team_list_holds_the_rows_recorded_under_the_admins_team() -> None:
    _admin_headers()
    alice = _register_second_user("alice", "alicepass1")
    bob = _register_second_user("bob", "bobpass1")
    carol = _register_second_user("carol", "carolpass1")
    scopes = _install_teams(
        alice=AgentTeamScope(team_id=TEAM, is_team_admin=True),
        bob=AgentTeamScope(team_id=TEAM, is_team_admin=False),
        carol=AgentTeamScope(team_id=OTHER_TEAM, is_team_admin=True),
    )
    kept = _team_agent(bob, "Kept")
    deleted = _team_agent(bob, "Deleted")
    assert client.delete(f"/api/agents/{deleted}", headers=bob).status_code == 200
    elsewhere = _team_agent(carol, "Elsewhere")
    assert client.delete(f"/api/agents/{elsewhere}", headers=carol).status_code == 200
    _create(bob, "Bob Personal")
    _create(alice, "Alice Personal")
    demoted = _team_agent(bob, "Demoted")
    assert (
        client.post(f"/api/agents/{demoted}/demote-personal", headers=bob).status_code
        == 200
    )
    # Recorded without a team: the agent is personal by now.
    renamed = client.put(
        f"/api/agents/{demoted}", headers=bob, json={"name": "Demoted Renamed"}
    )
    assert renamed.status_code == 200, renamed.text

    response = _team(alice)

    assert response.status_code == 200, response.text
    # Rows recorded while an agent was personal (every ``create``, both
    # personal agents, the rename after the demotion) and the other team's
    # rows are not listed.
    assert _seen(response.json()) == [
        ("Demoted", "demote_personal", demoted),
        ("Demoted", "promote_team", demoted),
        # Deleted agents' rows lose their agent_id and stay on their team.
        ("Deleted", "delete", None),
        ("Deleted", "promote_team", None),
        ("Kept", "promote_team", kept),
    ]

    # Moved to the other team, the admin sees only that team's rows.
    scopes[_user_id("alice")] = AgentTeamScope(team_id=OTHER_TEAM, is_team_admin=True)
    assert _seen(_team(alice).json()) == [
        ("Elsewhere", "delete", None),
        ("Elsewhere", "promote_team", None),
    ]


def _seen(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [(row["target_name"], row["action"], row["agent_id"]) for row in rows]


def test_team_list_is_for_team_admins_only() -> None:
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    carol = _register_second_user("carol", "carolpass1")
    _install_teams(bob=AgentTeamScope(team_id=TEAM, is_team_admin=False))

    assert _team(bob).status_code == 403
    # No team at all.
    assert _team(carol).status_code == 403


def test_team_list_without_operations_is_empty() -> None:
    _admin_headers()
    alice = _register_second_user("alice", "alicepass1")
    _install_teams(alice=AgentTeamScope(team_id=TEAM, is_team_admin=True))

    response = _team(alice)

    assert response.status_code == 200, response.text
    assert response.json() == []


# -- both lists -----------------------------------------------------------


def _reader() -> tuple[dict[str, str], int]:
    """A team admin and one agent of theirs."""
    _admin_headers()
    alice = _register_second_user("alice", "alicepass1")
    _install_teams(alice=AgentTeamScope(team_id=TEAM, is_team_admin=True))
    return alice, _create(alice, "Alice Agent")


@pytest.mark.parametrize(
    ("reader", "url"),
    [
        ("list_agent_operations", "/api/agents/{agent_id}/operations"),
        ("list_team_agent_operations", "/api/agent-operations?scope=team"),
    ],
)
def test_read_failure_is_500(
    monkeypatch: pytest.MonkeyPatch, reader: str, url: str
) -> None:
    headers, agent_id = _reader()

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(agents_api.config_operations, reader, broken)

    response = client.get(url.format(agent_id=agent_id), headers=headers)

    assert response.status_code == 500


@pytest.mark.parametrize(
    "url", ["/api/agents/{agent_id}/operations", "/api/agent-operations?scope=team"]
)
def test_page_beyond_the_limit_is_422(url: str) -> None:
    headers, agent_id = _reader()

    response = client.get(
        url.format(agent_id=agent_id), headers=headers, params={"page": 10001}
    )

    assert response.status_code == 422


def test_responses_leave_out_the_key_prefix() -> None:
    headers, agent_id = _reader()

    rows = [*_operations(headers, agent_id).json(), *_team(headers).json()]

    assert rows
    assert all("actor_key_prefix" not in row for row in rows)
