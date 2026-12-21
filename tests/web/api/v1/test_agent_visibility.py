"""``visibility`` in ``PATCH /v1/agents/{agent_id}``.

``visibility`` is not a versioned field, so a change writes no version row.
The team admin rule is applied by the write function when it writes: the
refusal it raises is turned into 403 ``agent_forbidden`` and nothing is
written. On a personal agent (``team_id`` null) a value that differs from the
stored one is refused with 400 before the model slots are checked, and a value
equal to the stored one is never written or refused. A change that is written
records one ``visibility`` operation for the key holder.
"""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import patch

import pytest

from xagent.web.models.agent_version import AgentVersion
from xagent.web.models.config_operation import ConfigOperation
from xagent.web.services.agent_team_scope import (
    AgentTeamScope,
    set_agent_team_scope_hook,
)
from xagent.web.services.model_service import (
    set_model_visibility_hook,
    set_visible_user_ids_hook,
)

from ..conftest import _direct_db_session, _register_second_user, client
from .test_agent_detail import (
    NOT_FOUND,
    _add_model,
    _add_user,
    _get,
    _install_role,
    _seed_agent,
)
from .test_agent_detail import _user_id as _user_id_of
from .test_agent_update import (
    CACHE_CLEAR,
    UNKNOWN_LOG,
    Holder,
    _patch,
    _row,
    _seed,
    _update_records,
)
from .test_management import _bearer
from .test_skills import _error, _key_for

pytestmark = pytest.mark.usefixtures("_test_db")

FORBIDDEN = (
    "Only a team admin can set visibility to admins or change the visibility "
    "of an admins-only agent."
)
PERSONAL = (
    "visibility applies only to team agents; this agent is personal (team_id is null)."
)
TAKEN = "Agent with this name already exists."


@pytest.fixture(autouse=True)
def _reset_hooks():
    yield
    set_agent_team_scope_hook(None)
    set_visible_user_ids_hook(None)
    set_model_visibility_hook(None)


def _operations(agent_id: int) -> list[tuple[Any, ...]]:
    """``(action, actor_kind, actor_user_id, actor_key_prefix, actor_source,
    changed_fields, team_id)`` of the agent's operation rows, oldest first."""
    db = _direct_db_session()
    try:
        rows = (
            db.query(ConfigOperation)
            .filter(ConfigOperation.agent_id == agent_id)
            .order_by(ConfigOperation.id)
            .all()
        )
        return [
            (
                row.action,
                row.actor_kind,
                row.actor_user_id,
                row.actor_key_prefix,
                row.actor_source,
                row.changed_fields,
                row.team_id,
            )
            for row in rows
        ]
    finally:
        db.close()


def _version_count(agent_id: int) -> int:
    db = _direct_db_session()
    try:
        return db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id).count()
    finally:
        db.close()


def _prime(holder: Holder, agent_id: int) -> None:
    """Write the agent once as a team admin, so that its baseline version
    exists before a case counts version rows."""
    _install_role("team-admin", holder.user_id)
    resp = _patch(holder, agent_id, {"description": "primed"})
    assert resp.status_code == 200, resp.text
    set_agent_team_scope_hook(None)


# (id, role, owner, team_id, stored, sent, status); "same" is a value equal to
# the stored one, which is answered 200 and not written.
_MATRIX = [
    ("admin-team-to-admins", "team-admin", "bob", 1, "team", "admins", 200),
    ("admin-admins-to-team", "team-admin", "bob", 1, "admins", "team", 200),
    ("admin-team-same", "team-admin", "bob", 1, "team", "team", "same"),
    ("admin-admins-same", "team-admin", "bob", 1, "admins", "admins", "same"),
    ("admin-own-team-to-admins", "team-admin", "me", 1, "team", "admins", 200),
    ("member-team-to-admins", "member", "bob", 1, "team", "admins", 403),
    ("member-own-team-to-admins", "member", "me", 1, "team", "admins", 403),
    ("member-team-same", "member", "bob", 1, "team", "team", "same"),
    ("member-admins-others-to-team", "member", "bob", 1, "admins", "team", 404),
    ("member-admins-others-same", "member", "bob", 1, "admins", "admins", 404),
    ("member-admins-own-to-team", "member", "me", 1, "admins", "team", 404),
    ("member-admins-own-same", "member", "me", 1, "admins", "admins", 404),
    ("personal-member-owner-to-admins", "member", "me", None, "team", "admins", 400),
    ("personal-admin-owner-to-admins", "team-admin", "me", None, "team", "admins", 400),
    ("personal-same", "member", "me", None, "team", "team", "same"),
    (
        "personal-stored-admins-same",
        "team-admin",
        "me",
        None,
        "admins",
        "admins",
        "same",
    ),
    ("personal-stored-admins-to-team", "team-admin", "me", None, "admins", "team", 400),
    ("nohook-team-to-admins", "no-hook", "me", 1, "team", "admins", 403),
    ("nohook-admins-to-team", "no-hook", "me", 1, "admins", "team", 403),
]


@pytest.mark.parametrize(
    ("role", "owner", "team_id", "stored", "sent", "status"),
    [row[1:] for row in _MATRIX if row[6] != "same"],
    ids=[row[0] for row in _MATRIX if row[6] != "same"],
)
def test_patch_visibility_matrix(caplog, role, owner, team_id, stored, sent, status):
    holder = Holder()
    owner_id = holder.user_id if owner == "me" else _add_user("bob")
    agent_id = _seed_agent(owner_id, team_id=team_id, visibility=stored)
    # No version row is created by the change itself, so the baseline version
    # is written first.
    _prime(holder, agent_id)
    _install_role(role, holder.user_id)
    before = _row(agent_id)
    versions = _version_count(agent_id)
    operations = _operations(agent_id)

    # caplog keeps every record of the test, so the update logged by the setup
    # is cleared before the request under test.
    caplog.clear()
    with patch(CACHE_CLEAR) as cleared, caplog.at_level(logging.INFO):
        resp = _patch(holder, agent_id, {"visibility": sent})

    records = _update_records(caplog)
    assert _update_records(caplog, UNKNOWN_LOG) == []
    assert _version_count(agent_id) == versions
    if status == 200:
        assert resp.status_code == 200, resp.text
        assert resp.json()["visibility"] == sent
        assert _row(agent_id)["visibility"] == sent
        assert _operations(agent_id) == [
            *operations,
            (
                "visibility",
                "api_key",
                holder.user_id,
                holder.prefix,
                "v1",
                ["visibility"],
                team_id,
            ),
        ]
        assert [r.args for r in records] == [
            (holder.prefix, holder.user_id, agent_id, "visibility")
        ]
        cleared.assert_called()
        return
    assert _row(agent_id) == before
    assert _operations(agent_id) == operations
    assert records == []
    cleared.assert_not_called()
    if status == 404:
        assert resp.status_code == 404 and resp.json() == NOT_FOUND
        # An agent that is hidden looks exactly like one that does not exist.
        assert resp.content == _patch(holder, 999_998, {"visibility": sent}).content
    elif status == 403:
        error = _error(resp, 403, "agent_forbidden")
        assert error["message"] == FORBIDDEN
        assert error["details"] == {"reason": "team_admin_required"}
    else:
        assert status == 400
        assert _error(resp, 400, "invalid_input")["message"] == PERSONAL


@pytest.mark.parametrize(
    ("role", "owner", "team_id", "stored", "sent"),
    [(row[1], row[2], row[3], row[4], row[5]) for row in _MATRIX if row[6] == "same"],
    ids=[row[0] for row in _MATRIX if row[6] == "same"],
)
def test_unchanged_visibility_is_not_written(
    caplog, role, owner, team_id, stored, sent
):
    holder = Holder()
    owner_id = holder.user_id if owner == "me" else _add_user("bob")
    agent_id = _seed_agent(owner_id, team_id=team_id, visibility=stored)
    _prime(holder, agent_id)
    _install_role(role, holder.user_id)
    before = _row(agent_id)
    versions = _version_count(agent_id)
    operations = _operations(agent_id)

    caplog.clear()
    with patch(CACHE_CLEAR) as cleared, caplog.at_level(logging.INFO):
        resp = _patch(holder, agent_id, {"visibility": sent})

    assert resp.status_code == 200, resp.text
    assert resp.json()["visibility"] == sent
    assert _row(agent_id) == before
    assert _version_count(agent_id) == versions
    assert _operations(agent_id) == operations
    assert _update_records(caplog) == []
    assert _update_records(caplog, UNKNOWN_LOG) == []
    cleared.assert_not_called()


def test_forbidden_visibility_change_writes_nothing_else(caplog):
    holder = Holder()
    bob = _add_user("bob")
    agent_id = _seed_agent(bob, team_id=1, visibility="team")
    _prime(holder, agent_id)
    _install_role("member", holder.user_id)
    before = _row(agent_id)
    versions = _version_count(agent_id)
    operations = _operations(agent_id)

    caplog.clear()
    with patch(CACHE_CLEAR) as cleared, caplog.at_level(logging.INFO):
        resp = _patch(
            holder,
            agent_id,
            {"visibility": "admins", "suggested_prompts": ["new"], "name": "renamed"},
        )

    _error(resp, 403, "agent_forbidden")
    row = _row(agent_id)
    assert row == before
    assert row["name"] != "renamed" and row["suggested_prompts"] != ["new"]
    assert _version_count(agent_id) == versions
    assert _operations(agent_id) == operations
    assert _update_records(caplog) == []
    assert _update_records(caplog, UNKNOWN_LOG) == []
    cleared.assert_not_called()


def test_personal_visibility_refusal_writes_nothing_else(caplog):
    holder = Holder()
    agent_id = _seed(holder.user_id, name="mine")
    _prime(holder, agent_id)
    before = _row(agent_id)
    versions = _version_count(agent_id)
    operations = _operations(agent_id)

    caplog.clear()
    with patch(CACHE_CLEAR) as cleared, caplog.at_level(logging.INFO):
        resp = _patch(holder, agent_id, {"visibility": "admins", "name": "renamed"})

    assert _error(resp, 400, "invalid_input")["message"] == PERSONAL
    assert _row(agent_id) == before
    assert _row(agent_id)["name"] == "mine"
    assert _version_count(agent_id) == versions
    assert _operations(agent_id) == operations
    assert _update_records(caplog) == []
    assert _update_records(caplog, UNKNOWN_LOG) == []
    cleared.assert_not_called()


def test_visibility_checked_after_the_name():
    holder = Holder()
    _seed(holder.user_id, name="taken")
    agent_id = _seed(holder.user_id, name="mine")
    before = _row(agent_id)

    resp = _patch(holder, agent_id, {"name": "taken", "visibility": "admins"})

    assert _error(resp, 400, "invalid_input")["message"] == TAKEN
    assert _row(agent_id) == before


def test_visibility_checked_before_the_models():
    holder = Holder()
    me = holder.user_id
    stale = _add_model("stale", active=False, links=((me, True, False),))
    agent_id = _seed(me, name="mine")
    before = _row(agent_id)

    resp = _patch(
        holder, agent_id, {"visibility": "admins", "models": {"general": stale}}
    )

    assert _error(resp, 400, "invalid_input")["message"] == PERSONAL
    assert _row(agent_id) == before


def test_patch_visibility_effect_on_members():
    admin = Holder()
    member_headers = _register_second_user("mia")
    member_key = _key_for(member_headers)["full_key"]
    member_id = _user_id_of("mia")
    scopes = {
        admin.user_id: AgentTeamScope(team_id=1, is_team_admin=True),
        member_id: AgentTeamScope(team_id=1, is_team_admin=False),
    }
    set_agent_team_scope_hook(lambda _db, user_id: scopes.get(int(user_id)))
    agent_id = _seed_agent(member_id, team_id=1, visibility="team")

    resp = _patch(admin, agent_id, {"visibility": "admins"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["visibility"] == "admins"
    seen = _get(admin.key, agent_id)
    assert seen.status_code == 200 and seen.json()["visibility"] == "admins"
    assert _get(member_key, agent_id).status_code == 404
    hidden = client.patch(
        f"/v1/agents/{agent_id}",
        headers=_bearer(member_key),
        json={"description": "x"},
    )
    assert hidden.status_code == 404 and hidden.json() == NOT_FOUND

    resp = _patch(admin, agent_id, {"visibility": "team"})
    assert resp.status_code == 200, resp.text
    assert _get(member_key, agent_id).status_code == 200


def test_visibility_and_name_record_two_operations():
    holder = Holder()
    bob = _add_user("bob")
    agent_id = _seed_agent(bob, team_id=1, visibility="team")
    _prime(holder, agent_id)
    _install_role("team-admin", holder.user_id)
    operations = _operations(agent_id)

    resp = _patch(holder, agent_id, {"name": "renamed", "visibility": "admins"})

    assert resp.status_code == 200, resp.text
    added = _operations(agent_id)[len(operations) :]
    assert [row[0] for row in added] == ["rename", "visibility"]
    assert added[1][5] == ["visibility"]


@pytest.mark.parametrize("stored", ["team", "admins"])
def test_personal_agent_same_visibility_does_not_block_other_changes(stored):
    holder = Holder()
    agent_id = _seed(holder.user_id, name="mine", visibility=stored)
    _prime(holder, agent_id)
    operations = _operations(agent_id)

    resp = _patch(holder, agent_id, {"visibility": stored, "name": "renamed"})

    assert resp.status_code == 200, resp.text
    row = _row(agent_id)
    assert row["name"] == "renamed" and row["visibility"] == stored
    added = _operations(agent_id)[len(operations) :]
    assert [op[0] for op in added] == ["rename"]
