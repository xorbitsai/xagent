"""Integration tests for listing, adding and revoking an agent's runtime keys
over /v1."""

import asyncio
import logging
import threading
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import event
from sqlalchemy.orm import Session

from xagent.core.utils.api_key import ApiKeyKind, generate_api_key
from xagent.web.models.agent import AgentOrigin
from xagent.web.models.agent_api_key import AgentApiKey
from xagent.web.models.database import get_engine
from xagent.web.models.workforce import Workforce
from xagent.web.services import agent_management
from xagent.web.services.agent_management import AgentManagementRuntime
from xagent.web.services.agent_team_scope import (
    AgentTeamScope,
    set_agent_team_scope_hook,
)
from xagent.web.services.api_keys import (
    AgentApiKeyService,
    AgentRuntimeKeyNotFoundError,
)

from ..conftest import _admin_headers, _direct_db_session, _register_second_user, client
from .test_agent_skills import _seed_agent, _set_visibility, _user_id
from .test_management import _bearer, _personal_key
from .test_skills import _error

pytestmark = pytest.mark.usefixtures("_test_db")

_ITEM_FIELDS = {
    "id",
    "label",
    "key_prefix",
    "masked_key",
    "status",
    "created_at",
    "last_used_at",
    "revoked_at",
}
_REVOCATION_FIELDS = {"id", "key_prefix", "revoked", "revoked_at"}
_MISSING_ID = 999_999


@pytest.fixture
def team_scopes():
    """Team scopes by user id, as an application that groups users installs."""
    scopes: dict[int, AgentTeamScope] = {}
    set_agent_team_scope_hook(lambda _db, user_id: scopes.get(int(user_id)))
    yield scopes
    set_agent_team_scope_hook(None)


# ===== helpers =====


class _Key:
    def __init__(self, key_id: int, full_key: str, key_prefix: str, key_hash: str):
        self.id = key_id
        self.full_key = full_key
        self.key_prefix = key_prefix
        self.key_hash = key_hash


def _seed_key(
    agent_id: int | None = None,
    *,
    workforce_id: int | None = None,
    label: str | None = None,
    paused: bool = False,
    revoked_at: datetime | None = None,
    created_at: datetime | None = None,
    last_used_at: datetime | None = None,
) -> _Key:
    db = _direct_db_session()
    try:
        full_key, key_prefix, key_hash = generate_api_key(db, kind=ApiKeyKind.AGENT)
        row = AgentApiKey(
            agent_id=agent_id,
            workforce_id=workforce_id,
            label=label,
            key_prefix=key_prefix,
            key_hash=key_hash,
            paused_at=datetime.now(timezone.utc) if paused else None,
            revoked_at=revoked_at,
            last_used_at=last_used_at,
        )
        if created_at is not None:
            row.created_at = created_at
        db.add(row)
        db.commit()
        return _Key(int(row.id), full_key, key_prefix, key_hash)
    finally:
        db.close()


def _seed_workforce_key(owner: str = "admin") -> _Key:
    manager_id = _seed_agent(
        owner, origin=AgentOrigin.WORKFORCE_GENERATED_MANAGER.value
    )
    db = _direct_db_session()
    try:
        workforce = Workforce(
            owner_user_id=_user_id(owner),
            scope_id=str(_user_id(owner)),
            name="crew",
            manager_agent_id=manager_id,
        )
        db.add(workforce)
        db.commit()
        workforce_id = int(workforce.id)
    finally:
        db.close()
    return _seed_key(workforce_id=workforce_id)


def _key_table() -> list[tuple]:
    db = _direct_db_session()
    try:
        return [
            (
                row.id,
                row.agent_id,
                row.workforce_id,
                row.label,
                row.key_prefix,
                row.key_hash,
                row.paused_at,
                row.revoked_at,
                row.updated_at,
            )
            for row in db.query(AgentApiKey).order_by(AgentApiKey.id).all()
        ]
    finally:
        db.close()


def _stored(key_id: int) -> AgentApiKey:
    db = _direct_db_session()
    try:
        row = db.get(AgentApiKey, key_id)
        db.expunge(row)
        return row
    finally:
        db.close()


def _list(key: str | None, agent_id: int, **params):
    return client.get(
        f"/v1/agents/{agent_id}/api-keys",
        headers=_bearer(key) if key is not None else {},
        params=params,
    )


def _revoke(key: str | None, agent_id: int, key_id: int):
    return client.delete(
        f"/v1/agents/{agent_id}/api-keys/{key_id}",
        headers=_bearer(key) if key is not None else {},
    )


def _add(key: str | None, agent_id: int, body=None):
    return client.post(
        f"/v1/agents/{agent_id}/api-keys",
        headers=_bearer(key) if key is not None else {},
        json={} if body is None else body,
    )


def _rotate(key: str, agent_id: int):
    return client.post(f"/v1/agents/{agent_id}/api-key", headers=_bearer(key))


def _personal_credential() -> tuple[str, str]:
    """A personal key's secret and its public prefix."""
    created = client.post("/api/me/personal-keys", headers=_admin_headers()).json()
    return created["full_key"], created["key_prefix"]


def _record_generated_keys(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Collect the plaintext of every key the add path generates."""
    real = agent_management.generate_api_key
    generated: list[str] = []

    def record(*args, **kwargs):
        candidate = real(*args, **kwargs)
        generated.append(candidate[0])
        return candidate

    monkeypatch.setattr(agent_management, "generate_api_key", record)
    return generated


def _added_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("runtime key added:")
    ]


def _compensation_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith(
            ("Compensated undelivered", "Failed to compensate")
        )
    ]


def _authenticates(runtime_key: str) -> bool:
    """Whether a runtime key is still accepted by a runtime-key route."""
    resp = client.get(f"/v1/chat/tasks/{_MISSING_ID}", headers=_bearer(runtime_key))
    assert resp.status_code in (401, 404), resp.text
    return resp.status_code == 404


def _unmanageable_agent(kind: str, team_scopes: dict) -> int:
    """An agent id the admin caller must not be able to manage."""
    if kind == "missing":
        return _MISSING_ID
    if kind == "workforce-manager":
        return _seed_agent(origin=AgentOrigin.WORKFORCE_GENERATED_MANAGER.value)
    _register_second_user("bob")
    if kind == "another-users-agent":
        return _seed_agent("bob")
    team_scopes[_user_id()] = AgentTeamScope(team_id=1, is_team_admin=False)
    if kind == "another-teams-agent":
        return _seed_agent("bob", team_id=2)
    assert kind == "teammates-restricted-agent"
    return _seed_agent("bob", team_id=1, visibility="admins")


_UNMANAGEABLE = [
    "another-users-agent",
    "another-teams-agent",
    "teammates-restricted-agent",
    "missing",
    "workforce-manager",
]


# ===== listing =====


def test_lists_keys_of_own_agent():
    key = _personal_key()
    agent_id = _seed_agent()
    now = datetime.now(timezone.utc)
    older = _seed_key(agent_id, label="ci", created_at=now - timedelta(hours=1))
    newer = _seed_key(agent_id, created_at=now)

    resp = _list(key, agent_id)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [item["id"] for item in body] == [newer.id, older.id]
    assert body[1]["label"] == "ci"
    assert body[1]["key_prefix"] == older.key_prefix
    assert body[1]["masked_key"] == f"xag_{older.key_prefix}_••••••••"
    assert body[1]["status"] == "active"
    assert body[1]["last_used_at"] is None
    assert body[1]["revoked_at"] is None


def test_list_orders_keys_created_together_by_descending_id():
    key = _personal_key()
    agent_id = _seed_agent()
    created = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    first = _seed_key(agent_id, created_at=created)
    second = _seed_key(agent_id, created_at=created)
    third = _seed_key(agent_id, created_at=created)

    resp = _list(key, agent_id)

    assert resp.status_code == 200, resp.text
    assert [item["id"] for item in resp.json()] == [third.id, second.id, first.id]


def test_list_reports_timestamps_as_aware_utc_values():
    key = _personal_key()
    agent_id = _seed_agent()
    created = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    used = created + timedelta(hours=1)
    revoked = created + timedelta(hours=2)
    _seed_key(agent_id, created_at=created, last_used_at=used, revoked_at=revoked)

    resp = _list(key, agent_id, include_revoked=True)

    assert resp.status_code == 200, resp.text
    (item,) = resp.json()
    for field, expected in (
        ("created_at", created),
        ("last_used_at", used),
        ("revoked_at", revoked),
    ):
        reported = datetime.fromisoformat(item[field])
        assert reported.tzinfo is not None, field
        assert reported == expected, field


def test_agent_without_keys_lists_empty():
    key = _personal_key()

    resp = _list(key, _seed_agent())

    assert resp.status_code == 200, resp.text
    assert resp.json() == []


def test_list_exposes_only_the_documented_fields():
    key = _personal_key()
    agent_id = _seed_agent()
    live = _seed_key(agent_id)
    gone = _seed_key(agent_id, revoked_at=datetime.now(timezone.utc))

    listed = _list(key, agent_id, include_revoked=True)
    revoked = _revoke(key, agent_id, live.id)

    assert listed.status_code == 200, listed.text
    assert [set(item) for item in listed.json()] == [_ITEM_FIELDS, _ITEM_FIELDS]
    assert revoked.status_code == 200, revoked.text
    assert set(revoked.json()) == _REVOCATION_FIELDS
    for text in (listed.text, revoked.text):
        for seeded in (live, gone):
            assert seeded.full_key not in text
            assert seeded.key_hash not in text


def test_list_hides_revoked_keys_unless_asked():
    key = _personal_key()
    agent_id = _seed_agent()
    live = _seed_key(agent_id)
    gone = _seed_key(agent_id, revoked_at=datetime.now(timezone.utc))

    default = _list(key, agent_id).json()
    everything = _list(key, agent_id, include_revoked=True).json()

    assert [item["id"] for item in default] == [live.id]
    assert {item["id"]: item["status"] for item in everything} == {
        live.id: "active",
        gone.id: "revoked",
    }
    assert next(i for i in everything if i["id"] == gone.id)["revoked_at"] is not None


@pytest.mark.parametrize("include_revoked", [False, True])
def test_list_reports_paused_keys(include_revoked):
    key = _personal_key()
    agent_id = _seed_agent()
    paused = _seed_key(agent_id, paused=True)

    body = _list(key, agent_id, include_revoked=include_revoked).json()

    assert [(item["id"], item["status"]) for item in body] == [(paused.id, "paused")]


def test_list_never_includes_other_owners_keys():
    key = _personal_key()
    agent_id = _seed_agent()
    own = _seed_key(agent_id)
    _seed_key(_seed_agent())
    _seed_workforce_key()
    _register_second_user("bob")
    _seed_key(_seed_agent("bob"))

    body = _list(key, agent_id, include_revoked=True).json()

    assert [item["id"] for item in body] == [own.id]


# ===== revoking =====


def test_revoke_disables_only_the_named_key():
    key = _personal_key()
    agent_id = _seed_agent()
    target = _seed_key(agent_id)
    sibling = _seed_key(agent_id)
    elsewhere = _seed_key(_seed_agent())
    assert _authenticates(target.full_key)

    resp = _revoke(key, agent_id, target.id)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["id"] == target.id
    assert body["key_prefix"] == target.key_prefix
    assert body["revoked"] is True
    assert body["revoked_at"] is not None
    assert _stored(target.id).revoked_at is not None
    assert not _authenticates(target.full_key)
    assert _authenticates(sibling.full_key)
    assert _authenticates(elsewhere.full_key)
    assert [item["id"] for item in _list(key, agent_id).json()] == [sibling.id]


def test_revoke_applies_to_a_paused_key():
    key = _personal_key()
    agent_id = _seed_agent()
    paused = _seed_key(agent_id, paused=True)
    paused_at = _stored(paused.id).paused_at

    resp = _revoke(key, agent_id, paused.id)

    assert resp.status_code == 200, resp.text
    assert resp.json()["revoked"] is True
    stored = _stored(paused.id)
    assert stored.revoked_at is not None
    assert stored.paused_at == paused_at


def test_revoke_is_idempotent(caplog):
    key = _personal_key()
    agent_id = _seed_agent()
    target = _seed_key(agent_id)
    first = _revoke(key, agent_id, target.id)
    before = _key_table()
    caplog.set_level(logging.INFO, logger=agent_management.__name__)
    caplog.clear()

    second = _revoke(key, agent_id, target.id)

    assert second.status_code == 200, second.text
    assert second.json() == {**first.json(), "revoked": False}
    assert _key_table() == before
    assert "runtime key revoked" not in caplog.text


def test_revoke_logs_the_calling_credential(caplog):
    headers = _admin_headers()
    created = client.post("/api/me/personal-keys", headers=headers).json()
    agent_id = _seed_agent()
    target = _seed_key(agent_id)
    caplog.set_level(logging.INFO, logger=agent_management.__name__)

    assert _revoke(created["full_key"], agent_id, target.id).status_code == 200

    lines = [r.getMessage() for r in caplog.records if "runtime key revoked" in r.msg]
    assert lines == [
        f"runtime key revoked: credential=personal_key:{created['key_prefix']} "
        f"user_id={_user_id()} agent_id={agent_id} key_id={target.id} "
        f"key_prefix={target.key_prefix}"
    ]
    assert target.full_key not in caplog.text
    assert created["full_key"] not in caplog.text


def test_revoke_reports_a_failed_commit_as_an_error(monkeypatch, caplog):
    key = _personal_key()
    agent_id = _seed_agent()
    target = _seed_key(agent_id)
    real_stage = AgentApiKeyService.revoke_key_for_agent
    real_commit = Session.commit
    staged: list[Session] = []

    def stage(self, *args, **kwargs):
        staged.append(self.db)
        return real_stage(self, *args, **kwargs)

    def commit(self):
        if self in staged:
            raise RuntimeError("commit failed")
        return real_commit(self)

    monkeypatch.setattr(AgentApiKeyService, "revoke_key_for_agent", stage)
    monkeypatch.setattr(Session, "commit", commit)
    caplog.set_level(logging.INFO, logger=agent_management.__name__)

    resp = _revoke(key, agent_id, target.id)

    assert staged, "the revocation was staged before the commit failed"
    assert resp.status_code == 500, resp.text
    assert "runtime key revoked" not in caplog.text
    assert _stored(target.id).revoked_at is None
    assert _authenticates(target.full_key)


@pytest.mark.parametrize("bound_to", ["another-agent", "workforce"])
def test_staged_revocation_never_writes_a_key_bound_elsewhere(bound_to):
    _admin_headers()
    agent_id = _seed_agent()
    _seed_key(agent_id)
    other = (
        _seed_key(_seed_agent())
        if bound_to == "another-agent"
        else _seed_workforce_key()
    )
    before = _key_table()
    db = _direct_db_session()
    try:
        with pytest.raises(AgentRuntimeKeyNotFoundError):
            AgentApiKeyService(db).revoke_key_for_agent(agent_id, other.id)
        # Commit instead of rolling back: nothing may have been staged.
        db.commit()
    finally:
        db.close()

    assert _key_table() == before


# ===== who may manage an agent's keys =====


@pytest.mark.parametrize("kind", _UNMANAGEABLE)
def test_unmanageable_agent_is_agent_not_found(kind, team_scopes):
    key = _personal_key()
    own_key = _seed_key(_seed_agent())
    agent_id = _unmanageable_agent(kind, team_scopes)
    its_key = own_key if kind == "missing" else _seed_key(agent_id)
    before = _key_table()

    listed = _list(key, agent_id, include_revoked=True)
    with_real_key = _revoke(key, agent_id, its_key.id)
    with_own_key = _revoke(key, agent_id, own_key.id)
    with_missing_key = _revoke(key, agent_id, _MISSING_ID)

    for resp in (listed, with_real_key, with_own_key, with_missing_key):
        _error(resp, 404, "agent_not_found")
    assert with_real_key.content == with_missing_key.content == with_own_key.content
    assert _key_table() == before
    assert _authenticates(own_key.full_key)


@pytest.mark.parametrize("kind", _UNMANAGEABLE)
def test_unmanageable_agent_never_touches_the_key_table(kind, team_scopes):
    key = _personal_key()
    own_agent = _seed_agent()
    own_key = _seed_key(own_agent)
    agent_id = _unmanageable_agent(kind, team_scopes)
    statements: list[str] = []

    def record(_conn, _cursor, statement, *_rest):
        statements.append(statement)

    def recorded(send) -> list[str]:
        statements.clear()
        send()
        return list(statements)

    engine = get_engine()
    event.listen(engine, "before_cursor_execute", record)
    try:
        refused = recorded(lambda: _list(key, agent_id)) + recorded(
            lambda: _revoke(key, agent_id, own_key.id)
        )
        allowed = recorded(lambda: _list(key, own_agent))
    finally:
        event.remove(engine, "before_cursor_execute", record)

    assert any("agents" in statement for statement in refused)
    assert not [s for s in refused if "agent_api_keys" in s]
    assert [s for s in allowed if "agent_api_keys" in s]


@pytest.mark.parametrize("kind", _UNMANAGEABLE)
def test_unmanageable_agent_row_is_never_locked(kind, team_scopes, monkeypatch):
    key = _personal_key()
    own_agent = _seed_agent()
    own_key = _seed_key(own_agent)
    agent_id = _unmanageable_agent(kind, team_scopes)
    real = agent_management.acquire_runtime_key_transition_fence
    locked: list[int] = []

    def record(db, locked_agent_id):
        locked.append(locked_agent_id)
        return real(db, locked_agent_id)

    monkeypatch.setattr(
        agent_management, "acquire_runtime_key_transition_fence", record
    )

    _error(_revoke(key, agent_id, own_key.id), 404, "agent_not_found")
    assert locked == []
    assert _revoke(key, own_agent, own_key.id).status_code == 200
    assert locked == [own_agent]


@pytest.mark.parametrize(
    "outside",
    ["missing", "own-other-agent", "another-users-agent", "workforce"],
)
def test_key_outside_the_agent_is_api_key_not_found(outside):
    key = _personal_key()
    agent_id = _seed_agent()
    _seed_key(agent_id)
    reference = _revoke(key, agent_id, _MISSING_ID)
    if outside == "missing":
        other = None
    elif outside == "own-other-agent":
        other = _seed_key(_seed_agent())
    elif outside == "another-users-agent":
        _register_second_user("bob")
        other = _seed_key(_seed_agent("bob"))
    else:
        other = _seed_workforce_key()
    before = _key_table()

    resp = _revoke(key, agent_id, other.id if other is not None else _MISSING_ID)

    _error(resp, 404, "api_key_not_found")
    assert resp.content == reference.content
    assert _key_table() == before
    if other is not None:
        assert _stored(other.id).revoked_at is None


@pytest.mark.parametrize(
    ("scope", "stored_as", "reachable"),
    [
        (
            AgentTeamScope(team_id=1, is_team_admin=False),
            {"team_id": 1, "visibility": "team"},
            True,
        ),
        (
            AgentTeamScope(team_id=1, is_team_admin=False),
            {"team_id": 1, "visibility": "admins"},
            False,
        ),
        (
            AgentTeamScope(team_id=1, is_team_admin=True),
            {"team_id": 1, "visibility": "admins"},
            True,
        ),
        (None, {"owner": "admin", "team_id": 1, "visibility": "team"}, True),
    ],
    ids=[
        "member-team-visible",
        "member-restricted",
        "team-admin-restricted",
        "no-membership-own-team-agent",
    ],
)
def test_team_access_follows_the_agent_ownership_rule(
    scope, stored_as, reachable, team_scopes
):
    key = _personal_key()
    _register_second_user("bob")
    if scope is not None:
        team_scopes[_user_id()] = scope
    agent_id = _seed_agent(stored_as.pop("owner", "bob"), **stored_as)
    target = _seed_key(agent_id)

    listed = _list(key, agent_id)
    revoked = _revoke(key, agent_id, target.id)

    if reachable:
        assert [item["id"] for item in listed.json()] == [target.id]
        assert revoked.status_code == 200, revoked.text
        assert _stored(target.id).revoked_at is not None
    else:
        _error(listed, 404, "agent_not_found")
        _error(revoked, 404, "agent_not_found")
        assert _stored(target.id).revoked_at is None


@pytest.mark.parametrize("lost", ["agent-restricted", "caller-demoted"])
def test_revoke_rechecks_ownership_under_the_agent_lock(lost, team_scopes, monkeypatch):
    key = _personal_key()
    _register_second_user("bob")
    if lost == "agent-restricted":
        team_scopes[_user_id()] = AgentTeamScope(team_id=1, is_team_admin=False)
        agent_id = _seed_agent("bob", team_id=1, visibility="team")
    else:
        team_scopes[_user_id()] = AgentTeamScope(team_id=1, is_team_admin=True)
        agent_id = _seed_agent("bob", team_id=1, visibility="admins")
    target = _seed_key(agent_id)
    before = _key_table()
    real = agent_management.acquire_runtime_key_transition_fence

    def lose_access_then_lock(db, locked_agent_id):
        if lost == "agent-restricted":
            _set_visibility(agent_id, "admins")
        else:
            team_scopes[_user_id()] = AgentTeamScope(team_id=1, is_team_admin=False)
        return real(db, locked_agent_id)

    monkeypatch.setattr(
        agent_management, "acquire_runtime_key_transition_fence", lose_access_then_lock
    )

    _error(_revoke(key, agent_id, target.id), 404, "agent_not_found")
    assert _key_table() == before
    assert _authenticates(target.full_key)


def test_revoke_reports_an_earlier_revocation_unchanged(monkeypatch):
    key = _personal_key()
    agent_id = _seed_agent()
    target = _seed_key(agent_id)
    earlier = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    real = agent_management.acquire_runtime_key_transition_fence

    def revoke_elsewhere_then_lock(db, locked_agent_id):
        other = _direct_db_session()
        try:
            other.get(AgentApiKey, target.id).revoked_at = earlier
            other.commit()
        finally:
            other.close()
        return real(db, locked_agent_id)

    monkeypatch.setattr(
        agent_management,
        "acquire_runtime_key_transition_fence",
        revoke_elsewhere_then_lock,
    )

    resp = _revoke(key, agent_id, target.id)

    assert resp.status_code == 200, resp.text
    assert resp.json()["revoked"] is False
    assert datetime.fromisoformat(resp.json()["revoked_at"]) == earlier
    assert _stored(target.id).revoked_at.replace(tzinfo=timezone.utc) == earlier


# ===== credentials and path bounds =====


@pytest.mark.parametrize(
    "credential", ["none", "malformed", "runtime-key", "revoked-personal-key"]
)
def test_requires_a_usable_personal_key(credential):
    headers = _admin_headers()
    agent_id = _seed_agent()
    target = _seed_key(agent_id)
    if credential == "none":
        presented = None
    elif credential == "malformed":
        presented = "xag_personal_nope"
    elif credential == "runtime-key":
        presented = target.full_key
    else:
        created = client.post("/api/me/personal-keys", headers=headers).json()
        deleted = client.delete(
            f"/api/me/personal-keys/{created['id']}", headers=headers
        )
        assert deleted.json()["revoked"] is True
        presented = created["full_key"]
    before = _key_table()

    _error(_list(presented, agent_id), 401, "invalid_api_key")
    _error(_revoke(presented, agent_id, target.id), 401, "invalid_api_key")
    _error(_add(presented, agent_id), 401, "invalid_api_key")
    assert _key_table() == before


@pytest.mark.parametrize(
    ("agent_id", "key_id"), [(0, 1), (2**31, 1), (1, 0), (1, 2**31)]
)
def test_ids_outside_the_column_range_are_rejected(agent_id, key_id):
    key = _personal_key()

    assert _revoke(key, agent_id, key_id).status_code == 422
    if key_id == 1:
        assert _list(key, agent_id).status_code == 422
        assert _add(key, agent_id).status_code == 422


# ===== adding =====


def test_add_leaves_every_other_key_unchanged():
    key = _personal_key()
    agent_id = _seed_agent()
    active = _seed_key(agent_id)
    paused = _seed_key(agent_id, paused=True)
    revoked = _seed_key(agent_id, revoked_at=datetime.now(timezone.utc))
    before = _key_table()

    resp = _add(key, agent_id, {"label": "next"})

    assert resp.status_code == 200, resp.text
    after = _key_table()
    assert after[:3] == before
    assert [row[0] for row in after] == [
        active.id,
        paused.id,
        revoked.id,
        resp.json()["id"],
    ]
    assert _authenticates(resp.json()["full_key"])
    assert _authenticates(active.full_key)


def test_add_returns_the_documented_fields_once():
    key = _personal_key()
    agent_id = _seed_agent()

    resp = _add(key, agent_id, {"label": "prod-2026-12"})

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert set(body) == {"id", "label", "key_prefix", "full_key", "created_at"}
    assert body["full_key"].startswith(f"xag_{body['key_prefix']}_")
    assert datetime.fromisoformat(body["created_at"]).tzinfo is not None
    listed = _list(key, agent_id)
    assert [(item["id"], item["label"]) for item in listed.json()] == [
        (body["id"], "prod-2026-12")
    ]
    assert body["full_key"] not in listed.text


_LABEL_ACCEPTED = [
    ("omitted", {}, None),
    ("null", {"label": None}, None),
    ("plain", {"label": "prod-2026-12"}, "prod-2026-12"),
    ("surrounding-spaces", {"label": "  a "}, "  a "),
    ("hundred-ascii", {"label": "a" * 100}, "a" * 100),
    ("hundred-cjk", {"label": "中" * 100}, "中" * 100),
    ("hundred-emoji", {"label": "\U0001f600" * 100}, "\U0001f600" * 100),
]
_LABEL_REFUSED = [
    ("empty", {"label": ""}),
    ("spaces", {"label": "   "}),
    ("newline", {"label": "\n"}),
    ("too-long", {"label": "a" * 101}),
    ("nul", {"label": "a\x00b"}),
    ("number", {"label": 5}),
    ("extra-field", {"label": "a", "agent_id": 1}),
    ("not-an-object", ["a"]),
]


@pytest.mark.parametrize(
    ("body", "stored"),
    [row[1:] for row in _LABEL_ACCEPTED],
    ids=[row[0] for row in _LABEL_ACCEPTED],
)
def test_add_accepts_these_labels_as_sent(body, stored):
    key = _personal_key()
    agent_id = _seed_agent()

    resp = _add(key, agent_id, body)

    assert resp.status_code == 200, resp.text
    assert resp.json()["label"] == stored
    assert _stored(resp.json()["id"]).label == stored


def test_add_accepts_a_label_an_existing_key_already_has():
    key = _personal_key()
    agent_id = _seed_agent()
    existing = _seed_key(agent_id, label="prod")

    resp = _add(key, agent_id, {"label": "prod"})

    assert resp.status_code == 200, resp.text
    assert {_stored(existing.id).label, _stored(resp.json()["id"]).label} == {"prod"}


@pytest.mark.parametrize(
    "body", [row[1] for row in _LABEL_REFUSED], ids=[row[0] for row in _LABEL_REFUSED]
)
def test_add_refuses_these_bodies_and_writes_nothing(body):
    key = _personal_key()
    agent_id = _seed_agent()
    _seed_key(agent_id)
    before = _key_table()

    _error(_add(key, agent_id, body), 422, "invalid_input")

    assert _key_table() == before


def test_add_refuses_a_missing_body():
    key = _personal_key()
    agent_id = _seed_agent()
    before = _key_table()

    resp = client.post(f"/v1/agents/{agent_id}/api-keys", headers=_bearer(key))

    _error(resp, 422, "invalid_input")
    assert _key_table() == before


@pytest.mark.parametrize("kind", _UNMANAGEABLE)
def test_add_on_unmanageable_agent_is_agent_not_found(kind, team_scopes, monkeypatch):
    key = _personal_key()
    own_agent = _seed_agent()
    own_key = _seed_key(own_agent)
    agent_id = _unmanageable_agent(kind, team_scopes)
    if kind != "missing":
        _seed_key(agent_id)
    before = _key_table()
    real = agent_management.acquire_runtime_key_transition_fence
    locked: list[int] = []

    def record(db, locked_agent_id):
        locked.append(locked_agent_id)
        return real(db, locked_agent_id)

    monkeypatch.setattr(
        agent_management, "acquire_runtime_key_transition_fence", record
    )

    refused = _add(key, agent_id, {"label": "x"})

    _error(refused, 404, "agent_not_found")
    assert refused.content == _add(key, _MISSING_ID + 1).content
    assert _key_table() == before
    assert locked == []
    assert _authenticates(own_key.full_key)
    assert _add(key, own_agent).status_code == 200
    assert locked == [own_agent]


@pytest.mark.parametrize("lost", ["agent-restricted", "caller-demoted"])
def test_add_rechecks_ownership_under_the_agent_lock(lost, team_scopes, monkeypatch):
    key = _personal_key()
    _register_second_user("bob")
    if lost == "agent-restricted":
        team_scopes[_user_id()] = AgentTeamScope(team_id=1, is_team_admin=False)
        agent_id = _seed_agent("bob", team_id=1, visibility="team")
    else:
        team_scopes[_user_id()] = AgentTeamScope(team_id=1, is_team_admin=True)
        agent_id = _seed_agent("bob", team_id=1, visibility="admins")
    _seed_key(agent_id)
    before = _key_table()
    real = agent_management.acquire_runtime_key_transition_fence

    locked: list[int] = []

    def lose_access_then_lock(db, locked_agent_id):
        locked.append(locked_agent_id)
        if lost == "agent-restricted":
            _set_visibility(agent_id, "admins")
        else:
            team_scopes[_user_id()] = AgentTeamScope(team_id=1, is_team_admin=False)
        return real(db, locked_agent_id)

    monkeypatch.setattr(
        agent_management, "acquire_runtime_key_transition_fence", lose_access_then_lock
    )

    _error(_add(key, agent_id), 404, "agent_not_found")
    assert locked == [agent_id]
    assert _key_table() == before


@pytest.mark.parametrize(
    ("scope", "stored_as", "reachable"),
    [
        (
            AgentTeamScope(team_id=1, is_team_admin=False),
            {"team_id": 1, "visibility": "team"},
            True,
        ),
        (
            AgentTeamScope(team_id=1, is_team_admin=False),
            {"team_id": 1, "visibility": "admins"},
            False,
        ),
        (
            AgentTeamScope(team_id=1, is_team_admin=True),
            {"team_id": 1, "visibility": "admins"},
            True,
        ),
        (None, {"owner": "admin", "team_id": 1, "visibility": "team"}, True),
    ],
    ids=[
        "member-team-visible",
        "member-restricted",
        "team-admin-restricted",
        "no-membership-own-team-agent",
    ],
)
def test_add_follows_the_agent_ownership_rule(scope, stored_as, reachable, team_scopes):
    key = _personal_key()
    _register_second_user("bob")
    if scope is not None:
        team_scopes[_user_id()] = scope
    agent_id = _seed_agent(stored_as.pop("owner", "bob"), **stored_as)
    target = _seed_key(agent_id)

    added = _add(key, agent_id)
    revoked = _revoke(key, agent_id, target.id)

    if reachable:
        assert added.status_code == 200, added.text
        assert revoked.status_code == 200, revoked.text
    else:
        _error(added, 404, "agent_not_found")
        _error(revoked, 404, "agent_not_found")
        assert [row[0] for row in _key_table()] == [target.id]


def test_add_retries_a_prefix_collision(monkeypatch):
    key = _personal_key()
    agent_id = _seed_agent()
    existing = _seed_key(agent_id)
    real = agent_management.generate_api_key
    candidates = iter(
        [("xag_%s_%s" % (existing.key_prefix, "a" * 32), existing.key_prefix, "h")]
    )
    monkeypatch.setattr(
        agent_management,
        "generate_api_key",
        lambda *args, **kwargs: next(candidates, None) or real(*args, **kwargs),
    )

    resp = _add(key, agent_id)

    assert resp.status_code == 200, resp.text
    assert resp.json()["key_prefix"] != existing.key_prefix
    assert len(_key_table()) == 2


def test_add_reports_exhausted_prefix_collisions(monkeypatch, caplog):
    key = _personal_key()
    agent_id = _seed_agent()
    existing = _seed_key(agent_id)
    before = _key_table()
    monkeypatch.setattr(
        agent_management,
        "generate_api_key",
        lambda *_a, **_k: (
            "xag_%s_%s" % (existing.key_prefix, "a" * 32),
            existing.key_prefix,
            "h",
        ),
    )
    caplog.set_level(logging.INFO, logger=agent_management.__name__)

    resp = _add(key, agent_id)

    assert _error(resp, 409, "internal_error")["message"] == (
        "Runtime key creation conflict."
    )
    assert _key_table() == before
    assert _added_lines(caplog) == []


def test_rotate_after_add_revokes_the_added_key_too():
    key = _personal_key()
    agent_id = _seed_agent()
    _seed_key(agent_id)
    added = _add(key, agent_id).json()

    rotated = _rotate(key, agent_id)

    assert rotated.status_code == 200, rotated.text
    listed = _list(key, agent_id).json()
    assert [item["key_prefix"] for item in listed] == [rotated.json()["key_prefix"]]
    assert _stored(added["id"]).revoked_at is not None
    assert not _authenticates(added["full_key"])


def test_add_logs_the_calling_credential(caplog):
    personal, personal_prefix = _personal_credential()
    agent_id = _seed_agent()
    caplog.set_level(logging.INFO, logger=agent_management.__name__)

    resp = _add(personal, agent_id, {"label": "line1\nline2"})

    body = resp.json()
    assert _added_lines(caplog) == [
        f"runtime key added: credential=personal_key:{personal_prefix} "
        f"user_id={_user_id()} agent_id={agent_id} key_id={body['id']} "
        f"key_prefix={body['key_prefix']} label='line1\\nline2' committed=yes"
    ]
    assert body["full_key"] not in caplog.text
    assert personal not in caplog.text


@pytest.mark.parametrize("compensation", ["succeeds", "fails"])
def test_undelivered_added_key_is_revoked_after_a_failed_response(
    monkeypatch, caplog, compensation
):
    personal, personal_prefix = _personal_credential()
    agent_id = _seed_agent()
    active = _seed_key(agent_id)
    paused = _seed_key(agent_id, paused=True)
    before = _key_table()
    generated = _record_generated_keys(monkeypatch)

    def build_fails(*_args, **_kwargs):
        raise RuntimeError("response construction failed")

    monkeypatch.setattr(agent_management, "normalize_datetime_from_db", build_fails)
    if compensation == "fails":

        def compensate_fails(_receipt):
            raise RuntimeError("compensation failed")

        monkeypatch.setattr(
            AgentManagementRuntime,
            "_compensate_runtime_key_sync",
            staticmethod(compensate_fails),
        )
    caplog.set_level(logging.INFO, logger=agent_management.__name__)

    resp = _add(personal, agent_id, {"label": "gone"})

    assert resp.status_code == 500, resp.text
    after = _key_table()
    assert after[:2] == before
    (new_row,) = after[2:]
    new_id, new_prefix = new_row[0], new_row[4]
    assert _added_lines(caplog) == [
        f"runtime key added: credential=personal_key:{personal_prefix} "
        f"user_id={_user_id()} agent_id={agent_id} key_id={new_id} "
        f"key_prefix={new_prefix} label='gone' committed=unknown"
    ]
    (compensated,) = _compensation_lines(caplog)
    if compensation == "succeeds":
        assert new_row[7] is not None
        assert f"id={new_id} " in compensated
        assert (
            "new_key_revoked=1, prior_keys_restored=0, expected_prior=0" in compensated
        )
    else:
        assert new_row[7] is None
        assert compensated.startswith("Failed to compensate undelivered runtime key")
        assert f"id={new_id} " in compensated
    assert _authenticates(active.full_key)
    assert paused.id == after[1][0]
    assert len(generated) == 1
    assert generated[0] not in caplog.text
    assert personal not in caplog.text


@pytest.mark.asyncio
async def test_cancelled_add_revokes_the_undelivered_key(monkeypatch, caplog):
    personal, personal_prefix = _personal_credential()
    user_id = _user_id()
    agent_id = _seed_agent()
    active = _seed_key(agent_id)
    before = _key_table()
    committed = threading.Event()
    release = threading.Event()
    real = agent_management.AgentManagementService.add_agent_runtime_key

    def pause_after_commit(service, *args, **kwargs):
        added = real(service, *args, **kwargs)
        committed.set()
        assert release.wait(timeout=30)
        return added

    monkeypatch.setattr(
        agent_management.AgentManagementService,
        "add_agent_runtime_key",
        pause_after_commit,
    )
    caplog.set_level(logging.INFO, logger=agent_management.__name__)
    operation = asyncio.create_task(
        AgentManagementRuntime().add_agent_runtime_key(
            user_id=user_id,
            credential_ref=f"personal_key:{personal_prefix}",
            agent_id=agent_id,
            label="cancelled",
        )
    )

    assert await asyncio.to_thread(committed.wait, 30)
    operation.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(operation, timeout=30)

    after = _key_table()
    assert after[:1] == before
    (new_row,) = after[1:]
    assert new_row[7] is not None
    assert len(_added_lines(caplog)) == 1
    assert f"key_id={new_row[0]} " in _added_lines(caplog)[0]
    assert _added_lines(caplog)[0].endswith("label='cancelled' committed=yes")
    (compensated,) = _compensation_lines(caplog)
    assert "new_key_revoked=1, prior_keys_restored=0, expected_prior=0" in compensated
    assert _authenticates(active.full_key)


def test_add_reports_a_failed_commit_as_an_error(monkeypatch, caplog):
    personal, personal_prefix = _personal_credential()
    agent_id = _seed_agent()
    _seed_key(agent_id)
    before = _key_table()
    real_stage = AgentApiKeyService.stage_added_key
    real_commit = Session.commit
    staged: list[Session] = []

    def stage(self, *args, **kwargs):
        staged.append(self.db)
        return real_stage(self, *args, **kwargs)

    def commit(self):
        if self in staged:
            raise RuntimeError("commit failed")
        return real_commit(self)

    monkeypatch.setattr(AgentApiKeyService, "stage_added_key", stage)
    monkeypatch.setattr(Session, "commit", commit)
    generated = _record_generated_keys(monkeypatch)
    caplog.set_level(logging.INFO, logger=agent_management.__name__)

    resp = _add(personal, agent_id, {"label": "doomed"})

    assert staged, "the key was staged before the commit failed"
    assert resp.status_code == 500, resp.text
    assert _key_table() == before
    (line,) = _added_lines(caplog)
    assert line.startswith(
        f"runtime key added: credential=personal_key:{personal_prefix} "
    )
    assert line.endswith("label='doomed' committed=unknown")
    (compensated,) = _compensation_lines(caplog)
    assert "new_key_revoked=0" in compensated
    assert len(generated) == 1
    assert generated[0] not in caplog.text
    assert personal not in caplog.text
