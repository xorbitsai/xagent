"""``POST /v1/agents/{agent_id}/publish`` and ``/unpublish``.

The routes publish and unpublish through the store functions the web app
uses, for the agents the key holder can manage. An agent already in the
requested state is not written or logged, and starting a task with a key does
not depend on the state.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from tests.shared.postgres_disposable import disposable_database_factory
from xagent.web import models as _all_models  # noqa: F401  (registers every table)
from xagent.web.api.widget import _resolve_widget_agent_by_key
from xagent.web.models.agent import Agent, AgentStatus
from xagent.web.models.config_operation import ConfigOperation
from xagent.web.models.database import Base
from xagent.web.models.user import User
from xagent.web.services import agent_management
from xagent.web.services.agent_store import AgentStore
from xagent.web.services.agent_team_scope import (
    AgentTeamScope,
    get_agent_team_scope,
    set_agent_team_scope_hook,
)
from xagent.web.services.config_operations import list_team_agent_operations
from xagent.web.services.model_service import (
    set_model_visibility_hook,
    set_visible_user_ids_hook,
)

from ..conftest import _direct_db_session, client
from .test_agent_detail import (
    _CELLS,
    NOT_FOUND,
    _add_user,
    _install_role,
    _seed_agent,
    _seed_column,
)
from .test_agent_update import Holder, _row
from .test_management import _bearer
from .test_skills import _KEY_KINDS, _error, _headers_for

pytestmark = pytest.mark.usefixtures("_test_db")

PUBLISH_LOG = "personal key agent publish:"
UNKNOWN_LOG = "personal key agent publish outcome unknown:"
ROUTES = ("publish", "unpublish")
EARLIER = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _reset_hooks():
    yield
    set_agent_team_scope_hook(None)
    set_visible_user_ids_hook(None)
    set_model_visibility_hook(None)


def _post(key: str, agent_id: int | str, action: str):
    return client.post(f"/v1/agents/{agent_id}/{action}", headers=_bearer(key))


def _get(key: str, agent_id: int):
    return client.get(f"/v1/agents/{agent_id}", headers=_bearer(key))


def _records(caplog: pytest.LogCaptureFixture, prefix: str):
    return [
        record
        for record in caplog.records
        if record.getMessage().startswith(prefix)
        and record.name == agent_management.logger.name
    ]


# ===== the state change =====

# (id, stored status, route, whether the request changes the row)
_TRANSITIONS = [
    ("draft-publish", AgentStatus.DRAFT, "publish", True),
    ("published-publish", AgentStatus.PUBLISHED, "publish", False),
    ("published-unpublish", AgentStatus.PUBLISHED, "unpublish", True),
    ("draft-unpublish", AgentStatus.DRAFT, "unpublish", False),
    ("archived-publish", AgentStatus.ARCHIVED, "publish", True),
    ("archived-unpublish", AgentStatus.ARCHIVED, "unpublish", False),
]


def _operations(agent_id: int) -> list[tuple[str, str, int | None, str | None, str]]:
    """``(action, actor_kind, actor_user_id, actor_key_prefix, actor_source)``
    of the agent's operation rows, oldest first."""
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
            )
            for row in rows
        ]
    finally:
        db.close()


def _utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("status", "action", "changes"),
    [row[1:] for row in _TRANSITIONS],
    ids=[row[0] for row in _TRANSITIONS],
)
def test_publish_unpublish_transitions(caplog, status, action, changes):
    holder = Holder()
    agent_id = _seed_agent(
        holder.user_id,
        status=status,
        published_at=EARLIER if status != AgentStatus.DRAFT else None,
    )
    before = _get(holder.key, agent_id).json()
    published = action == "publish"
    expected = (
        AgentStatus.PUBLISHED
        if published
        else (AgentStatus.DRAFT if changes else status)
    )

    with caplog.at_level(logging.INFO):
        requested_at = datetime.now(timezone.utc)
        resp = _post(holder.key, agent_id, action)
        answered_at = datetime.now(timezone.utc)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == expected.value
    if not changes:
        # The stored time is returned as it was, not stamped again.
        assert body["published_at"] == before["published_at"]
        assert _records(caplog, PUBLISH_LOG) == []
    elif published:
        assert body["published_at"] != before["published_at"]
        assert requested_at <= _utc(body["published_at"]) <= answered_at
    else:
        assert body["published_at"] is None
    assert _row(agent_id)["status"] == expected
    assert body == _get(holder.key, agent_id).json()
    if changes:
        logged = _records(caplog, PUBLISH_LOG)
        assert [r.args for r in logged] == [
            (holder.prefix, holder.user_id, agent_id, published)
        ]
    # The operation row names the key holder and the key, not "unspecified".
    assert _operations(agent_id) == (
        [(action, "api_key", holder.user_id, holder.prefix, "v1")] if changes else []
    )
    assert _records(caplog, UNKNOWN_LOG) == []


def test_unpublish_does_not_stop_a_key_starting_a_task():
    holder = Holder()
    agent_id = _seed_agent(holder.user_id)
    assert _post(holder.key, agent_id, "publish").status_code == 200
    assert _post(holder.key, agent_id, "unpublish").status_code == 200
    assert _row(agent_id)["status"] == AgentStatus.DRAFT

    with patch("xagent.web.services.task_orchestrator._schedule_bg", new=MagicMock()):
        resp = client.post(
            "/v1/chat/tasks",
            headers=_bearer(holder.key),
            json={
                "agent_id": agent_id,
                "message": {"role": "user", "content": "hi"},
            },
        )

    assert resp.status_code == 202, resp.text


# ===== who can publish =====


@pytest.mark.parametrize("action", ROUTES)
@pytest.mark.parametrize(
    ("role", "column", "status"), _CELLS, ids=[f"{r}-{c}" for r, c, _ in _CELLS]
)
def test_publish_visibility_matrix(role, column, status, action):
    holder = Holder()
    bob = _add_user("bob")
    _install_role(role, holder.user_id)
    agent_id = _seed_column(column, holder.user_id, bob)
    if status == 200 and action == "unpublish":
        _publish_row(agent_id)
    before = _row(agent_id) if column != "nonexistent" else None

    resp = _post(holder.key, agent_id, action)

    assert resp.status_code == status, resp.text
    if status == 404:
        assert resp.json() == NOT_FOUND
        # An agent that is hidden looks exactly like one that does not exist.
        assert resp.content == _post(holder.key, 999_998, action).content
        if before is not None:
            assert _row(agent_id) == before
    else:
        expected = AgentStatus.PUBLISHED if action == "publish" else AgentStatus.DRAFT
        assert resp.json()["status"] == expected.value
        assert _row(agent_id)["status"] == expected


def _publish_row(agent_id: int) -> None:
    db = _direct_db_session()
    try:
        agent = db.get(Agent, agent_id)
        agent.status = AgentStatus.PUBLISHED
        agent.published_at = EARLIER
        db.commit()
    finally:
        db.close()


@pytest.mark.parametrize("action", ROUTES)
@pytest.mark.parametrize("kind", _KEY_KINDS)
def test_publish_routes_accept_only_a_live_personal_key(action, kind):
    assert len(_KEY_KINDS) == 4
    resp = client.post(f"/v1/agents/1/{action}", headers=_headers_for(kind))

    _error(resp, 401, "invalid_api_key")


@pytest.mark.parametrize("action", ROUTES)
@pytest.mark.parametrize("bad", ["0", "-1", str(2**31), "abc"])
def test_agent_id_must_be_a_positive_32_bit_integer(action, bad):
    holder = Holder()

    _error(_post(holder.key, bad, action), 422, "invalid_input")


# ===== what publishing opens =====


def test_publish_opens_and_unpublish_closes_the_widget():
    holder = Holder()
    agent_id = _seed_agent(
        holder.user_id, widget_enabled=True, widget_key="wk-publish-test"
    )

    def resolved() -> int | None:
        db = _direct_db_session()
        try:
            agent = _resolve_widget_agent_by_key(db, "wk-publish-test")
            return None if agent is None else int(agent.id)
        finally:
            db.close()

    assert resolved() is None
    assert _post(holder.key, agent_id, "publish").status_code == 200
    assert resolved() == agent_id
    assert _post(holder.key, agent_id, "unpublish").status_code == 200
    assert resolved() is None


# ===== a failed write =====


@pytest.mark.parametrize("action", ROUTES)
def test_failure_in_the_write_logs_outcome_unknown(caplog, action):
    holder = Holder()
    published = action == "publish"
    agent_id = _seed_agent(
        holder.user_id,
        status=AgentStatus.DRAFT if published else AgentStatus.PUBLISHED,
        published_at=None if published else EARLIER,
    )
    before = _row(agent_id)
    boom = OperationalError("UPDATE secret_table", {}, Exception("secret detail"))

    with (
        patch.object(
            AgentStore,
            "publish_agent" if published else "unpublish_agent",
            side_effect=boom,
        ),
        caplog.at_level(logging.INFO),
    ):
        resp = _post(holder.key, agent_id, action)

    _error(resp, 500, "internal_error")
    assert "secret" not in resp.text.lower()
    assert _row(agent_id) == before
    unknown = _records(caplog, UNKNOWN_LOG)
    assert [r.args for r in unknown] == [
        (holder.prefix, holder.user_id, agent_id, published)
    ]
    assert _records(caplog, PUBLISH_LOG) == []


def test_failure_after_the_commit_keeps_the_change_and_a_retry_is_safe(caplog):
    holder = Holder()
    agent_id = _seed_agent(holder.user_id)
    boom = OperationalError("DELETE cache", {}, Exception("cache down"))

    with (
        patch(
            "xagent.web.services.agent_store.invalidate_agent_cache",
            side_effect=boom,
        ),
        caplog.at_level(logging.INFO),
    ):
        failed = _post(holder.key, agent_id, "publish")

    _error(failed, 500, "internal_error")
    assert _row(agent_id)["status"] == AgentStatus.PUBLISHED
    stored_at = _row(agent_id)["published_at"]
    assert [r.args for r in _records(caplog, UNKNOWN_LOG)] == [
        (holder.prefix, holder.user_id, agent_id, True)
    ]
    assert _records(caplog, PUBLISH_LOG) == []

    caplog.clear()
    with caplog.at_level(logging.INFO):
        retry = _post(holder.key, agent_id, "publish")

    assert retry.status_code == 200, retry.text
    assert retry.json()["status"] == AgentStatus.PUBLISHED.value
    assert _row(agent_id)["published_at"] == stored_at
    assert _records(caplog, PUBLISH_LOG) == []
    assert _records(caplog, UNKNOWN_LOG) == []


# ===== a concurrent change before the publish =====


def test_publish_after_a_concurrent_make_personal_records_no_team():
    """The route loads the agent, another request makes it personal, then the
    publish runs: the operation is recorded without the former team and is not
    in that team's history."""
    holder = Holder()
    scope = AgentTeamScope(team_id=7, is_team_admin=True)
    set_agent_team_scope_hook(lambda _db, _user_id: scope)
    agent_id = _seed_agent(holder.user_id, team_id=7)
    original = AgentStore.publish_agent

    def make_personal_first(self, *args, **kwargs):
        other = _direct_db_session()
        try:
            AgentStore(other).demote_agent_to_personal(holder.user_id, agent_id)
        finally:
            other.close()
        return original(self, *args, **kwargs)

    with patch.object(AgentStore, "publish_agent", make_personal_first):
        resp = _post(holder.key, agent_id, "publish")

    assert resp.status_code == 200, resp.text
    assert _row(agent_id)["status"] == AgentStatus.PUBLISHED
    db = _direct_db_session()
    try:
        rows = [
            (row.action, row.team_id)
            for row in db.query(ConfigOperation)
            .filter(ConfigOperation.agent_id == agent_id)
            .order_by(ConfigOperation.id)
        ]
        team_actions = [
            row["action"]
            for row in list_team_agent_operations(db, scope, page=1, size=100)
            if row["agent_id"] == agent_id
        ]
    finally:
        db.close()
    assert rows == [("demote_personal", 7), ("publish", None)]
    assert team_actions == ["demote_personal"]


# ===== a concurrent update before the publish survives =====


@pytest.mark.postgresql
def test_publish_does_not_overwrite_concurrent_update():
    """The write sets two columns, so a change another session committed to
    another column after this one loaded the agent survives."""
    with disposable_database_factory("xagent_v1_agent_publish") as make_database:
        engine = make_database("publish")
        Base.metadata.create_all(bind=engine)
        factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)

        with factory() as db:
            user = User(username="holder", password_hash="x", is_admin=False)
            db.add(user)
            db.flush()
            agent = Agent(user_id=user.id, name="agent", instructions="first")
            db.add(agent)
            db.commit()
            holder_id, agent_id = int(user.id), int(agent.id)

        first, second = factory(), factory()
        try:
            store_one = AgentStore(first)
            scope = get_agent_team_scope(first, holder_id)
            loaded = store_one.get_owned_agent(holder_id, agent_id, scope)
            assert loaded is not None and loaded.instructions == "first"

            assert (
                AgentStore(second).update_agent_fields(
                    holder_id, agent_id, {"instructions": "second"}
                )
                is not None
            )

            published = store_one.publish_agent(holder_id, agent_id)
            assert published is not None
        finally:
            first.close()
            second.close()

        with factory() as db:
            stored = db.get(Agent, agent_id)
            assert stored.instructions == "second"
            assert stored.status == AgentStatus.PUBLISHED
            assert stored.published_at is not None
