"""GitHub trigger provider: hook lifecycle, signed delivery, dedup, audit."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from xagent.web.api.triggers import _read_callback_body
from xagent.web.models.agent import Agent, AgentStatus
from xagent.web.models.database import Base, get_db, get_engine, init_db
from xagent.web.models.trigger import (
    AgentTrigger,
    TriggerAudit,
    TriggerAuditOutcome,
    TriggerProvisioningStatus,
    TriggerRun,
)
from xagent.web.models.user import User
from xagent.web.models.user_oauth import UserOAuth
from xagent.web.services.trigger_providers import (
    CallbackRequestContext,
    GithubProvider,
    process_trigger_callback,
    sign_github_payload,
)
from xagent.web.services.trigger_providers.github import MAX_BODY_BYTES
from xagent.web.services.triggers import (
    TriggerNotFoundError,
    TriggerServiceError,
    create_agent_trigger,
    delete_agent_trigger,
    update_agent_trigger,
)

BASE_URL = "https://api.example.test"


class FakeGithub:
    """Records hook API calls; behaviour is scripted per test."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.fail_status: int | None = None
        self.delete_status = 204
        self.tokens: list[str] = []
        self.hook_repos: dict[int, str] = {}
        self.patch_gate: Any = None  # called with the body before PATCH applies
        self.post_gate: Any = None  # called before a hook is created
        self.delete_gate: Any = None  # called before a DELETE applies
        self.applied: list[tuple[str, int]] = []  # effects, in the order they land
        self.hooks: dict[int, dict[str, Any]] = {}
        self._next_id = 1000
        self.RequestException = Exception

    def _response(self, status: int, body: dict[str, Any] | None = None):
        return SimpleNamespace(status_code=status, json=lambda: body or {})

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append(("GET", url, dict(params or {})))
        self.tokens.append(headers["Authorization"])
        repo = url.split("/repos/", 1)[1].split("/hooks")[0].lower()
        listed = [
            {"id": hook_id, "config": {"url": body["config"]["url"]}}
            for hook_id, body in sorted(self.hooks.items())
            if self.hook_repos.get(hook_id, repo) == repo
        ]
        per_page = int(params["per_page"])
        start = (int(params["page"]) - 1) * per_page
        return self._response(200, listed[start : start + per_page])

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append(("POST", url, json or {}))
        self.tokens.append(headers["Authorization"])
        if self.fail_status:
            return self._response(self.fail_status, {"message": "nope"})
        if self.post_gate is not None:
            self.post_gate()
        self._next_id += 1
        self.hooks[self._next_id] = json
        self.hook_repos[self._next_id] = (
            url.split("/repos/", 1)[1].split("/hooks")[0].lower()
        )
        return self._response(201, {"id": self._next_id})

    def patch(self, url, headers=None, json=None, timeout=None):
        self.calls.append(("PATCH", url, json or {}))
        hook_id = int(url.rsplit("/", 1)[1])
        if hook_id not in self.hooks:
            return self._response(404)
        if self.patch_gate is not None:
            self.patch_gate(json)
        self.hooks[hook_id] = json
        self.applied.append(("PATCH", hook_id))
        return self._response(200, {"id": hook_id})

    def delete(self, url, headers=None, timeout=None):
        self.calls.append(("DELETE", url, {}))
        self.tokens.append(headers["Authorization"])
        if self.delete_gate is not None:
            self.delete_gate()
        if self.delete_status >= 400:
            return self._response(self.delete_status)
        hook_id = int(url.rsplit("/", 1)[1])
        self.hooks.pop(hook_id, None)
        self.applied.append(("DELETE", hook_id))
        return self._response(204)

    def methods(self) -> list[str]:
        return [call[0] for call in self.calls]


@pytest.fixture()
def db_session(tmp_path):
    init_db(db_url=f"sqlite:///{tmp_path / 'github_trigger.db'}")
    db = next(get_db())
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=get_engine())


@pytest.fixture()
def github():
    fake = FakeGithub()
    with (
        patch("xagent.web.services.github_provisioning.requests", fake),
        patch(
            "xagent.web.services.trigger_providers.github.get_trigger_callback_base_url",
            return_value=BASE_URL,
        ),
    ):
        yield fake


@pytest.fixture(autouse=True)
def _fast_run_start():
    async def _noop_start(db, *, run, wait_for_completion=False):
        return True

    with patch(
        "xagent.web.services.triggers.start_prepared_trigger_run", new=_noop_start
    ):
        yield


@pytest.fixture()
def owner(db_session):
    user = User(username="gh-owner", password_hash="hash", is_admin=False)
    db_session.add(user)
    db_session.commit()
    agent = Agent(
        user_id=user.id,
        name="GH Agent",
        description="gh",
        instructions="gh",
        execution_mode="balanced",
        models={"general": "test-model"},
        knowledge_bases=[],
        skills=[],
        tool_categories=[],
        suggested_prompts=[],
        status=AgentStatus.PUBLISHED,
    )
    db_session.add(agent)
    db_session.commit()
    return user, agent


def _connect_github(
    db,
    user,
    *,
    token_type: str | None = None,
    token: str = "gho_test",
    provider_user_id: str = "42",
    resource_owner_key: str | None = None,
):
    account = UserOAuth(
        user_id=user.id,
        provider="github",
        access_token=token,
        provider_user_id=provider_user_id,
        token_type=token_type,
        resource_owner_key=resource_owner_key,
    )
    db.add(account)
    db.commit()
    return account


def _account_id(db, user) -> int:
    """The user's most recently connected GitHub account."""
    account = (
        db.query(UserOAuth)
        .filter(UserOAuth.user_id == user.id, UserOAuth.provider == "github")
        .order_by(UserOAuth.id.desc())
        .first()
    )
    assert account is not None, "connect a GitHub account first"
    return int(account.id)


def _cfg(db, user, **extra):
    """A valid GitHub trigger config (the account is required)."""
    return {
        "repository": "Acme/Widgets",
        "oauth_account_id": _account_id(db, user),
        **extra,
    }


def _create(db, user, agent, **config):
    return create_agent_trigger(
        db,
        user_id=user.id,
        agent_id=agent.id,
        trigger_type="github",
        config=_cfg(db, user, **config),
    )[0]


def _secret(trigger: AgentTrigger) -> str:
    from xagent.core.utils.encryption import decrypt_value

    return decrypt_value(str(trigger.secret_encrypted))


def _delivery(
    trigger: AgentTrigger,
    event: str,
    payload: dict[str, Any],
    *,
    delivery: str = "d-1",
    secret: str | None = None,
    hook_id: str | None = None,
    signature: str | None = None,
) -> tuple[CallbackRequestContext, bytes]:
    body = json.dumps(payload).encode()
    _, _, bound = str(trigger.resource_id).partition("#")
    headers = {
        "x-github-event": event,
        "x-github-delivery": delivery,
        "x-github-hook-id": hook_id or bound,
        "x-hub-signature-256": signature
        or sign_github_payload(secret or _secret(trigger), body),
    }
    context = CallbackRequestContext(
        provider="github",
        callback_id=str(trigger.callback_id),
        headers=headers,
        remote_ip="203.0.113.7",
    )
    return context, body


def _pr_payload(action: str = "opened") -> dict[str, Any]:
    return {
        "action": action,
        "repository": {"full_name": "Acme/Widgets", "private": True},
        "sender": {"login": "octo"},
        "pull_request": {
            "number": 7,
            "title": "Add widgets",
            "html_url": "https://github.com/Acme/Widgets/pull/7",
            "user": {"login": "octo"},
            "base": {"ref": "main"},
            "head": {"ref": "feat/w"},
        },
    }


def _run(coro):
    return asyncio.run(coro)


def _audits(db) -> list[TriggerAudit]:
    return db.query(TriggerAudit).order_by(TriggerAudit.id).all()


def test_create_registers_hook_with_owners_account(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)

    assert github.methods() == ["POST"]
    _, url, body = github.calls[0]
    assert url == "https://api.github.com/repos/Acme/Widgets/hooks"
    assert body["config"]["url"] == (
        f"{BASE_URL}/api/triggers/callback/github/{trigger.callback_id}"
    )
    assert body["config"]["secret"] == _secret(trigger)
    assert set(body["events"]) == {
        "pull_request",
        "issues",
        "issue_comment",
        "pull_request_review",
        "push",
        "create",
        "delete",
    }
    assert trigger.provisioning_status == TriggerProvisioningStatus.ACTIVE.value
    assert trigger.resource_id == "acme/widgets#1001"


def test_signed_event_fires_exactly_once_and_dedups_delivery(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)

    context, body = _delivery(trigger, "pull_request", _pr_payload())
    first = _run(process_trigger_callback(db_session, context=context, raw_body=body))
    again = _run(process_trigger_callback(db_session, context=context, raw_body=body))

    assert first.status_code == 200
    assert len(first.runs) == 1
    assert again.status_code == 200
    assert again.runs == [] and again.duplicates == 1
    assert db_session.query(TriggerRun).count() == 1
    run = db_session.query(TriggerRun).one()
    assert run.source_event_id == "d-1"


def test_normalized_pull_request_event_shape(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)
    context, body = _delivery(trigger, "pull_request", _pr_payload())
    events = _run(
        GithubProvider().parse_events(
            context, db=db_session, trigger=trigger, raw_body=body
        )
    )
    assert len(events) == 1
    assert events[0].event_type == "pull_request.opened"
    assert events[0].source_event_id == "d-1"
    assert events[0].payload["pull_request"]["number"] == 7
    assert events[0].payload["repository"]["full_name"] == "Acme/Widgets"


@pytest.mark.parametrize(
    ("event", "payload", "expected"),
    [
        ("issues", {"action": "opened", "issue": {"number": 1}}, "issues.opened"),
        (
            "issue_comment",
            {"action": "created", "issue": {"number": 1}, "comment": {"id": 2}},
            "issue_comment.created",
        ),
        (
            "pull_request_review",
            {"action": "submitted", "review": {"id": 3}, "pull_request": {}},
            "pull_request_review.submitted",
        ),
        ("push", {"ref": "refs/heads/main", "commits": [{"id": "a"}]}, "push"),
        ("create", {"ref": "v1", "ref_type": "tag"}, "create"),
        ("delete", {"ref": "old", "ref_type": "branch"}, "delete"),
    ],
)
def test_supported_events_normalize(
    db_session, owner, github, event, payload, expected
):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)
    payload = {"repository": {"full_name": "Acme/Widgets"}, **payload}
    context, body = _delivery(trigger, event, payload)
    events = _run(
        GithubProvider().parse_events(
            context, db=db_session, trigger=trigger, raw_body=body
        )
    )
    assert [e.event_type for e in events] == [expected]


def test_bad_signature_is_rejected_and_audited(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)

    context, body = _delivery(trigger, "pull_request", _pr_payload(), secret="wrong")
    result = _run(process_trigger_callback(db_session, context=context, raw_body=body))

    assert result.status_code == 401
    assert db_session.query(TriggerRun).count() == 0
    assert _audits(db_session)[-1].outcome == (
        TriggerAuditOutcome.REJECTED_SIGNATURE.value
    )


def test_ping_is_acknowledged_only_when_signed(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)

    good, body = _delivery(trigger, "ping", {"zen": "hi", "hook_id": 1001})
    ok = _run(process_trigger_callback(db_session, context=good, raw_body=body))
    bad, body = _delivery(trigger, "ping", {"zen": "hi"}, secret="wrong")
    rejected = _run(process_trigger_callback(db_session, context=bad, raw_body=body))

    assert ok.status_code == 200 and ok.runs == []
    assert rejected.status_code == 401


def test_delivery_from_a_different_hook_is_rejected(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)

    context, body = _delivery(trigger, "pull_request", _pr_payload(), hook_id="999")
    result = _run(process_trigger_callback(db_session, context=context, raw_body=body))

    assert result.status_code == 403
    assert db_session.query(TriggerRun).count() == 0
    assert _audits(db_session)[-1].outcome == (
        TriggerAuditOutcome.REJECTED_RESOURCE.value
    )


def test_event_types_scope_the_hook_and_filter_deliveries(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent, event_types=["pull_request.opened"])

    assert github.calls[0][2]["events"] == ["pull_request"]
    wanted, body = _delivery(trigger, "pull_request", _pr_payload("opened"))
    other, body2 = _delivery(
        trigger, "pull_request", _pr_payload("closed"), delivery="d-2"
    )
    fired = _run(process_trigger_callback(db_session, context=wanted, raw_body=body))
    skipped = _run(process_trigger_callback(db_session, context=other, raw_body=body2))

    assert len(fired.runs) == 1
    assert skipped.runs == [] and skipped.filtered_events == 1


def test_delete_trigger_removes_the_hook(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)

    delete_agent_trigger(
        db_session, user_id=user.id, agent_id=agent.id, trigger_id=trigger.id
    )

    assert github.calls[-1][:2] == (
        "DELETE",
        "https://api.github.com/repos/acme/widgets/hooks/1001",
    )
    assert github.hooks == {}


def test_unchanged_update_reuses_hook_and_rotation_pushes_new_secret(
    db_session, owner, github
):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)
    old_secret = _secret(trigger)

    update_agent_trigger(
        db_session,
        user_id=user.id,
        agent_id=agent.id,
        trigger_id=trigger.id,
        updates={"name": "renamed", "config": _cfg(db_session, user)},
    )
    assert github.methods() == ["POST", "PATCH"]
    assert trigger.resource_id == "acme/widgets#1001"

    _, plain = update_agent_trigger(
        db_session,
        user_id=user.id,
        agent_id=agent.id,
        trigger_id=trigger.id,
        updates={"rotate_secret": True},
    )
    assert plain is None
    assert _secret(trigger) != old_secret
    assert github.calls[-1][2]["config"]["secret"] == _secret(trigger)


def test_repository_cannot_be_changed_after_creation(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)

    with pytest.raises(TriggerServiceError, match="repository cannot be changed"):
        update_agent_trigger(
            db_session,
            user_id=user.id,
            agent_id=agent.id,
            trigger_id=trigger.id,
            updates={"config": _cfg(db_session, user, repository="Acme/Gadgets")},
        )
    # Same repository with different casing is the same repository.
    update_agent_trigger(
        db_session,
        user_id=user.id,
        agent_id=agent.id,
        trigger_id=trigger.id,
        updates={"config": _cfg(db_session, user, repository="acme/widgets")},
    )
    assert trigger.resource_id == "acme/widgets#1001"


def test_account_is_fixed_after_creation(db_session, owner, github):
    user, agent = owner
    first = _connect_github(db_session, user, token="gho_test", provider_user_id="1")
    other = _connect_github(db_session, user, token="gho_other", provider_user_id="2")
    trigger = create_agent_trigger(
        db_session,
        user_id=user.id,
        agent_id=agent.id,
        trigger_type="github",
        config={"repository": "Acme/Widgets", "oauth_account_id": first.id},
    )[0]
    assert set(github.tokens) == {"Bearer gho_test"}

    update_agent_trigger(  # the same account is accepted
        db_session,
        user_id=user.id,
        agent_id=agent.id,
        trigger_id=trigger.id,
        updates={"config": _cfg(db_session, user, oauth_account_id=first.id)},
    )
    for config in (
        _cfg(db_session, user, oauth_account_id=other.id),  # another account
        {"repository": "Acme/Widgets"},  # no account at all
    ):
        with pytest.raises(TriggerServiceError):
            update_agent_trigger(
                db_session,
                user_id=user.id,
                agent_id=agent.id,
                trigger_id=trigger.id,
                updates={"config": config},
            )
    assert trigger.config["oauth_account_id"] == first.id


def test_permission_failure_is_a_provisioning_error(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user)
    github.fail_status = 404
    trigger = _create(db_session, user, agent)

    assert trigger.provisioning_status == TriggerProvisioningStatus.FAILED.value
    assert "admin access" in str(trigger.provisioning_error)
    assert trigger.resource_id == "acme/widgets"


def test_creation_requires_one_of_the_owners_github_accounts(db_session, owner, github):
    user, agent = owner
    foreign = User(username="gh-other", password_hash="hash", is_admin=False)
    db_session.add(foreign)
    db_session.commit()
    foreign_account = _connect_github(db_session, foreign, provider_user_id="9")
    _connect_github(db_session, user)
    for config in (
        {"repository": "Acme/Widgets"},  # missing
        {"repository": "Acme/Widgets", "oauth_account_id": 99999},  # unknown
        {"repository": "Acme/Widgets", "oauth_account_id": foreign_account.id},
    ):
        with pytest.raises(TriggerServiceError):
            create_agent_trigger(
                db_session,
                user_id=user.id,
                agent_id=agent.id,
                trigger_type="github",
                config=config,
            )
    assert github.calls == []


def test_composio_grants_cannot_manage_hooks(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user, token_type="composio")
    trigger = _create(db_session, user, agent)

    assert trigger.provisioning_status == TriggerProvisioningStatus.FAILED.value
    assert "Composio" in str(trigger.provisioning_error)


@pytest.mark.parametrize(
    "config",
    [
        {"repository": "not-a-repo"},
        {"repository": "a/b/c"},
        {"repository": "../x"},
        {"repository": "a/b", "event_types": ["pull_request"]},
        {"repository": "a/b", "event_types": ["star.created"]},
        {"repository": "a/b", "event_types": ["push.created"]},
    ],
)
def test_invalid_config_is_rejected(db_session, owner, github, config):
    user, agent = owner
    _connect_github(db_session, user)
    with pytest.raises(TriggerServiceError):
        create_agent_trigger(
            db_session,
            user_id=user.id,
            agent_id=agent.id,
            trigger_type="github",
            config={**_cfg(db_session, user), **config},
        )


def test_caller_cannot_supply_the_hook_secret(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user)
    with pytest.raises(TriggerServiceError, match="manage their own secret"):
        create_agent_trigger(
            db_session,
            user_id=user.id,
            agent_id=agent.id,
            trigger_type="github",
            config=_cfg(db_session, user, repository="a/b"),
            secret="mine",
        )


class _FakeRequest:
    def __init__(self, chunks: list[bytes], content_length: str | None = None):
        self.headers = {"content-length": content_length} if content_length else {}
        self._chunks = chunks

    async def stream(self):
        for chunk in self._chunks:
            yield chunk

    async def body(self):  # pragma: no cover - must not be used for github
        raise AssertionError("unbounded read")


def test_body_cap_matches_githubs_25mb_limit(github):
    assert MAX_BODY_BYTES == 25 * 1024 * 1024
    assert _run(_read_callback_body(_FakeRequest([b"ab", b"cd"]), "github")) == b"abcd"
    with pytest.raises(HTTPException) as declared:
        _run(
            _read_callback_body(
                _FakeRequest([], content_length=str(MAX_BODY_BYTES + 1)), "github"
            )
        )
    assert declared.value.status_code == 413
    with pytest.raises(HTTPException) as streamed:
        _run(_read_callback_body(_FakeRequest([b"x" * MAX_BODY_BYTES, b"x"]), "github"))
    assert streamed.value.status_code == 413


def _expire(db, account) -> None:
    account.expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
    db.commit()


@pytest.mark.parametrize(
    ("exception_name", "message"),
    [
        ("_OAuthRefreshPermanentlyInvalid", "reconnect the GitHub account"),
        ("_OAuthRefreshClientRejected", "OAuth client"),
    ],
)
def test_classified_refresh_failures_become_provisioning_errors(
    db_session, owner, github, exception_name, message
):
    from xagent.web.tools import config as tools_config

    user, agent = owner
    account = _connect_github(db_session, user)
    _expire(db_session, account)
    exc = getattr(tools_config, exception_name)

    async def _boom(*args, **kwargs):
        raise exc("dead") if exception_name.endswith("Rejected") else exc()

    with patch.object(tools_config, "refresh_oauth_token_if_needed", _boom):
        trigger = _create(db_session, user, agent)

    assert trigger.provisioning_status == TriggerProvisioningStatus.FAILED.value
    assert message in str(trigger.provisioning_error)
    assert github.calls == []


@pytest.mark.parametrize("delete_status", [204, 500])
def test_teardown_keeps_the_rotated_oauth_pair(
    db_session, owner, github, delete_status
):
    from xagent.web.tools import config as tools_config

    user, agent = owner
    account = _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)
    _expire(db_session, account)
    github.delete_status = delete_status

    async def _rotate(db, oauth_account, provider, **kwargs):
        oauth_account.access_token = "gho_rotated"
        db.flush()  # the real helper only flushes
        return True

    with patch.object(tools_config, "refresh_oauth_token_if_needed", _rotate):
        delete_agent_trigger(
            db_session, user_id=user.id, agent_id=agent.id, trigger_id=trigger.id
        )

    db_session.expire_all()
    fresh = next(get_db())
    try:
        stored = fresh.query(UserOAuth).filter(UserOAuth.id == account.id).one()
        assert stored.access_token == "gho_rotated"
    finally:
        fresh.close()


def _wait_for(predicate, timeout: float = 20.0) -> None:
    """Poll until predicate() is true; the observable acknowledgment of a race step."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached")


def _committed(trigger_id: int, read):
    """Read a trigger value through a fresh session (what other requests see)."""
    db = next(get_db())
    try:
        row = db.get(AgentTrigger, trigger_id)
        return None if row is None else read(row)
    finally:
        db.close()


def _in_thread(fn):
    """Run fn in a thread; join() re-raises its exception."""
    box: dict[str, Any] = {}

    def _target():
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised by join
            box["exc"] = exc

    thread = threading.Thread(target=_target)
    thread.start()

    def _join(timeout: float = 20):
        thread.join(timeout)
        assert not thread.is_alive(), "worker still running"
        if "exc" in box:
            raise box["exc"]

    return _join


def _update_in_new_session(user_id, agent_id, trigger_id, updates):
    db = next(get_db())
    try:
        update_agent_trigger(
            db,
            user_id=user_id,
            agent_id=agent_id,
            trigger_id=trigger_id,
            updates=updates,
        )
    finally:
        db.close()


def test_stale_reassertion_cannot_overwrite_a_newer_secret(db_session, owner, github):
    """The earlier request's PATCH would land last; the lock must prevent it."""
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)
    trigger_id, agent_id, user_id = trigger.id, agent.id, user.id
    initial_secret = _secret(trigger)

    entered = threading.Event()
    release = threading.Event()
    first = {"seen": False}

    def _gate(body):
        if not first["seen"]:
            first["seen"] = True
            entered.set()
            assert release.wait(20)

    github.patch_gate = _gate

    older = _in_thread(
        lambda: _update_in_new_session(
            user_id, agent_id, trigger_id, {"name": "renamed"}
        )
    )
    assert entered.wait(20)
    newer = _in_thread(
        lambda: _update_in_new_session(
            user_id, agent_id, trigger_id, {"rotate_secret": True}
        )
    )
    # The rotation has committed its new secret while the old PATCH is blocked.
    _wait_for(lambda: _committed(trigger_id, lambda r: _secret(r)) != initial_secret)
    release.set()
    older()
    newer()

    db_session.expire_all()
    stored = db_session.get(AgentTrigger, trigger_id)
    assert _secret(stored) != initial_secret
    assert github.hooks[1001]["config"]["secret"] == _secret(stored)


def test_delayed_disable_cannot_delete_a_re_enabled_hook(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)
    trigger_id, agent_id, user_id = trigger.id, agent.id, user.id

    entered = threading.Event()
    release = threading.Event()

    def _gate():
        entered.set()
        assert release.wait(20)

    github.delete_gate = _gate
    disable = _in_thread(
        lambda: _update_in_new_session(
            user_id, agent_id, trigger_id, {"enabled": False}
        )
    )
    assert entered.wait(20)
    github.delete_gate = None
    enable = _in_thread(
        lambda: _update_in_new_session(user_id, agent_id, trigger_id, {"enabled": True})
    )
    # The re-enable has committed while the disable's DELETE is still blocked.
    _wait_for(lambda: _committed(trigger_id, lambda r: bool(r.enabled)) is True)
    release.set()
    disable()
    enable()

    db_session.expire_all()
    stored = db_session.get(AgentTrigger, trigger_id)
    _, _, hook = str(stored.resource_id).partition("#")
    assert stored.enabled and int(hook) in github.hooks
    # The stale disable must not delete a hook the re-enable already
    # re-asserted, even if a later repair would recreate it.
    deleted_at = github.applied.index(("DELETE", 1001))
    assert ("PATCH", 1001) not in github.applied[:deleted_at]


def test_unregister_skips_a_hook_the_enabled_trigger_still_owns(
    db_session, owner, github
):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)
    github.calls.clear()

    _run(
        GithubProvider().unregister(
            db_session,
            trigger,
            dict(trigger.config),
            resource_id=str(trigger.resource_id),
        )
    )

    assert github.calls == []
    assert 1001 in github.hooks


def test_delete_racing_a_first_registration_removes_its_hook(db_session, owner, github):
    user, agent = owner
    _connect_github(db_session, user)
    disabled = create_agent_trigger(
        db_session,
        user_id=user.id,
        agent_id=agent.id,
        trigger_type="github",
        enabled=False,
        config=_cfg(db_session, user),
    )[0]
    trigger_id, agent_id, user_id = disabled.id, agent.id, user.id
    assert disabled.resource_id == "acme/widgets"

    entered = threading.Event()
    release = threading.Event()

    def _gate():
        entered.set()
        assert release.wait(20)

    github.post_gate = _gate
    enable = _in_thread(
        lambda: _update_in_new_session(user_id, agent_id, trigger_id, {"enabled": True})
    )
    assert entered.wait(20)

    def _delete():
        db = next(get_db())
        try:
            delete_agent_trigger(
                db, user_id=user_id, agent_id=agent_id, trigger_id=trigger_id
            )
        finally:
            db.close()

    delete = _in_thread(_delete)
    # The delete has committed while the registration's POST is still blocked.
    _wait_for(lambda: _committed(trigger_id, lambda r: r.id) is None)
    release.set()
    try:
        enable()
    except TriggerNotFoundError:
        pass  # the update's final refresh found the row already deleted
    delete()

    db_session.expire_all()
    assert db_session.get(AgentTrigger, trigger_id) is None
    assert github.hooks == {}


@pytest.mark.parametrize("signature", ["sha256=\xe9abc", "sha256=" + "\u00e9" * 8])
def test_non_ascii_signature_is_a_rejection_not_an_error(
    db_session, owner, github, signature
):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)

    context, body = _delivery(
        trigger, "pull_request", _pr_payload(), signature=signature
    )
    result = _run(process_trigger_callback(db_session, context=context, raw_body=body))

    assert result.status_code == 401
    assert _audits(db_session)[-1].outcome == (
        TriggerAuditOutcome.REJECTED_SIGNATURE.value
    )


def test_register_skips_remote_write_for_a_trigger_disabled_meanwhile(
    db_session, owner, github
):
    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)
    trigger.enabled = False
    db_session.commit()
    calls_before = len(github.calls)

    result = _run(GithubProvider().register(db_session, trigger, trigger.config))

    assert result.status == TriggerProvisioningStatus.PENDING
    assert len(github.calls) == calls_before


def test_teardown_lists_every_page_and_matches_only_this_trigger(
    db_session, owner, github
):
    user, agent = owner
    _connect_github(db_session, user)
    mine = _create(db_session, user, agent)
    other = _create(db_session, user, agent)
    assert len(github.hooks) == 2

    with patch("xagent.web.services.github_provisioning._HOOK_PAGE_SIZE", 1):
        delete_agent_trigger(
            db_session, user_id=user.id, agent_id=agent.id, trigger_id=mine.id
        )

    pages = [c[2]["page"] for c in github.calls if c[0] == "GET"]
    assert pages == [1, 2]
    assert len(github.hooks) == 1
    remaining = next(iter(github.hooks.values()))["config"]["url"]
    assert remaining.endswith(str(other.callback_id))


def test_teardown_with_a_hookless_snapshot_still_removes_the_hook(
    db_session, owner, github
):
    """The workforce hard-delete shape: a snapshot taken before registration."""
    from xagent.web.services.triggers import unregister_deleted_trigger_bindings

    user, agent = owner
    _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)
    stale = (trigger, "github", dict(trigger.config), "acme/widgets")  # no hook id
    db_session.expunge(trigger)
    row = db_session.get(AgentTrigger, trigger.id)
    db_session.delete(row)
    db_session.commit()

    unregister_deleted_trigger_bindings([stale])

    assert github.hooks == {}


def test_deleting_an_agent_removes_its_github_hooks(db_session, owner, github):
    from xagent.web.services.agent_management import AgentManagementService

    user, agent = owner
    _connect_github(db_session, user)
    _create(db_session, user, agent)
    assert len(github.hooks) == 1

    result = AgentManagementService(db_session).delete_agent(
        actor=user, agent_id=agent.id
    )

    assert result is not None
    assert github.hooks == {}


def test_string_account_id_selects_that_account_for_teardown(db_session, owner, github):
    user, agent = owner
    selected = _connect_github(
        db_session, user, token="gho_selected", provider_user_id="1"
    )
    _connect_github(db_session, user, token="gho_latest", provider_user_id="2")
    trigger = create_agent_trigger(
        db_session,
        user_id=user.id,
        agent_id=agent.id,
        trigger_type="github",
        config=_cfg(db_session, user, oauth_account_id=str(selected.id)),
    )[0]
    assert set(github.tokens) == {"Bearer gho_selected"}
    github.tokens.clear()

    delete_agent_trigger(
        db_session, user_id=user.id, agent_id=agent.id, trigger_id=trigger.id
    )

    assert github.hooks == {}
    assert set(github.tokens) == {"Bearer gho_selected"}


def _create_disabled(db, user, agent, **config):
    return create_agent_trigger(
        db,
        user_id=user.id,
        agent_id=agent.id,
        trigger_type="github",
        enabled=False,
        config=_cfg(db, user, **config),
    )[0]


def test_delete_during_first_registration_tears_down_with_the_creating_account(
    db_session, owner, github
):
    user, agent = owner
    _connect_github(db_session, user, token="gho_test", provider_user_id="1")
    disabled = _create_disabled(db_session, user, agent)
    trigger_id, agent_id, user_id = disabled.id, agent.id, user.id

    entered = threading.Event()
    release = threading.Event()

    def _gate():
        entered.set()
        assert release.wait(20)

    github.post_gate = _gate
    enable = _in_thread(
        lambda: _update_in_new_session(user_id, agent_id, trigger_id, {"enabled": True})
    )
    assert entered.wait(20)
    _connect_github(db_session, user, token="gho_newer", provider_user_id="2")

    def _delete():
        db = next(get_db())
        try:
            delete_agent_trigger(
                db, user_id=user_id, agent_id=agent_id, trigger_id=trigger_id
            )
        finally:
            db.close()

    delete = _in_thread(_delete)
    _wait_for(lambda: _committed(trigger_id, lambda r: r.id) is None)
    github.tokens.clear()
    release.set()
    try:
        enable()
    except TriggerNotFoundError:
        pass  # the update's final refresh found the row already deleted
    delete()

    assert github.hooks == {}
    assert set(github.tokens) == {"Bearer gho_test"}


def test_update_never_returns_or_writes_a_row_that_reused_the_trigger_id(
    db_session, owner, github
):
    user, agent = owner
    _connect_github(db_session, user)
    disabled = _create_disabled(db_session, user, agent)
    trigger_id, agent_id, user_id = disabled.id, agent.id, user.id
    # Another owner, who will create the trigger that reuses the id.
    other = User(username="gh-other", password_hash="hash", is_admin=False)
    db_session.add(other)
    db_session.commit()
    other_agent = Agent(
        user_id=other.id,
        name="Other Agent",
        description="other",
        instructions="other",
        execution_mode="balanced",
        models={"general": "test-model"},
        knowledge_bases=[],
        skills=[],
        tool_categories=[],
        suggested_prompts=[],
        status=AgentStatus.PUBLISHED,
    )
    db_session.add(other_agent)
    db_session.commit()
    _connect_github(db_session, other, token="gho_other", provider_user_id="7")

    entered = threading.Event()
    release = threading.Event()

    def _gate():
        entered.set()
        assert release.wait(20)

    github.post_gate = _gate
    enable = _in_thread(
        lambda: _update_in_new_session(user_id, agent_id, trigger_id, {"enabled": True})
    )
    assert entered.wait(20)

    def _delete():
        db = next(get_db())
        try:
            delete_agent_trigger(
                db, user_id=user_id, agent_id=agent_id, trigger_id=trigger_id
            )
        finally:
            db.close()

    delete = _in_thread(_delete)
    _wait_for(lambda: _committed(trigger_id, lambda r: r.id) is None)
    # SQLite hands the freed highest id to the next insert.
    replacement = _create_disabled(
        db_session, other, other_agent, repository="Acme/Other"
    )
    assert replacement.id == trigger_id
    release.set()
    # The original owner's update must report "not found", never the other
    # owner's trigger, and must not write the old binding into that row.
    with pytest.raises(TriggerNotFoundError):
        enable()
    delete()

    db_session.expire_all()
    row = db_session.get(AgentTrigger, trigger_id)
    assert row.user_id == other.id
    assert row.resource_id == "acme/other"
    assert row.provisioning_status is None
    assert github.hooks == {}


def test_a_token_inside_the_refresh_window_is_rotated_before_teardown(
    db_session, owner, github
):
    from xagent.web.tools import config as tools_config

    user, agent = owner
    account = _connect_github(db_session, user)
    trigger = _create(db_session, user, agent)
    # Not expired yet, but inside the shared refresh window.
    account.expires_at = datetime.now(timezone.utc) + timedelta(minutes=2)
    db_session.commit()
    refreshed: list[int] = []

    async def _rotate(db, oauth_account, provider, **kwargs):
        refreshed.append(int(oauth_account.id))
        oauth_account.access_token = "gho_rotated"
        oauth_account.expires_at = datetime.now(timezone.utc) + timedelta(hours=8)
        db.flush()
        return True

    with patch.object(tools_config, "refresh_oauth_token_if_needed", _rotate):
        delete_agent_trigger(
            db_session, user_id=user.id, agent_id=agent.id, trigger_id=trigger.id
        )

    assert refreshed == [account.id]
    assert github.hooks == {}


def test_teardown_ignores_a_same_repository_trigger_that_reused_the_id(
    db_session, owner, github
):
    from xagent.web.services.triggers import unregister_deleted_trigger_bindings

    user, agent = owner
    _connect_github(db_session, user)
    original = _create(db_session, user, agent)
    snapshot = (
        original,
        "github",
        dict(original.config),
        str(original.resource_id),
    )
    original_id = original.id
    db_session.expunge(original)
    db_session.delete(db_session.get(AgentTrigger, original_id))
    db_session.commit()  # the row goes away without its teardown
    replacement = _create(db_session, user, agent)  # same repository, reused id
    assert replacement.id == original_id

    unregister_deleted_trigger_bindings([snapshot])

    urls = [h["config"]["url"] for h in github.hooks.values()]
    assert len(urls) == 1 and urls[0].endswith(str(replacement.callback_id))


OWNER_KEY = "toby:ws-1:member-1"


def _create_with_key(db, user, agent, account, key, trusted=..., **extra):
    """Create as a trusted caller that vouches for ``key`` (default) or not."""
    return create_agent_trigger(
        db,
        user_id=user.id,
        agent_id=agent.id,
        trigger_type="github",
        config={
            "repository": "Acme/Widgets",
            "oauth_account_id": account.id,
            "resource_owner_key": key,
            **extra,
        },
        resource_owner_key=key if trusted is ... else trusted,
    )[0]


def test_owner_keyed_account_drives_create_disable_enable_delete(
    db_session, owner, github
):
    user, agent = owner
    member = _connect_github(
        db_session, user, token="gho_member", resource_owner_key=OWNER_KEY
    )
    trigger = _create_with_key(db_session, user, agent, member, OWNER_KEY)

    assert trigger.provisioning_status == TriggerProvisioningStatus.ACTIVE.value
    assert trigger.config["resource_owner_key"] == OWNER_KEY
    assert github.methods() == ["POST"]

    update_agent_trigger(
        db_session,
        user_id=user.id,
        agent_id=agent.id,
        trigger_id=trigger.id,
        updates={"enabled": False},
    )
    assert github.hooks == {}
    update_agent_trigger(
        db_session,
        user_id=user.id,
        agent_id=agent.id,
        trigger_id=trigger.id,
        updates={"enabled": True},
    )
    assert len(github.hooks) == 1
    delete_agent_trigger(
        db_session, user_id=user.id, agent_id=agent.id, trigger_id=trigger.id
    )
    assert github.hooks == {}
    assert set(github.tokens) == {"Bearer gho_member"}


def test_owner_key_must_match_the_account_exactly(db_session, owner, github):
    user, agent = owner
    ordinary = _connect_github(db_session, user, provider_user_id="1")
    member = _connect_github(
        db_session, user, provider_user_id="2", resource_owner_key=OWNER_KEY
    )
    cases = [
        (member, None),  # owned account, no key
        (ordinary, OWNER_KEY),  # ordinary account, key set
        (member, "toby:ws-1:someone-else"),  # different key
    ]
    for account, key in cases:
        with pytest.raises(TriggerServiceError):
            _create_with_key(db_session, user, agent, account, key)
    assert github.calls == []


def test_owner_key_is_pinned_for_the_triggers_lifetime(db_session, owner, github):
    user, agent = owner
    member = _connect_github(
        db_session, user, provider_user_id="2", resource_owner_key=OWNER_KEY
    )
    trigger = _create_with_key(db_session, user, agent, member, OWNER_KEY)
    for key in (None, "toby:ws-1:someone-else"):
        with pytest.raises(TriggerServiceError):
            update_agent_trigger(
                db_session,
                user_id=user.id,
                agent_id=agent.id,
                trigger_id=trigger.id,
                updates={
                    "config": {
                        "repository": "Acme/Widgets",
                        "oauth_account_id": member.id,
                        "resource_owner_key": key,
                    }
                },
            )
    assert trigger.config["resource_owner_key"] == OWNER_KEY


def test_blank_owner_key_is_rejected(db_session, owner, github):
    user, agent = owner
    member = _connect_github(
        db_session, user, provider_user_id="2", resource_owner_key=OWNER_KEY
    )
    with pytest.raises(TriggerServiceError):
        _create_with_key(db_session, user, agent, member, "  ")
    assert github.calls == []


def test_unkeyed_trigger_never_reaches_an_owned_account(db_session, owner, github):
    """Default None keeps the ordinary namespace: owned rows stay invisible."""
    user, agent = owner
    member = _connect_github(
        db_session, user, provider_user_id="2", resource_owner_key=OWNER_KEY
    )
    with pytest.raises(TriggerServiceError):
        create_agent_trigger(
            db_session,
            user_id=user.id,
            agent_id=agent.id,
            trigger_type="github",
            config={"repository": "Acme/Widgets", "oauth_account_id": member.id},
        )
    assert github.calls == []


def test_config_owner_key_needs_a_trusted_caller_to_vouch_for_it(
    db_session, owner, github
):
    """A key typed into public trigger JSON is not authority to use that grant."""
    user, agent = owner
    member = _connect_github(
        db_session, user, provider_user_id="2", resource_owner_key=OWNER_KEY
    )
    for trusted in (None, "toby:ws-1:someone-else"):
        with pytest.raises(TriggerServiceError):
            _create_with_key(db_session, user, agent, member, OWNER_KEY, trusted)
    assert github.calls == []


def test_stored_owner_key_can_be_resent_without_a_trusted_caller(
    db_session, owner, github
):
    user, agent = owner
    member = _connect_github(
        db_session, user, provider_user_id="2", resource_owner_key=OWNER_KEY
    )
    trigger = _create_with_key(db_session, user, agent, member, OWNER_KEY)
    update_agent_trigger(
        db_session,
        user_id=user.id,
        agent_id=agent.id,
        trigger_id=trigger.id,
        updates={
            "config": {
                "repository": "Acme/Widgets",
                "oauth_account_id": member.id,
                "resource_owner_key": OWNER_KEY,
                "event_types": ["push"],
            }
        },
    )
    assert trigger.config["event_types"] == ["push"]
    assert trigger.config["resource_owner_key"] == OWNER_KEY


def test_padded_owner_key_survives_an_untrusted_config_update(
    db_session, owner, github
):
    user, agent = owner
    member = _connect_github(
        db_session, user, provider_user_id="2", resource_owner_key=OWNER_KEY
    )
    padded = f"  {OWNER_KEY} "
    trigger = _create_with_key(db_session, user, agent, member, padded, trusted=padded)
    update_agent_trigger(
        db_session,
        user_id=user.id,
        agent_id=agent.id,
        trigger_id=trigger.id,
        updates={
            "config": {
                "repository": "Acme/Widgets",
                "oauth_account_id": member.id,
                "resource_owner_key": OWNER_KEY,
                "event_types": ["push"],
            }
        },
    )
    assert trigger.config["event_types"] == ["push"]
