"""GitHub trigger provider (inbound): signed delivery, dedup, audit, body cap."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from xagent.web.api.triggers import _callback_url, _read_callback_body
from xagent.web.models.agent import Agent, AgentStatus
from xagent.web.models.database import Base, get_db, get_engine, init_db
from xagent.web.models.trigger import (
    AgentTrigger,
    TriggerAudit,
    TriggerAuditOutcome,
    TriggerRun,
)
from xagent.web.models.user import User
from xagent.web.services.trigger_providers import (
    CallbackRequestContext,
    GithubProvider,
    process_trigger_callback,
    sign_github_payload,
)
from xagent.web.services.trigger_providers.github import MAX_BODY_BYTES
from xagent.web.services.triggers import (
    TriggerServiceError,
    create_agent_trigger,
    update_agent_trigger,
)


@pytest.fixture()
def db_session(tmp_path):
    init_db(db_url=f"sqlite:///{tmp_path / 'github_trigger.db'}")
    db = next(get_db())
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=get_engine())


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


def _create(db, user, agent, **config):
    """Create a trigger; returns (trigger, plaintext secret shown once)."""
    return create_agent_trigger(
        db,
        user_id=user.id,
        agent_id=agent.id,
        trigger_type="github",
        config={"repository": "Acme/Widgets", **config},
    )


def _delivery(
    trigger: AgentTrigger,
    event: str,
    payload: dict[str, Any],
    *,
    secret: str,
    delivery: str = "d-1",
    signature: str | None = None,
) -> tuple[CallbackRequestContext, bytes]:
    body = json.dumps(payload).encode()
    headers = {
        "x-github-event": event,
        "x-github-delivery": delivery,
        "x-hub-signature-256": (
            signature if signature is not None else sign_github_payload(secret, body)
        ),
    }
    context = CallbackRequestContext(
        provider="github",
        callback_id=str(trigger.callback_id),
        headers=headers,
        remote_ip="203.0.113.7",
    )
    return context, body


def _pr_payload(action: str = "opened", repo: str = "Acme/Widgets") -> dict[str, Any]:
    return {
        "action": action,
        "repository": {"full_name": repo, "private": True},
        "sender": {"login": "octo"},
        "pull_request": {
            "number": 7,
            "title": "Add widgets",
            "html_url": f"https://github.com/{repo}/pull/7",
            "user": {"login": "octo"},
            "base": {"ref": "main"},
            "head": {"ref": "feat/w"},
        },
    }


def _run(coro):
    return asyncio.run(coro)


def _audits(db) -> list[TriggerAudit]:
    return db.query(TriggerAudit).order_by(TriggerAudit.id).all()


def test_creation_hands_out_the_callback_id_and_secret_once(db_session, owner):
    user, agent = owner
    trigger, secret = _create(db_session, user, agent)

    assert trigger.callback_id and secret
    assert trigger.resource_id == "acme/widgets"


def test_signed_event_fires_exactly_once_and_dedups_delivery(db_session, owner):
    user, agent = owner
    trigger, secret = _create(db_session, user, agent)

    context, body = _delivery(trigger, "pull_request", _pr_payload(), secret=secret)
    first = _run(process_trigger_callback(db_session, context=context, raw_body=body))
    again = _run(process_trigger_callback(db_session, context=context, raw_body=body))

    assert first.status_code == 200
    assert len(first.runs) == 1
    assert again.status_code == 200
    assert again.runs == [] and again.duplicates == 1
    assert db_session.query(TriggerRun).count() == 1
    assert db_session.query(TriggerRun).one().source_event_id == "d-1"


def test_normalized_pull_request_event_shape(db_session, owner):
    user, agent = owner
    trigger, secret = _create(db_session, user, agent)
    context, body = _delivery(trigger, "pull_request", _pr_payload(), secret=secret)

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
def test_supported_events_normalize(db_session, owner, event, payload, expected):
    user, agent = owner
    trigger, secret = _create(db_session, user, agent)
    payload = {"repository": {"full_name": "Acme/Widgets"}, **payload}
    context, body = _delivery(trigger, event, payload, secret=secret)

    events = _run(
        GithubProvider().parse_events(
            context, db=db_session, trigger=trigger, raw_body=body
        )
    )

    assert [e.event_type for e in events] == [expected]


def test_unsupported_events_are_acknowledged_without_firing(db_session, owner):
    user, agent = owner
    trigger, secret = _create(db_session, user, agent)

    context, body = _delivery(
        trigger,
        "star",
        {"action": "created", "repository": {"full_name": "Acme/Widgets"}},
        secret=secret,
    )
    result = _run(process_trigger_callback(db_session, context=context, raw_body=body))

    assert result.status_code == 200 and result.runs == []


def test_bad_signature_is_rejected_and_audited(db_session, owner):
    user, agent = owner
    trigger, _ = _create(db_session, user, agent)

    context, body = _delivery(trigger, "pull_request", _pr_payload(), secret="wrong")
    result = _run(process_trigger_callback(db_session, context=context, raw_body=body))

    assert result.status_code == 401
    assert db_session.query(TriggerRun).count() == 0
    assert _audits(db_session)[-1].outcome == (
        TriggerAuditOutcome.REJECTED_SIGNATURE.value
    )


@pytest.mark.parametrize("signature", ["sha256=\xe9abc", "sha256=" + "é" * 8, ""])
def test_malformed_or_non_ascii_signature_is_a_rejection(db_session, owner, signature):
    user, agent = owner
    trigger, secret = _create(db_session, user, agent)

    context, body = _delivery(
        trigger, "pull_request", _pr_payload(), secret=secret, signature=signature
    )
    result = _run(process_trigger_callback(db_session, context=context, raw_body=body))

    assert result.status_code == 401
    assert _audits(db_session)[-1].outcome == (
        TriggerAuditOutcome.REJECTED_SIGNATURE.value
    )


def test_ping_is_acknowledged_only_when_signed(db_session, owner):
    user, agent = owner
    trigger, secret = _create(db_session, user, agent)

    good, body = _delivery(trigger, "ping", {"zen": "hi"}, secret=secret)
    ok = _run(process_trigger_callback(db_session, context=good, raw_body=body))
    bad, body = _delivery(trigger, "ping", {"zen": "hi"}, secret="wrong")
    rejected = _run(process_trigger_callback(db_session, context=bad, raw_body=body))

    assert ok.status_code == 200 and ok.runs == []
    assert rejected.status_code == 401


def test_delivery_for_another_repository_is_rejected(db_session, owner):
    user, agent = owner
    trigger, secret = _create(db_session, user, agent)

    context, body = _delivery(
        trigger, "pull_request", _pr_payload(repo="Acme/Other"), secret=secret
    )
    result = _run(process_trigger_callback(db_session, context=context, raw_body=body))

    assert result.status_code == 403
    assert db_session.query(TriggerRun).count() == 0
    assert _audits(db_session)[-1].outcome == (
        TriggerAuditOutcome.REJECTED_RESOURCE.value
    )


def test_repository_match_ignores_case(db_session, owner):
    user, agent = owner
    trigger, secret = _create(db_session, user, agent, repository="ACME/widgets")

    context, body = _delivery(
        trigger, "pull_request", _pr_payload(repo="acme/WIDGETS"), secret=secret
    )
    result = _run(process_trigger_callback(db_session, context=context, raw_body=body))

    assert len(result.runs) == 1


def test_missing_delivery_id_is_rejected(db_session, owner):
    user, agent = owner
    trigger, secret = _create(db_session, user, agent)
    context, body = _delivery(trigger, "pull_request", _pr_payload(), secret=secret)
    headers = {k: v for k, v in context.headers.items() if k != "x-github-delivery"}
    context = CallbackRequestContext(
        provider="github",
        callback_id=context.callback_id,
        headers=headers,
        remote_ip=context.remote_ip,
    )

    result = _run(process_trigger_callback(db_session, context=context, raw_body=body))

    assert result.status_code == 401


def test_event_types_filter_deliveries(db_session, owner):
    user, agent = owner
    trigger, secret = _create(
        db_session, user, agent, event_types=["pull_request.opened"]
    )

    wanted, body = _delivery(
        trigger, "pull_request", _pr_payload("opened"), secret=secret
    )
    other, body2 = _delivery(
        trigger, "pull_request", _pr_payload("closed"), secret=secret, delivery="d-2"
    )
    fired = _run(process_trigger_callback(db_session, context=wanted, raw_body=body))
    skipped = _run(process_trigger_callback(db_session, context=other, raw_body=body2))

    assert len(fired.runs) == 1
    assert skipped.runs == [] and skipped.filtered_events == 1


def test_disabled_trigger_does_not_fire(db_session, owner):
    user, agent = owner
    trigger, secret = _create(db_session, user, agent)
    trigger.enabled = False
    db_session.commit()

    context, body = _delivery(trigger, "pull_request", _pr_payload(), secret=secret)
    result = _run(process_trigger_callback(db_session, context=context, raw_body=body))

    assert result.status_code == 409 and result.runs == []


def test_rotating_the_secret_invalidates_the_old_one(db_session, owner):
    user, agent = owner
    trigger, old_secret = _create(db_session, user, agent)

    _, new_secret = update_agent_trigger(
        db_session,
        user_id=user.id,
        agent_id=agent.id,
        trigger_id=trigger.id,
        updates={"rotate_secret": True},
    )

    assert new_secret and new_secret != old_secret
    stale, body = _delivery(trigger, "pull_request", _pr_payload(), secret=old_secret)
    fresh, body2 = _delivery(trigger, "pull_request", _pr_payload(), secret=new_secret)
    assert (
        _run(
            process_trigger_callback(db_session, context=stale, raw_body=body)
        ).status_code
        == 401
    )
    assert (
        len(
            _run(
                process_trigger_callback(db_session, context=fresh, raw_body=body2)
            ).runs
        )
        == 1
    )


def test_a_chosen_secret_is_accepted(db_session, owner):
    user, agent = owner
    trigger, secret = create_agent_trigger(
        db_session,
        user_id=user.id,
        agent_id=agent.id,
        trigger_type="github",
        config={"repository": "Acme/Widgets"},
        secret="chosen-secret",
    )

    assert secret == "chosen-secret"
    context, body = _delivery(
        trigger, "pull_request", _pr_payload(), secret="chosen-secret"
    )
    assert (
        _run(
            process_trigger_callback(db_session, context=context, raw_body=body)
        ).status_code
        == 200
    )


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"repository": "not-a-repo"},
        {"repository": "a/b/c"},
        {"repository": "../x"},
        {"repository": "a/b", "event_types": ["pull_request"]},
        {"repository": "a/b", "event_types": ["star.created"]},
        {"repository": "a/b", "event_types": ["push.created"]},
    ],
)
def test_invalid_config_is_rejected(db_session, owner, config):
    user, agent = owner
    with pytest.raises(TriggerServiceError):
        create_agent_trigger(
            db_session,
            user_id=user.id,
            agent_id=agent.id,
            trigger_type="github",
            config=config,
        )


def test_callback_url_is_returned_for_owner_registration(db_session, owner):
    user, agent = owner
    trigger, _ = _create(db_session, user, agent)

    with patch(
        "xagent.web.api.triggers.get_trigger_callback_base_url",
        return_value="https://api.example.test/",
    ):
        assert _callback_url(trigger) == (
            f"https://api.example.test/api/triggers/callback/github/{trigger.callback_id}"
        )
    with patch(
        "xagent.web.api.triggers.get_trigger_callback_base_url", return_value=None
    ):
        assert _callback_url(trigger) is None


class _FakeRequest:
    def __init__(self, chunks: list[bytes], content_length: str | None = None):
        self.headers = {"content-length": content_length} if content_length else {}
        self._chunks = chunks

    async def stream(self):
        for chunk in self._chunks:
            yield chunk

    async def body(self):  # pragma: no cover - must not be used for github
        raise AssertionError("unbounded read")


def test_body_cap_matches_githubs_25mb_limit():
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
