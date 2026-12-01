"""GitHub trigger provider: inbound repository webhooks on the callback route.

The trigger owner registers the webhook on GitHub themselves, pointing it at
the trigger's callback URL with the trigger's secret (``content type:
application/json``). This provider only authenticates and interprets the
deliveries: ``X-Hub-Signature-256`` HMAC over the raw body with the trigger's
encrypted secret, the repository named in the (authenticated) payload against
the trigger's repository, and ``X-GitHub-Delivery`` as the dedupe key. It never
calls the GitHub API and is channel-agnostic: it only produces normalized
events for the shared pipeline.

Event types are ``<event>.<action>`` for pull_request, issues, issue_comment
and pull_request_review (e.g. ``pull_request.opened``), and the bare event
name for push, create and delete.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any, Mapping

from pydantic import ValidationError
from sqlalchemy.orm import Session

from ....core.utils.encryption import decrypt_value
from ...models.trigger import AgentTrigger, TriggerProvisioningStatus, TriggerType
from .base import (
    CallbackRequestContext,
    TriggerConfigError,
    TriggerEventParseError,
)
from .registry import register_trigger_provider
from .schemas import (
    GITHUB_ACTION_EVENTS,
    GITHUB_HOOK_EVENTS,
    AckPolicy,
    ChallengeResponse,
    NormalizedEvent,
    RegistrationResult,
    VerificationResult,
    parse_trigger_config,
)

SIGNATURE_HEADER = "x-hub-signature-256"
EVENT_HEADER = "x-github-event"
DELIVERY_HEADER = "x-github-delivery"
# GitHub caps webhook payloads at 25 MB; anything larger is not from GitHub.
MAX_BODY_BYTES = 25 * 1024 * 1024
_TEXT_LIMIT = 4000
_COMMIT_LIMIT = 20


def sign_github_payload(secret: str, raw_body: bytes) -> str:
    """Compute the ``X-Hub-Signature-256`` header value for a body."""
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _obj(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: object) -> str | None:
    if value is None:
        return None
    return str(value)[:_TEXT_LIMIT]


def _user(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict) or not value.get("login"):
        return None
    return {"login": value.get("login"), "url": value.get("html_url")}


def _pull_request(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    base = _obj(value.get("base"))
    head = _obj(value.get("head"))
    return {
        "number": value.get("number"),
        "title": _text(value.get("title")),
        "url": value.get("html_url"),
        "state": value.get("state"),
        "draft": value.get("draft"),
        "merged": value.get("merged"),
        "author": _user(value.get("user")),
        "base_ref": base.get("ref"),
        "head_ref": head.get("ref"),
        "body": _text(value.get("body")),
    }


def _issue(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    raw_labels = value.get("labels")
    labels: list[Any] = raw_labels if isinstance(raw_labels, list) else []
    return {
        "number": value.get("number"),
        "title": _text(value.get("title")),
        "url": value.get("html_url"),
        "state": value.get("state"),
        "author": _user(value.get("user")),
        "labels": [
            str(label.get("name")) for label in labels if isinstance(label, dict)
        ],
        "is_pull_request": "pull_request" in value,
        "body": _text(value.get("body")),
    }


def _comment_like(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    return {
        "id": value.get("id"),
        "url": value.get("html_url"),
        "state": value.get("state"),
        "author": _user(value.get("user")),
        "body": _text(value.get("body")),
    }


def _commits(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [
        {
            "id": commit.get("id"),
            "message": _text(commit.get("message")),
            "url": commit.get("url"),
            "author": (commit.get("author") or {}).get("name"),
        }
        for commit in value[:_COMMIT_LIMIT]
        if isinstance(commit, dict)
    ]


def normalize_github_event(
    event: str, payload: dict[str, Any], *, delivery_id: str | None
) -> NormalizedEvent | None:
    """Normalize one verified delivery; None for events this provider ignores."""
    if event not in GITHUB_HOOK_EVENTS:
        return None
    action = payload.get("action")
    if event in GITHUB_ACTION_EVENTS:
        if not isinstance(action, str) or not action:
            return None
        event_type = f"{event}.{action}"
    else:
        event_type = event

    repository = payload.get("repository")
    repo = repository if isinstance(repository, dict) else {}
    full_name = repo.get("full_name")
    body: dict[str, Any] = {
        "provider": "github",
        "event": event,
        "action": action if isinstance(action, str) else None,
        "delivery_id": delivery_id,
        "repository": {
            "full_name": full_name,
            "url": repo.get("html_url"),
            "private": repo.get("private"),
        },
        "sender": _user(payload.get("sender")),
    }
    if event == "pull_request":
        body["pull_request"] = _pull_request(payload.get("pull_request"))
    elif event == "issues":
        body["issue"] = _issue(payload.get("issue"))
    elif event == "issue_comment":
        body["issue"] = _issue(payload.get("issue"))
        body["comment"] = _comment_like(payload.get("comment"))
    elif event == "pull_request_review":
        body["pull_request"] = _pull_request(payload.get("pull_request"))
        body["review"] = _comment_like(payload.get("review"))
    elif event == "push":
        head_commit = payload.get("head_commit")
        pusher = payload.get("pusher")
        all_commits = payload.get("commits")
        body.update(
            {
                "ref": payload.get("ref"),
                "before": payload.get("before"),
                "after": payload.get("after"),
                "compare_url": payload.get("compare"),
                "created": payload.get("created"),
                "deleted": payload.get("deleted"),
                "forced": payload.get("forced"),
                "pusher": pusher.get("name") if isinstance(pusher, dict) else None,
                "head_commit": _commits([head_commit])[0]
                if isinstance(head_commit, dict)
                else None,
                "commit_count": len(all_commits)
                if isinstance(all_commits, list)
                else 0,
                "commits": _commits(all_commits),
            }
        )
    else:  # create / delete
        body.update({"ref": payload.get("ref"), "ref_type": payload.get("ref_type")})
    return NormalizedEvent(
        event_type=event_type,
        source_event_id=delivery_id,
        resource_id=str(full_name) if full_name else None,
        payload=body,
    )


class GithubProvider:
    """Inbound GitHub repository-webhook provider for the callback pipeline."""

    name = TriggerType.GITHUB.value
    # GitHub does not retry deliveries; a rejected one is visible in its
    # delivery log, so use the default (non-2xx) statuses.
    ack_policy = AckPolicy()
    max_body_bytes = MAX_BODY_BYTES

    def validate_config(self, config: Mapping[str, Any]) -> Any:
        try:
            return parse_trigger_config(self.name, dict(config))
        except ValidationError as exc:
            raise TriggerConfigError(str(exc)) from exc

    def locate_trigger(self, db: Session, callback_id: str) -> AgentTrigger | None:
        return (
            db.query(AgentTrigger)
            .filter(
                AgentTrigger.callback_id == callback_id,
                AgentTrigger.type == self.name,
            )
            .first()
        )

    def handle_challenge(
        self, context: CallbackRequestContext, raw_body: bytes
    ) -> ChallengeResponse | None:
        # GitHub's ``ping`` needs no special answer: it is verified like any
        # delivery and then acknowledged as an event this provider ignores, so
        # an unauthenticated caller cannot probe callback ids.
        return None

    def authorize_resource(
        self,
        trigger: AgentTrigger,
        attested_resource_id: str | None,
        event: NormalizedEvent,
    ) -> bool:
        if not trigger.resource_id or not attested_resource_id:
            return False
        return (
            str(trigger.resource_id).strip().lower()
            == attested_resource_id.strip().lower()
        )

    async def verify(
        self,
        context: CallbackRequestContext,
        *,
        db: Session,
        trigger: AgentTrigger | None,
        raw_body: bytes,
    ) -> VerificationResult:
        if trigger is None or not trigger.secret_encrypted:
            return VerificationResult.reject("GitHub trigger has no signing secret")
        signature = (context.header(SIGNATURE_HEADER) or "").strip()
        if not signature.startswith("sha256="):
            return VerificationResult.reject("Missing GitHub signature header")
        if not signature.isascii():
            # compare_digest raises TypeError on non-ASCII text.
            return VerificationResult.reject("Invalid GitHub signature")
        secret = decrypt_value(str(trigger.secret_encrypted))
        expected = sign_github_payload(secret, raw_body)
        if not hmac.compare_digest(expected, signature):
            return VerificationResult.reject("Invalid GitHub signature")
        if not (context.header(DELIVERY_HEADER) or "").strip():
            return VerificationResult.reject("Missing GitHub delivery id")

        # The body is authentic from here on, so its repository is attested.
        full_name = ""
        try:
            decoded = json.loads(raw_body.decode("utf-8"))
            repository = (
                decoded.get("repository") if isinstance(decoded, dict) else None
            )
            if isinstance(repository, dict):
                full_name = str(repository.get("full_name") or "")
        except (UnicodeDecodeError, ValueError):
            pass
        return VerificationResult.ok(attested_resource_id=full_name or None)

    async def register(
        self, db: Session, trigger: AgentTrigger, config: Any
    ) -> RegistrationResult:
        # Nothing to provision: the owner registers the webhook on GitHub.
        return RegistrationResult(status=TriggerProvisioningStatus.ACTIVE)

    async def unregister(
        self,
        db: Session,
        trigger: AgentTrigger,
        config: Any,
        *,
        resource_id: str | None = None,
    ) -> None:
        return None

    async def parse_events(
        self,
        context: CallbackRequestContext,
        *,
        db: Session,
        trigger: AgentTrigger | None,
        raw_body: bytes,
    ) -> list[NormalizedEvent]:
        event = (context.header(EVENT_HEADER) or "").strip()
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise TriggerEventParseError("GitHub payload must be JSON") from exc
        if not isinstance(payload, dict):
            raise TriggerEventParseError("GitHub payload must be a JSON object")
        normalized = normalize_github_event(
            event,
            payload,
            delivery_id=(context.header(DELIVERY_HEADER) or "").strip() or None,
        )
        return [normalized] if normalized is not None else []

    async def finalize_callback(
        self,
        *,
        db: Session,
        context: CallbackRequestContext,
        trigger: AgentTrigger | None,
        events: list[NormalizedEvent],
        raw_body: bytes,
    ) -> None:
        """GitHub delivery has no cursor state to advance."""


register_trigger_provider(GithubProvider(), replace=True)
