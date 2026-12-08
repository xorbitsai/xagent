"""GitHub trigger provider: repository webhooks on the unified callback route.

Each trigger owns one repository webhook, created with the trigger owner's
connected GitHub account. Deliveries are authenticated with GitHub's
``X-Hub-Signature-256`` HMAC over the raw body using the trigger's encrypted
secret, and deduplicated on ``X-GitHub-Delivery``. The provider is
channel-agnostic: it only produces normalized events for the shared pipeline.

Event types are ``<event>.<action>`` for pull_request, issues, issue_comment
and pull_request_review (e.g. ``pull_request.opened``), and the bare event
name for push, create and delete.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
from dataclasses import dataclass
from typing import Any, Mapping

from pydantic import ValidationError
from sqlalchemy.orm import Session

from ....config import get_trigger_callback_base_url
from ....core.utils.encryption import decrypt_value
from ...models.trigger import AgentTrigger, TriggerProvisioningStatus, TriggerType
from ..github_provisioning import (
    GithubProvisioningError,
    async_provisioning_lock,
    create_hook,
    delete_hooks_for_callback,
    ensure_fresh_token,
    join_binding,
    lock_trigger_row,
    release_non_row_locked_transaction,
    resolve_github_account,
    split_binding,
    update_hook,
)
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

logger = logging.getLogger(__name__)

SIGNATURE_HEADER = "x-hub-signature-256"
EVENT_HEADER = "x-github-event"
DELIVERY_HEADER = "x-github-delivery"
HOOK_ID_HEADER = "x-github-hook-id"
# GitHub caps webhook payloads at 25 MB; anything larger is not from GitHub.
MAX_BODY_BYTES = 25 * 1024 * 1024
_TEXT_LIMIT = 4000
_COMMIT_LIMIT = 20

CALLBACK_BASE_URL_MISSING_ERROR = (
    "Trigger callback base URL is not configured (XAGENT_PUBLIC_API_BASE_URL)"
)


def sign_github_payload(secret: str, raw_body: bytes) -> str:
    """Compute the ``X-Hub-Signature-256`` header value for a body."""
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def github_callback_url(base_url: str, callback_id: str) -> str:
    return f"{base_url.rstrip('/')}/api/triggers/callback/github/{callback_id}"


def hook_events_for(config: Mapping[str, Any]) -> list[str]:
    """GitHub hook-level events to subscribe to for a trigger config."""
    allow_list = config.get("event_types")
    if not isinstance(allow_list, list) or not allow_list:
        return list(GITHUB_HOOK_EVENTS)
    wanted = {str(item).partition(".")[0] for item in allow_list}
    return [event for event in GITHUB_HOOK_EVENTS if event in wanted]


def _obj(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _stored_config(trigger: AgentTrigger) -> dict[str, Any]:
    config = trigger.config
    return dict(config) if isinstance(config, dict) else {}


@dataclass(frozen=True)
class _TriggerIdentity:
    """What makes a row *this* trigger: its id alone is not enough on SQLite.

    ``callback_id`` is random and unique across all triggers, so matching it
    proves the row is the same trigger and not a later one that reused its
    integer id.
    """

    trigger_id: int
    callback_id: str
    user_id: int


def _reload_verified(db: Session, identity: _TriggerIdentity) -> AgentTrigger | None:
    """Row-lock the trigger and confirm it is still the one registration began with.

    Returns None (releasing the lock) when the row is gone or its id now belongs
    to a different trigger.
    """
    row = lock_trigger_row(db, identity.trigger_id)
    if (
        row is None
        or not identity.callback_id
        or str(row.callback_id or "") != identity.callback_id
    ):
        db.rollback()
        return None
    return row


def _text(value: object) -> str | None:
    if value is None:
        return None
    return str(value)[:_TEXT_LIMIT]


def _timestamp(value: object) -> str | int | float | None:
    """A GitHub timestamp: ISO-8601 text, or epoch seconds (push ``repository``).

    Anything else in an untrusted payload is dropped rather than coerced.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        return value[:_TEXT_LIMIT]
    if isinstance(value, (int, float)):
        return value
    return None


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
        "created_at": _timestamp(value.get("created_at")),
        "closed_at": _timestamp(value.get("closed_at")),
        "updated_at": _timestamp(value.get("updated_at")),
        "merged_at": _timestamp(value.get("merged_at")),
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
        "created_at": _timestamp(value.get("created_at")),
        "closed_at": _timestamp(value.get("closed_at")),
        "updated_at": _timestamp(value.get("updated_at")),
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
            "default_branch": _text(repo.get("default_branch")),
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
        body["repository"]["pushed_at"] = _timestamp(repo.get("pushed_at"))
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
                "head_commit": {
                    **_commits([head_commit])[0],
                    "timestamp": _timestamp(head_commit.get("timestamp")),
                }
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
    """GitHub repository-webhook provider for the unified callback pipeline."""

    name = TriggerType.GITHUB.value
    # GitHub does not retry deliveries; a rejected one is simply visible in its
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
        # ``ping`` is answered after signature verification (see parse_events)
        # so an unauthenticated caller cannot probe callback ids.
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
        # The hook id binds the delivery to the hook this trigger registered.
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
        hook_id = (context.header(HOOK_ID_HEADER) or "").strip()
        attested = (
            join_binding(full_name, int(hook_id))
            if (full_name and hook_id.isdecimal())
            else None
        )
        return VerificationResult.ok(attested_resource_id=attested)

    async def register(
        self, db: Session, trigger: AgentTrigger, config: Any
    ) -> RegistrationResult:
        # The trigger's identity, captured before anything can change the row.
        # SQLite reuses the id of a deleted highest-id row, so every write-back
        # below re-verifies this identity rather than trusting the integer id.
        identity = _TriggerIdentity(
            trigger_id=int(trigger.id),
            callback_id=str(trigger.callback_id or ""),
            user_id=int(trigger.user_id),
        )
        try:
            base_url = get_trigger_callback_base_url()
            if not base_url:
                raise GithubProvisioningError(CALLBACK_BASE_URL_MISSING_ERROR)
            # Serialize account choice -> hook write -> persist per trigger, so
            # a stale request cannot reinstall an older secret and a concurrent
            # update/delete cannot act on an account the hook was not made with.
            async with async_provisioning_lock(identity.trigger_id):
                fresh = _reload_verified(db, identity)
                if fresh is None or not bool(fresh.enabled):
                    return RegistrationResult(status=TriggerProvisioningStatus.PENDING)
                if not fresh.secret_encrypted:
                    raise GithubProvisioningError(
                        "GitHub trigger has no callback secret"
                    )
                current = self.validate_config(_stored_config(fresh))
                account = resolve_github_account(
                    db,
                    user_id=identity.user_id,
                    oauth_account_id=current.oauth_account_id,
                    resource_owner_key=current.resource_owner_key,
                )
                # Refresh commits, which also ends the row lock: reload after.
                token = await ensure_fresh_token(db, account)
                fresh = _reload_verified(db, identity)
                if fresh is None or not bool(fresh.enabled):
                    return RegistrationResult(status=TriggerProvisioningStatus.PENDING)
                current = self.validate_config(_stored_config(fresh))
                repository = str(current.repository)
                _, hook_id = split_binding(
                    str(fresh.resource_id) if fresh.resource_id else None
                )
                callback_url = github_callback_url(base_url, identity.callback_id)
                secret = decrypt_value(str(fresh.secret_encrypted))
                events = hook_events_for(_stored_config(fresh))
                release_non_row_locked_transaction(db)
                hook = None
                if hook_id is not None:
                    hook = await asyncio.to_thread(
                        update_hook,
                        token,
                        repository,
                        hook_id,
                        callback_url=callback_url,
                        secret=secret,
                        events=events,
                    )
                if hook is None:
                    hook = await asyncio.to_thread(
                        create_hook,
                        token,
                        repository,
                        callback_url=callback_url,
                        secret=secret,
                        events=events,
                    )
                # The row may have been deleted (or its id reused by another
                # trigger) during the HTTP call. Then its deleter's teardown,
                # which waits for this lock, removes the hook by callback URL,
                # so there is nothing to persist.
                latest = _reload_verified(db, identity)
                if latest is None:
                    return RegistrationResult(status=TriggerProvisioningStatus.PENDING)
                binding = join_binding(repository.lower(), hook.hook_id)
                setattr(latest, "resource_id", binding)
                setattr(
                    latest,
                    "provisioning_status",
                    TriggerProvisioningStatus.ACTIVE.value,
                )
                setattr(latest, "provisioning_error", None)
                db.add(latest)
                db.commit()
                return RegistrationResult(
                    status=TriggerProvisioningStatus.ACTIVE, resource_id=binding
                )
        except GithubProvisioningError as exc:
            logger.warning(
                "GitHub hook provisioning failed for trigger %s: %s",
                identity.trigger_id,
                exc,
            )
            db.rollback()
            try:
                target = _reload_verified(db, identity)
            except GithubProvisioningError:
                target = None  # lock timeout: the failure stays unrecorded
            if target is None:
                return RegistrationResult(
                    status=TriggerProvisioningStatus.FAILED, error=str(exc)
                )
            setattr(
                target, "provisioning_status", TriggerProvisioningStatus.FAILED.value
            )
            setattr(target, "provisioning_error", str(exc))
            db.add(target)
            db.commit()
            return RegistrationResult(
                status=TriggerProvisioningStatus.FAILED, error=str(exc)
            )

    async def unregister(
        self,
        db: Session,
        trigger: AgentTrigger,
        config: Any,
        *,
        resource_id: str | None = None,
    ) -> None:
        repository, _ = split_binding(resource_id)
        if repository is None:
            return
        # Read before any commit: the trigger row may already be deleted.
        user_id = int(trigger.user_id)
        trigger_id = int(trigger.id)
        callback_id = str(trigger.callback_id or "")
        if not callback_id:
            return  # never had a callback URL, so no hook can point at it
        try:
            stored = self.validate_config(config if isinstance(config, dict) else {})
            account_id = stored.oauth_account_id
            owner_key = stored.resource_owner_key
        except TriggerConfigError:
            logger.warning(
                "GitHub trigger %s has no usable account in its config; "
                "its webhook on %s cannot be removed automatically",
                trigger_id,
                repository,
            )
            return
        try:
            account = resolve_github_account(
                db,
                user_id=user_id,
                oauth_account_id=account_id,
                resource_owner_key=owner_key,
            )
            # Refresh commits, so it runs before the row lock is taken.
            token = await ensure_fresh_token(db, account)
            async with async_provisioning_lock(trigger_id):
                try:
                    current = lock_trigger_row(db, trigger_id)
                    if (
                        current is not None
                        and str(current.callback_id or "") == callback_id
                        and bool(current.enabled)
                        and split_binding(
                            str(current.resource_id) if current.resource_id else None
                        )[0]
                        == repository
                    ):
                        # An enabled trigger still owns this repository's hook
                        # (a concurrent re-enable or an unchanged binding);
                        # registration keeps it in sync, so do not delete it.
                        return
                    release_non_row_locked_transaction(db)
                    await asyncio.to_thread(
                        delete_hooks_for_callback, token, repository, callback_id
                    )
                finally:
                    db.rollback()  # end the transaction holding the row lock
        except GithubProvisioningError as exc:
            # Raised so trigger CRUD logs the leak; the row is already gone or
            # re-bound, so there is nothing to roll back here.
            raise RuntimeError(
                f"Could not delete the GitHub webhook on {repository}: {exc}"
            ) from exc

    async def parse_events(
        self,
        context: CallbackRequestContext,
        *,
        db: Session,
        trigger: AgentTrigger | None,
        raw_body: bytes,
    ) -> list[NormalizedEvent]:
        event = (context.header(EVENT_HEADER) or "").strip()
        if event == "ping":
            return []  # verified handshake: acknowledged, nothing to fire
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
