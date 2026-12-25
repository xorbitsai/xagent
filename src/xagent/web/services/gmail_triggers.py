from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, cast
from urllib.parse import quote

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import (
    AuthorizedSession,
    Request,
)
from google.oauth2.credentials import Credentials
from sqlalchemy import String, case
from sqlalchemy import cast as sql_cast
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from ...config import (
    get_gmail_watch_enabled,
    get_gmail_watch_renewal_lead_seconds,
)
from ...core.utils.encryption import decrypt_value
from ..models.gmail_watch import GmailWatchState
from ..models.oauth_provider import OAuthProvider
from ..models.trigger import AgentTrigger, TriggerProvisioningStatus, TriggerType
from ..models.user_oauth import UserOAuth
from ..oauth_provider_quirks import is_google_revoked_refresh_error
from .time_utils import coerce_utc as _coerce_utc
from .user_oauth import (
    get_scoped_user_oauth_account,
    is_native_gmail_credential,
    is_ordinary_gmail,
    ordinary_gmail_clause,
)

logger = logging.getLogger(__name__)

GOOGLE_TOKEN_URI = "https://oauth2.googleapis.com/token"
GMAIL_API_ROOT = "https://gmail.googleapis.com/gmail/v1"

GmailServiceFactory = Callable[[Session, UserOAuth], Any]


class GmailTriggerError(RuntimeError):
    """Base error for Gmail trigger integration failures."""


class GmailWatchConfigurationError(GmailTriggerError):
    """Raised when Gmail watch cannot be configured for the deployment."""


class GmailWatchDisabledError(GmailWatchConfigurationError):
    """Raised when watch (re-)registration is blocked by XAGENT_GMAIL_WATCH_ENABLED."""


class GmailOAuthReconnectRequiredError(GmailWatchConfigurationError):
    """A structured Google response confirmed that this grant is dead.

    The attempted token is retained only for a compare-before-clear check. It
    is deliberately not included in ``args`` or the exception message, so
    logs and tracebacks cannot disclose it.
    """

    def __init__(self, *, attempted_refresh_token: str | None = None) -> None:
        super().__init__("Gmail OAuth credentials are unavailable; reconnect required")
        self.attempted_refresh_token = attempted_refresh_token


def _is_google_revoked_refresh_exception(exc: RefreshError) -> bool:
    """Classify google-auth's structured, non-retryable refresh response."""

    if exc.retryable:
        return False
    details = next(
        (value for value in reversed(exc.args) if isinstance(value, Mapping)),
        None,
    )
    if details is None:
        return False
    return is_google_revoked_refresh_error(
        error_code=details.get("error"),
        error_description=details.get("error_description"),
        error_subtype=details.get("error_subtype"),
    )


class _GmailApiRequest:
    def __init__(
        self,
        session: Any,
        method: str,
        url: str,
        attempted_refresh_token: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._session = session
        self._method = method
        self._url = url
        self._kwargs = kwargs
        self._attempted_refresh_token = attempted_refresh_token

    def execute(self) -> dict[str, Any]:
        try:
            response = self._session.request(
                self._method,
                self._url,
                timeout=10,
                **self._kwargs,
            )
        except RefreshError as exc:
            if _is_google_revoked_refresh_exception(exc):
                raise GmailOAuthReconnectRequiredError(
                    attempted_refresh_token=self._attempted_refresh_token
                ) from exc
            raise
        response.raise_for_status()
        if not response.content:
            return {}
        payload = response.json()
        return payload if isinstance(payload, dict) else {}


class _GmailMessagesResource:
    def __init__(
        self,
        session: Any,
        user_id: str,
        attempted_refresh_token: str | None,
    ) -> None:
        self._session = session
        self._user_id = quote(user_id, safe="")
        self._attempted_refresh_token = attempted_refresh_token

    def get(self, **kwargs: Any) -> _GmailApiRequest:
        message_id = quote(str(kwargs.pop("id")), safe="")
        return _GmailApiRequest(
            self._session,
            "GET",
            f"{GMAIL_API_ROOT}/users/{self._user_id}/messages/{message_id}",
            attempted_refresh_token=self._attempted_refresh_token,
            params=kwargs,
        )


class _GmailHistoryResource:
    def __init__(
        self,
        session: Any,
        user_id: str,
        attempted_refresh_token: str | None,
    ) -> None:
        self._session = session
        self._user_id = quote(user_id, safe="")
        self._attempted_refresh_token = attempted_refresh_token

    def list(self, **kwargs: Any) -> _GmailApiRequest:
        return _GmailApiRequest(
            self._session,
            "GET",
            f"{GMAIL_API_ROOT}/users/{self._user_id}/history",
            attempted_refresh_token=self._attempted_refresh_token,
            params=kwargs,
        )


class _GmailUsersResource:
    def __init__(self, session: Any, attempted_refresh_token: str | None) -> None:
        self._session = session
        self._user_id = "me"
        self._attempted_refresh_token = attempted_refresh_token

    def watch(self, *, userId: str, body: dict[str, Any]) -> _GmailApiRequest:
        user_id = quote(userId, safe="")
        return _GmailApiRequest(
            self._session,
            "POST",
            f"{GMAIL_API_ROOT}/users/{user_id}/watch",
            attempted_refresh_token=self._attempted_refresh_token,
            json=body,
        )

    def stop(self, *, userId: str) -> _GmailApiRequest:
        user_id = quote(userId, safe="")
        return _GmailApiRequest(
            self._session,
            "POST",
            f"{GMAIL_API_ROOT}/users/{user_id}/stop",
            attempted_refresh_token=self._attempted_refresh_token,
        )

    def history(self) -> _GmailHistoryResource:
        return _GmailHistoryResource(
            self._session,
            self._user_id,
            self._attempted_refresh_token,
        )

    def messages(self) -> _GmailMessagesResource:
        return _GmailMessagesResource(
            self._session,
            self._user_id,
            self._attempted_refresh_token,
        )


class _GmailApiService:
    def __init__(self, session: Any, *, attempted_refresh_token: str | None) -> None:
        self._session = session
        self._attempted_refresh_token = attempted_refresh_token

    def users(self) -> _GmailUsersResource:
        return _GmailUsersResource(self._session, self._attempted_refresh_token)


@dataclass(frozen=True)
class GmailPubsubNotification:
    email_address: str
    history_id: str
    pubsub_message_id: str | None = None


@dataclass(frozen=True)
class GmailCollectedEvent:
    trigger_id: int
    payload: dict[str, Any]
    source_event_id: str
    event_type: str
    resource_id: str


@dataclass(frozen=True)
class GmailPubsubEventCollection:
    events: list[GmailCollectedEvent]
    skipped: int = 0


def _get_google_oauth_config(db: Session) -> tuple[str | None, str | None]:
    env_client_id = os.environ.get("GOOGLE_CLIENT_ID")
    env_client_secret = os.environ.get("GOOGLE_CLIENT_SECRET")
    provider = (
        db.query(OAuthProvider).filter(OAuthProvider.provider_name == "google").first()
    )
    if not provider:
        return (env_client_id, env_client_secret)

    client_id = decrypt_value(str(provider.client_id))
    client_secret = decrypt_value(str(provider.client_secret))
    return client_id or env_client_id, client_secret or env_client_secret


def _gmail_oauth_scopes(oauth_account: UserOAuth) -> list[str]:
    return [
        scope for scope in str(oauth_account.scope or "").split(" ") if scope.strip()
    ]


def _credentials_expiry(value: datetime | None) -> datetime | None:
    """google-auth requires Credentials.expiry to be a naive UTC datetime.

    Timezone-aware databases (PostgreSQL) return aware datetimes for
    UserOAuth.expires_at; passing one through makes creds.expired raise
    "can't compare offset-naive and offset-aware datetimes".
    """
    if value is None or value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def build_gmail_service(db: Session, oauth_account: UserOAuth) -> Any:
    """Build Gmail trigger access for one ordinary connected account."""
    if not is_ordinary_gmail(oauth_account):
        raise GmailWatchConfigurationError(
            "Gmail watch access requires an ordinary Gmail account"
        )
    if not is_native_gmail_credential(oauth_account):
        # A Composio-backed grant holds a connected account id, not a Google
        # token; building native Credentials from it would send that id to
        # Google. Gmail triggers stay native-only.
        raise GmailWatchConfigurationError(
            "Gmail trigger access requires a native Gmail connection"
        )
    if not oauth_account.access_token:
        raise GmailWatchConfigurationError(
            "Gmail OAuth credentials are unavailable; reconnect required"
        )

    client_id, client_secret = _get_google_oauth_config(db)
    if not client_id or not client_secret:
        raise GmailWatchConfigurationError("Google OAuth configuration missing")

    creds = Credentials(
        token=str(oauth_account.access_token),
        refresh_token=oauth_account.refresh_token,
        token_uri=GOOGLE_TOKEN_URI,
        client_id=client_id,
        client_secret=client_secret,
        scopes=_gmail_oauth_scopes(oauth_account),
        # cast: legacy Column[...] typing on UserOAuth; runtime value is the
        # datetime (or None) loaded from the row.
        expiry=_credentials_expiry(cast("datetime | None", oauth_account.expires_at)),
    )
    if creds.expired and creds.refresh_token:
        attempted_refresh_token = str(creds.refresh_token)
        try:
            creds.refresh(Request())
        except RefreshError as exc:
            db.rollback()
            if _is_google_revoked_refresh_exception(exc):
                raise GmailOAuthReconnectRequiredError(
                    attempted_refresh_token=attempted_refresh_token
                ) from exc
            raise GmailWatchConfigurationError(
                "Gmail credential refresh failed"
            ) from exc
        setattr(oauth_account, "access_token", creds.token)
        if creds.expiry:
            # google-auth hands back naive UTC; store it timezone-aware.
            setattr(oauth_account, "expires_at", _coerce_utc(creds.expiry))
        db.commit()

    return _GmailApiService(
        AuthorizedSession(creds),
        attempted_refresh_token=(
            str(creds.refresh_token) if creds.refresh_token is not None else None
        ),
    )


def _exception_status_code(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "resp", None)
        status_code = getattr(resp, "status", None)
    if status_code is None:
        return None
    try:
        return int(status_code)
    except (TypeError, ValueError):
        return None


# Message-level failures in this set are permanent for a given message id
# (deleted/inaccessible, malformed, or unauthorized) and should be skipped
# rather than held for Pub/Sub redelivery, which would otherwise re-hit the
# same error on every retry and wedge the history cursor.
#
# 429 is deliberately excluded: it is a transient rate limit, not a
# permanent per-message failure. Treating it as non-retriable would drop the
# message for good; instead it falls through to the "hold cursor, let
# Pub/Sub redeliver" path so its built-in backoff can retry the batch.
_NON_RETRIABLE_MESSAGE_STATUS_CODES = frozenset({400, 403, 404, 410})


def _is_non_retriable_message_error(exc: Exception) -> bool:
    return _exception_status_code(exc) in _NON_RETRIABLE_MESSAGE_STATUS_CODES


def _record_watch_state_error(
    db: Session,
    *,
    state_id: int,
    error_message: str,
    mark_failed: bool = False,
) -> None:
    ordinary_account_exists = (
        db.query(UserOAuth.id)
        .filter(
            UserOAuth.id == GmailWatchState.oauth_account_id,
            UserOAuth.user_id == GmailWatchState.user_id,
            ordinary_gmail_clause(),
        )
        .exists()
    )
    values: dict[Any, Any] = {GmailWatchState.last_error: error_message}
    if mark_failed:
        values[GmailWatchState.status] = TriggerProvisioningStatus.FAILED.value
    updated = (
        db.query(GmailWatchState)
        .filter(GmailWatchState.id == state_id, ordinary_account_exists)
        .update(values, synchronize_session=False)
    )
    if updated:
        db.commit()


def _renew_watch_for_account(
    db: Session,
    oauth_account: UserOAuth,
    *,
    service_factory: GmailServiceFactory,
) -> GmailWatchState:
    """Renew one mailbox watch through the per-mailbox provisioning machine.

    The legacy shared-token global-topic registration path has been removed;
    a deployment without per-mailbox Pub/Sub configuration converges to a
    failed watch state with a clear last_error instead.

    Gated on ``XAGENT_GMAIL_WATCH_ENABLED`` like the renewal scan that calls
    this directly: without the gate here too, the webhook stale-history path
    (``collect_gmail_pubsub_events``) would reach this function ungated and
    re-register a watch while the flag is off, recreating the
    silently-expiring-watch bug (#1231).
    """
    from .gmail_provisioning import (
        GMAIL_RECONNECT_REQUIRED_ERROR,
        GMAIL_WATCH_DISABLED_ERROR,
        ensure_gmail_mailbox_provisioned,
    )

    if not get_gmail_watch_enabled():
        raise GmailWatchDisabledError(GMAIL_WATCH_DISABLED_ERROR)

    state = ensure_gmail_mailbox_provisioned(
        db,
        oauth_account,
        service_factory=service_factory,
    )
    if str(state.status or "") != "active":
        if str(state.last_error or "") == GMAIL_RECONNECT_REQUIRED_ERROR:
            raise GmailOAuthReconnectRequiredError()
        raise GmailTriggerError(
            str(state.last_error or "Gmail per-mailbox provisioning failed")
        )
    return state


def scan_due_gmail_watch_renewals(
    db: Session,
    *,
    now: datetime | None = None,
    service_factory: GmailServiceFactory = build_gmail_service,
    limit: int = 500,
) -> int:
    if not get_gmail_watch_enabled():
        return 0

    scan_time = _coerce_utc(now) or datetime.now(timezone.utc)
    renew_before = scan_time + timedelta(seconds=get_gmail_watch_renewal_lead_seconds())
    batch_size = max(1, min(int(limit), 500))
    enabled_gmail_users = (
        db.query(AgentTrigger.user_id.label("user_id"))
        .filter(
            AgentTrigger.type == TriggerType.GMAIL.value,
            AgentTrigger.enabled.is_(True),
        )
        .distinct()
        .subquery()
    )
    candidate_rows = (
        db.query(UserOAuth, GmailWatchState)
        .join(enabled_gmail_users, enabled_gmail_users.c.user_id == UserOAuth.user_id)
        .outerjoin(
            GmailWatchState,
            GmailWatchState.oauth_account_id == UserOAuth.id,
        )
        .filter(ordinary_gmail_clause())
        .filter(
            or_(
                GmailWatchState.id.is_(None),
                GmailWatchState.user_id == UserOAuth.user_id,
            )
        )
        .filter(
            or_(
                GmailWatchState.id.is_(None),
                GmailWatchState.watch_expiration.is_(None),
                GmailWatchState.watch_expiration <= renew_before,
            )
        )
        .order_by(
            case((GmailWatchState.watch_expiration.is_(None), 0), else_=1),
            GmailWatchState.watch_expiration,
            UserOAuth.id,
        )
        .all()
    )
    rows = [
        (oauth_account, state)
        for oauth_account, state in candidate_rows
        # A Composio-backed Gmail grant holds a connected account id, not a
        # Google token, so it cannot renew a native watch. Exclude it before
        # the batch slice: otherwise repeated rows could crowd a native
        # account out of one scan without it ever being retried.
        if oauth_account.access_token and is_native_gmail_credential(oauth_account)
    ][:batch_size]

    renewed = 0
    for oauth_account, state in rows:
        user_id = int(oauth_account.user_id)
        try:
            _renew_watch_for_account(
                db,
                oauth_account,
                service_factory=service_factory,
            )
            renewed += 1
        except GmailOAuthReconnectRequiredError:
            logger.warning(
                "Gmail watch for user %s, oauth_account %s requires reconnect",
                user_id,
                oauth_account.id,
            )
            db.rollback()
            continue
        except Exception as exc:
            logger.error(
                "Failed to renew Gmail watch for user %s, oauth_account %s: %s",
                user_id,
                oauth_account.id,
                exc,
                exc_info=True,
            )
            db.rollback()
            if state is None:
                continue
            ordinary_account_exists = (
                db.query(UserOAuth.id)
                .filter(
                    UserOAuth.id == GmailWatchState.oauth_account_id,
                    UserOAuth.user_id == GmailWatchState.user_id,
                    ordinary_gmail_clause(),
                )
                .exists()
            )
            updated = (
                db.query(GmailWatchState)
                .filter(
                    GmailWatchState.oauth_account_id == int(oauth_account.id),
                    ordinary_account_exists,
                )
                .update(
                    {GmailWatchState.last_error: str(exc)},
                    synchronize_session=False,
                )
            )
            if not updated:
                continue
            try:
                db.commit()
            except Exception as commit_exc:
                db.rollback()
                logger.warning(
                    "Failed to save Gmail watch renewal error for %s: %s",
                    oauth_account.id,
                    commit_exc,
                )

    return renewed


def _header_value(message: dict[str, Any], name: str) -> str:
    headers = (
        message.get("payload", {}).get("headers", [])
        if isinstance(message.get("payload"), dict)
        else []
    )
    for header in headers:
        if not isinstance(header, dict):
            continue
        if str(header.get("name", "")).lower() == name.lower():
            return str(header.get("value") or "")
    return ""


def _message_payload(
    message: dict[str, Any], *, notification: GmailPubsubNotification
) -> dict[str, Any]:
    label_ids = [str(label_id) for label_id in message.get("labelIds", [])]
    return {
        "message_id": str(message.get("id") or ""),
        "thread_id": str(message.get("threadId") or ""),
        "history_id": notification.history_id,
        "pubsub_message_id": notification.pubsub_message_id,
        "from": _header_value(message, "From"),
        "subject": _header_value(message, "Subject"),
        "snippet": str(message.get("snippet") or ""),
        "label_ids": label_ids,
    }


# Gmail's own non-incoming categories: a message the user sent, drafted, or
# that landed in spam/trash. `history.list` is called with no `labelId`
# filter, so these show up alongside real incoming mail and must be excluded
# explicitly — the UI's "watch all incoming emails" promise otherwise means
# "watch literally everything, sent mail included."
_NON_INCOMING_LABELS = {"sent", "draft", "spam", "trash"}


def _trigger_matches_message(trigger: AgentTrigger, payload: dict[str, Any]) -> bool:
    config = dict(trigger.config or {})
    label_ids = {str(label_id).lower() for label_id in payload.get("label_ids", [])}
    # Strip BEFORE falling back to the default: a whitespace-only stored
    # value (e.g. " ") is truthy pre-strip, so `... or "inbox"` alone would
    # skip the default and strip down to "", which matches neither the
    # wildcard branch below nor a real label — silently disabling all
    # filtering instead of falling back to INBOX.
    watch_label = str(config.get("watch_label") or "").strip().lower() or "inbox"
    # Gmail's own non-incoming categories are excluded regardless of which
    # branch below matches — a custom label manually applied to an
    # already-sent/draft/spam/trash message must not fire either, not just
    # the wildcard "watch everything incoming" case.
    if label_ids & _NON_INCOMING_LABELS:
        return False
    if watch_label not in {"*", "all"} and watch_label not in label_ids:
        return False

    sender_filter = str(config.get("sender_filter") or "").strip().lower()
    if sender_filter and sender_filter not in str(payload.get("from") or "").lower():
        return False

    subject_keyword = str(config.get("subject_keyword") or "").strip().lower()
    if (
        subject_keyword
        and subject_keyword not in str(payload.get("subject") or "").lower()
    ):
        return False

    return True


def gmail_binding_id(config: Any) -> int | None:
    """Return an explicit Gmail OAuth account id when it is valid."""
    if not isinstance(config, dict) or "oauth_account_id" not in config:
        return None

    value = config["oauth_account_id"]
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
        return None
    account_id = int(value)
    return account_id if account_id > 0 else None


def is_legacy_gmail_binding(config: Any) -> bool:
    """Return true only when a Gmail trigger has no account-binding key."""
    return isinstance(config, dict) and "oauth_account_id" not in config


def ordinary_gmail_triggers(
    *,
    triggers: list[AgentTrigger],
    oauth_account_id: int,
    mailbox: str,
) -> list[AgentTrigger]:
    """Match triggers to a verified ordinary Gmail account and mailbox.

    Explicit bindings use the account ID. A legacy binding must have no
    ``oauth_account_id`` key and must match the callback mailbox.
    """
    normalized_mailbox = mailbox.strip().lower()
    ordinary_triggers: list[AgentTrigger] = []
    for trigger in triggers:
        account_id = gmail_binding_id(trigger.config)
        if account_id is None:
            legacy_mailbox = str(trigger.resource_id or "").strip().lower()
            if (
                is_legacy_gmail_binding(trigger.config)
                and legacy_mailbox == normalized_mailbox
            ):
                ordinary_triggers.append(trigger)
            continue

        if account_id == oauth_account_id:
            ordinary_triggers.append(trigger)

    return ordinary_triggers


def _added_message_ids_from_history(history_response: dict[str, Any]) -> list[str]:
    message_ids: list[str] = []
    for history_item in history_response.get("history", []) or []:
        if not isinstance(history_item, dict):
            continue
        for added in history_item.get("messagesAdded", []) or []:
            if not isinstance(added, dict):
                continue
            message = added.get("message")
            if isinstance(message, dict) and message.get("id"):
                message_ids.append(str(message["id"]))
    return message_ids


def _list_added_message_ids(service: Any, *, start_history_id: str) -> list[str]:
    message_ids: list[str] = []
    page_token: str | None = None
    while True:
        kwargs: dict[str, Any] = {
            "userId": "me",
            "startHistoryId": start_history_id,
            "historyTypes": ["messageAdded"],
        }
        if page_token:
            kwargs["pageToken"] = page_token
        response = service.users().history().list(**kwargs).execute()
        if isinstance(response, dict):
            message_ids.extend(_added_message_ids_from_history(response))
            page_token = response.get("nextPageToken")
        else:
            page_token = None
        if not page_token:
            return message_ids


def _get_gmail_message(service: Any, message_id: str) -> dict[str, Any]:
    response = (
        service.users()
        .messages()
        .get(userId="me", id=message_id, format="full")
        .execute()
    )
    return response if isinstance(response, dict) else {}


async def _quiesce_gmail_oauth_reconnect(
    db: Session,
    *,
    oauth_account: UserOAuth,
    state_id: int,
    exc: GmailOAuthReconnectRequiredError,
) -> GmailPubsubEventCollection:
    """Persist a reconnect tombstone and acknowledge the current callback."""

    db.rollback()
    from .gmail_provisioning import mark_gmail_oauth_reconnect_required

    updated = await asyncio.to_thread(
        mark_gmail_oauth_reconnect_required,
        db,
        oauth_account=oauth_account,
        expected_refresh_token=exc.attempted_refresh_token,
    )
    if updated is not None:
        logger.warning(
            "Gmail OAuth grant for watch %s requires reconnect; "
            "acknowledging callback without reading more Gmail data",
            state_id,
        )
        return GmailPubsubEventCollection(events=[], skipped=1)

    replacement_error = GmailWatchConfigurationError(
        "Gmail credential refresh was superseded by newer credentials"
    )
    _record_watch_state_error(
        db,
        state_id=state_id,
        error_message=str(replacement_error),
    )
    raise replacement_error from exc


async def collect_gmail_pubsub_events(
    db: Session,
    notification: GmailPubsubNotification,
    *,
    state: GmailWatchState,
    service_factory: GmailServiceFactory = build_gmail_service,
) -> GmailPubsubEventCollection:
    """Decode Gmail history into provider-normalized events without firing.

    The unified TriggerProvider pipeline owns authorization, idempotency,
    audit, and execution. This helper keeps Gmail-specific history traversal
    and trigger filter matching in the Gmail module. It never advances the
    watch cursor: ``GmailProvider.finalize_callback`` moves ``history_id``
    only after every collected event fired successfully, so a failed batch
    stays redeliverable.

    ``state`` must be the watch state the callback was addressed to (resolved
    by callback id). GmailWatchState.email is not unique — two accounts can
    watch the same mailbox — so resolving by email here could read another
    account's cursor and OAuth token while the caller advances this one's.
    """
    email_address = notification.email_address.strip().lower()
    if not email_address or not notification.history_id:
        return GmailPubsubEventCollection(events=[], skipped=1)

    oauth_account = get_scoped_user_oauth_account(
        db,
        user_id=int(state.user_id),
        account_id=int(state.oauth_account_id),
        resource_owner_key=None,
    )
    if oauth_account is None or not is_ordinary_gmail(oauth_account):
        logger.warning(
            "Skipping Gmail callback for watch %s because account %s is not "
            "an ordinary Gmail account for user %s",
            state.id,
            state.oauth_account_id,
            state.user_id,
        )
        return GmailPubsubEventCollection(events=[], skipped=1)

    state_id = int(state.id)
    try:
        service = await asyncio.to_thread(service_factory, db, oauth_account)
    except GmailOAuthReconnectRequiredError as exc:
        return await _quiesce_gmail_oauth_reconnect(
            db,
            oauth_account=oauth_account,
            state_id=state_id,
            exc=exc,
        )
    except GmailTriggerError as exc:
        db.rollback()
        _record_watch_state_error(
            db,
            state_id=state_id,
            error_message=str(exc),
        )
        raise

    start_history_id = str(state.history_id)
    try:
        message_ids = await asyncio.to_thread(
            _list_added_message_ids,
            service,
            start_history_id=start_history_id,
        )
    except GmailOAuthReconnectRequiredError as exc:
        return await _quiesce_gmail_oauth_reconnect(
            db,
            oauth_account=oauth_account,
            state_id=state_id,
            exc=exc,
        )
    except Exception as exc:
        if _exception_status_code(exc) not in (400, 404):
            raise
        logger.warning(
            "Gmail startHistoryId %s is too old or expired for %s; "
            "re-registering watch: %s",
            start_history_id,
            email_address,
            exc,
        )
        db.rollback()
        try:
            await asyncio.to_thread(
                _renew_watch_for_account,
                db,
                oauth_account,
                service_factory=service_factory,
            )
        except GmailOAuthReconnectRequiredError:
            return GmailPubsubEventCollection(events=[], skipped=1)
        except Exception as watch_exc:
            logger.error(
                "Failed to re-register Gmail watch for %s: %s",
                email_address,
                watch_exc,
                exc_info=True,
            )
            db.rollback()
            from .gmail_provisioning import GMAIL_WATCH_DISABLED_ERROR

            watch_error = str(watch_exc).strip()
            disabled = isinstance(watch_exc, GmailWatchDisabledError)
            error_message = (
                GMAIL_WATCH_DISABLED_ERROR
                if disabled
                else (
                    "Gmail history expired and re-registration failed"
                    + (f": {watch_error}" if watch_error else "")
                )
            )
            # The disabled case is a permanent condition, not a transient
            # failure: retrying re-registration will fail identically until an
            # operator flips XAGENT_GMAIL_WATCH_ENABLED, and the renewal scan
            # already retries by expiration once it is. Mark the row failed
            # and ack (200) instead of raising, so Pub/Sub does not redeliver
            # with backoff for the retention window; a transient failure keeps
            # last_error only (no status flip) and still raises so the
            # pipeline's failure_status=500 preserves redelivery semantics.
            _record_watch_state_error(
                db,
                state_id=state_id,
                error_message=error_message,
                mark_failed=disabled,
            )
            if disabled:
                return GmailPubsubEventCollection(events=[], skipped=1)
            raise GmailTriggerError(error_message) from watch_exc
        return GmailPubsubEventCollection(events=[], skipped=1)

    triggers = (
        db.query(AgentTrigger)
        .filter(
            AgentTrigger.user_id == int(state.user_id),
            AgentTrigger.type == TriggerType.GMAIL.value,
            AgentTrigger.provider == TriggerType.GMAIL.value,
            AgentTrigger.enabled.is_(True),
        )
        .all()
    )
    triggers = ordinary_gmail_triggers(
        triggers=triggers,
        oauth_account_id=int(oauth_account.id),
        mailbox=email_address,
    )

    events: list[GmailCollectedEvent] = []
    skipped = 0
    failed_message_ids: list[str] = []
    for message_id in message_ids:
        try:
            try:
                message = await asyncio.to_thread(
                    _get_gmail_message, service, message_id
                )
            except Exception as exc:
                if _is_non_retriable_message_error(exc):
                    logger.warning(
                        "Skipping inaccessible Gmail message %s for %s: %s",
                        message_id,
                        email_address,
                        exc,
                    )
                    skipped += 1
                    continue
                raise

            payload = _message_payload(message, notification=notification)
            payload["message_id"] = payload["message_id"] or message_id
            matched = False
            for trigger in triggers:
                if not _trigger_matches_message(trigger, payload):
                    continue
                matched = True
                events.append(
                    GmailCollectedEvent(
                        trigger_id=int(trigger.id),
                        payload=dict(payload),
                        source_event_id=f"gmail:{message_id}",
                        event_type="gmail.message",
                        resource_id=email_address,
                    )
                )
            if not matched:
                skipped += 1
        except GmailOAuthReconnectRequiredError as exc:
            return await _quiesce_gmail_oauth_reconnect(
                db,
                oauth_account=oauth_account,
                state_id=state_id,
                exc=exc,
            )
        except Exception as exc:
            logger.error(
                "Failed to collect Gmail message %s for %s: %s",
                message_id,
                email_address,
                exc,
                exc_info=True,
            )
            db.rollback()
            failed_message_ids.append(message_id)
            skipped += 1

    if failed_message_ids:
        error_message = "Failed to process Gmail message(s): " + ", ".join(
            failed_message_ids
        )
        _record_watch_state_error(
            db,
            state_id=state_id,
            error_message=error_message,
        )
        raise GmailTriggerError(error_message)

    # History reads can outlive the initial account lookup. Do not emit work
    # that the callback pipeline could execute after ownership changed.
    current_account = get_scoped_user_oauth_account(
        db,
        user_id=int(state.user_id),
        account_id=int(state.oauth_account_id),
        resource_owner_key=None,
    )
    if current_account is None or not is_ordinary_gmail(current_account):
        logger.warning(
            "Skipping Gmail callback for watch %s because account ownership changed",
            state.id,
        )
        return GmailPubsubEventCollection(events=[], skipped=1)

    binding_text = sql_cast(
        AgentTrigger.config["oauth_account_id"].as_string(),
        String,
    )
    normalized_binding = func.coalesce(
        func.nullif(func.ltrim(binding_text, "0"), ""),
        "0",
    )
    ordinary_account_exists = (
        db.query(UserOAuth.id)
        .filter(
            UserOAuth.id == int(state.oauth_account_id),
            UserOAuth.user_id == int(state.user_id),
            ordinary_gmail_clause(),
        )
        .exists()
    )
    rejected_trigger_ids: set[int] = set()
    resource_updated = False
    for trigger in triggers:
        if gmail_binding_id(trigger.config) is None:
            continue
        if str(trigger.resource_id or "").strip().lower() == email_address:
            continue

        # Repair only while this exact Gmail binding remains valid.
        updated = (
            db.query(AgentTrigger)
            .filter(
                AgentTrigger.id == int(trigger.id),
                AgentTrigger.user_id == int(state.user_id),
                AgentTrigger.type == TriggerType.GMAIL.value,
                AgentTrigger.provider == TriggerType.GMAIL.value,
                AgentTrigger.enabled.is_(True),
                normalized_binding == str(state.oauth_account_id),
                ordinary_account_exists,
            )
            .update(
                {AgentTrigger.resource_id: email_address},
                synchronize_session=False,
            )
        )
        if updated == 0:
            rejected_trigger_ids.add(int(trigger.id))
            continue
        resource_updated = True
    if resource_updated:
        db.commit()
    if rejected_trigger_ids:
        events = [
            event for event in events if event.trigger_id not in rejected_trigger_ids
        ]
        skipped += len(rejected_trigger_ids)

    return GmailPubsubEventCollection(events=events, skipped=skipped)
