"""Owner-scoped access to builtin OAuth credentials.

All ordinary callers pass ``resource_owner_key=None``. Trusted actor callers
pass an exact server-derived key. Centralizing the predicate prevents a direct
ID lookup or provider list from accidentally widening into another namespace.

An actor may hold several grants for one ``multi_account`` app (several Gmail
accounts, see ``composio_apps``). Each is one row, which carries the member's
optional ``label`` and an ``is_default`` mark. The account a request that
names none uses is the *effective default* (``effective_default_account``):
the row marked ``is_default``, else the earliest created. Nothing ever
promotes a row on delete: when the marked row goes, the rule itself makes the
earliest remaining one the default, and a single-account actor (whose row
predates the mark, or was never marked) has its only row as the default.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from datetime import datetime, timezone
from typing import Any, cast

from sqlalchemy import and_
from sqlalchemy.orm import Query, Session
from sqlalchemy.sql.elements import ColumnElement

from ..models.user_oauth import (
    COMPOSIO_TOKEN_TYPE,
    USER_OAUTH_LABEL_MAX_LENGTH,
    USER_OAUTH_RESOURCE_OWNER_KEY_MAX_LENGTH,
    UserOAuth,
)

GMAIL_OAUTH_PROVIDER = "gmail"


def normalize_user_oauth_resource_owner_key(value: Any) -> str | None:
    """Return one valid owner key, preserving ``None`` as ordinary ownership."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("resource_owner_key must be a string")
    normalized = value.strip()
    if not normalized:
        raise ValueError("resource_owner_key must not be blank")
    if len(normalized) > USER_OAUTH_RESOURCE_OWNER_KEY_MAX_LENGTH:
        raise ValueError(
            "resource_owner_key exceeds "
            f"{USER_OAUTH_RESOURCE_OWNER_KEY_MAX_LENGTH} characters"
        )
    return normalized


def user_oauth_owner_clause(
    resource_owner_key: str | None,
) -> ColumnElement[bool]:
    """Build the exact SQL predicate for one credential owner namespace."""
    owner_key = normalize_user_oauth_resource_owner_key(resource_owner_key)
    if owner_key is None:
        return UserOAuth.resource_owner_key.is_(None)
    return UserOAuth.resource_owner_key == owner_key


def ordinary_gmail_clause() -> ColumnElement[bool]:
    """Build the ordinary-Gmail conditions for a direct ``UserOAuth`` query.

    Queries based on ``scoped_user_oauth_query(..., resource_owner_key=None)``
    must also filter ``UserOAuth.provider`` to Gmail.
    """
    return and_(
        UserOAuth.provider == GMAIL_OAUTH_PROVIDER,
        user_oauth_owner_clause(None),
    )


def is_ordinary_gmail(account: UserOAuth) -> bool:
    """Return whether a loaded credential is an ordinary Gmail credential."""
    return bool(
        account.provider == GMAIL_OAUTH_PROVIDER and account.resource_owner_key is None
    )


def is_native_gmail_credential(account: UserOAuth) -> bool:
    """Whether an ordinary Gmail row holds a token our own Google client issued.

    A Composio-backed ordinary Gmail grant stores a Composio connected account
    id in ``access_token`` and no Google token at all, so native Gmail callers
    (triggers, watches, Google API clients) must not build credentials from it.
    This is the one predicate those callers share; actor grants stay separate
    through ``resource_owner_key``.
    """
    return bool(
        is_ordinary_gmail(account) and account.token_type != COMPOSIO_TOKEN_TYPE
    )


def scoped_user_oauth_query(
    db: Session,
    *,
    user_id: int,
    resource_owner_key: str | None,
) -> Query[UserOAuth]:
    """Build a query restricted to one xagent user and one owner namespace."""
    return db.query(UserOAuth).filter(
        UserOAuth.user_id == user_id,
        user_oauth_owner_clause(resource_owner_key),
    )


def list_scoped_user_oauth_accounts(
    db: Session,
    *,
    user_id: int,
    resource_owner_key: str | None,
) -> list[UserOAuth]:
    """List one owner's credentials in stable creation order."""
    return (
        scoped_user_oauth_query(
            db,
            user_id=user_id,
            resource_owner_key=resource_owner_key,
        )
        .order_by(UserOAuth.id)
        .all()
    )


def get_scoped_user_oauth_account(
    db: Session,
    *,
    user_id: int,
    account_id: int,
    resource_owner_key: str | None,
) -> UserOAuth | None:
    """Get a credential by ID only when the expected owner also matches."""
    return (
        scoped_user_oauth_query(
            db,
            user_id=user_id,
            resource_owner_key=resource_owner_key,
        )
        .filter(UserOAuth.id == int(account_id))
        .populate_existing()
        .first()
    )


def get_user_oauth_account_by_id(
    db: Session,
    *,
    account_id: int,
    resource_owner_key: str | None,
) -> UserOAuth | None:
    """Get a foreign-key-addressed credential in one owner namespace.

    Internal Gmail watch rows already bind a globally unique OAuth primary key
    and may not have an independently trusted account id at every reload site.
    This shape preserves that existing lookup while centralizing its owner
    namespace predicate.
    """
    return (
        db.query(UserOAuth)
        .filter(
            UserOAuth.id == int(account_id),
            user_oauth_owner_clause(resource_owner_key),
        )
        .populate_existing()
        .first()
    )


def delete_scoped_user_oauth_accounts(
    db: Session,
    *,
    user_id: int,
    resource_owner_key: str | None,
    providers: Sequence[str],
    account_ids: Collection[int] | None = None,
) -> int:
    """Delete selected local credentials without committing the session.

    An empty sequence deletes nothing. Requiring explicit provider names keeps
    a missing or falsy filter from becoming a namespace-wide deletion.
    ``account_ids`` narrows the deletion to those rows (one account of a
    multi-account app, say); None keeps every row of the providers, and an
    empty collection deletes nothing. An id outside the owner namespace or
    the providers is simply not matched. Deleting the default account
    promotes nothing: ``effective_default_account`` then picks the earliest
    remaining row.
    Transaction ownership remains with the caller; this function never
    commits. Callers must not retain matching identity-mapped rows because the
    bulk delete does not synchronize those in-memory objects.

    Deleting a Composio-backed grant also deletes its Composio connected
    account, best-effort, after the caller's transaction commits; a rollback
    keeps it.
    """
    if isinstance(providers, str):
        raise TypeError("providers must be a sequence, not a string")
    provider_keys = tuple(dict.fromkeys(str(provider) for provider in providers))
    if not provider_keys or (account_ids is not None and not account_ids):
        return 0
    query = scoped_user_oauth_query(
        db,
        user_id=user_id,
        resource_owner_key=resource_owner_key,
    ).filter(UserOAuth.provider.in_(provider_keys))
    if account_ids is not None:
        query = query.filter(UserOAuth.id.in_([int(i) for i in account_ids]))
    from ..composio_auth import composio_account_ids, schedule_account_deletions

    # A Composio-backed grant also lives at Composio; it is deleted there only
    # once the caller commits this local delete.
    composio_accounts = composio_account_ids(query)
    deleted = int(query.delete(synchronize_session=False))
    schedule_account_deletions(db, user_id=user_id, account_ids=composio_accounts)
    return deleted


# --- Several accounts of one app per actor -----------------------------------

# Sorts a row that was never flushed (no ``created_at`` yet) after every
# stored one: it is the newest.
_NOT_YET_CREATED = datetime.max.replace(tzinfo=timezone.utc)


def _account_order_key(account: UserOAuth) -> tuple[bool, datetime, int]:
    """Default first, then oldest first, then lowest id.

    ``created_at`` is compared as UTC: SQLite hands it back naive.
    """
    created: datetime | None = cast(Any, account.created_at)
    if created is None:
        created = _NOT_YET_CREATED
    elif created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return (not account.is_default, created, int(account.id or 0))


def effective_default_account(accounts: Iterable[UserOAuth]) -> UserOAuth | None:
    """The account a request that names none uses; None for no accounts.

    The row marked ``is_default``, else the earliest ``created_at``, ties
    broken by the lowest id. ``accounts`` are one actor's rows for one app.
    This is the one definition of the default: the runtime, the account
    listings and the management calls all use it, so a deleted default needs
    no promotion write.
    """
    return min(accounts, key=_account_order_key, default=None)


def order_actor_accounts(accounts: Iterable[UserOAuth]) -> list[UserOAuth]:
    """``accounts`` with the effective default first, the rest oldest first."""
    return sorted(accounts, key=_account_order_key)


def _actor_app_query(
    db: Session, *, user_id: int, resource_owner_key: str, provider: str
) -> Query[UserOAuth]:
    return scoped_user_oauth_query(
        db, user_id=user_id, resource_owner_key=resource_owner_key
    ).filter(UserOAuth.provider == provider)


def list_actor_app_accounts(
    db: Session, *, user_id: int, resource_owner_key: str, provider: str
) -> list[UserOAuth]:
    """One actor's grants for one app, the effective default first.

    ``provider`` is the grant's app id as stored (``"gmail"``). The rest
    follow oldest first, the order the member connected them in.
    """
    return order_actor_accounts(
        _actor_app_query(
            db,
            user_id=user_id,
            resource_owner_key=resource_owner_key,
            provider=provider,
        ).all()
    )


class ActorAccountError(Exception):
    """A change to one of an actor's accounts was refused; ``code`` names why."""

    code = "account_error"


class ActorAccountNotFound(ActorAccountError):
    """No such account in this actor's namespace.

    An id of another user or actor gets this too, so the answer does not say
    whether the id exists elsewhere.
    """

    code = "account_not_found"


class ActorAccountLabelTaken(ActorAccountError):
    """Another of the actor's accounts for the app has this label."""

    code = "label_taken"


class ActorAccountLabelTooLong(ActorAccountError):
    """The label is longer than ``USER_OAUTH_LABEL_MAX_LENGTH`` characters."""

    code = "label_too_long"


def _owned_account(
    db: Session, *, user_id: int, resource_owner_key: str, account_id: int
) -> UserOAuth:
    account = get_scoped_user_oauth_account(
        db,
        user_id=user_id,
        account_id=account_id,
        resource_owner_key=resource_owner_key,
    )
    if account is None:
        raise ActorAccountNotFound(account_id)
    return account


def _locked_siblings(db: Session, account: UserOAuth) -> list[UserOAuth]:
    """Every row of the account's actor and app, locked for this transaction.

    The lock serializes concurrent label and default changes of one actor's
    app, so the sibling rows a change checks cannot change before it
    commits. PostgreSQL locks the rows read. SQLite ignores ``FOR UPDATE``,
    so a no-op write of the same rows first takes its database write lock
    (as ``WebToolConfig._locked_actor_oauth_query`` does); a concurrent
    writer then waits until this transaction ends.
    """
    query = _actor_app_query(
        db,
        user_id=int(account.user_id),
        resource_owner_key=str(account.resource_owner_key),
        provider=str(account.provider),
    )
    if db.get_bind().dialect.name == "sqlite":
        query.update({UserOAuth.id: UserOAuth.id}, synchronize_session=False)
    return query.with_for_update().populate_existing().all()


def set_actor_account_label(
    db: Session,
    *,
    user_id: int,
    resource_owner_key: str,
    account_id: int,
    label: str | None,
) -> UserOAuth:
    """Name one of the actor's accounts; flushes, never commits.

    ``label`` is stripped, and None or blank clears it. It may be at most
    ``USER_OAUTH_LABEL_MAX_LENGTH`` characters (``ActorAccountLabelTooLong``)
    and must differ, ignoring case, from the label of every other account the
    actor holds for the same app (``ActorAccountLabelTaken``): the agent
    matches a requested account by label without regard to case. An account
    outside the actor's namespace raises ``ActorAccountNotFound``. Returns
    the updated row.
    """
    account = _owned_account(
        db,
        user_id=user_id,
        resource_owner_key=resource_owner_key,
        account_id=account_id,
    )
    normalized = (label or "").strip() or None
    if normalized is not None:
        if len(normalized) > USER_OAUTH_LABEL_MAX_LENGTH:
            raise ActorAccountLabelTooLong(account_id)
        folded = normalized.casefold()
        if any(
            sibling.id != account.id and (sibling.label or "").casefold() == folded
            for sibling in _locked_siblings(db, account)
        ):
            raise ActorAccountLabelTaken(account_id)
    account.label = normalized  # type: ignore[assignment]
    db.flush()
    return account


def set_actor_default_account(
    db: Session,
    *,
    user_id: int,
    resource_owner_key: str,
    account_id: int,
) -> UserOAuth:
    """Make one of the actor's accounts its app's default; flushes, never commits.

    The previous mark is cleared first, in its own statement, and the new
    one set after it, so the partial unique index ``uq_user_oauth_actor_default``
    never sees two marked rows. Both changes belong to the caller's
    transaction. An account outside the actor's namespace raises
    ``ActorAccountNotFound``. Returns the updated row.
    """
    account = _owned_account(
        db,
        user_id=user_id,
        resource_owner_key=resource_owner_key,
        account_id=account_id,
    )
    _locked_siblings(db, account)
    _actor_app_query(
        db,
        user_id=user_id,
        resource_owner_key=resource_owner_key,
        provider=str(account.provider),
    ).filter(UserOAuth.is_default.is_(True), UserOAuth.id != account.id).update(
        {UserOAuth.is_default: False}, synchronize_session="fetch"
    )
    account.is_default = True  # type: ignore[assignment]
    db.flush()
    return account
