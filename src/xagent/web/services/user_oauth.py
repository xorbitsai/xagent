"""Owner-scoped access to builtin OAuth credentials.

All ordinary callers pass ``resource_owner_key=None``. Trusted actor callers
pass an exact server-derived key. Centralizing the predicate prevents a direct
ID lookup or provider list from accidentally widening into another namespace.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import and_
from sqlalchemy.orm import Query, Session
from sqlalchemy.sql.elements import ColumnElement

from ..models.user_oauth import (
    USER_OAUTH_RESOURCE_OWNER_KEY_MAX_LENGTH,
    UserOAuth,
)
from ..models.user_oauth_default import UserOAuthDefaultAccount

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
) -> int:
    """Delete selected local credentials without committing the session.

    An empty sequence deletes nothing. Requiring explicit provider names keeps
    a missing or falsy filter from becoming a namespace-wide deletion.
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
    if not provider_keys:
        return 0
    query = scoped_user_oauth_query(
        db,
        user_id=user_id,
        resource_owner_key=resource_owner_key,
    ).filter(UserOAuth.provider.in_(provider_keys))
    from ..composio_auth import composio_account_ids, schedule_account_deletions

    # A Composio-backed grant also lives at Composio; it is deleted there only
    # once the caller commits this local delete.
    composio_accounts = composio_account_ids(query)
    deleted = int(query.delete(synchronize_session=False))
    _delete_default_rows(
        db,
        user_id=user_id,
        resource_owner_key=resource_owner_key,
        providers=provider_keys,
    )
    schedule_account_deletions(db, user_id=user_id, account_ids=composio_accounts)
    return deleted


def _actor_owner_key(resource_owner_key: str | None) -> str:
    owner_key = normalize_user_oauth_resource_owner_key(resource_owner_key)
    if owner_key is None:
        raise ValueError("only actor-owned credentials have a default account")
    return owner_key


def _delete_default_rows(
    db: Session,
    *,
    user_id: int,
    resource_owner_key: str | None,
    providers: Sequence[str],
) -> None:
    """Drop the default rows of the given apps; ordinary owners have none."""
    owner_key = normalize_user_oauth_resource_owner_key(resource_owner_key)
    if owner_key is None or not providers:
        return
    db.query(UserOAuthDefaultAccount).filter(
        UserOAuthDefaultAccount.user_id == user_id,
        UserOAuthDefaultAccount.resource_owner_key == owner_key,
        UserOAuthDefaultAccount.provider.in_(tuple(providers)),
    ).delete(synchronize_session=False)


def get_default_user_oauth_account_id(
    db: Session,
    *,
    user_id: int,
    resource_owner_key: str | None,
    provider: str,
) -> int | None:
    """The actor's default credential for one app, or None when it has none.

    A default whose credential is gone, or no longer the actor's credential
    for that app, counts as none.
    """
    owner_key = _actor_owner_key(resource_owner_key)
    row = (
        db.query(UserOAuth.id)
        .join(
            UserOAuthDefaultAccount,
            UserOAuthDefaultAccount.oauth_account_id == UserOAuth.id,
        )
        .filter(
            UserOAuthDefaultAccount.user_id == user_id,
            UserOAuthDefaultAccount.resource_owner_key == owner_key,
            UserOAuthDefaultAccount.provider == provider,
            UserOAuth.user_id == user_id,
            UserOAuth.resource_owner_key == owner_key,
            UserOAuth.provider == provider,
        )
        .first()
    )
    return int(row[0]) if row is not None else None


def get_effective_default_user_oauth_account_id(
    db: Session,
    *,
    user_id: int,
    resource_owner_key: str | None,
    provider: str,
) -> int | None:
    """The credential the runtime uses for the actor's app.

    The explicit default when it is still the actor's credential for that app,
    otherwise the newest one; None when the actor has none. The connect
    callback uses this; the runtime's locked lookup orders rows the same way.
    """
    default_id = get_default_user_oauth_account_id(
        db, user_id=user_id, resource_owner_key=resource_owner_key, provider=provider
    )
    if default_id is not None:
        return default_id
    newest = (
        scoped_user_oauth_query(
            db, user_id=user_id, resource_owner_key=_actor_owner_key(resource_owner_key)
        )
        .filter(UserOAuth.provider == provider)
        .with_entities(UserOAuth.id)
        .order_by(UserOAuth.id.desc())
        .first()
    )
    return int(newest[0]) if newest is not None else None


def lock_user_oauth_writers(db: Session, user_id: int) -> bool:
    """Serialize writers of one user's credentials; False when the user is gone.

    PostgreSQL locks the ``User`` row ``FOR UPDATE``. SQLite ignores that
    clause, and pysqlite's default transaction handling does not even begin a
    transaction for a read, so a no-op write on the row takes the database's
    write lock instead (as ``api/auth.py`` does for preferences). Either way
    the lock is held until the transaction ends, so the caller's reads after
    this see every earlier writer's commit.

    The connect callback locks the actor's link, then this row, before it
    writes; a caller that locks only this row waits for a callback (and the
    reverse) without a lock cycle. Call it before reading anything the write
    depends on, and before locking any ``user_oauth`` row.
    """
    from sqlalchemy import text

    from ..models.user import User

    if db.get_bind().dialect.name == "sqlite":
        db.execute(
            text("UPDATE users SET id = id WHERE id = :user_id"), {"user_id": user_id}
        )
        return db.query(User.id).filter(User.id == user_id).first() is not None
    return (
        db.query(User.id).filter(User.id == user_id).with_for_update().first()
        is not None
    )


def set_default_user_oauth_account(
    db: Session,
    *,
    user_id: int,
    resource_owner_key: str | None,
    provider: str,
    account_id: int,
) -> bool:
    """Make one of the actor's credentials for an app its default.

    Returns False, changing nothing, when the credential is not this actor's
    credential for that app. Never commits.

    Locks the ``User`` row first, so concurrent writers for the same user
    (another call, a connect callback, a disconnect) run one at a time.
    """
    owner_key = _actor_owner_key(resource_owner_key)
    if not lock_user_oauth_writers(db, user_id):
        return False
    owned = (
        scoped_user_oauth_query(db, user_id=user_id, resource_owner_key=owner_key)
        .filter(UserOAuth.id == int(account_id), UserOAuth.provider == provider)
        .with_entities(UserOAuth.id)
        .first()
    )
    if owned is None:
        return False
    existing = (
        db.query(UserOAuthDefaultAccount)
        .filter(
            UserOAuthDefaultAccount.user_id == user_id,
            UserOAuthDefaultAccount.resource_owner_key == owner_key,
            UserOAuthDefaultAccount.provider == provider,
        )
        .first()
    )
    if existing is None:
        db.add(
            UserOAuthDefaultAccount(
                user_id=user_id,
                resource_owner_key=owner_key,
                provider=provider,
                oauth_account_id=int(account_id),
            )
        )
    else:
        existing.oauth_account_id = int(account_id)  # type: ignore[assignment]
    db.flush()
    return True


def delete_scoped_user_oauth_account(
    db: Session,
    *,
    user_id: int,
    resource_owner_key: str | None,
    provider: str,
    account_id: int,
) -> int:
    """Delete one of the actor's credentials for an app, leaving the others.

    Returns how many rows were deleted (0 when it is not this actor's
    credential for that app). Clears the app's default when it named this
    credential, and deletes a Composio-backed credential's connected account
    after the caller commits, like ``delete_scoped_user_oauth_accounts``.
    No other credential is promoted: with no default the newest is in use
    (``get_effective_default_user_oauth_account_id``). Never commits. Locks
    the ``User`` row first, like ``set_default_user_oauth_account``.
    """
    owner_key = _actor_owner_key(resource_owner_key)
    if not lock_user_oauth_writers(db, user_id):
        return 0
    query = scoped_user_oauth_query(
        db, user_id=user_id, resource_owner_key=owner_key
    ).filter(UserOAuth.id == int(account_id), UserOAuth.provider == provider)
    from ..composio_auth import composio_account_ids, schedule_account_deletions

    composio_accounts = composio_account_ids(query)
    deleted = int(query.delete(synchronize_session=False))
    if deleted:
        db.query(UserOAuthDefaultAccount).filter(
            UserOAuthDefaultAccount.user_id == user_id,
            UserOAuthDefaultAccount.resource_owner_key == owner_key,
            UserOAuthDefaultAccount.provider == provider,
            UserOAuthDefaultAccount.oauth_account_id == int(account_id),
        ).delete(synchronize_session=False)
    schedule_account_deletions(db, user_id=user_id, account_ids=composio_accounts)
    return deleted
