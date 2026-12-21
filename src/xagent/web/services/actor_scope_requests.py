"""Fence scoped callbacks across browser tabs and disconnects."""

import json
from datetime import UTC, datetime
from hashlib import sha256

from sqlalchemy.orm import Session

from ..models.actor_oauth_flow import ActorScopeRequest
from ..models.user import User


def _key(user_id: int, owner: str, app_id: str) -> str:
    return sha256(json.dumps([user_id, owner, app_id]).encode()).hexdigest()


def cancel_pending(db: Session, user_id: int, owner: str, app_id: str) -> None:
    db.query(ActorScopeRequest).filter_by(
        owner_app=_key(user_id, owner, app_id)
    ).delete(synchronize_session=False)


def remember(
    db: Session, user_id: int, owner: str, app_id: str, nonce: str, expires_at: datetime
) -> None:
    # Same stable user lock used when the callback stores the grant. The
    # browser nonce is consumed BEFORE provider I/O and cannot fence that race.
    # NO KEY UPDATE still serializes writers, but allows the KEY SHARE
    # held by connector inserts referencing users.id in this transaction
    # or another workspace request.
    db.query(User.id).filter(User.id == user_id).with_for_update(key_share=True).one()
    cancel_pending(db, user_id, owner, app_id)
    # Another workspace may already be replacing its own expired row.
    # Never wait for it while holding ours. Expiry is enforced by consume
    # even when cleanup skips a busy row or leaves a backlog.
    expired = (
        db.query(ActorScopeRequest.owner_app)
        .filter(ActorScopeRequest.expires_at <= datetime.now(UTC))
        .order_by(ActorScopeRequest.owner_app)
        .limit(64)
        .with_for_update(skip_locked=True)
    )
    db.query(ActorScopeRequest).filter(ActorScopeRequest.owner_app.in_(expired)).delete(
        synchronize_session=False
    )
    db.add(
        ActorScopeRequest(
            owner_app=_key(user_id, owner, app_id), nonce=nonce, expires_at=expires_at
        )
    )


def consume(db: Session, user_id: int, owner: str, app_id: str, nonce: str) -> bool:
    return (
        db.query(ActorScopeRequest)
        .filter_by(owner_app=_key(user_id, owner, app_id), nonce=nonce)
        .filter(ActorScopeRequest.expires_at > datetime.now(UTC))
        .delete(synchronize_session=False)
        == 1
    )
