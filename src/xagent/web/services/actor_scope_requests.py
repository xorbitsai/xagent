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
    db.query(User.id).filter(User.id == user_id).with_for_update().one()
    cancel_pending(db, user_id, owner, app_id)
    db.query(ActorScopeRequest).filter(
        ActorScopeRequest.expires_at <= datetime.now(UTC)
    ).delete(synchronize_session=False)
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
