"""The runtime uses an actor's default credential when it has several."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from xagent.web.models.database import Base
from xagent.web.models.user import User
from xagent.web.models.user_oauth import COMPOSIO_TOKEN_TYPE, UserOAuth
from xagent.web.services.user_oauth import set_default_user_oauth_account
from xagent.web.tools.config import WebToolConfig

OWNER = "toby:1:alice"


@pytest.fixture()
def db_session(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'actor-default.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = session_factory()
    user = User(username="workspace-owner", password_hash="x", is_admin=False)
    db.add(user)
    db.commit()
    db.refresh(user)
    yield db, user, session_factory
    db.close()
    engine.dispose()


def _gmail(db, user: User, *, subject: str, account_id: str) -> UserOAuth:
    row = UserOAuth(
        user_id=int(user.id),
        provider="gmail",
        resource_owner_key=OWNER,
        provider_user_id=subject,
        access_token=account_id,
        token_type=COMPOSIO_TOKEN_TYPE,
        instance_url="xagent-composio-user",
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


async def _resolved_account(db, user: User, session_factory) -> str | None:
    config = WebToolConfig(
        db=db,
        request=None,
        user=user,
        user_id=user.id,
        workspace_config={"base_dir": "/tmp", "task_id": "task-1"},
        db_factory=session_factory,
    )
    resolution = await config._resolve_actor_oauth_access_token(
        provider_name="google",
        app_id="gmail",
        app_info={"oauth_scopes": []},
        resource_owner_key=OWNER,
        user_id=int(user.id),
    )
    return resolution.access_token


@pytest.mark.asyncio
async def test_without_a_default_the_newest_account_is_used(db_session):
    db, user, session_factory = db_session
    _gmail(db, user, subject="personal", account_id="ca_personal")
    _gmail(db, user, subject="support", account_id="ca_support")

    assert await _resolved_account(db, user, session_factory) == "ca_support"


@pytest.mark.asyncio
async def test_the_default_account_is_used_over_a_newer_one(db_session):
    db, user, session_factory = db_session
    personal = _gmail(db, user, subject="personal", account_id="ca_personal")
    _gmail(db, user, subject="support", account_id="ca_support")
    assert set_default_user_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=OWNER,
        provider="gmail",
        account_id=int(personal.id),
    )
    db.commit()

    assert await _resolved_account(db, user, session_factory) == "ca_personal"


@pytest.mark.asyncio
async def test_a_default_whose_account_is_gone_falls_back_to_the_newest(db_session):
    db, user, session_factory = db_session
    _gmail(db, user, subject="personal", account_id="ca_personal")
    support = _gmail(db, user, subject="support", account_id="ca_support")
    third = _gmail(db, user, subject="third", account_id="ca_third")
    set_default_user_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=OWNER,
        provider="gmail",
        account_id=int(third.id),
    )
    db.commit()
    # Removed without the helpers; SQLite here does not cascade.
    db.query(UserOAuth).filter(UserOAuth.id == third.id).delete()
    db.commit()

    assert await _resolved_account(db, user, session_factory) == "ca_support"
    assert support.id is not None
