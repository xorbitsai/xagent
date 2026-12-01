"""Which of an actor's several credentials for one app is the default."""

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.sql import func

from .database import Base
from .user_oauth import USER_OAUTH_RESOURCE_OWNER_KEY_MAX_LENGTH


class UserOAuthDefaultAccount(Base):  # type: ignore[no-any-unimported]
    """The default ``UserOAuth`` row of one actor for one app.

    Only actor-owned credentials (a non-null ``resource_owner_key``) have a
    default: an actor may hold several credentials for one app, for example
    two Gmail accounts, and the runtime uses this one unless told otherwise.
    No row means "no explicit default"; readers then keep their existing
    choice. A row whose credential is gone is ignored by readers, so a delete
    that bypasses the foreign key (SQLite without ``PRAGMA foreign_keys``)
    cannot make a stale default win.
    """

    __tablename__ = "user_oauth_default_accounts"
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "resource_owner_key",
            "provider",
            name="uq_user_oauth_default_account_owner_provider",
        ),
        # Deleting a credential looks up the defaults naming it.
        Index("ix_user_oauth_default_accounts_oauth_account_id", "oauth_account_id"),
    )

    id = Column(Integer, primary_key=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    resource_owner_key = Column(
        String(USER_OAUTH_RESOURCE_OWNER_KEY_MAX_LENGTH), nullable=False
    )
    provider = Column(String(50), nullable=False)
    oauth_account_id = Column(
        Integer, ForeignKey("user_oauth.id", ondelete="CASCADE"), nullable=False
    )
    created_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
