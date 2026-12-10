"""Configuration operations that version rows do not answer.

A content change to an agent is answered by its ``agent_versions`` row: who
made it, when, and which version it produced. This table records the rest:
that the change was a save or a system rewrite, renames, logo and visibility
changes, moves between personal and team ownership, enabling, disabling and
deleting; for a skill, its deletion. Each row is written in the transaction
of the action it records, by
``xagent.web.services.config_operations.record_agent_operation`` or
``record_skill_operation``.

Rows keep their target's name, owner and team as they were when the action
happened, and outlive the target: deleting an agent sets ``agent_id`` to
NULL, and ``skill_id`` has no foreign key.
``changed_fields`` holds field names only, never values.
"""

from sqlalchemy import JSON, Column, DateTime, ForeignKey, Index, Integer, String
from sqlalchemy.sql import func

from .database import Base


class ConfigOperation(Base):  # type: ignore
    __tablename__ = "config_operations"
    __table_args__ = (
        # One per list: an agent's rows and a team's rows, newest first
        # (``created_at``, then ``id``, descending). Deleting an agent finds
        # the rows to clear by ``agent_id`` alone, through the first index.
        Index(
            "ix_config_operations_agent_id_created_at_id",
            "agent_id",
            "created_at",
            "id",
        ),
        Index(
            "ix_config_operations_team_id_created_at_id", "team_id", "created_at", "id"
        ),
        {"sqlite_autoincrement": True},
    )

    id = Column(Integer, primary_key=True)
    created_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    # ``user``, ``api_key``, ``workspace_key``, ``system`` or ``unspecified``.
    actor_kind = Column(String(16), nullable=False)
    # SET NULL keeps the row when the user is deleted; indexed because that
    # delete has to find the rows to clear.
    actor_user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    # Personal key prefix, or the id of a workspace key.
    actor_key_prefix = Column(String(32), nullable=True)
    # Entry point, e.g. ``web``, ``builder_tool``, ``v1``, ``baseline``.
    actor_source = Column(String(64), nullable=True)
    # ``agent`` or ``skill``.
    target_type = Column(String(16), nullable=False)
    # SET NULL: the row outlives the agent.
    agent_id = Column(
        Integer,
        ForeignKey("agents.id", ondelete="SET NULL"),
        nullable=True,
    )
    # No foreign key: the row outlives the skill.
    skill_id = Column(Integer, nullable=True, index=True)
    # The target's name when the action happened; for ``rename``, the new one.
    target_name = Column(String(200), nullable=False)
    # Set only by ``rename``: the name before it.
    previous_name = Column(String(200), nullable=True)
    # The target's owner when the action happened; NULL only once that user
    # is deleted.
    owner_user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    # The target's team when the action happened.
    team_id = Column(Integer, nullable=True)
    action = Column(String(40), nullable=False)
    # The version the action produced or left the agent at, when it has one.
    version_no = Column(Integer, nullable=True)
    # Names of the fields the action changed; never their values.
    changed_fields = Column(JSON, nullable=True)
