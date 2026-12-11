"""Recorded versions of a personal skill's files.

Every table here hangs off ``user_skills`` with a database-level
``ON DELETE CASCADE``, so deleting a skill row deletes its history whichever
way the row is deleted: an ORM delete, a bulk ``DELETE``, or the cascade from
deleting its owner. ``UserSkill`` has no relationship to these tables on
purpose: a delete never loads the history into memory.

- ``skill_blobs``: the distinct file contents of one skill, one row per
  ``sha256``.
- ``skill_versions``: one row per recorded state of the skill's files.
- ``skill_version_files``: the files of a version, each path pointing at the
  blob holding its content.

Rows are written only by
``xagent.web.services.skill_versions.record_skill_version``.
"""

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    UniqueConstraint,
)
from sqlalchemy.sql import func

from .database import Base


class SkillBlob(Base):  # type: ignore
    __tablename__ = "skill_blobs"
    __table_args__ = (
        # Leading ``skill_id`` also serves the foreign key.
        UniqueConstraint("skill_id", "sha256", name="uq_skill_blobs_skill_id_sha256"),
    )

    id = Column(Integer, primary_key=True)
    skill_id = Column(
        Integer, ForeignKey("user_skills.id", ondelete="CASCADE"), nullable=False
    )
    sha256 = Column(String(64), nullable=False)
    size_bytes = Column(Integer, nullable=False)
    content = Column(LargeBinary, nullable=False)


class SkillVersion(Base):  # type: ignore
    __tablename__ = "skill_versions"
    __table_args__ = (
        # Leading ``skill_id`` also serves the foreign key and the "newest
        # version of this skill" lookup.
        UniqueConstraint(
            "skill_id", "version_no", name="uq_skill_versions_skill_id_version_no"
        ),
        {"sqlite_autoincrement": True},
    )

    id = Column(Integer, primary_key=True)
    skill_id = Column(
        Integer, ForeignKey("user_skills.id", ondelete="CASCADE"), nullable=False
    )
    # The skill's owner and name when the version was recorded.
    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    skill_name = Column(String(100), nullable=False)
    version_no = Column(Integer, nullable=False)
    # ``initial``, ``create``, ``save``, ``untracked``, ``import`` or
    # ``restore``.
    kind = Column(String(32), nullable=False)
    # ``user``, ``api_key``, ``workspace_key``, ``system`` or ``unspecified``.
    actor_kind = Column(String(16), nullable=False)
    # SET NULL keeps the row when the acting user is deleted; indexed because
    # that delete has to find the rows to clear.
    actor_user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    # Personal key prefix, or the id of a workspace key.
    actor_key_prefix = Column(String(32), nullable=True)
    # Entry point, e.g. ``web``, ``v1``, ``import``, ``baseline``.
    actor_source = Column(String(64), nullable=True)
    created_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class SkillVersionFile(Base):  # type: ignore
    __tablename__ = "skill_version_files"
    __table_args__ = (
        # A path appears once per version. Leading ``skill_version_id`` also
        # serves the foreign key and the "files of this version" lookup.
        UniqueConstraint(
            "skill_version_id",
            "path",
            name="uq_skill_version_files_skill_version_id_path",
        ),
    )

    id = Column(Integer, primary_key=True)
    skill_version_id = Column(
        Integer,
        ForeignKey("skill_versions.id", ondelete="CASCADE"),
        nullable=False,
    )
    path = Column(String(500), nullable=False)
    blob_id = Column(
        Integer,
        ForeignKey("skill_blobs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
