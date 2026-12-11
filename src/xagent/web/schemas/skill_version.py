"""Response and request schemas of the skill version history endpoints."""

from typing import List, Optional

from pydantic import BaseModel, Field

from .agent import UtcDatetime

# Same page bound as the agent version list.
SKILL_VERSIONS_MAX_PAGE = 10000
# ``skill_versions.version_no`` is a 32-bit integer column.
SKILL_VERSION_NO_MAX = 2**31 - 1


class SkillChangedFiles(BaseModel):
    """Paths that differ from the next older version, each list sorted."""

    added: List[str]
    removed: List[str]
    modified: List[str]


class SkillVersionSummary(BaseModel):
    """One recorded state of a skill's files, without the files.

    The skill's oldest version lists no changed files. The actor's key prefix
    is stored but not returned.
    """

    version_no: int
    kind: str
    created_at: UtcDatetime
    actor_kind: str
    actor_user_id: Optional[int]
    actor_source: Optional[str]
    changed_files: SkillChangedFiles


class SkillVersionList(BaseModel):
    """A page of a skill's versions, newest first."""

    # Largest version number of the skill; 0 when it has no versions.
    current_version_no: int
    items: List[SkillVersionSummary]


class SkillVersionFileEntry(BaseModel):
    path: str
    size_bytes: int
    sha256: str
    # The file's text when it decodes as UTF-8, otherwise ``None``.
    content: Optional[str]


class SkillVersionDetail(SkillVersionSummary):
    """One version with its files, ordered by path."""

    files: List[SkillVersionFileEntry]


class SkillRestoreRequest(BaseModel):
    version_no: int = Field(gt=0, le=SKILL_VERSION_NO_MAX)


class SkillRestoreResponse(BaseModel):
    # The skill's version number after the restore.
    version_no: int
    restored_from: int
    # Whether a ``restore`` version was recorded. False when the files already
    # were those of ``restored_from``; ``version_no`` is then the current one.
    restored: bool
