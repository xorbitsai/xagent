"""The tables a personal-skill write touches, for tests that create only those."""

from __future__ import annotations

from sqlalchemy import Table


def personal_skill_tables() -> list[Table]:
    """Users, personal skills and their files, and the skills' version history."""
    from xagent.web.models.skill import UserSkill, UserSkillFile
    from xagent.web.models.skill_version import (
        SkillBlob,
        SkillVersion,
        SkillVersionFile,
    )
    from xagent.web.models.user import User

    return [
        User.__table__,
        UserSkill.__table__,
        UserSkillFile.__table__,
        SkillBlob.__table__,
        SkillVersion.__table__,
        SkillVersionFile.__table__,
    ]
