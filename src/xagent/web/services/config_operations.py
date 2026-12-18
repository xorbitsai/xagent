"""Write and read ``config_operations`` rows for agents and skills.

:func:`record_agent_operation` is the single writer of agent rows and
:func:`record_skill_operation` of skill rows. Both run in the caller's
transaction and never commit or catch: when the row cannot be written the
action it records fails with it.

Writers, one per kind of action:

- ``apply_agent_change`` (``agent_versions``): ``save``, ``system_rewrite``,
  ``rollback``, ``untracked_detected``, ``rename``, ``avatar``,
  ``visibility``.
- ``_record_agent_created``: ``create``.
- ``AgentStore.promote_agent_to_team`` / ``demote_agent_to_personal``:
  ``promote_team`` / ``demote_personal`` (``visibility`` when only the
  visibility changed).
- ``AgentStore.publish_agent`` / ``unpublish_agent``: ``publish`` /
  ``unpublish``.
- ``AgentManagementService.delete_agent``: ``delete``.

Skill rows: ``skill_delete``, written by
``xagent.web.api.skill_hub._delete_locked_personal_skill``, which the delete
of a personal skill (``_delete_personal_skill``, used by the web and ``/v1``
routes) calls. The importer's overwrite (``xagent.migration.loaders``)
changes the skill in place and writes none. A user deleted with their skills
gets none.

Rows written by ``apply_agent_change`` and ``_record_agent_created`` carry the
agent's version number after the call (``rename``, ``avatar`` and
``visibility`` too, though they record no version of their own). Rows
written by the promote, demote, publish, unpublish and delete functions
have no version number (``version_no`` NULL), including a ``visibility``
row written by ``promote_agent_to_team``.

Readers: :func:`list_agent_operations` lists one agent's rows (the caller
checks that the agent's detail is readable); :func:`list_team_agent_operations`
lists, for a team admin, every agent row recorded under the admin's current
team; :func:`list_skill_deletions` lists an owner's personal skill deletions.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from sqlalchemy import insert, select
from sqlalchemy.orm import Session

from ..models.agent import Agent
from ..models.config_operation import ConfigOperation
from .agent_team_scope import AgentTeamScope

if TYPE_CHECKING:
    from .agent_versions import ConfigActor

AGENT_TARGET = "agent"

# Every action written for an agent today.
AGENT_ACTIONS: tuple[str, ...] = (
    "save",
    "system_rewrite",
    "rollback",
    "untracked_detected",
    "create",
    "rename",
    "avatar",
    "visibility",
    "delete",
    "promote_team",
    "demote_personal",
    "publish",
    "unpublish",
)

SKILL_TARGET = "skill"

# Every action written for a skill today.
SKILL_ACTIONS: tuple[str, ...] = ("skill_delete",)

_OPERATIONS = ConfigOperation.__table__


def record_agent_operation(
    db: Session,
    *,
    action: str,
    actor: ConfigActor,
    agent_id: int,
    target_name: str,
    owner_user_id: int,
    team_id: int | None,
    previous_name: str | None = None,
    version_no: int | None = None,
    changed_fields: Sequence[str] | None = None,
) -> None:
    """Insert one agent operation row in the caller's transaction.

    ``target_name``, ``owner_user_id`` and ``team_id`` are the agent's values
    when the action happened. ``changed_fields`` lists field names only.
    """
    if action not in AGENT_ACTIONS:
        raise ValueError(f"Unsupported agent operation: {action}")
    db.execute(
        insert(_OPERATIONS).values(
            actor_kind=actor.kind,
            actor_user_id=actor.user_id,
            actor_key_prefix=actor.key_prefix,
            actor_source=actor.entry_point,
            target_type=AGENT_TARGET,
            agent_id=int(agent_id),
            target_name=target_name,
            previous_name=previous_name,
            owner_user_id=int(owner_user_id),
            team_id=team_id,
            action=action,
            version_no=version_no,
            changed_fields=list(changed_fields) if changed_fields else None,
        )
    )


def record_skill_operation(
    db: Session,
    *,
    action: str,
    actor: ConfigActor,
    skill_id: int,
    target_name: str,
    owner_user_id: int,
    team_id: int | None = None,
) -> None:
    """Insert one skill operation row in the caller's transaction.

    ``target_name`` and ``owner_user_id`` are the skill's values when the
    action happened; ``team_id`` is empty for a personal skill.
    """
    if action not in SKILL_ACTIONS:
        raise ValueError(f"Unsupported skill operation: {action}")
    db.execute(
        insert(_OPERATIONS).values(
            actor_kind=actor.kind,
            actor_user_id=actor.user_id,
            actor_key_prefix=actor.key_prefix,
            actor_source=actor.entry_point,
            target_type=SKILL_TARGET,
            skill_id=int(skill_id),
            target_name=target_name,
            owner_user_id=int(owner_user_id),
            team_id=team_id,
            action=action,
        )
    )


def record_ownership_change(
    db: Session,
    agent: Agent,
    *,
    previous_team_id: int | None,
    previous_visibility: str | None,
    actor: ConfigActor,
) -> None:
    """Record a move of ``agent`` between personal and team ownership.

    ``agent`` holds the new ``team_id`` and ``visibility``. A call that left
    the team unchanged records ``visibility`` when only that changed, and
    nothing when neither did.
    """
    team_id = agent.team_id
    changed = [
        field
        for field, before, after in (
            ("team_id", previous_team_id, team_id),
            ("visibility", previous_visibility, agent.visibility),
        )
        if before != after
    ]
    if not changed:
        return
    if "team_id" not in changed:
        action = "visibility"
    else:
        action = "promote_team" if team_id is not None else "demote_personal"
    record_agent_operation(
        db,
        action=action,
        actor=actor,
        agent_id=int(agent.id),
        target_name=str(agent.name),
        owner_user_id=int(agent.user_id),
        # A demoted agent is recorded under the team it left.
        team_id=int(team_id) if team_id is not None else previous_team_id,
        changed_fields=changed,
    )


def list_agent_operations(
    db: Session, agent_id: int, *, page: int, size: int
) -> list[dict[str, Any]]:
    """Operation rows of one agent, newest first. The caller checks access."""
    query = select(_OPERATIONS).where(
        _OPERATIONS.c.target_type == AGENT_TARGET,
        _OPERATIONS.c.agent_id == int(agent_id),
    )
    return _fetch(db, query, page, size)


def list_team_agent_operations(
    db: Session, scope: AgentTeamScope, *, page: int, size: int
) -> list[dict[str, Any]]:
    """Agent operation rows recorded under ``scope.team_id``, newest first.

    A row's ``team_id`` is the agent's team when the action happened, so the
    list keeps an agent's team history whatever became of the agent: deleted
    (``agent_id`` NULL) or made personal (the ``demote_personal`` row is
    recorded under the team it left; later actions on the personal agent
    have no team and are not listed). Personal agents' rows are never
    listed. The caller checks that ``scope`` is a team admin's.
    """
    query = select(_OPERATIONS).where(
        _OPERATIONS.c.target_type == AGENT_TARGET,
        _OPERATIONS.c.team_id == scope.team_id,
    )
    return _fetch(db, query, page, size)


def list_skill_deletions(
    db: Session, owner_user_id: int, *, page: int, size: int
) -> list[dict[str, Any]]:
    """Deletion rows of ``owner_user_id``'s personal skills, newest first.

    A skill's row keeps the name and owner it had when it was deleted, so the
    list survives the skill itself. Deletions of team skills are not listed
    here: their rows carry a ``team_id``.
    """
    query = select(_OPERATIONS).where(
        _OPERATIONS.c.target_type == SKILL_TARGET,
        _OPERATIONS.c.action == "skill_delete",
        _OPERATIONS.c.owner_user_id == int(owner_user_id),
        _OPERATIONS.c.team_id.is_(None),
    )
    return _fetch(db, query, page, size)


def _fetch(db: Session, query: Any, page: int, size: int) -> list[dict[str, Any]]:
    query = (
        query.order_by(_OPERATIONS.c.created_at.desc(), _OPERATIONS.c.id.desc())
        .limit(size)
        .offset((page - 1) * size)
    )
    return [dict(row) for row in db.execute(query).mappings()]
