"""Agent DB/cache boundary for web and builder write paths."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, cast

from pydantic import TypeAdapter, ValidationError
from sqlalchemy.orm import Session

from ...core.agent.llm_settings import (
    check_agent_llm_combination,
    normalize_agent_llm_field,
    read_agent_llm_field,
)
from ...core.tools.adapters.vibe.base import AGENT_CONFIG_UNASSIGNABLE_CATEGORIES
from ...core.utils.type_check import ensure_list
from ..models.agent import Agent, AgentOrigin, AgentStatus
from ..models.agent_api_key import AgentApiKey
from ..models.database import (
    release_db_connection_if_clean,
    root_transaction_end_count,
)
from ..models.task import Task
from ..schemas.agent import PromptContextFieldList
from .agent_team_scope import (
    get_agent_team_scope,
    owned_agent_clause,
    team_id_of,
    validate_team_agent_connectors,
    validate_team_agent_knowledge_bases,
)
from .agent_versions import (
    ConfigActor,
    OwnedBy,
    SessionBoundaryError,
    _ensure_row_matches_version_one,
    _lock_and_read,
    _record_agent_created,
    apply_agent_change,
    check_save_base_version,
    current_version_no,
)
from .config_operations import record_agent_operation, record_ownership_change

# Single source of truth for the widget embed credential; re-exported here so
# existing ``from ..services.agent_store import new_widget_key`` callers keep
# working (the agent and workforce channels mint the same kind of key).
from .deployments import new_widget_key
from .hot_path_cache import (
    agent_detail_key,
    agent_list_key,
    cache_get,
    cache_set,
    invalidate_agent_cache,
)

# ``status`` written through ``update_agent_fields`` records no ``publish`` or
# ``unpublish`` operation; publishing and unpublishing go through ``publish_agent``
# and ``unpublish_agent``.
_AGENT_UPDATE_FIELDS = {
    "name",
    "description",
    "instructions",
    "execution_mode",
    "models",
    "knowledge_bases",
    "skills",
    "tool_categories",
    "suggested_prompts",
    "prompt_context_fields",
    "tool_choice",
    "reasoning_effort",
    "logo_url",
    "status",
    "widget_enabled",
    "allowed_domains",
    "widget_key",
    "share_enabled",
    "share_token",
    "share_updated_at",
    "visibility",
}


# Sentinel so callers can pass an already-resolved scope (even a real ``None``)
# and skip the second team-scope lookup within a single write method.
_UNRESOLVED = object()


_VALID_VISIBILITIES = {"team", "admins"}


class UnsharedConnectorsError(Exception):
    """A team agent selects connectors not shared with or resolvable by its team.

    Carries the offending connectors so the API layer can surface them
    (mapped to HTTP 422) and the frontend can prompt the user to share or
    correct the references.
    """

    def __init__(self, connectors: list) -> None:
        self.connectors = connectors
        super().__init__(
            "agent selects connectors not shared with or resolvable by the team"
        )


class UnsharedKnowledgeBasesError(Exception):
    """A team agent selects knowledge bases not owned by its team."""

    def __init__(self, knowledge_bases: list) -> None:
        self.knowledge_bases = knowledge_bases
        super().__init__("agent selects knowledge bases not shared with the team")


def _assert_can_set_visibility(
    team_scope: Any,
    visibility: str | None,
    current_visibility: str | None = None,
) -> None:
    """Guard visibility writes: value-domain (#14) + admins-only gate (#8/#9).

    - Unknown values raise ``ValueError`` (store-layer domain check, not just
      the API Pydantic Literal).
    - Setting ``admins`` requires a resolved team scope with admin rights;
      no scope (standalone / legacy) is fail-closed, not fail-open (#8).
    - A team admin is also required to change an agent that is *currently*
      admins-only, so a non-admin cannot downgrade it (#9).
    """
    is_team_admin = bool(team_scope and getattr(team_scope, "is_team_admin", False))
    if visibility is not None and visibility not in _VALID_VISIBILITIES:
        raise ValueError(f"Unsupported agent visibility: {visibility}")
    if visibility == "admins" and not is_team_admin:
        raise PermissionError(
            "Only team admins can set an agent to admins-only visibility"
        )
    if visibility is not None and current_visibility == "admins" and not is_team_admin:
        raise PermissionError(
            "Only team admins can change the visibility of an admins-only agent"
        )


def normalize_tool_categories(categories: Any) -> list[str] | None:
    """Drop non-assignable categories while preserving ``None``.

    ``None`` and ``[]`` are distinct at runtime
    (:meth:`ToolSelectionSpec.from_raw`): ``None`` is the legacy
    "unconfigured" value that keeps the full default tool set, while
    ``[]`` means the caller explicitly selected zero tools. Write paths
    must use this helper so an omitted selection is not persisted as
    "zero tools" (issue #944).
    """
    parsed = ensure_list(categories)
    if parsed is None:
        return None
    return [c for c in parsed if c not in AGENT_CONFIG_UNASSIGNABLE_CATEGORIES]


def clean_tool_categories(categories: Any) -> list[str]:
    """``normalize_tool_categories`` coerced for response payloads.

    Response schemas type ``tool_categories`` as a non-optional list,
    so ``None`` renders as ``[]`` here. Never use this on a write path.
    """
    return normalize_tool_categories(categories) or []


_PROMPT_CONTEXT_FIELDS: TypeAdapter[Any] = TypeAdapter(PromptContextFieldList)


def clean_prompt_context_fields(value: Any) -> list[dict[str, Any]]:
    """Coerce a stored declaration list for response payloads.

    ``ensure_list`` is string-oriented and would flatten the declaration
    mappings, so this keeps mapping entries (and tolerates a JSON string).
    Malformed stored values fail closed to no declarations.
    """
    parsed = value
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except ValueError:
            return []
    try:
        validated = _PROMPT_CONTEXT_FIELDS.validate_python(parsed, strict=True)
    except ValidationError:
        return []
    return [dict(item) for item in validated]


def _actor_or_unspecified(actor: ConfigActor | None) -> ConfigActor:
    return actor if actor is not None else ConfigActor.unspecified()


def _normalized_updates(updates: dict[str, Any]) -> dict[str, Any]:
    """``updates`` as :meth:`AgentStore.save_agent_fields` writes them.

    Raises ``AgentLLMSettingsError`` for an invalid LLM setting.
    """
    change = dict(updates)
    if "tool_categories" in change:
        change["tool_categories"] = normalize_tool_categories(change["tool_categories"])
    for name in ("tool_choice", "reasoning_effort"):
        if name in change:
            change[name] = normalize_agent_llm_field(name, change[name])
    return change


@dataclass(frozen=True)
class SavedAgent:
    """An agent written by :meth:`AgentStore.save_agent_fields`.

    ``version_no`` is the agent's newest version number right after this
    write's commit, as the write itself recorded it. ``replaced_logo_url`` is
    the ``logo_url`` this write replaced, read under the row lock; ``None``
    when it replaced none.
    """

    agent: Agent
    version_no: int
    replaced_logo_url: str | None


class AgentStore:
    """Owns Agent reads/writes that participate in hot-path cache policy."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def agent_to_response_dict(
        self, agent: Agent, *, version_no: int | None = None
    ) -> dict[str, Any]:
        return {
            "id": agent.id,
            "user_id": agent.user_id,
            "team_id": agent.team_id,
            "name": agent.name,
            "description": agent.description,
            "instructions": agent.instructions,
            "template_id": agent.template_id,
            "execution_mode": agent.execution_mode or "graph",
            "models": agent.models,
            "knowledge_bases": ensure_list(agent.knowledge_bases) or [],
            "skills": ensure_list(agent.skills) or [],
            "tool_categories": clean_tool_categories(agent.tool_categories),
            "suggested_prompts": ensure_list(agent.suggested_prompts) or [],
            "prompt_context_fields": clean_prompt_context_fields(
                agent.prompt_context_fields
            ),
            "tool_choice": read_agent_llm_field(
                "tool_choice", agent.tool_choice, agent_id=agent.id
            ),
            "reasoning_effort": read_agent_llm_field(
                "reasoning_effort", agent.reasoning_effort, agent_id=agent.id
            ),
            "logo_url": agent.logo_url,
            "status": agent.status.value,
            "visibility": agent.visibility,
            "published_at": agent.published_at.isoformat()
            if agent.published_at
            else None,
            "created_at": agent.created_at.isoformat(),
            "updated_at": agent.updated_at.isoformat(),
            "widget_enabled": agent.widget_enabled,
            "allowed_domains": ensure_list(agent.allowed_domains) or [],
            "share_enabled": agent.share_enabled,
            "share_updated_at": agent.share_updated_at.isoformat()
            if agent.share_updated_at
            else None,
            "current_version_no": (
                version_no
                if version_no is not None
                else current_version_no(self.db, int(agent.id))
            ),
        }

    def agent_to_list_item_dict(self, agent: Agent) -> dict[str, Any]:
        return {
            "id": agent.id,
            "team_id": agent.team_id,
            "name": agent.name,
            "description": agent.description,
            "template_id": agent.template_id,
            "logo_url": agent.logo_url,
            "suggested_prompts": ensure_list(agent.suggested_prompts) or [],
            "status": agent.status.value,
            "visibility": agent.visibility,
            "created_at": agent.created_at.isoformat(),
            "updated_at": agent.updated_at.isoformat()
            if agent.updated_at
            else agent.created_at.isoformat(),
            "widget_enabled": agent.widget_enabled,
            "allowed_domains": ensure_list(agent.allowed_domains) or [],
            "share_enabled": agent.share_enabled,
            "share_updated_at": agent.share_updated_at.isoformat()
            if agent.share_updated_at
            else None,
        }

    def list_agent_items(self, user_id: int) -> list[dict[str, Any]]:
        team_scope = get_agent_team_scope(self.db, user_id)
        cache_key = agent_list_key(
            user_id,
            team_id_of(team_scope),
            bool(team_scope and team_scope.is_team_admin),
        )
        # A team-scope hook may query through this Session. End that read-only
        # transaction before synchronous Redis I/O; if the hook left pending
        # changes, bypass the optional cache rather than risk discarding them
        # or pinning the database connection.
        cached = (
            cache_get(cache_key) if release_db_connection_if_clean(self.db) else None
        )
        if isinstance(cached, list):
            return cached

        agents = (
            self.db.query(Agent)
            .filter(owned_agent_clause(user_id, team_scope))
            .filter(Agent.origin != AgentOrigin.WORKFORCE_GENERATED_MANAGER.value)
            .order_by(Agent.created_at.desc())
            .all()
        )
        response = [self.agent_to_list_item_dict(agent) for agent in agents]
        # The response is detached plain data. Return the pool slot before the
        # cache write so a slow or unavailable Redis backend cannot reduce
        # database capacity.
        if release_db_connection_if_clean(self.db):
            cache_set(cache_key, response)
        return response

    def get_agent_response(self, user_id: int, agent_id: int) -> dict[str, Any] | None:
        team_scope = get_agent_team_scope(self.db, user_id)
        cache_key = agent_detail_key(
            user_id,
            agent_id,
            team_id_of(team_scope),
            bool(team_scope and team_scope.is_team_admin),
        )
        cached = cache_get(cache_key)
        # Entries written before prompt_context_fields, tool_choice,
        # reasoning_effort or current_version_no shipped are stale.
        if (
            isinstance(cached, dict)
            and "prompt_context_fields" in cached
            and "tool_choice" in cached
            and "reasoning_effort" in cached
            and "current_version_no" in cached
        ):
            return cached

        # The number is read before the row, so a response can pair a newer
        # row with an older number (the next save is then refused once),
        # never an older row with a newer number.
        version_no = current_version_no(self.db, agent_id)
        agent = self.get_owned_agent(user_id, agent_id, team_scope)
        if agent is None:
            return None

        response = self.agent_to_response_dict(agent, version_no=version_no)
        cache_set(cache_key, response)
        return response

    def get_owned_agent(
        self,
        user_id: int,
        agent_id: int,
        team_scope: Any = _UNRESOLVED,
        *,
        for_update: bool = False,
    ) -> Agent | None:
        if team_scope is _UNRESOLVED:
            team_scope = get_agent_team_scope(self.db, user_id)
        query = self.db.query(Agent).filter(
            Agent.id == agent_id,
            owned_agent_clause(user_id, team_scope),
            Agent.origin != AgentOrigin.WORKFORCE_GENERATED_MANAGER.value,
        )
        if for_update:
            query = query.with_for_update()
        return query.first()

    def _lock_owned_agent(
        self,
        user_id: int,
        agent_id: int,
        team_scope: Any,
        *,
        for_delete: bool = False,
    ) -> Agent | None:
        """Lock the agent row ``user_id`` may manage and reload its object.

        The ownership check and the lock are one statement (``_lock_and_read``:
        ``FOR NO KEY UPDATE`` on PostgreSQL, the database write lock on SQLite).
        The session's object for the agent is then reloaded from the locked
        row, so a copy loaded earlier in the session is not used; changes made
        to it and not flushed are discarded. ``for_delete`` takes PostgreSQL's
        plain ``FOR UPDATE`` instead, so rows that would reference the agent
        are not inserted until the deletion ends (SQLite's write lock already
        holds them off). Returns ``None`` when the agent does not exist or
        ``user_id`` cannot manage it. The lock is held until the session's
        transaction ends, also when ``None`` is returned.
        """
        row = _lock_and_read(
            self.db, agent_id, OwnedBy(user_id, team_scope), key_share=not for_delete
        )
        if row is None:
            return None
        return self.db.get(Agent, agent_id, populate_existing=True)

    def _assert_lock_kept(self, ends_before: int | None, agent_id: int) -> None:
        """Refuse when a call made under the agent row lock ended the transaction.

        Ending it released the lock the decision was made under; same check as
        ``apply_agent_change`` makes around its ``validate`` callback.
        """
        if ends_before is not None and root_transaction_end_count(self.db) != (
            ends_before
        ):
            raise SessionBoundaryError(
                f"a team-sharing check ended the transaction of agent {agent_id}'s change"
            )

    def get_agent_response_for_admin(self, agent_id: int) -> dict[str, Any] | None:
        """Read any agent's detail regardless of owner (admin-only path).

        Deliberately bypasses the hot-path cache: the detail cache is keyed by
        (viewer_user_id, agent_id) and only invalidated for the owner on write,
        so caching an admin's cross-user read would go stale on owner edits.
        """
        agent = (
            self.db.query(Agent)
            .filter(
                Agent.id == agent_id,
                Agent.origin != AgentOrigin.WORKFORCE_GENERATED_MANAGER.value,
            )
            .first()
        )
        if agent is None:
            return None
        return self.agent_to_response_dict(agent)

    def agent_name_exists(
        self,
        user_id: int,
        name: str,
        *,
        exclude_agent_id: int | None = None,
        team_scope: Any = _UNRESOLVED,
    ) -> bool:
        if team_scope is _UNRESOLVED:
            team_scope = get_agent_team_scope(self.db, user_id)
        query = self.db.query(Agent.id).filter(
            owned_agent_clause(user_id, team_scope),
            Agent.name == name,
            Agent.origin != AgentOrigin.WORKFORCE_GENERATED_MANAGER.value,
        )
        if exclude_agent_id is not None:
            query = query.filter(Agent.id != exclude_agent_id)
        return query.first() is not None

    def create_agent(
        self,
        *,
        user_id: int,
        name: str,
        description: str | None,
        instructions: str | None,
        execution_mode: str | None = None,
        models: dict[str, Any] | None = None,
        knowledge_bases: list[str] | None = None,
        skills: list[str] | None = None,
        tool_categories: list[str] | None = None,
        suggested_prompts: list[str] | None = None,
        prompt_context_fields: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        reasoning_effort: str | None = None,
        origin: str = AgentOrigin.USER.value,
        status: AgentStatus = AgentStatus.DRAFT,
        published_at: datetime | None = None,
        widget_enabled: bool = True,
        allowed_domains: list[str] | None = None,
        share_enabled: bool = False,
        share_token: str | None = None,
        share_updated_at: datetime | None = None,
        visibility: str | None = None,
        template_id: str | None = None,
        before_commit: Callable[[Agent], None] | None = None,
        actor: ConfigActor | None = None,
    ) -> Agent:
        """``add_agent`` (which records version 1), ``before_commit``, commit.

        ``before_commit`` runs after version 1 is written and must not change
        any of the ten versioned fields. When it is given, the session is
        flushed after it returns and the row is re-read from the database; if
        a versioned field no longer equals version 1, ``VersionOneMismatch``
        is raised before the commit. On any exception nothing is committed and
        the caller rolls back.
        """
        agent = self.add_agent(
            user_id=user_id,
            name=name,
            description=description,
            instructions=instructions,
            execution_mode=execution_mode,
            models=models,
            knowledge_bases=knowledge_bases,
            skills=skills,
            tool_categories=tool_categories,
            suggested_prompts=suggested_prompts,
            prompt_context_fields=prompt_context_fields,
            tool_choice=tool_choice,
            reasoning_effort=reasoning_effort,
            origin=origin,
            status=status,
            published_at=published_at,
            widget_enabled=widget_enabled,
            allowed_domains=allowed_domains,
            share_enabled=share_enabled,
            share_token=share_token,
            share_updated_at=share_updated_at,
            visibility=visibility,
            template_id=template_id,
            actor=actor,
        )
        if before_commit is not None:
            before_commit(agent)
            _ensure_row_matches_version_one(self.db, int(agent.id))
        self.db.commit()
        self.db.refresh(agent)
        # Agents are created personal (team_id NULL); promotion is explicit.
        invalidate_agent_cache(
            user_id, int(agent.id), cast("int | None", agent.team_id)
        )
        return agent

    def add_agent(
        self,
        *,
        user_id: int,
        name: str,
        description: str | None,
        instructions: str | None,
        execution_mode: str | None = None,
        models: dict[str, Any] | None = None,
        knowledge_bases: list[str] | None = None,
        skills: list[str] | None = None,
        tool_categories: list[str] | None = None,
        suggested_prompts: list[str] | None = None,
        prompt_context_fields: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        reasoning_effort: str | None = None,
        origin: str = AgentOrigin.USER.value,
        status: AgentStatus = AgentStatus.DRAFT,
        published_at: datetime | None = None,
        widget_enabled: bool = True,
        allowed_domains: list[str] | None = None,
        share_enabled: bool = False,
        share_token: str | None = None,
        share_updated_at: datetime | None = None,
        visibility: str | None = None,
        template_id: str | None = None,
        actor: ConfigActor | None = None,
    ) -> Agent:
        """Insert a new agent and record its version 1; flush, no commit.

        The version is attributed to ``actor`` (``unspecified`` when
        omitted). The agent row and its first version are in the caller's
        transaction: on any exception the caller rolls back, never commits.
        """
        if status == AgentStatus.PUBLISHED and published_at is None:
            published_at = datetime.now(timezone.utc)
        stored_tool_choice = normalize_agent_llm_field("tool_choice", tool_choice)
        stored_reasoning_effort = normalize_agent_llm_field(
            "reasoning_effort", reasoning_effort
        )
        check_agent_llm_combination(stored_reasoning_effort, stored_tool_choice)
        # Widget-enabled agents always carry an embed credential; agents
        # created disabled get one when the widget is first enabled.
        if visibility is not None and visibility not in _VALID_VISIBILITIES:
            raise ValueError(f"Unsupported agent visibility: {visibility}")
        widget_key = new_widget_key() if widget_enabled else None
        from .model_service import with_default_general_model

        models = with_default_general_model(self.db, models, user_id=user_id)
        # Agents are created personal (team_id NULL). Team ownership is granted
        # only by an explicit promote (see ``promote_agent_to_team``); a create
        # never stamps the caller's team. ``visibility`` is stored but only
        # takes effect once the agent is a team agent.
        agent = Agent(
            user_id=user_id,
            team_id=None,
            name=name,
            description=description,
            instructions=instructions,
            template_id=template_id,
            execution_mode=execution_mode or "graph",
            models=models,
            knowledge_bases=knowledge_bases or [],
            skills=skills or [],
            tool_categories=normalize_tool_categories(tool_categories),
            suggested_prompts=suggested_prompts or [],
            prompt_context_fields=prompt_context_fields or [],
            tool_choice=stored_tool_choice,
            reasoning_effort=stored_reasoning_effort,
            origin=origin,
            status=status,
            published_at=published_at,
            widget_enabled=widget_enabled,
            allowed_domains=allowed_domains or [],
            widget_key=widget_key,
            share_enabled=share_enabled,
            share_token=share_token,
            share_updated_at=share_updated_at,
            visibility=visibility or "team",
        )
        self.db.add(agent)
        self.db.flush()
        _record_agent_created(
            self.db,
            agent,
            actor=_actor_or_unspecified(actor),
        )
        return agent

    def check_save_base(
        self, agent_id: int, base_version_no: int, updates: dict[str, Any]
    ) -> int:
        """Whether :meth:`save_agent_fields` would accept this base now.

        Reads without a lock, so the save checks again. Returns the agent's
        newest version number or raises ``VersionConflict``.
        """
        return check_save_base_version(
            self.db, agent_id, base_version_no, _normalized_updates(updates)
        )

    def update_agent_fields(
        self,
        user_id: int,
        agent_id: int,
        updates: dict[str, Any],
        *,
        team_scope: Any = _UNRESOLVED,
        agent: Agent | None = None,
        actor: ConfigActor | None = None,
    ) -> Agent | None:
        """Apply ``updates`` to an agent ``user_id`` may manage, and commit.

        The change goes through ``apply_agent_change`` under ``OwnedBy``: the
        row is locked and re-read with the ownership predicate, and the checks
        below run against that locked row. Versioned values equal to the
        stored ones in canonical form, compared as JSON (``same_value``), and
        other values equal to the stored ones, are not written; a change to a
        versioned field records a new version attributed to ``actor``
        (``unspecified`` when omitted). A field callers may not write raises
        ``ValueError`` whatever its value; the visibility and team-sharing
        checks run only on values that change.

        ``agent`` is the caller's already loaded object for this id; it is the
        object returned. Returns ``None`` only when the agent does not exist
        or ``user_id`` cannot manage it; the session is rolled back first. On
        any exception the session is rolled back before it propagates.

        It is :meth:`save_agent_fields` without a base version, returning only
        the agent.
        """
        saved = self.save_agent_fields(
            user_id,
            agent_id,
            updates,
            team_scope=team_scope,
            agent=agent,
            actor=actor,
        )
        return saved.agent if saved is not None else None

    def save_agent_fields(
        self,
        user_id: int,
        agent_id: int,
        updates: dict[str, Any],
        *,
        team_scope: Any = _UNRESOLVED,
        agent: Agent | None = None,
        actor: ConfigActor | None = None,
        base_version_no: int | None = None,
    ) -> SavedAgent | None:
        """Apply ``updates`` to an agent ``user_id`` may manage, and commit.

        The change goes through ``apply_agent_change`` under ``OwnedBy``: the
        row is locked and re-read with the ownership predicate, and the checks
        below run against that locked row. Versioned values equal to the
        stored ones in canonical form, and other values equal to the stored
        ones, are not written; a change to a
        versioned field records a new version attributed to ``actor``
        (``unspecified`` when omitted). A field callers may not write raises
        ``ValueError`` whatever its value; the visibility and team-sharing
        checks run only on values that change.

        ``agent`` is the caller's already loaded object for this id; it is the
        object returned. Returns ``None`` only when the agent does not exist
        or ``user_id`` cannot manage it; the session is rolled back first. On
        any exception the session is rolled back before it propagates.

        ``base_version_no`` is passed to ``apply_agent_change``; a stale one
        raises ``VersionConflict`` after the session is rolled back, unless
        ``updates`` applied to the base version gives the agent's current
        content (see ``check_save_base_version``). Returns the agent with the
        version number this write recorded and the logo it replaced, whose
        file is the caller's to delete.
        """
        if team_scope is _UNRESOLVED:
            team_scope = get_agent_team_scope(self.db, user_id)

        replaced_logo_url: str | None = None

        def validate(row: dict[str, Any], pending: dict[str, Any]) -> None:
            nonlocal replaced_logo_url
            if "logo_url" in pending:
                replaced_logo_url = row["logo_url"]
            if "tool_choice" in pending:
                # Already normalized before the lock; this rejects any value that
                # still is not a stored spelling.
                normalize_agent_llm_field("tool_choice", pending["tool_choice"])
            if "reasoning_effort" in pending:
                normalize_agent_llm_field(
                    "reasoning_effort", pending["reasoning_effort"]
                )
            if "tool_choice" in pending or "reasoning_effort" in pending:
                # The pair as it will be stored: a stored value that is not a
                # valid spelling reads as NULL, then the pending values apply.
                combined = {
                    name: read_agent_llm_field(name, row.get(name), agent_id=row["id"])
                    for name in ("reasoning_effort", "tool_choice")
                }
                combined.update(
                    {
                        name: pending[name]
                        for name in ("reasoning_effort", "tool_choice")
                        if name in pending
                    }
                )
                check_agent_llm_combination(
                    combined["reasoning_effort"], combined["tool_choice"]
                )

            if "visibility" in pending:
                _assert_can_set_visibility(
                    team_scope, pending.get("visibility"), row["visibility"]
                )

            # A team agent (team_id set) may only select connectors already
            # shared with its team. Re-validate when its connector selection
            # changes.
            if row["team_id"] is not None and "tool_categories" in pending:
                unshared = validate_team_agent_connectors(
                    self.db,
                    user_id,
                    int(row["team_id"]),
                    clean_tool_categories(pending.get("tool_categories")),
                )
                if unshared:
                    raise UnsharedConnectorsError(unshared)

            if row["team_id"] is not None and "knowledge_bases" in pending:
                unshared_kbs = validate_team_agent_knowledge_bases(
                    self.db,
                    user_id,
                    int(row["team_id"]),
                    ensure_list(pending.get("knowledge_bases")) or [],
                )
                if unshared_kbs:
                    raise UnsharedKnowledgeBasesError(unshared_kbs)

        try:
            # Every requested field, changed or not, must be one callers may
            # write.
            unknown_fields = set(updates) - _AGENT_UPDATE_FIELDS
            if unknown_fields:
                raise ValueError(
                    "Unsupported agent update fields: "
                    f"{', '.join(sorted(unknown_fields))}"
                )
            change = _normalized_updates(updates)
            result = apply_agent_change(
                self.db,
                agent_id,
                change,
                actor=_actor_or_unspecified(actor),
                authority=OwnedBy(user_id, team_scope),
                validate=validate,
                base_version_no=base_version_no,
            )
            if result.status == "not_found":
                # Ends the transaction the row lock opened (on SQLite it holds
                # the database write lock); nothing was written.
                self.db.rollback()
                return None
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

        if agent is None:
            agent = self.db.get(Agent, agent_id)
            if agent is None:
                # Deleted by another transaction after this one committed.
                return None
        self.db.refresh(agent)
        invalidate_agent_cache(user_id, agent_id, team_id_of(team_scope))
        return SavedAgent(
            agent=agent,
            version_no=result.version_no if result.version_no is not None else 0,
            replaced_logo_url=replaced_logo_url,
        )

    def promote_agent_to_team(
        self,
        user_id: int,
        agent_id: int,
        scope: Any,
        *,
        visibility: str = "team",
        actor: ConfigActor | None = None,
    ) -> Agent | None:
        """Make a personal agent team-owned, gated on shared connectors.

        The agent is locked and read again first (:meth:`_lock_owned_agent`);
        the visibility check, the unchanged check and the connector and
        knowledge-base checks use that read, and the lock is held through the
        change, the operation row and the commit. Raises
        :class:`UnsharedConnectorsError` (or
        :class:`UnsharedKnowledgeBasesError`) with the offenders when the agent
        selects any not shared with ``scope.team_id``, and
        :class:`SessionBoundaryError` when a team-sharing check ended the
        transaction, which released the lock. A promote that changes nothing
        returns the agent with no operation and no commit, which leaves the
        transaction, and the lock, to the caller. The operation is attributed
        to ``actor`` (``unspecified`` when omitted). From the lock on, an
        exception, including a failed check, rolls the session back before it
        propagates.
        """
        team_scope = get_agent_team_scope(self.db, user_id)
        try:
            agent = self._lock_owned_agent(user_id, agent_id, team_scope)
            if agent is None:
                return None
            _assert_can_set_visibility(
                scope, visibility, cast("str | None", agent.visibility)
            )
            if (
                agent.team_id is not None
                and int(agent.team_id) == int(scope.team_id)
                and str(agent.visibility) == visibility
            ):
                return agent
            ends_before = root_transaction_end_count(self.db)
            unshared = validate_team_agent_connectors(
                self.db,
                user_id,
                int(scope.team_id),
                clean_tool_categories(agent.tool_categories),
            )
            self._assert_lock_kept(ends_before, agent_id)
            if unshared:
                raise UnsharedConnectorsError(unshared)
            unshared_kbs = validate_team_agent_knowledge_bases(
                self.db,
                user_id,
                int(scope.team_id),
                ensure_list(agent.knowledge_bases) or [],
            )
            self._assert_lock_kept(ends_before, agent_id)
            if unshared_kbs:
                raise UnsharedKnowledgeBasesError(unshared_kbs)
            previous_team_id = cast("int | None", agent.team_id)
            previous_visibility = cast("str | None", agent.visibility)
            agent.team_id = scope.team_id
            agent.visibility = visibility  # type: ignore[assignment]
            record_ownership_change(
                self.db,
                agent,
                previous_team_id=previous_team_id,
                previous_visibility=previous_visibility,
                actor=_actor_or_unspecified(actor),
            )
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        self.db.refresh(agent)
        invalidate_agent_cache(user_id, agent_id, team_id_of(team_scope))
        return agent

    def demote_agent_to_personal(
        self, user_id: int, agent_id: int, *, actor: ConfigActor | None = None
    ) -> Agent | None:
        """Revert a team agent to personal (team_id NULL).

        The agent is locked and read again first (:meth:`_lock_owned_agent`);
        who may make it personal and the team the row is recorded under come
        from that read, and the lock is held through the change, the operation
        row and the commit. The operation is attributed to ``actor``
        (``unspecified`` when omitted). From the lock on, an exception,
        including the permission refusal, rolls the session back before it
        propagates.
        """
        team_scope = get_agent_team_scope(self.db, user_id)
        try:
            agent = self._lock_owned_agent(user_id, agent_id, team_scope)
            if agent is None:
                return None
            if (
                team_scope is not None
                and agent.team_id is not None
                and not team_scope.is_team_admin
                and int(agent.user_id) != int(user_id)
            ):
                raise PermissionError(
                    "Only a team admin or the agent creator can make it personal"
                )
            previous_team_id = cast("int | None", agent.team_id)
            previous_visibility = cast("str | None", agent.visibility)
            agent.team_id = None  # type: ignore[assignment]
            # Reset to the default so a restrictive value (e.g. "admins")
            # cannot survive on a personal agent, where the visibility control
            # is hidden.
            agent.visibility = "team"  # type: ignore[assignment]
            record_ownership_change(
                self.db,
                agent,
                previous_team_id=previous_team_id,
                previous_visibility=previous_visibility,
                actor=_actor_or_unspecified(actor),
            )
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        self.db.refresh(agent)
        invalidate_agent_cache(user_id, agent_id, team_id_of(team_scope))
        return agent

    def _record_status_change(
        self, agent: Agent, action: str, actor: ConfigActor | None
    ) -> None:
        record_agent_operation(
            self.db,
            action=action,
            actor=_actor_or_unspecified(actor),
            agent_id=int(agent.id),
            target_name=str(agent.name),
            owner_user_id=int(agent.user_id),
            team_id=cast("int | None", agent.team_id),
            changed_fields=["status"],
        )

    def stage_delete_agent(self, agent: Agent) -> None:
        """Stage the Agent aggregate deletion without committing or caching."""
        agent_id = int(agent.id)
        self.db.query(AgentApiKey).filter(AgentApiKey.agent_id == agent_id).delete(
            synchronize_session=False
        )
        self.db.query(Task).filter(Task.agent_id == agent_id).update(
            {Task.agent_id: None}, synchronize_session=False
        )
        self.db.delete(agent)
        self.db.flush()

    def publish_agent(
        self, user_id: int, agent_id: int, *, actor: ConfigActor | None = None
    ) -> Agent | None:
        """Publish an agent ``user_id`` may manage and record ``publish``.

        The agent is locked and read again first (:meth:`_lock_owned_agent`);
        the decision and the operation row use that read, and the lock is held
        through the status change, the row and the commit. The operation is
        attributed to ``actor`` (``unspecified`` when omitted). An agent
        already published is returned unchanged, with no operation and no
        commit; like ``None`` for an agent ``user_id`` cannot manage, it
        leaves the transaction, and the lock, to the caller. From the lock on,
        an exception rolls the session back before it propagates.
        """
        team_scope = get_agent_team_scope(self.db, user_id)
        try:
            agent = self._lock_owned_agent(user_id, agent_id, team_scope)
            if agent is None or agent.status == AgentStatus.PUBLISHED:
                return agent
            agent.status = AgentStatus.PUBLISHED
            agent.published_at = datetime.now(timezone.utc)  # type: ignore[assignment]
            self._record_status_change(agent, "publish", actor)
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        self.db.refresh(agent)
        invalidate_agent_cache(user_id, agent_id, team_id_of(team_scope))
        return agent

    def unpublish_agent(
        self, user_id: int, agent_id: int, *, actor: ConfigActor | None = None
    ) -> Agent | None:
        """Unpublish an agent ``user_id`` may manage and record ``unpublish``.

        Same locking, transaction and failure handling as
        :meth:`publish_agent`. An agent that is not published is returned
        unchanged, with no operation.
        """
        team_scope = get_agent_team_scope(self.db, user_id)
        try:
            agent = self._lock_owned_agent(user_id, agent_id, team_scope)
            if agent is None or agent.status != AgentStatus.PUBLISHED:
                return agent
            agent.status = AgentStatus.DRAFT
            agent.published_at = None  # type: ignore[assignment]
            self._record_status_change(agent, "unpublish", actor)
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        self.db.refresh(agent)
        invalidate_agent_cache(user_id, agent_id, team_id_of(team_scope))
        return agent
