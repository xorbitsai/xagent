"""Reusable agent management operations for web, SDK, and SaaS adapters."""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import Any, Callable, Generic, Literal, TypeVar, cast

from sqlalchemy import func, or_, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, aliased

from ...core.agent.llm_settings import (
    AgentLLMSettingsConflictError,
    normalize_agent_llm_field,
)
from ...core.tools.adapters.vibe.agent_model_resolution import AGENT_MODEL_KEYS
from ...core.tools.adapters.vibe.selection_spec import normalize_mcp_server_name
from ...core.tools.core.document_search import find_missing_knowledge_bases
from ...core.utils.api_key import (
    PREFIX_COLLISION_RETRIES,
    ApiKeyKind,
    generate_api_key,
)
from ...core.utils.type_check import ensure_list
from ...db.sqlite import begin_sqlite_write_transaction
from ...templates.manager import TemplateManager
from ..models.agent import (
    AGENT_NAME_UNIQUE_INDEX,
    AGENT_TEMPLATE_QUICK_ACCESS_UNIQUE_INDEX,
    Agent,
    AgentOrigin,
    AgentStatus,
)
from ..models.agent_api_key import AgentApiKey
from ..models.database import get_session_local, release_db_connection_if_clean
from ..models.model import Model as DBModel
from ..models.user import User
from ..models.workforce import Workforce, WorkforceAgent, WorkforceRun
from ..schemas.agent_api_key import APIKeyGenerateResponse
from ..schemas.v1 import (
    V1_AGENT_ALLOWED_DOMAIN_MAX_CHARS,
    V1_AGENT_ALLOWED_DOMAINS_MAX_ITEMS,
    V1_AGENT_DESCRIPTION_MAX_CHARS,
    V1_AGENT_SUGGESTED_PROMPT_MAX_CHARS,
    V1_AGENT_SUGGESTED_PROMPTS_MAX_ITEMS,
    V1AgentCreateRequest,
    V1AgentTemplateCreateRequest,
)
from ..services.agent_store import (
    AgentStore,
    UnsharedConnectorsError,
    _actor_or_unspecified,
    invalidate_agent_cache,
)
from ..utils.db_timezone import normalize_datetime_from_db
from .agent_team_scope import get_agent_team_scope
from .agent_versions import (
    VERSIONED_FIELDS,
    ConfigActor,
    model_slot_is_unset,
    same_value,
)
from .api_keys import (
    AgentApiKeyService,
    AgentKeyMetadata,
    AgentKeyRevocation,
    ApiKeyCandidate,
    KeyRotationConflict,
    RuntimeKeyDeliveryError,
    RuntimeKeyReceipt,
    acquire_runtime_key_transition_fence,
)
from .config_operations import record_agent_operation
from .db_runtime import (
    await_task_settlement,
    is_process_control_exception,
    propagate_deferred_cancellation,
    run_db_io_cancellation_safe,
)
from .deployments import new_widget_key
from .mcp_server_management import HolderConnectorNames, holder_connector_names
from .skill_management import SkillManagementRuntime, is_valid_personal_skill_name
from .triggers import (
    collect_github_trigger_teardowns,
    unregister_deleted_trigger_bindings,
)
from .widget_appearance import snapshot_owner_images
from .widget_domains import parse_widget_allowed_domain
from .workforce_access import can_edit_workforce, filter_visible_workforces
from .workforce_lifecycle import is_workforce_manager_removal_safe
from .workforce_names import resolve_unique_agent_name

logger = logging.getLogger(__name__)
_RuntimeKeyResultT = TypeVar("_RuntimeKeyResultT")

# Agent-builder tool category that gates knowledge-base access. A KB
# selection is only valid when this category is also enabled.
KNOWLEDGE_TOOL_CATEGORY = "knowledge"

# Select-then-insert retries for resolve_agent_from_template: each retry
# re-selects, so a concurrent insert of this same template's agent converges
# to reuse and an unrelated name race picks a fresh candidate name.
TEMPLATE_RESOLVE_RACE_RETRIES = 3


class DuplicateAgentNameError(ValueError):
    """Raised when a user already owns an agent with the requested name."""


class AgentTextTooLongError(ValueError):
    """Raised when a text field would grow past its limit.

    A value no longer than the stored one is never refused for its length, so
    ``field`` here is one that grows and exceeds ``limit``.
    """

    def __init__(self, field: str, limit: int) -> None:
        super().__init__(field)
        self.field = field
        self.limit = limit


AgentListLimitKind = Literal["count", "item_length"]


class AgentListLimitError(ValueError):
    """Raised when a list field would grow past its limit, or take an entry
    that is not allowed.

    ``field`` names the list field. ``kind`` is ``"count"`` when the list has
    more than ``limit`` entries and more than the stored list, and
    ``"item_length"`` when an entry that is new to the list is empty, only
    whitespace, or longer than ``limit`` characters. An entry the stored list
    already holds is never refused.
    """

    def __init__(self, field: str, limit: int, kind: AgentListLimitKind) -> None:
        super().__init__(f"{field}: {kind}")
        self.field = field
        self.limit = limit
        self.kind: AgentListLimitKind = kind


class InvalidWidgetDomainError(ValueError):
    """Raised when an ``allowed_domains`` list adds an entry that
    :func:`parse_widget_allowed_domain` refuses.

    ``index`` is the position, counted from 0 in the requested list, of the
    first such entry. Only the copies of an entry beyond those the stored list
    holds are checked, so an entry is refused only for such a copy. The entry
    itself is not kept here.
    """

    def __init__(self, index: int) -> None:
        super().__init__(f"allowed_domains[{index}]")
        self.index = index


class VisibilityNotApplicableError(ValueError):
    """Raised when a change sets the ``visibility`` of a personal agent
    (``team_id`` is null) to a value that differs from the stored one.

    A value equal to the stored one is never refused.
    """


class AgentChangeForbiddenError(Exception):
    """Raised when the key holder may manage the agent but this change needs
    a team admin.

    ``update_agent_fields`` refuses a ``visibility`` change in its validate
    step, before writing, and rolls the session back; this is what its
    ``PermissionError`` is turned into, so nothing was written.
    """

    def __init__(self, reason: Literal["team_admin_required"]) -> None:
        super().__init__(reason)
        self.reason: Literal["team_admin_required"] = reason


class ModelSlotsUnusableError(ValueError):
    """Raised when a slot would be set to a model it cannot take.

    ``rejections`` has one entry per refused slot, in slot order: ``slot``,
    ``id`` (the model's primary key), ``reason`` and, for
    ``owner_cannot_use`` only, ``owner_user_id``.
    """

    def __init__(self, rejections: list[dict[str, Any]]) -> None:
        super().__init__(", ".join(str(r["slot"]) for r in rejections))
        self.rejections = rejections


class TemplateQuickAccessRaceError(ValueError):
    """Raised when a concurrent insert wins the (user_id, template_id)
    quick-access race - see AGENT_TEMPLATE_QUICK_ACCESS_UNIQUE_INDEX and
    _resolve_agent_from_template_sync's retry loop."""


class TemplateNotFoundError(LookupError):
    """Raised when a template id cannot be resolved."""


class WorkforceTemplateNotSupportedError(ValueError):
    """Raised when a template's `type` is "workforce" but the caller only
    knows how to create a single Agent from it.

    A workforce template's `agent_config` carries no real instructions (see
    `TemplateManager._enrich_template`), so without this gate every one of
    these single-agent creation paths would silently publish an agent with
    empty instructions instead of failing.
    """


class InvalidAgentModelConfigError(ValueError):
    """Raised when the agent model slot payload does not match DB id shape."""


class InvalidKnowledgeBaseError(ValueError):
    """Raised when KB selection fails the knowledge-tool or visibility rule."""


_KNOWLEDGE_TOOL_NOT_ENABLED = (
    "Knowledge bases are selected but the Knowledge tool category is not enabled."
)


def _knowledge_bases_not_visible(missing: list[str]) -> str:
    return "Knowledge base(s) not found or not visible to this user: " + ", ".join(
        missing
    )


class InvalidAgentSkillNamesError(ValueError):
    """Raised when a skill list replacement adds names no skill can carry.

    Each name is neither visible to the caller nor a valid personal skill
    name. The message lists at most five of them, each cut to 100 characters
    of its ``repr``: the names are caller input of up to 1000 characters.
    """

    def __init__(self, names: list[str]) -> None:
        self.names = names
        super().__init__(
            "These names are neither valid personal skill names nor the names "
            "of skills this key can see: "
            + ", ".join(repr(name)[:100] for name in names[:5])
        )


class InvalidAgentConnectorsError(ValueError):
    """Raised when a connector list replacement cannot be accepted as given."""


class AgentToolsUnconfiguredError(Exception):
    """Raised when the agent has no tool selection to read connectors from."""


class AgentConnectorsNotSharedError(Exception):
    """Raised when a team agent would select connectors its team cannot use.

    ``connectors`` holds one ``{"name", "reason"}`` entry per connector, with
    ``reason`` one of ``not_shared``, ``disabled`` or ``unresolved``. The
    message lists at most five names, each cut to 100 characters of its
    ``repr``: the names are caller input.
    """

    def __init__(self, connectors: list[dict[str, str]]) -> None:
        self.connectors = connectors
        super().__init__(
            "The agent's team cannot use these connectors: "
            + ", ".join(repr(c["name"])[:100] for c in connectors[:5])
            + ". Share them with the team in the web app; a connector you "
            "disabled must be enabled first."
        )


def _string_list_elements(value: Any) -> list[str]:
    """Filters a possibly-malformed list down to its string elements. A
    template's agent_config.skills/tool_categories is author-provided YAML
    data with no element-type validation upstream (see
    TemplateManager._enrich_template) - a single non-string entry (e.g. an
    authoring typo like `[123, "web_search"]`) would otherwise reach
    AgentCreateSpec untouched (a plain dataclass, no runtime type
    enforcement) and only fail later as an unhandled Pydantic
    ValidationError when AgentResponse serializes the created agent back
    out, 500ing an otherwise-successful creation."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


@dataclass(frozen=True)
class AgentCreateSpec:
    """Detached input for one agent-management create transaction."""

    name: str
    description: str | None
    instructions: str | None
    execution_mode: str | None
    models: tuple[tuple[str, int | None], ...] | None
    knowledge_bases: tuple[str, ...]
    skills: tuple[str, ...]
    tool_categories: tuple[str, ...]
    suggested_prompts: tuple[str, ...]
    prompt_context_fields: tuple[dict[str, Any], ...]
    generate_runtime_key: bool
    template_id: str | None = None
    # "required", "auto", "default" or None; ``AgentStore.add_agent``
    # normalizes it.
    tool_choice: str | None = None
    reasoning_effort: str | None = None

    @classmethod
    def from_v1_request(cls, request: V1AgentCreateRequest) -> AgentCreateSpec:
        """The spec for a ``POST /v1/agents`` body, every field forwarded.

        Callers build create specs through here so a field added to the
        request cannot be accepted and then dropped by one entry point.
        """
        return cls.from_values(
            name=request.name,
            description=request.description,
            instructions=request.instructions,
            execution_mode=request.execution_mode,
            models=request.models,
            knowledge_bases=request.knowledge_bases,
            skills=request.skills,
            tool_categories=request.tool_categories,
            suggested_prompts=request.suggested_prompts,
            prompt_context_fields=[
                declaration.model_dump()
                for declaration in request.prompt_context_fields
            ],
            generate_runtime_key=request.generate_runtime_key,
            tool_choice=request.tool_choice,
            reasoning_effort=request.reasoning_effort,
        )

    @classmethod
    def from_values(
        cls,
        *,
        name: str,
        description: str | None,
        instructions: str | None,
        execution_mode: str | None,
        models: dict[str, Any] | None,
        knowledge_bases: list[str] | tuple[str, ...] | None,
        skills: list[str] | tuple[str, ...] | None,
        tool_categories: list[str] | tuple[str, ...] | None,
        suggested_prompts: list[str] | tuple[str, ...] | None,
        prompt_context_fields: list[dict[str, Any]] | None = None,
        generate_runtime_key: bool,
        template_id: str | None = None,
        tool_choice: str | None = None,
        reasoning_effort: str | None = None,
    ) -> AgentCreateSpec:
        frozen_models: tuple[tuple[str, int | None], ...] | None = None
        if models is not None:
            frozen_models = tuple(
                (str(slot), cast("int | None", model_id))
                for slot, model_id in models.items()
            )
        return cls(
            name=name,
            description=description,
            instructions=instructions,
            execution_mode=execution_mode,
            models=frozen_models,
            knowledge_bases=tuple(knowledge_bases or ()),
            skills=tuple(skills or ()),
            tool_categories=tuple(tool_categories or ()),
            suggested_prompts=tuple(suggested_prompts or ()),
            prompt_context_fields=tuple(
                dict(item) for item in prompt_context_fields or ()
            ),
            template_id=template_id,
            generate_runtime_key=generate_runtime_key,
            tool_choice=tool_choice,
            reasoning_effort=reasoning_effort,
        )

    def model_mapping(self) -> dict[str, Any] | None:
        return dict(self.models) if self.models is not None else None


@dataclass(frozen=True)
class AgentSummarySnapshot:
    """Frozen V1 list item detached from its worker-owned Session."""

    id: int
    name: str
    description: str | None
    logo_url: str | None
    status: str
    created_at: str
    updated_at: str
    widget_enabled: bool
    allowed_domains: tuple[str, ...]
    share_enabled: bool
    share_updated_at: str | None


@dataclass(frozen=True)
class AgentResponseSnapshot:
    """Frozen agent detail detached from its worker-owned Session."""

    id: int
    user_id: int
    team_id: int | None
    name: str
    description: str | None
    instructions: str | None
    execution_mode: str
    models: tuple[tuple[str, int | None], ...] | None
    knowledge_bases: tuple[str, ...]
    skills: tuple[str, ...]
    tool_categories: tuple[str, ...]
    suggested_prompts: tuple[str, ...]
    prompt_context_fields: tuple[dict[str, Any], ...]
    logo_url: str | None
    status: str
    visibility: str
    published_at: str | None
    created_at: str
    updated_at: str
    widget_enabled: bool
    allowed_domains: tuple[str, ...]
    share_enabled: bool
    share_updated_at: str | None
    # Largest version number of the agent's history; 0 when it has none.
    current_version_no: int
    template_id: str | None = None
    tool_choice: str | None = None
    reasoning_effort: str | None = None

    def model_mapping(self) -> dict[str, Any] | None:
        return dict(self.models) if self.models is not None else None

    def to_response_dict(self) -> dict[str, Any]:
        """Return the shared detached payload consumed by web and V1 schemas."""

        return {
            "id": self.id,
            "user_id": self.user_id,
            "team_id": self.team_id,
            "name": self.name,
            "description": self.description,
            "instructions": self.instructions,
            "execution_mode": self.execution_mode,
            "models": self.model_mapping(),
            "knowledge_bases": list(self.knowledge_bases),
            "skills": list(self.skills),
            "tool_categories": list(self.tool_categories),
            "suggested_prompts": list(self.suggested_prompts),
            "prompt_context_fields": [
                dict(item) for item in self.prompt_context_fields
            ],
            "logo_url": self.logo_url,
            "status": self.status,
            "visibility": self.visibility,
            "published_at": self.published_at,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "widget_enabled": self.widget_enabled,
            "allowed_domains": list(self.allowed_domains),
            "share_enabled": self.share_enabled,
            "share_updated_at": self.share_updated_at,
            "template_id": self.template_id,
            "tool_choice": self.tool_choice,
            "reasoning_effort": self.reasoning_effort,
            "current_version_no": self.current_version_no,
        }


@dataclass(frozen=True)
class AgentDetailSnapshot:
    """Detached full configuration of one agent plus the holder's model check."""

    agent: AgentResponseSnapshot
    unresolved_models: tuple[str, ...]


def _ability_names(stored: Any) -> tuple[str, ...]:
    """The ability names in a stored ``models.abilities`` value.

    A list or tuple gives each element as ``str(element)``; for a list or a
    tuple this is the same reading as ``_model_has_ability`` in
    ``web/api/model.py``. A stored string is one ability. Any other value
    (null, a number, an object) gives no abilities.
    """
    if isinstance(stored, str):
        return (stored,)
    if isinstance(stored, (list, tuple)):
        return tuple(str(item) for item in stored)
    return ()


@dataclass(frozen=True)
class UsableModelSnapshot:
    """Detached public fields of one model the key holder can use."""

    id: int
    model_id: str
    model_name: str
    model_provider: str
    category: str
    abilities: tuple[str, ...]
    is_platform: bool
    owned_by_you: bool


@dataclass(frozen=True)
class UsableModelForAgentSnapshot(UsableModelSnapshot):
    """A usable model plus whether one agent's owner can use it too."""

    owner_can_use: bool


@dataclass(frozen=True)
class RuntimeKeySnapshot:
    """One-shot runtime key returned after its write transaction commits."""

    full_key: str
    key_prefix: str
    created_at: datetime


@dataclass(frozen=True)
class AddedRuntimeKeySnapshot:
    """One-shot runtime key added next to an agent's other keys."""

    id: int
    label: str | None
    key_prefix: str
    full_key: str
    created_at: datetime


@dataclass(frozen=True)
class AgentCreateSnapshot:
    """Detached result of atomic agent + optional runtime-key creation."""

    agent: AgentResponseSnapshot
    api_key: RuntimeKeySnapshot | None


@dataclass(frozen=True)
class AgentSkillsUpdateSnapshot:
    """Detached result of replacing an agent's skill list."""

    skills: tuple[str, ...]
    unresolved_for_caller: tuple[str, ...]


@dataclass(frozen=True)
class AgentConnectorsSnapshot:
    """Detached connector selection of one agent."""

    connectors: tuple[str, ...]
    all_connectors: bool
    unresolved: tuple[str, ...]


_MCP_ENTRY_PREFIX = "mcp:"
_ALL_MCP_CATEGORY = "mcp"


def _selected_connector_names(tool_categories: list[Any]) -> list[str]:
    """The ``<name>`` of every ``mcp:<name>`` entry, in stored order."""
    return [
        entry.split(":", 1)[1]
        for entry in tool_categories
        if isinstance(entry, str) and entry.startswith(_MCP_ENTRY_PREFIX)
    ]


def _connector_selection(
    tool_categories: list[Any] | None, visible: frozenset[str]
) -> AgentConnectorsSnapshot:
    """What an agent's tool list selects, as the key holder sees it."""
    if tool_categories is None:
        return AgentConnectorsSnapshot((), True, ())
    names = _selected_connector_names(tool_categories)
    return AgentConnectorsSnapshot(
        connectors=tuple(names),
        all_connectors=_ALL_MCP_CATEGORY in tool_categories,
        unresolved=tuple(
            name for name in names if normalize_mcp_server_name(name) not in visible
        ),
    )


def _relabel_unshared(
    unshared: list[Any], names: HolderConnectorNames
) -> list[dict[str, str]]:
    """Give each refused connector the reason shown to the caller.

    An entry carrying ``reason == "unresolved"`` is ``disabled`` when the name
    is one of the holder's own disabled connectors and nothing else with that
    name could be loaded for them.
    """
    labelled: list[dict[str, str]] = []
    for entry in unshared:
        name = str(entry.get("name", ""))
        reason = "not_shared"
        if entry.get("reason") == "unresolved":
            key = normalize_mcp_server_name(name)
            reason = (
                "disabled"
                if key in names.own_inactive
                and key not in names.own_active
                and key not in names.team_keys
                else "unresolved"
            )
        labelled.append({"name": name, "reason": reason})
    return labelled


@dataclass(frozen=True)
class AgentWorkforceReference:
    workforce_id: int
    name: str
    status: str
    roles: tuple[Literal["manager", "worker"], ...]
    can_edit: bool
    can_discard: bool


@dataclass(frozen=True)
class _AgentWorkforceReferenceSnapshot:
    workforce_id: int
    roles: tuple[Literal["manager", "worker"], ...]
    is_visible: bool


@dataclass(frozen=True)
class AgentDeleteResult:
    logo_url: str | None
    # The widget appearance images to remove now that the delete is committed.
    appearance_images: tuple[Path, ...] = ()


@dataclass(frozen=True)
class _RuntimeKeyDeliveryOutcome(Generic[_RuntimeKeyResultT]):
    """Detached worker result that retains an exact key receipt on failure."""

    result: _RuntimeKeyResultT | None
    receipt: RuntimeKeyReceipt | None
    error: BaseException | None
    traceback: TracebackType | None


@dataclass(frozen=True)
class _RuntimeKeyCompensationResult:
    """Auditable row counts from one fenced compensation transaction."""

    new_key_revoked: int
    prior_keys_restored: int


class AgentWorkforceConflictError(RuntimeError):
    """Raised when a Workforce FK prevents deletion of an Agent."""

    def __init__(
        self,
        references: tuple[AgentWorkforceReference, ...],
        *,
        has_hidden_references: bool,
    ) -> None:
        if not references and not has_hidden_references:
            raise ValueError("Workforce conflict requires blocker evidence.")
        if any(not reference.roles for reference in references):
            raise ValueError("Visible Workforce references require at least one role.")
        super().__init__("Agent is used by one or more workforces.")
        self.references = references
        self.has_hidden_references = has_hidden_references


class AgentManagementService:
    """High-level user-owned agent management workflow boundary."""

    MODEL_SLOTS = frozenset({"general", "small_fast", "visual", "compact"})

    def __init__(self, db: Session, template_manager: TemplateManager | None = None):
        self.db = db
        self.store = AgentStore(db)
        self.template_manager = template_manager
        self.key_service = AgentApiKeyService(db)
        self.runtime_key_receipt: RuntimeKeyReceipt | None = None

    def list_agents_for_user(self, user_id: int) -> list[dict[str, Any]]:
        return self.store.list_agent_items(user_id)

    def _workforce_reference_snapshot(
        self,
        *,
        actor: User,
        agent_id: int,
    ) -> tuple[_AgentWorkforceReferenceSnapshot, ...]:
        """Capture blocker roles and policy-owned visibility in one statement."""
        blocker_workforce = aliased(Workforce)
        manager_reference = blocker_workforce.manager_agent_id == agent_id
        worker_reference = (
            select(WorkforceAgent.id)
            .where(
                WorkforceAgent.workforce_id == blocker_workforce.id,
                WorkforceAgent.agent_id == agent_id,
            )
            .exists()
        )
        visible_reference = (
            filter_visible_workforces(
                self.db,
                actor,
                self.db.query(Workforce),
            )
            .filter(Workforce.id == blocker_workforce.id)
            .exists()
            .correlate(blocker_workforce)
        )
        rows = (
            self.db.query(
                blocker_workforce.id,
                manager_reference.label("is_manager_reference"),
                worker_reference.label("is_worker_reference"),
                visible_reference.label("is_visible"),
            )
            .filter(or_(manager_reference, worker_reference))
            .order_by(blocker_workforce.id)
            .all()
        )

        snapshot: list[_AgentWorkforceReferenceSnapshot] = []
        for workforce_id, is_manager, is_worker, is_visible in rows:
            roles: list[Literal["manager", "worker"]] = []
            if is_manager:
                roles.append("manager")
            if is_worker:
                roles.append("worker")
            snapshot.append(
                _AgentWorkforceReferenceSnapshot(
                    workforce_id=int(workforce_id),
                    roles=tuple(roles),
                    is_visible=bool(is_visible),
                )
            )
        return tuple(snapshot)

    def _visible_workforce_references(
        self,
        *,
        actor: User,
        snapshot: tuple[_AgentWorkforceReferenceSnapshot, ...],
    ) -> tuple[AgentWorkforceReference, ...]:
        snapshot_by_id = {
            reference.workforce_id: reference
            for reference in snapshot
            if reference.is_visible
        }
        snapshot_ids = tuple(snapshot_by_id)
        if not snapshot_ids:
            return ()
        visible_rows = (
            self.db.query(Workforce).filter(Workforce.id.in_(snapshot_ids)).all()
        )
        workforces_by_id = {int(workforce.id): workforce for workforce in visible_rows}
        workforce_ids = tuple(sorted(workforces_by_id))
        if not workforce_ids:
            return ()

        run_counts = {
            int(workforce_id): int(count)
            for workforce_id, count in (
                self.db.query(WorkforceRun.workforce_id, func.count(WorkforceRun.id))
                .filter(WorkforceRun.workforce_id.in_(workforce_ids))
                .group_by(WorkforceRun.workforce_id)
                .all()
            )
        }
        manager_ids = tuple(
            {int(workforce.manager_agent_id) for workforce in visible_rows}
        )
        managers_by_id = {
            int(manager.id): manager
            for manager in self.db.query(Agent).filter(Agent.id.in_(manager_ids)).all()
        }
        manager_reference_counts = {
            int(manager_id): int(count)
            for manager_id, count in (
                self.db.query(Workforce.manager_agent_id, func.count(Workforce.id))
                .filter(Workforce.manager_agent_id.in_(manager_ids))
                .group_by(Workforce.manager_agent_id)
                .all()
            )
        }
        managers_used_as_workers = {
            int(manager_id)
            for (manager_id,) in (
                self.db.query(WorkforceAgent.agent_id)
                .filter(WorkforceAgent.agent_id.in_(manager_ids))
                .distinct()
                .all()
            )
        }

        references: list[AgentWorkforceReference] = []
        for workforce_id in workforce_ids:
            workforce = workforces_by_id[workforce_id]
            status = str(workforce.status)
            can_edit = bool(
                status != "archived" and can_edit_workforce(self.db, actor, workforce)
            )
            manager_id = int(workforce.manager_agent_id)
            manager_removal_safe = is_workforce_manager_removal_safe(
                workforce,
                managers_by_id.get(manager_id),
                used_as_other_manager=manager_reference_counts.get(manager_id, 0) > 1,
                used_as_worker=manager_id in managers_used_as_workers,
            )
            references.append(
                AgentWorkforceReference(
                    workforce_id=workforce_id,
                    name=str(workforce.name),
                    status=status,
                    roles=snapshot_by_id[workforce_id].roles,
                    can_edit=can_edit,
                    can_discard=bool(
                        can_edit
                        and status == "draft"
                        and run_counts.get(workforce_id, 0) == 0
                        and manager_removal_safe
                    ),
                )
            )
        return tuple(references)

    def _workforce_conflict(
        self, *, actor: User, agent_id: int
    ) -> AgentWorkforceConflictError | None:
        snapshot = self._workforce_reference_snapshot(actor=actor, agent_id=agent_id)
        if not snapshot:
            return None
        references = self._visible_workforce_references(
            actor=actor,
            snapshot=snapshot,
        )
        has_hidden_references = any(not reference.is_visible for reference in snapshot)
        if not references and not has_hidden_references:
            return None
        return AgentWorkforceConflictError(
            references,
            has_hidden_references=has_hidden_references,
        )

    def delete_agent(
        self,
        *,
        actor: User,
        agent_id: int,
        config_actor: ConfigActor | None = None,
    ) -> AgentDeleteResult | None:
        """Delete an owned Agent unless any Workforce still references it.

        The agent row is locked and read again first
        (``AgentStore._lock_owned_agent`` with ``for_delete``: plain ``FOR
        UPDATE`` on PostgreSQL, the database write lock on SQLite). The
        Workforce reference check and the ``delete`` operation (attributed to
        ``config_actor``, ``unspecified`` when omitted; name, owner and team
        from that read) run under the lock, and the operation is committed
        with the deletion; when it cannot be written nothing is deleted.
        ``None`` and a Workforce conflict leave the transaction, and the
        lock, to the caller.
        """
        actor_user_id = int(actor.id)
        agent = self.store._lock_owned_agent(
            actor_user_id,
            agent_id,
            get_agent_team_scope(self.db, actor_user_id),
            for_delete=True,
        )
        if agent is None:
            return None
        conflict = self._workforce_conflict(actor=actor, agent_id=agent_id)
        if conflict is not None:
            raise conflict

        logo_url = cast("str | None", agent.logo_url)
        agent_owner_user_id = int(agent.user_id)
        agent_team_id = cast("int | None", agent.team_id)
        # The agent's triggers cascade away with it; snapshot the ones that own
        # external resources first so their teardown can run after the commit.
        trigger_teardowns = collect_github_trigger_teardowns(self.db, agent_id=agent_id)
        try:
            record_agent_operation(
                self.db,
                action="delete",
                actor=_actor_or_unspecified(config_actor),
                agent_id=agent_id,
                target_name=str(agent.name),
                owner_user_id=agent_owner_user_id,
                team_id=agent_team_id,
            )
            self.store.stage_delete_agent(agent)
            appearance_images = snapshot_owner_images("agent", agent_id)
            self.db.commit()
        except IntegrityError:
            self.db.rollback()
            conflict = self._workforce_conflict(actor=actor, agent_id=agent_id)
            if conflict is not None:
                raise conflict from None
            raise
        except Exception:
            self.db.rollback()
            raise

        if trigger_teardowns:
            try:
                unregister_deleted_trigger_bindings(trigger_teardowns)
            except Exception:
                # The delete is committed; teardown failures must not fail it.
                logger.exception(
                    "Failed to tear down trigger bindings of deleted agent %s",
                    agent_id,
                )

        try:
            invalidate_agent_cache(
                agent_owner_user_id,
                agent_id,
                agent_team_id,
            )
        except Exception:
            logger.warning(
                "Failed to invalidate cache after deleting agent %s",
                agent_id,
                exc_info=True,
            )
        return AgentDeleteResult(logo_url=logo_url, appearance_images=appearance_images)

    async def validate_knowledge_bases(
        self,
        *,
        knowledge_bases: list[str] | None,
        tool_categories: list[str] | None,
        user_id: int,
        is_admin: bool,
    ) -> None:
        """Enforce the knowledge-base invariant shared with ``/api/agents``.

        A non-empty KB selection requires the ``knowledge`` tool category
        and every named KB must be visible to the user. Raises
        :class:`InvalidKnowledgeBaseError` on either violation. This is
        async (KB visibility is an I/O lookup), so it lives on the async
        :meth:`create_agent` entry point rather than the sync transaction
        executor.
        """
        await _validate_agent_knowledge_bases(
            knowledge_bases=tuple(knowledge_bases or ()),
            tool_categories=tuple(tool_categories or ()),
            user_id=user_id,
            is_admin=is_admin,
        )

    async def create_agent(
        self,
        *,
        user_id: int,
        is_admin: bool,
        name: str,
        description: str | None,
        instructions: str | None,
        execution_mode: str | None = "balanced",
        models: dict[str, Any] | None = None,
        knowledge_bases: list[str] | None = None,
        skills: list[str] | None = None,
        tool_categories: list[str] | None = None,
        suggested_prompts: list[str] | None = None,
        prompt_context_fields: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        reasoning_effort: str | None = None,
        generate_runtime_key: bool = True,
        template_id: str | None = None,
        actor: ConfigActor | None = None,
    ) -> tuple[Agent, APIKeyGenerateResponse | None]:
        """Sole external create entry point: validate KBs (async) then
        run the transactional create. Every public create path
        (``POST /v1/agents`` and ``POST /v1/agents/from-template``) goes
        through here, so the KB invariant has a single enforcement point.
        """
        await self.validate_knowledge_bases(
            knowledge_bases=knowledge_bases,
            tool_categories=tool_categories,
            user_id=user_id,
            is_admin=is_admin,
        )
        return self.create_agent_with_optional_key(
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
            generate_runtime_key=generate_runtime_key,
            template_id=template_id,
            actor=actor,
        )

    def create_agent_with_optional_key(
        self,
        *,
        user_id: int,
        name: str,
        description: str | None,
        instructions: str | None,
        execution_mode: str | None = "balanced",
        models: dict[str, Any] | None = None,
        knowledge_bases: list[str] | None = None,
        skills: list[str] | None = None,
        tool_categories: list[str] | None = None,
        suggested_prompts: list[str] | None = None,
        prompt_context_fields: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        reasoning_effort: str | None = None,
        generate_runtime_key: bool = True,
        runtime_key_candidate: ApiKeyCandidate | None = None,
        template_id: str | None = None,
        origin: str = AgentOrigin.USER.value,
        actor: ConfigActor | None = None,
    ) -> tuple[Agent, APIKeyGenerateResponse | None]:
        """Create an agent and (optionally) its first runtime key in a
        single transaction. Internal transaction executor: assumes
        knowledge-base inputs were already validated by the async
        :meth:`create_agent` entry point; this method only validates
        models and owns the commit boundary.

        Committing the agent and its first key separately would leave a
        persisted agent behind if the key step fails, so a client retry
        would hit duplicate-name even though the create appeared to
        fail. This method stages both writes (flush, no commit; the agent
        insert also stages its version 1, attributed to ``actor``) and
        commits once at the boundary, rolling back atomically on any
        failure.

        Conflict contract: ``agent_name_exists`` is a fast-path pre-check,
        not the source of truth -- the ``uq_agents_user_id_name_active``
        partial unique index (excludes workforce-generated-manager agents)
        is what actually prevents a same-user concurrent-request race, so
        the agent insert's flush can itself raise IntegrityError and is
        translated to ``DuplicateAgentNameError`` below. The index is keyed
        on ``(user_id, name)`` only, so it matches ``agent_name_exists``
        exactly in standalone xagent (no team-scope hook, where the check is
        also purely per-user). When a team-scope hook is installed,
        ``agent_name_exists`` widens to a team-wide check (any teammate's
        ``visibility="team"`` agent, or all of them for an admin) that this
        per-user index does not mirror -- two different users on the same
        team can still race past it with identical names; only a single
        user's own double-submit is guaranteed to be caught here. A second
        partial unique index, ``uq_agents_user_id_template_id_quick_access``
        (scoped to ``origin=template_quick_access``), similarly turns an
        insert into ``TemplateQuickAccessRaceError`` below -- see
        ``AgentManagementService._resolve_agent_from_template_sync``. The
        insert of the agent's version 1 can raise IntegrityError on the
        ``agent_versions`` (agent_id, version_no) unique constraint; it
        matches neither translation and propagates. The other source is the
        runtime key's ``key_prefix`` unique constraint (the
        ``uq_agent_api_keys_agent_active`` partial index that used to also
        live here was dropped for multi-key support -- an agent may hold more
        than one active key now), handled separately inside
        ``complete_runtime_key_delivery``.

        Delivery contract: once a runtime-key receipt exists, an ambiguous
        commit result or post-commit response failure is wrapped in
        :class:`RuntimeKeyDeliveryError`. The runtime boundary is the sole
        consumer and compensates the exact transition in a fresh Session.
        """
        self.runtime_key_receipt = None
        if self.store.agent_name_exists(user_id, name):
            raise DuplicateAgentNameError(name)

        models = self._validate_models(models, user_id=user_id)

        try:
            agent = self.store.add_agent(  # flush, no commit
                user_id=user_id,
                name=name,
                description=description,
                instructions=instructions,
                execution_mode=execution_mode or "balanced",
                models=models,
                knowledge_bases=knowledge_bases or [],
                skills=skills or [],
                tool_categories=tool_categories or [],
                suggested_prompts=suggested_prompts or [],
                prompt_context_fields=prompt_context_fields or [],
                tool_choice=tool_choice,
                reasoning_effort=reasoning_effort,
                template_id=template_id,
                origin=origin,
                actor=actor,
            )
        except IntegrityError as exc:
            self.db.rollback()
            if is_agent_name_unique_violation(exc):
                raise DuplicateAgentNameError(name) from exc
            if is_agent_template_quick_access_unique_violation(exc):
                raise TemplateQuickAccessRaceError(template_id) from exc
            raise

        # The agent-name race is handled above via the add_agent flush; the
        # runtime key is the only remaining write that can raise
        # IntegrityError here, so its conflict-to-409 translation happens
        # inside complete_runtime_key_delivery. See the contract note in the
        # docstring above.
        def stage_runtime_key() -> tuple[AgentApiKey, str] | None:
            if generate_runtime_key:
                staged_key = self.key_service.stage_rotated_key(
                    int(agent.id),
                    candidate=runtime_key_candidate,
                )
                self.runtime_key_receipt = self.key_service.runtime_key_receipt
                return staged_key
            return None

        def build_response(
            staged_key: tuple[AgentApiKey, str] | None,
        ) -> tuple[Agent, APIKeyGenerateResponse | None]:
            key_resp: APIKeyGenerateResponse | None = None
            self.db.refresh(agent)
            agent_id = int(agent.id)
            agent_team_id = cast("int | None", agent.team_id)
            if staged_key is not None:
                new_row, full_key = staged_key
                self.db.refresh(new_row)
                key_resp = APIKeyGenerateResponse(
                    full_key=full_key,
                    key_prefix=new_row.key_prefix,
                    created_at=new_row.created_at,
                )
            # Preserve the fully-loaded response row as a detached object. The
            # read-only transaction release below expires attached ORM state.
            self.db.expunge(agent)
            # Refreshes above open a new read-only transaction. End it before
            # cache invalidation, which may perform synchronous remote I/O.
            release_db_connection_if_clean(self.db)
            try:
                invalidate_agent_cache(
                    user_id,
                    agent_id,
                    agent_team_id,
                )
            except Exception:
                logger.warning(
                    "Failed to invalidate cache after creating agent %s",
                    agent_id,
                    exc_info=True,
                )
            return agent, key_resp

        return self.key_service.complete_runtime_key_delivery(
            stage=stage_runtime_key,
            build_response=build_response,
        )

    async def create_agent_from_template(
        self,
        *,
        user_id: int,
        is_admin: bool,
        template_id: str,
        name: str | None = None,
        description: str | None = None,
        instructions: str | None = None,
        execution_mode: str | None = None,
        models: dict[str, Any] | None = None,
        knowledge_bases: list[str] | None = None,
        skills: list[str] | None = None,
        tool_categories: list[str] | None = None,
        suggested_prompts: list[str] | None = None,
        generate_runtime_key: bool = True,
        actor: ConfigActor | None = None,
    ) -> tuple[Agent, APIKeyGenerateResponse | None]:
        """Resolve a template (async I/O) then create the agent through
        :meth:`create_agent`, so KB validation and the single commit
        boundary are shared with the plain create path.
        """
        if self.template_manager is None:
            raise TemplateNotFoundError(template_id)

        template = await self.template_manager.get_template(template_id)
        if template is None:
            raise TemplateNotFoundError(template_id)
        if template.get("type", "agent") != "agent":
            raise WorkforceTemplateNotSupportedError(template_id)

        agent_config = template.get("agent_config") or {}
        final_name = name or template.get("name") or template_id
        final_description = description
        if final_description is None:
            descriptions = template.get("descriptions") or {}
            if isinstance(descriptions, dict):
                final_description = descriptions.get("en") or ""
            elif isinstance(descriptions, str):
                final_description = descriptions

        return await self.create_agent(
            user_id=user_id,
            is_admin=is_admin,
            generate_runtime_key=generate_runtime_key,
            actor=actor,
            name=final_name,
            description=final_description,
            template_id=template_id,
            instructions=(
                instructions
                if instructions is not None
                else agent_config.get("instructions")
            ),
            execution_mode=execution_mode or agent_config.get("execution_mode"),
            models=models if models is not None else agent_config.get("models"),
            knowledge_bases=(
                knowledge_bases
                if knowledge_bases is not None
                else agent_config.get("knowledge_bases") or []
            ),
            skills=(
                skills
                if skills is not None
                else _string_list_elements(agent_config.get("skills"))
            ),
            tool_categories=(
                tool_categories
                if tool_categories is not None
                else _string_list_elements(agent_config.get("tool_categories"))
            ),
            suggested_prompts=(
                suggested_prompts
                if suggested_prompts is not None
                else agent_config.get("suggested_prompts") or []
            ),
        )

    def generate_agent_runtime_key(
        self,
        *,
        user_id: int,
        agent_id: int,
        runtime_key_candidate: ApiKeyCandidate | None = None,
    ) -> APIKeyGenerateResponse | None:
        agent = self.store.get_owned_agent(user_id, agent_id)
        if agent is None:
            return None
        response = self.key_service.rotate_key_for_runtime_delivery(
            agent_id,
            candidate=runtime_key_candidate,
        )
        self.runtime_key_receipt = self.key_service.runtime_key_receipt
        return response

    def add_agent_runtime_key(
        self,
        *,
        user_id: int,
        agent_id: int,
        label: str | None,
        runtime_key_candidate: ApiKeyCandidate | None = None,
    ) -> AddedRuntimeKeySnapshot | None:
        """Add one runtime key to an agent the user can manage, keeping the
        agent's other keys as they are.

        Returns ``None`` when the user cannot manage the agent. That is
        checked before the agent row is locked and before any key is read,
        and again under the agent's runtime-key transition fence with a
        freshly resolved team scope, which is the check that decides.

        Only the asynchronous runtime may call this: it compensates a key
        that was committed but not delivered, using ``runtime_key_receipt``.
        """
        if self.store.get_owned_agent(user_id, agent_id) is None:
            return None

        def stage() -> tuple[AgentApiKey, str] | None:
            if not acquire_runtime_key_transition_fence(self.db, agent_id):
                return None
            if (
                self.store.get_owned_agent(
                    user_id, agent_id, get_agent_team_scope(self.db, user_id)
                )
                is None
            ):
                return None
            staged = self.key_service.stage_added_key(
                agent_id, label=label, candidate=runtime_key_candidate
            )
            self.runtime_key_receipt = self.key_service.runtime_key_receipt
            return staged

        def build(
            staged: tuple[AgentApiKey, str] | None,
        ) -> AddedRuntimeKeySnapshot | None:
            if staged is None:
                return None
            row, full_key = staged
            self.db.refresh(row)
            return AddedRuntimeKeySnapshot(
                id=int(row.id),
                label=cast("str | None", row.label),
                key_prefix=str(row.key_prefix),
                full_key=full_key,
                created_at=normalize_datetime_from_db(cast(datetime, row.created_at)),
            )

        return self.key_service.complete_runtime_key_delivery(
            stage=stage, build_response=build
        )

    def _validate_models(
        self, models: dict[str, Any] | None, *, user_id: int
    ) -> dict[str, Any] | None:
        if models is None:
            return None

        from .model_service import _is_model_visible_to_user

        normalized: dict[str, Any] = {}
        for slot, model_id in models.items():
            if slot not in self.MODEL_SLOTS:
                raise InvalidAgentModelConfigError(slot)
            if model_id is None:
                normalized[slot] = None
                continue
            if isinstance(model_id, bool) or not isinstance(model_id, int):
                raise InvalidAgentModelConfigError(slot)
            exists = (
                self.db.query(DBModel.id)
                .filter(DBModel.id == model_id, DBModel.is_active.is_(True))
                .first()
            )
            if exists is None or not _is_model_visible_to_user(
                self.db, model_id, user_id
            ):
                raise InvalidAgentModelConfigError(slot)
            normalized[slot] = model_id
        return normalized


# The text fields an update may change that are length limited, with their
# limits, in the order they are checked.
_UPDATE_TEXT_LIMITS = (("description", V1_AGENT_DESCRIPTION_MAX_CHARS),)

_MAX_MODEL_PK = 2**31 - 1


def _mark_new_entries(
    stored_list: list[str], requested: list[str]
) -> Iterator[tuple[int, str, bool]]:
    """Yield ``(index, entry, is_new)`` for each entry of *requested*, in order.

    An entry is new when *requested* holds it, up to and including this
    position, more often than *stored_list* holds it (counted per exact
    string), so copying a stored entry does not make the copy stored.
    """
    remaining = Counter(stored_list)
    for index, item in enumerate(requested):
        if remaining[item] > 0:
            remaining[item] -= 1
            yield index, item, False
        else:
            yield index, item, True


def _check_list_count(
    field: str, limit: int, requested: list[str], stored_list: list[str]
) -> None:
    """Refuse *requested* with :class:`AgentListLimitError` (``count``) when it
    has more than *limit* entries and more entries than *stored_list*."""
    if len(requested) > max(limit, len(stored_list)):
        raise AgentListLimitError(field, limit, "count")


def _check_suggested_prompts(stored: Any, requested: list[str]) -> None:
    """Refuse a ``suggested_prompts`` list that adds an unusable entry or grows
    past the limit.

    The stored value is read as ``GET /v1/agents/{agent_id}`` reads it
    (``ensure_list(stored) or []``): a stored list of one entry that holds a
    whole list as text counts as that list's entries, a stored string counts
    as the list it parses to or as one entry, an entry that is not a string
    counts as its string form, and any other value that is not a list counts
    as empty. So a list sent back as GET returned it adds no entry.

    An entry is new when the request holds it more often than that list does
    (counted per exact string), so copying a stored entry that is not allowed
    does not get it past the check. A new entry is refused when it is empty or
    only whitespace, or longer than the limit as sent. Stored entries are kept
    as they are.
    """
    # Read as GET /v1/agents/{agent_id} reads it, so a list sent back as GET
    # returned it adds no entry.
    stored_list = ensure_list(stored) or []
    for _, item, is_new in _mark_new_entries(stored_list, requested):
        if is_new and (
            not item.strip() or len(item) > V1_AGENT_SUGGESTED_PROMPT_MAX_CHARS
        ):
            raise AgentListLimitError(
                "suggested_prompts", V1_AGENT_SUGGESTED_PROMPT_MAX_CHARS, "item_length"
            )
    _check_list_count(
        "suggested_prompts",
        V1_AGENT_SUGGESTED_PROMPTS_MAX_ITEMS,
        requested,
        stored_list,
    )


def _resolve_allowed_domains(stored: Any, requested: list[str]) -> list[str]:
    """Return the ``allowed_domains`` list to store, or refuse the request.

    The stored value is read as ``GET /v1/agents/{agent_id}`` reads it
    (``ensure_list(stored) or []``), so a list sent back as GET returned it
    adds no entry.

    An entry is new when the request holds it more often than that list does
    (counted per exact string), so copying a stored entry that is not allowed
    does not get it past the check. A new entry must be accepted by
    :func:`parse_widget_allowed_domain` with the limit
    ``V1_AGENT_ALLOWED_DOMAIN_MAX_CHARS``, else
    :class:`InvalidWidgetDomainError` names its index; it is stored in the
    form that function returns. Stored entries are kept as they are. The list
    is then refused with :class:`AgentListLimitError` when it has more than
    ``V1_AGENT_ALLOWED_DOMAINS_MAX_ITEMS`` entries and more than the stored
    list.
    """
    stored_list = ensure_list(stored) or []
    resolved: list[str] = []
    for index, item, is_new in _mark_new_entries(stored_list, requested):
        if not is_new:
            resolved.append(item)
            continue
        entry = parse_widget_allowed_domain(
            item, max_chars=V1_AGENT_ALLOWED_DOMAIN_MAX_CHARS
        )
        if entry is None:
            raise InvalidWidgetDomainError(index)
        resolved.append(entry)
    _check_list_count(
        "allowed_domains", V1_AGENT_ALLOWED_DOMAINS_MAX_ITEMS, requested, stored_list
    )
    return resolved


def unresolved_models(db: Session, agent: Agent, user_id: int) -> tuple[str, ...]:
    """Slots of *agent* whose model *user_id* cannot be confirmed to resolve.

    A slot holding null, ``""``, integer 0 or ``false`` is unset
    (:func:`model_slot_is_unset`): slot resolution returns nothing for it
    without a query, so it is not listed.
    A slot holding a canonical integer id (an ``int``, not a ``bool``, from 1
    to 2**31 - 1) is listed unless the id is one of the models *user_id* can
    put in a slot. Any other stored value is listed: how slot resolution
    treats it depends on the database dialect and driver, so it is always
    reported as needing a rewrite with an integer id. Keys other than the four
    slots are ignored, and a stored value that is not a dict lists nothing.
    """
    from .model_service import slot_assignable_models

    stored = agent.models
    if not isinstance(stored, dict):
        return ()

    def is_canonical(value: Any) -> bool:
        return type(value) is int and 1 <= value <= _MAX_MODEL_PK

    set_slots = {
        slot: stored[slot]
        for slot in AGENT_MODEL_KEYS
        if slot in stored and not model_slot_is_unset(stored[slot])
    }
    ids = sorted({value for value in set_slots.values() if is_canonical(value)})
    assignable = (
        {model.id for model in slot_assignable_models(db, user_id, among_ids=ids)}
        if ids
        else set()
    )
    return tuple(
        slot
        for slot, value in set_slots.items()
        if not is_canonical(value) or value not in assignable
    )


def _agent_summary_snapshot(payload: dict[str, Any]) -> AgentSummarySnapshot:
    return AgentSummarySnapshot(
        id=int(payload["id"]),
        name=str(payload["name"]),
        description=cast("str | None", payload.get("description")),
        logo_url=cast("str | None", payload.get("logo_url")),
        status=str(payload["status"]),
        created_at=str(payload["created_at"]),
        updated_at=str(payload["updated_at"]),
        widget_enabled=bool(payload["widget_enabled"]),
        allowed_domains=tuple(payload.get("allowed_domains") or ()),
        share_enabled=bool(payload["share_enabled"]),
        share_updated_at=cast("str | None", payload.get("share_updated_at")),
    )


def _agent_response_snapshot(payload: dict[str, Any]) -> AgentResponseSnapshot:
    raw_models = payload.get("models")
    frozen_models = (
        tuple(
            (str(slot), cast("int | None", model_id))
            for slot, model_id in raw_models.items()
        )
        if isinstance(raw_models, dict)
        else None
    )
    return AgentResponseSnapshot(
        id=int(payload["id"]),
        user_id=int(payload["user_id"]),
        team_id=(
            int(payload["team_id"]) if payload.get("team_id") is not None else None
        ),
        name=str(payload["name"]),
        description=cast("str | None", payload.get("description")),
        instructions=cast("str | None", payload.get("instructions")),
        execution_mode=str(payload["execution_mode"]),
        models=frozen_models,
        knowledge_bases=tuple(payload.get("knowledge_bases") or ()),
        skills=tuple(payload.get("skills") or ()),
        tool_categories=tuple(payload.get("tool_categories") or ()),
        suggested_prompts=tuple(payload.get("suggested_prompts") or ()),
        prompt_context_fields=tuple(payload.get("prompt_context_fields") or ()),
        logo_url=cast("str | None", payload.get("logo_url")),
        status=str(payload["status"]),
        visibility=str(payload["visibility"]),
        published_at=cast("str | None", payload.get("published_at")),
        created_at=str(payload["created_at"]),
        updated_at=str(payload["updated_at"]),
        widget_enabled=bool(payload["widget_enabled"]),
        allowed_domains=tuple(payload.get("allowed_domains") or ()),
        share_enabled=bool(payload["share_enabled"]),
        share_updated_at=cast("str | None", payload.get("share_updated_at")),
        template_id=cast("str | None", payload.get("template_id")),
        tool_choice=cast("str | None", payload.get("tool_choice")),
        reasoning_effort=cast("str | None", payload.get("reasoning_effort")),
        current_version_no=int(payload["current_version_no"]),
    )


def _agent_detail_snapshot(
    db: Session, store: AgentStore, agent: Agent, user_id: int
) -> AgentDetailSnapshot:
    """The detached full configuration of ``agent`` as ``user_id`` sees it."""
    return AgentDetailSnapshot(
        agent=_agent_response_snapshot(store.agent_to_response_dict(agent)),
        unresolved_models=unresolved_models(db, agent, user_id),
    )


def _runtime_key_snapshot(
    response: APIKeyGenerateResponse | None,
) -> RuntimeKeySnapshot | None:
    if response is None:
        return None
    return RuntimeKeySnapshot(
        full_key=response.full_key,
        key_prefix=response.key_prefix,
        created_at=response.created_at,
    )


def _is_runtime_key_prefix_collision(error: BaseException) -> bool:
    """Recognize the authoritative key-prefix unique constraint failure."""

    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current).lower()
        if "key_prefix" in message and (
            "agent_api_keys" in message or "unique" in message or "duplicate" in message
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def is_agent_name_unique_violation(error: BaseException) -> bool:
    """Recognize the authoritative (user_id, name) unique index failure.

    Postgres includes the index name (``uq_agents_user_id_name_active``) in
    its error message; sqlite instead names the columns
    (``agents.user_id, agents.name``). Matching either keeps this from
    misclassifying an unrelated IntegrityError (e.g. a ``widget_key``
    collision or a foreign-key violation) as a duplicate-name conflict.
    """

    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current).lower()
        if AGENT_NAME_UNIQUE_INDEX.lower() in message:
            return True
        if (
            "agents.user_id" in message
            and "agents.name" in message
            and ("unique" in message or "duplicate" in message)
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def is_agent_template_quick_access_unique_violation(error: BaseException) -> bool:
    """Recognize the authoritative (user_id, template_id) quick-access
    unique index failure - the counterpart to is_agent_name_unique_violation
    above, for AGENT_TEMPLATE_QUICK_ACCESS_UNIQUE_INDEX. Fires when a
    concurrent request wins the resolve flow's create race even when the two
    inserts picked different (disambiguated) names, so
    is_agent_name_unique_violation alone would miss it (PR review findings
    B1/B2).
    """

    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current).lower()
        if AGENT_TEMPLATE_QUICK_ACCESS_UNIQUE_INDEX.lower() in message:
            return True
        if (
            "agents.user_id" in message
            and "agents.template_id" in message
            and ("unique" in message or "duplicate" in message)
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


async def _validate_agent_knowledge_bases(
    *,
    knowledge_bases: tuple[str, ...],
    tool_categories: tuple[str, ...],
    user_id: int,
    is_admin: bool,
) -> None:
    """Validate detached KB inputs without retaining a SQLAlchemy Session."""

    if not knowledge_bases:
        return
    if KNOWLEDGE_TOOL_CATEGORY not in tool_categories:
        raise InvalidKnowledgeBaseError(_KNOWLEDGE_TOOL_NOT_ENABLED)
    missing = await find_missing_knowledge_bases(
        list(knowledge_bases),
        user_id=user_id,
        is_admin=is_admin,
    )
    if missing:
        raise InvalidKnowledgeBaseError(_knowledge_bases_not_visible(missing))


class KnowledgeToolNotEnabledError(InvalidKnowledgeBaseError):
    """Knowledge bases are selected without the knowledge tool category."""


class KnowledgeBasesNotVisibleError(InvalidKnowledgeBaseError):
    """Selected knowledge bases are missing or not visible to the user."""

    def __init__(self, missing: list[str]) -> None:
        self.missing = missing
        super().__init__(_knowledge_bases_not_visible(missing))


def require_knowledge_tool(
    knowledge_bases: list[str], tool_categories: list[str]
) -> None:
    """Refuse knowledge bases selected without the knowledge tool category.

    The check the web save and rollback run on the agent's resulting
    selection; raises :class:`KnowledgeToolNotEnabledError`, whose message is
    the web save's ``detail``.
    """
    if knowledge_bases and KNOWLEDGE_TOOL_CATEGORY not in tool_categories:
        raise KnowledgeToolNotEnabledError(
            f"{_KNOWLEDGE_TOOL_NOT_ENABLED} Please enable the Knowledge tools "
            "before saving."
        )


async def require_visible_knowledge_bases(
    knowledge_bases: list[str], *, user_id: int, is_admin: bool
) -> None:
    """Refuse knowledge bases the user cannot see.

    The check the web save and rollback run, as the acting user; raises
    :class:`KnowledgeBasesNotVisibleError`. A failure to list the visible
    knowledge bases propagates.
    """
    missing = await find_missing_knowledge_bases(
        knowledge_bases,
        user_id=user_id,
        is_admin=is_admin,
    )
    if missing:
        raise KnowledgeBasesNotVisibleError(list(missing))


def _model_snapshots(
    db: Session, user_id: int, models: list[DBModel]
) -> tuple[UsableModelSnapshot, ...]:
    """Public fields of *models*, with whether *user_id* owns each."""
    from ..models.user import UserModel
    from .llm_utils import PLATFORM_MODEL_MANAGER

    owned: set[int] = set()
    if models:
        owned = {
            int(pk)
            for (pk,) in db.query(UserModel.model_id).filter(
                UserModel.user_id == user_id,
                UserModel.is_owner.is_(True),
                UserModel.model_id.in_([model.id for model in models]),
            )
        }
    return tuple(
        UsableModelSnapshot(
            id=int(model.id),
            model_id=str(model.model_id),
            model_name=str(model.model_name),
            model_provider=str(model.model_provider),
            category=str(model.category),
            abilities=_ability_names(model.abilities),
            is_platform=bool(model.managed_by == PLATFORM_MODEL_MANAGER),
            owned_by_you=int(model.id) in owned,
        )
        for model in models
    )


def _llm_settings_conflict_error(exc: AgentLLMSettingsConflictError) -> Exception:
    """The ``/v1`` error for a reasoning effort and tool choice that conflict."""
    # Imported here: the error module sits in the API layer, which imports
    # this service.
    from ..api.v1.errors import V1ApiError, V1ErrorCode

    return V1ApiError(V1ErrorCode.AGENT_LLM_SETTINGS_CONFLICT, 422, str(exc))


def _same_stored(field: str, agent: Agent, value: Any) -> bool:
    """Whether ``update_agent_fields`` would leave ``field`` as stored, for
    the fields this endpoint accepts.

    Versioned fields are compared with :func:`same_value` (canonical form, as
    JSON), so for example ``instructions`` that differ only in leading or
    trailing whitespace count as the stored value; other fields as they are.
    """
    stored = getattr(agent, field)
    if field in VERSIONED_FIELDS:
        return same_value(field, value, stored)
    return bool(stored == value)


def _changed_slots(
    base: dict[str, Any], requested: dict[str, int | None]
) -> dict[str, int | None]:
    """The requested slots whose stored value differs, in slot order.

    A requested id equals the stored value only when the stored value is an
    ``int`` itself: ``bool`` is a subclass of ``int``, and a stored ``True``,
    ``1.0`` or ``"1"`` must be rewritten with the integer. Clearing a slot is a
    no-op when it is absent or null.
    """
    changed: dict[str, int | None] = {}
    for slot in AGENT_MODEL_KEYS:
        if slot not in requested:
            continue
        new, old = requested[slot], base.get(slot)
        same = old is None if new is None else (type(old) is int and old == new)
        if not same:
            changed[slot] = new
    return changed


def _owner_assignable_ids(
    db: Session, holder_id: int, owner_id: int, holder_ok: set[int]
) -> set[int]:
    """The ids in *holder_ok*, the holder's slot models, the owner can use too."""
    from .model_service import slot_assignable_models

    if owner_id == holder_id:
        return holder_ok
    return {
        int(m.id)
        for m in slot_assignable_models(db, owner_id, among_ids=sorted(holder_ok))
    }


def _check_slot_models(
    db: Session, holder_id: int, owner_id: int, changed: dict[str, int | None]
) -> None:
    """Refuse the change unless every new model can be put in its slot.

    A model must be usable by the holder, then be of a kind slots accept, then
    be usable by the agent's owner. The holder is checked first so that a model
    the holder cannot see never reveals its category. Raises
    :class:`ModelSlotsUnusableError` naming every refused slot.
    """
    from .model_service import slot_assignable_models, usable_models

    ids = sorted({pk for pk in changed.values() if pk is not None})
    if not ids:
        return
    usable = {m.id for m in usable_models(db, holder_id, among_ids=ids)}
    holder_ok = {
        int(m.id) for m in slot_assignable_models(db, holder_id, among_ids=ids)
    }
    owner_ok = _owner_assignable_ids(db, holder_id, owner_id, holder_ok)
    rejections: list[dict[str, Any]] = []
    for slot, pk in changed.items():
        if pk is None:
            continue
        rejection: dict[str, Any] = {"slot": slot, "id": pk}
        if pk not in usable:
            rejection["reason"] = "unavailable"
        elif pk not in holder_ok:
            rejection["reason"] = "not_llm"
        elif pk not in owner_ok:
            rejection["reason"] = "owner_cannot_use"
            rejection["owner_user_id"] = owner_id
        else:
            continue
        rejections.append(rejection)
    if rejections:
        raise ModelSlotsUnusableError(rejections)


class AgentManagementRuntime:
    """Async owner for V1 agent management.

    The runtime itself owns no Session. Async template and knowledge-base
    materialization operate on detached values, while every synchronous SQL
    transaction runs in a worker that creates and closes its own Session.
    """

    def __init__(self, template_manager: TemplateManager | None = None) -> None:
        self.template_manager = template_manager

    async def list_agents(
        self,
        *,
        user_id: int,
    ) -> tuple[AgentSummarySnapshot, ...]:
        return await run_db_io_cancellation_safe(
            lambda: self._list_agents_sync(user_id=user_id)
        )

    @staticmethod
    def _list_agents_sync(*, user_id: int) -> tuple[AgentSummarySnapshot, ...]:
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            payloads = AgentManagementService(db).list_agents_for_user(user_id)
            return tuple(_agent_summary_snapshot(payload) for payload in payloads)

    async def get_agent_detail(
        self,
        *,
        user_id: int,
        agent_id: int,
    ) -> AgentDetailSnapshot | None:
        """The full configuration of an agent the user can see, else ``None``.

        Always read from the database, never from the agent cache, so a write
        is visible to the next read. ``unresolved_models`` is computed for
        ``user_id``. A database failure propagates; it is never reported as
        an empty or fully resolved configuration.
        """
        return await run_db_io_cancellation_safe(
            lambda: self._get_agent_detail_sync(user_id=user_id, agent_id=agent_id)
        )

    @staticmethod
    def _get_agent_detail_sync(
        *, user_id: int, agent_id: int
    ) -> AgentDetailSnapshot | None:
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            team_scope = get_agent_team_scope(db, user_id)
            store = AgentStore(db)
            agent = store.get_owned_agent(user_id, agent_id, team_scope)
            if agent is None:
                return None
            return AgentDetailSnapshot(
                agent=_agent_response_snapshot(store.agent_to_response_dict(agent)),
                unresolved_models=unresolved_models(db, agent, user_id),
            )

    async def update_agent(
        self,
        *,
        user_id: int,
        key_prefix: str,
        agent_id: int,
        changes: dict[str, Any],
    ) -> AgentDetailSnapshot | None:
        """Change the name, description, instructions, execution mode, model
        slots, suggested prompts, prompt context fields, tool choice,
        reasoning effort, widget switch, allowed domains or visibility of an
        agent.

        Raises :class:`AgentTextTooLongError`, :class:`AgentListLimitError`,
        :class:`InvalidWidgetDomainError`, :class:`DuplicateAgentNameError`,
        :class:`VisibilityNotApplicableError`, :class:`ModelSlotsUnusableError`
        or :class:`AgentChangeForbiddenError` when a change is refused;
        :meth:`_update_agent_sync` has the contract.
        """
        return await run_db_io_cancellation_safe(
            lambda: self._update_agent_sync(
                user_id=user_id,
                key_prefix=key_prefix,
                agent_id=agent_id,
                changes=changes,
            )
        )

    @staticmethod
    def _update_agent_sync(
        *,
        user_id: int,
        key_prefix: str,
        agent_id: int,
        changes: dict[str, Any],
    ) -> AgentDetailSnapshot | None:
        """Decide and write in one locked transaction, log, then read again.

        ``changes`` maps each field the request sent to its new value. An
        empty ``changes`` has nothing to decide: it takes no lock and returns
        what :meth:`_get_agent_detail_sync` returns, as ``GET`` does.

        Otherwise the decisions are made under a lock held until the
        transaction ends: the row lock on the agent, and on SQLite, which
        ignores that lock, the database's write lock, taken before the first
        read. When another writer holds the SQLite write lock past the busy
        timeout, this fails before reading anything and nothing is written.
        ``None`` is returned when the user cannot see the agent under the
        lock. Only a field whose value differs from the stored one is written,
        compared as ``update_agent_fields`` compares it (:func:`_same_stored`),
        and nothing is written, cleared from the cache or logged when none
        does.

        ``suggested_prompts`` and ``prompt_context_fields`` are replaced as a
        whole. A ``suggested_prompts`` that differs from the stored list is
        checked after the text lengths and before the name
        (:func:`_check_suggested_prompts`): only entries new to the list are
        checked, and a refusal raises :class:`AgentListLimitError` with
        nothing written.

        A ``tool_choice`` or ``reasoning_effort`` that, with the stored value
        of the other, would be a pair that cannot run
        (``check_agent_llm_combination``) is refused under the lock with a
        422 ``V1ApiError`` (``agent_llm_settings_conflict``), nothing written
        and no unknown-outcome line logged.

        ``widget_enabled`` and ``allowed_domains`` are not versioned. When
        ``widget_enabled`` is sent as true and the agent has no embed key, a
        new ``widget_key`` is written with it, whatever the stored switch is,
        as the web app does. An ``allowed_domains`` list that differs from the
        stored one is checked after ``suggested_prompts`` and before the name
        (:func:`_resolve_allowed_domains`): only entries new to the list are
        checked, they are stored normalized, and a refusal raises
        :class:`InvalidWidgetDomainError` or :class:`AgentListLimitError` with
        nothing written. A list equal to the stored one once resolved is not
        written.

        ``visibility`` is not versioned. A ``visibility`` that differs from the
        stored one on a personal agent raises
        :class:`VisibilityNotApplicableError` after the name check and before
        the model check, with nothing written. On a team agent the team admin
        rule is applied by ``update_agent_fields`` when it writes: the
        ``PermissionError`` it raises is turned into
        :class:`AgentChangeForbiddenError`, nothing was written, and it is not
        logged as an unknown outcome. A written change records one
        ``visibility`` operation.

        ``changes["models"]`` maps only the slots the request named to a model
        id or ``None``. Those that differ from the stored slots
        (:func:`_changed_slots`) are merged into a new dict. Each slot changed
        to a model id is checked under the lock, after the length and name
        checks (:func:`_check_slot_models`); a refused slot raises
        :class:`ModelSlotsUnusableError` and nothing is written. If every such
        slot is unset both as stored and as requested
        (:func:`model_slot_is_unset`), nothing is merged.

        The commit releases the lock, so after a write the agent is read again
        with the visibility rule and team scope of the first read, and the
        response, ``unresolved_models`` included, comes from that read alone.
        ``None`` is returned when that read finds nothing, although the change
        is stored.

        A cancelled request does not stop this worker, so both log lines are
        written here, not after the awaiting caller resumes. The lines carry
        field names only, never a value.

        Except for the ``PermissionError`` of a visibility change described
        above, an exception from the write may have come before or after the
        commit, which cannot be told apart here, so it is logged as an unknown
        outcome and re-raised. An exception from the read after the write comes
        after the change was stored and logged at INFO, and is re-raised
        without a line of its own. Retrying the same request is safe: a change
        that was stored shows no difference and writes nothing.
        """
        if not changes:
            return AgentManagementRuntime._get_agent_detail_sync(
                user_id=user_id, agent_id=agent_id
            )
        # "default" is stored as NULL; it is spelled that way before the
        # stored-value comparison below so it counts as a change exactly
        # when the stored value is not already NULL. A value that is
        # neither raises before anything is read or locked.
        changes = {
            **changes,
            **{
                name: normalize_agent_llm_field(name, changes[name])
                for name in ("tool_choice", "reasoning_effort")
                if name in changes
            },
        }
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            # First, before any read: SQLite ignores the row lock below.
            begin_sqlite_write_transaction(db)
            team_scope = get_agent_team_scope(db, user_id)
            store = AgentStore(db)
            agent = store.get_owned_agent(
                user_id, agent_id, team_scope, for_update=True
            )
            if agent is None:
                return None
            # Decided as ``update_agent_fields`` decides it, so a value is
            # logged as changed only when it is written.
            updates: dict[str, Any] = {
                field: value
                for field, value in changes.items()
                if field != "models" and not _same_stored(field, agent, value)
            }
            # A new dict; a stored value that is not a dict counts as empty.
            base: dict[str, Any] = (
                dict(agent.models) if isinstance(agent.models, dict) else {}
            )
            changed_slots = _changed_slots(base, changes.get("models") or {})
            if changed_slots and _same_stored(
                "models", agent, {**base, **changed_slots}
            ):
                # Only slots that are unset either way (model_slot_is_unset),
                # e.g. a stored ``0`` cleared to ``None``. A stored ``0.0``,
                # ``[]`` or ``{}`` is not unset, so clearing it is written.
                changed_slots = {}
            if changed_slots:
                updates["models"] = {**base, **changed_slots}
            if changes.get("widget_enabled") is True and not agent.widget_key:
                # Widget-enabled agents always carry an embed credential; heal
                # rows that predate the widget_key column, as the web app does.
                updates["widget_key"] = new_widget_key()
            if updates:
                for field, limit in _UPDATE_TEXT_LIMITS:
                    if field not in updates:
                        continue
                    stored_length = len(getattr(agent, field) or "")
                    if len(updates[field]) > max(limit, stored_length):
                        raise AgentTextTooLongError(field, limit)
                if "suggested_prompts" in updates:
                    _check_suggested_prompts(
                        agent.suggested_prompts, updates["suggested_prompts"]
                    )
                if "allowed_domains" in updates:
                    updates["allowed_domains"] = _resolve_allowed_domains(
                        agent.allowed_domains, updates["allowed_domains"]
                    )
                    if _same_stored(
                        "allowed_domains", agent, updates["allowed_domains"]
                    ):
                        # Equal once normalized: nothing to write.
                        del updates["allowed_domains"]
            if updates:
                if "name" in updates and store.agent_name_exists(
                    user_id,
                    updates["name"],
                    exclude_agent_id=agent_id,
                    team_scope=team_scope,
                ):
                    raise DuplicateAgentNameError()
                if "visibility" in updates and agent.team_id is None:
                    raise VisibilityNotApplicableError()
                if changed_slots:
                    _check_slot_models(db, user_id, int(agent.user_id), changed_slots)
                fields = ",".join(
                    f"models[{','.join(changed_slots)}]" if name == "models" else name
                    for name in sorted(updates)
                )
                try:
                    # update_agent_fields compares versioned values as JSON,
                    # so replacing a stored {"general": true} with
                    # {"general": 1} is written.
                    store.update_agent_fields(
                        user_id,
                        agent_id,
                        updates,
                        team_scope=team_scope,
                        agent=agent,
                        actor=ConfigActor.api_key(user_id, key_prefix),
                    )
                except BaseException as exc:
                    if isinstance(exc, IntegrityError) and (
                        is_agent_name_unique_violation(exc)
                    ):
                        db.rollback()
                        raise DuplicateAgentNameError() from exc
                    if isinstance(exc, PermissionError) and "visibility" in updates:
                        # update_agent_fields refused the visibility change in
                        # its validate step, before writing, and rolled the
                        # session back.
                        raise AgentChangeForbiddenError("team_admin_required") from exc
                    if isinstance(exc, AgentLLMSettingsConflictError):
                        # Refused in its validate step, before writing, with
                        # the session rolled back: a known outcome.
                        raise _llm_settings_conflict_error(exc) from exc
                    logger.error(
                        "personal key agent update outcome unknown: "
                        "key_prefix=%s user_id=%d agent_id=%d fields=%s",
                        key_prefix,
                        user_id,
                        agent_id,
                        fields,
                    )
                    raise
                logger.info(
                    "personal key agent update: key_prefix=%s user_id=%d "
                    "agent_id=%d fields=%s",
                    key_prefix,
                    user_id,
                    agent_id,
                    fields,
                )
                # The commit released the lock, so another writer may have
                # changed the row since, its visibility included. A query does
                # not overwrite the attributes of an object the session holds,
                # so the session's copy is expired before the agent is read
                # again.
                db.expire(agent)
                agent = store.get_owned_agent(user_id, agent_id, team_scope)
                if agent is None:
                    return None
            return AgentDetailSnapshot(
                agent=_agent_response_snapshot(store.agent_to_response_dict(agent)),
                unresolved_models=unresolved_models(db, agent, user_id),
            )

    async def set_agent_published(
        self,
        *,
        user_id: int,
        key_prefix: str,
        agent_id: int,
        published: bool,
    ) -> AgentDetailSnapshot | None:
        """Publish or unpublish an agent the user can manage.

        :meth:`_set_agent_published_sync` has the contract.
        """
        return await run_db_io_cancellation_safe(
            lambda: self._set_agent_published_sync(
                user_id=user_id,
                key_prefix=key_prefix,
                agent_id=agent_id,
                published=published,
            )
        )

    @staticmethod
    def _set_agent_published_sync(
        *,
        user_id: int,
        key_prefix: str,
        agent_id: int,
        published: bool,
    ) -> AgentDetailSnapshot | None:
        """Publish or unpublish through the write the web app uses, then read
        the agent again.

        ``None`` is returned when the user cannot manage the agent, and when
        the read after the write finds nothing although the change is stored.

        An agent already in the requested state is neither written nor logged;
        the response is built from its row. Only ``published`` status counts
        as published, so an ``archived`` agent is published by a publish
        request and is left as it is by an unpublish request, which is what
        :meth:`AgentStore.publish_agent` and :meth:`AgentStore.unpublish_agent`
        do to it.

        The write functions lock the agent row and read it again before
        deciding, so an agent that another request moved to the requested
        state after the read above is not written again and records no second
        operation; this request is still logged. They set only ``status`` and
        ``published_at``, so they do not overwrite another column a
        concurrent update writes. Two concurrent opposite requests end with
        whichever commits last. On SQLite the lock is the database write
        lock, so a busy database can fail the request.

        A cancelled request does not stop this worker, so the log line is
        written here. An exception from the write function may have come
        before or after the commit, which cannot be told apart here, so it is
        logged as an unknown outcome and re-raised. Retrying the same request
        is safe: a change that was stored is already the requested state.
        """
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            team_scope = get_agent_team_scope(db, user_id)
            store = AgentStore(db)
            agent = store.get_owned_agent(user_id, agent_id, team_scope)
            if agent is None:
                return None
            already = (agent.status == AgentStatus.PUBLISHED) == published
            if not already:
                actor = ConfigActor.api_key(user_id, key_prefix)
                try:
                    written = (
                        store.publish_agent(user_id, agent_id, actor=actor)
                        if published
                        else store.unpublish_agent(user_id, agent_id, actor=actor)
                    )
                except BaseException:
                    logger.error(
                        "personal key agent publish outcome unknown: "
                        "key_prefix=%s user_id=%d agent_id=%d published=%s",
                        key_prefix,
                        user_id,
                        agent_id,
                        published,
                    )
                    raise
                if written is None:
                    return None
                logger.info(
                    "personal key agent publish: key_prefix=%s user_id=%d "
                    "agent_id=%d published=%s",
                    key_prefix,
                    user_id,
                    agent_id,
                    published,
                )
            # A query does not overwrite the attributes of an object the
            # session holds, so the session's copy is expired before the
            # agent is read again with the same team scope.
            db.expire(agent)
            agent = store.get_owned_agent(user_id, agent_id, team_scope)
            if agent is None:
                return None
            return _agent_detail_snapshot(db, store, agent, user_id)

    async def list_usable_models(
        self, *, user_id: int
    ) -> tuple[UsableModelSnapshot, ...]:
        """Every model ``user_id`` may use, of any category.

        This is ``usable_models`` for the user, in its order, read from the
        database and never from the model cache. Only the public fields are
        carried. A database failure propagates; it is never reported as an
        empty list.
        """
        return await run_db_io_cancellation_safe(
            lambda: self._list_usable_models_sync(user_id=user_id)
        )

    @staticmethod
    def _list_usable_models_sync(*, user_id: int) -> tuple[UsableModelSnapshot, ...]:
        from .model_service import usable_models

        SessionLocal = get_session_local()
        with SessionLocal() as db:
            return _model_snapshots(db, user_id, usable_models(db, user_id))

    async def list_models_for_agent(
        self, *, user_id: int, agent_id: int
    ) -> tuple[UsableModelForAgentSnapshot, ...] | None:
        """The slot models ``user_id`` can use, marked for one agent's owner.

        Returns ``None`` when the user cannot manage the agent. Otherwise
        every model the user can put in a slot is listed, each with whether
        the agent's owner can use it too; a model the owner cannot use is
        marked, not left out, so an empty list always means the user has no
        slot model. Both sides come from ``slot_assignable_models``, the
        definition the update check uses. Read from the database; a database
        failure propagates.
        """
        return await run_db_io_cancellation_safe(
            lambda: self._list_models_for_agent_sync(user_id=user_id, agent_id=agent_id)
        )

    @staticmethod
    def _list_models_for_agent_sync(
        *, user_id: int, agent_id: int
    ) -> tuple[UsableModelForAgentSnapshot, ...] | None:
        from .model_service import slot_assignable_models

        SessionLocal = get_session_local()
        with SessionLocal() as db:
            team_scope = get_agent_team_scope(db, user_id)
            agent = AgentStore(db).get_owned_agent(user_id, agent_id, team_scope)
            if agent is None:
                return None
            holder = slot_assignable_models(db, user_id)
            owner_ok = _owner_assignable_ids(
                db, user_id, int(agent.user_id), {int(m.id) for m in holder}
            )
            return tuple(
                UsableModelForAgentSnapshot(
                    **asdict(snapshot),
                    owner_can_use=snapshot.id in owner_ok,
                )
                for snapshot in _model_snapshots(db, user_id, holder)
            )

    async def get_agent_skills(
        self,
        *,
        user_id: int,
        agent_id: int,
    ) -> tuple[str, ...] | None:
        """The skill names of an agent the user can see, else ``None``."""
        return await run_db_io_cancellation_safe(
            lambda: self._get_agent_skills_sync(user_id=user_id, agent_id=agent_id)
        )

    @staticmethod
    def _get_agent_skills_sync(
        *, user_id: int, agent_id: int
    ) -> tuple[str, ...] | None:
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            team_scope = get_agent_team_scope(db, user_id)
            agent = AgentStore(db).get_owned_agent(user_id, agent_id, team_scope)
            return None if agent is None else tuple(agent.skills or [])

    async def set_agent_skills(
        self,
        *,
        user_id: int,
        key_prefix: str,
        agent_id: int,
        skills: list[str],
    ) -> AgentSkillsUpdateSnapshot | None:
        """Replace the skill names of an agent the user can see.

        Returns ``None`` when the user cannot see the agent. That is checked
        before any skill is read, and again under the row lock the write
        takes, which is the check that decides. Only a name the request adds
        is checked: it has to be one of the user's visible skills or a valid
        personal skill name, else :class:`InvalidAgentSkillNamesError`. Names
        already on the agent are kept as they are. A failure to read the
        visible skills propagates and nothing is written.
        """
        if await self.get_agent_skills(user_id=user_id, agent_id=agent_id) is None:
            return None
        visible = await SkillManagementRuntime().visible_names(user_id=user_id)
        written = await run_db_io_cancellation_safe(
            lambda: self._set_agent_skills_sync(
                user_id=user_id,
                key_prefix=key_prefix,
                agent_id=agent_id,
                skills=skills,
                visible=visible,
            )
        )
        if written is None:
            return None
        requested, added = written
        return AgentSkillsUpdateSnapshot(
            skills=requested,
            unresolved_for_caller=tuple(name for name in added if name not in visible),
        )

    @staticmethod
    def _set_agent_skills_sync(
        *,
        user_id: int,
        key_prefix: str,
        agent_id: int,
        skills: list[str],
        visible: frozenset[str],
    ) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
        """Write the deduplicated list in one locked transaction.

        Returns the stored list and the names it added, or ``None`` when the
        user cannot see the agent.
        """
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            team_scope = get_agent_team_scope(db, user_id)
            store = AgentStore(db)
            agent = store.get_owned_agent(
                user_id, agent_id, team_scope, for_update=True
            )
            if agent is None:
                return None
            current = list(agent.skills or [])
            requested = list(dict.fromkeys(skills))
            added = [name for name in requested if name not in current]
            invalid = [
                name
                for name in added
                if name not in visible and not is_valid_personal_skill_name(name)
            ]
            if invalid:
                raise InvalidAgentSkillNamesError(invalid)
            updated = store.update_agent_fields(
                user_id,
                agent_id,
                {"skills": requested},
                team_scope=team_scope,
                agent=agent,
                actor=ConfigActor.api_key(user_id, key_prefix),
            )
            if updated is None:
                # The write's locked ownership check decides.
                return None
            # A reordered list is not a change and is not written; answer
            # with what is stored.
            stored = list(updated.skills or [])
        logger.info(
            "personal key agent skills write: key_prefix=%s user_id=%d "
            "agent_id=%d added=%d",
            key_prefix,
            user_id,
            agent_id,
            len(added),
        )
        return tuple(stored), tuple(added)

    async def get_agent_connectors(
        self,
        *,
        user_id: int,
        agent_id: int,
    ) -> AgentConnectorsSnapshot | None:
        """The connectors an agent the user can see selects, else ``None``.

        An agent on the default tool set selects every connector. Access is
        decided before any connector is read. A failure to read the visible
        connectors propagates.
        """
        return await run_db_io_cancellation_safe(
            lambda: self._get_agent_connectors_sync(user_id=user_id, agent_id=agent_id)
        )

    @staticmethod
    def _get_agent_connectors_sync(
        *, user_id: int, agent_id: int
    ) -> AgentConnectorsSnapshot | None:
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            team_scope = get_agent_team_scope(db, user_id)
            agent = AgentStore(db).get_owned_agent(user_id, agent_id, team_scope)
            if agent is None:
                return None
            tool_categories = cast(
                "list[Any] | None", ensure_list(agent.tool_categories)
            )
            if tool_categories is None:
                return _connector_selection(None, frozenset())
            visible = holder_connector_names(db, user_id).visible
            return _connector_selection(tool_categories, visible)

    async def set_agent_connectors(
        self,
        *,
        user_id: int,
        key_prefix: str,
        agent_id: int,
        connectors: list[str],
        all_connectors: bool,
    ) -> AgentConnectorsSnapshot | None:
        """Replace the connectors an agent the user can see selects.

        Returns ``None`` when the user cannot see the agent. That is checked
        first, then the visible connector names are read, and then the write
        takes the agent row lock and decides on the agent as it is under that
        lock. Each of the three steps uses its own Session, and the team list
        hook is called once, in the second, while no row lock is held. Only a
        name the request adds has to be visible to the user. A failure to read
        the visible names propagates and nothing is written.
        """
        if not await run_db_io_cancellation_safe(
            lambda: self._agent_is_visible_sync(user_id=user_id, agent_id=agent_id)
        ):
            return None
        names = await run_db_io_cancellation_safe(
            lambda: self._read_holder_connector_names_sync(user_id=user_id)
        )
        return await run_db_io_cancellation_safe(
            lambda: self._set_agent_connectors_sync(
                user_id=user_id,
                key_prefix=key_prefix,
                agent_id=agent_id,
                connectors=connectors,
                all_connectors=all_connectors,
                names=names,
            )
        )

    @staticmethod
    def _agent_is_visible_sync(*, user_id: int, agent_id: int) -> bool:
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            team_scope = get_agent_team_scope(db, user_id)
            agent = AgentStore(db).get_owned_agent(user_id, agent_id, team_scope)
            return agent is not None

    @staticmethod
    def _read_holder_connector_names_sync(*, user_id: int) -> HolderConnectorNames:
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            return holder_connector_names(db, user_id)

    @staticmethod
    def _set_agent_connectors_sync(
        *,
        user_id: int,
        key_prefix: str,
        agent_id: int,
        connectors: list[str],
        all_connectors: bool,
        names: HolderConnectorNames,
    ) -> AgentConnectorsSnapshot | None:
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            team_scope = get_agent_team_scope(db, user_id)
            store = AgentStore(db)
            agent = store.get_owned_agent(
                user_id, agent_id, team_scope, for_update=True
            )
            if agent is None:
                return None
            current: list[Any] | None = cast(
                "list[Any] | None", ensure_list(agent.tool_categories)
            )
            if current is None:
                raise AgentToolsUnconfiguredError()
            requested = list(dict.fromkeys(connectors))
            selected = list(dict.fromkeys(_selected_connector_names(current)))
            if requested == selected and all_connectors == (
                _ALL_MCP_CATEGORY in current
            ):
                return _connector_selection(current, names.visible)
            added = [name for name in requested if name not in selected]
            invisible = [
                name
                for name in added
                if normalize_mcp_server_name(name) not in names.visible
            ]
            if invisible:
                raise InvalidAgentConnectorsError(
                    "These connectors are not visible to the key holder: "
                    + ", ".join(repr(name)[:100] for name in invisible[:5])
                )
            kept = [
                entry
                for entry in current
                if not (isinstance(entry, str) and entry.startswith(_MCP_ENTRY_PREFIX))
            ]
            if not all_connectors:
                kept = [entry for entry in kept if entry != _ALL_MCP_CATEGORY]
            elif _ALL_MCP_CATEGORY not in kept:
                kept.append(_ALL_MCP_CATEGORY)
            replacement = kept + [f"{_MCP_ENTRY_PREFIX}{name}" for name in requested]
            try:
                updated = store.update_agent_fields(
                    user_id,
                    agent_id,
                    {"tool_categories": replacement},
                    team_scope=team_scope,
                    agent=agent,
                    actor=ConfigActor.api_key(user_id, key_prefix),
                )
            except UnsharedConnectorsError as exc:
                raise AgentConnectorsNotSharedError(
                    _relabel_unshared(exc.connectors, names)
                ) from exc
            if updated is None:
                # The write's locked ownership check decides.
                return None
            stored = list(updated.tool_categories or [])
            removed = [name for name in selected if name not in requested]
            logger.info(
                "personal key agent connectors write: key_prefix=%s user_id=%d "
                "agent_id=%d added=%d removed=%d all_connectors=%s",
                key_prefix,
                user_id,
                agent_id,
                len(added),
                len(removed),
                all_connectors,
            )
            return _connector_selection(stored, names.visible)

    async def list_agent_runtime_keys(
        self,
        *,
        user_id: int,
        agent_id: int,
        include_revoked: bool = False,
    ) -> tuple[AgentKeyMetadata, ...] | None:
        """The runtime keys of an agent the user can manage, newest first.

        Returns ``None`` when the user cannot manage the agent; that is
        decided before any key is read. An agent without matching keys is an
        empty tuple. Revoked keys are left out unless ``include_revoked``.
        A failed read propagates.
        """
        return await run_db_io_cancellation_safe(
            lambda: self._list_agent_runtime_keys_sync(
                user_id=user_id,
                agent_id=agent_id,
                include_revoked=include_revoked,
            )
        )

    @staticmethod
    def _list_agent_runtime_keys_sync(
        *, user_id: int, agent_id: int, include_revoked: bool
    ) -> tuple[AgentKeyMetadata, ...] | None:
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            team_scope = get_agent_team_scope(db, user_id)
            if AgentStore(db).get_owned_agent(user_id, agent_id, team_scope) is None:
                return None
            return tuple(
                AgentApiKeyService(db).list_keys_for_agent(
                    agent_id, include_revoked=include_revoked
                )
            )

    async def revoke_agent_runtime_key(
        self,
        *,
        user_id: int,
        credential_ref: str,
        agent_id: int,
        key_id: int,
    ) -> AgentKeyRevocation | None:
        """Revoke one runtime key of an agent the user can manage.

        Returns ``None`` when the user cannot manage the agent. That is
        checked before the agent row is locked and before any key is read,
        and again under the agent's runtime-key transition fence with a
        freshly resolved team scope, which is the check that decides. Raises
        :class:`~.api_keys.AgentRuntimeKeyNotFoundError` when the agent has no key with
        this id. Revoking an already revoked key changes nothing and reports
        ``revoked=False`` with the original time. A failed commit propagates
        and leaves the key as it was.

        ``credential_ref`` names the credential the request was made with and
        is only written to the log line of an effective revocation.
        """
        return await run_db_io_cancellation_safe(
            lambda: self._revoke_agent_runtime_key_sync(
                user_id=user_id,
                credential_ref=credential_ref,
                agent_id=agent_id,
                key_id=key_id,
            )
        )

    @staticmethod
    def _revoke_agent_runtime_key_sync(
        *, user_id: int, credential_ref: str, agent_id: int, key_id: int
    ) -> AgentKeyRevocation | None:
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            store = AgentStore(db)
            if (
                store.get_owned_agent(
                    user_id, agent_id, get_agent_team_scope(db, user_id)
                )
                is None
            ):
                return None
            if not acquire_runtime_key_transition_fence(db, agent_id):
                return None
            # The fence serializes changes to the agent row. Resolve the team
            # scope again so a membership change committed since the first
            # check is honored as well.
            if (
                store.get_owned_agent(
                    user_id, agent_id, get_agent_team_scope(db, user_id)
                )
                is None
            ):
                return None
            revocation = AgentApiKeyService(db).revoke_key_for_agent(agent_id, key_id)
            db.commit()
        if revocation.revoked:
            logger.info(
                "runtime key revoked: credential=%s user_id=%d agent_id=%d "
                "key_id=%d key_prefix=%s",
                credential_ref,
                user_id,
                agent_id,
                revocation.key_id,
                revocation.key_prefix,
            )
        return revocation

    @staticmethod
    def _run_runtime_key_session_operation(
        operation: Callable[
            [AgentManagementService],
            _RuntimeKeyResultT | None,
        ],
    ) -> _RuntimeKeyDeliveryOutcome[_RuntimeKeyResultT]:
        """Detach runtime-key outcomes before closing their worker Session.

        A committed key receipt is needed even when the service reports a
        post-commit failure.  ``Session.__exit__`` can itself fail, so this
        boundary converts the service failure to detached data before close;
        an operational close failure cannot replace that earlier failure.
        """

        db: Session | None = None
        service: AgentManagementService | None = None
        outcome: _RuntimeKeyDeliveryOutcome[_RuntimeKeyResultT] | None = None
        try:
            SessionLocal = get_session_local()
            db = SessionLocal()
            service = AgentManagementService(db)
            try:
                result = operation(service)
                outcome = _RuntimeKeyDeliveryOutcome(
                    result=result,
                    receipt=service.runtime_key_receipt,
                    error=None,
                    traceback=None,
                )
            except RuntimeKeyDeliveryError as exc:
                outcome = _RuntimeKeyDeliveryOutcome(
                    result=None,
                    receipt=exc.receipt,
                    error=exc.error,
                    traceback=exc.traceback,
                )
            except BaseException as exc:
                outcome = _RuntimeKeyDeliveryOutcome(
                    result=None,
                    receipt=(
                        None
                        if isinstance(exc, KeyRotationConflict)
                        else service.runtime_key_receipt
                    ),
                    error=exc,
                    traceback=exc.__traceback__,
                )
        except BaseException as exc:
            outcome = _RuntimeKeyDeliveryOutcome(
                result=None,
                receipt=None,
                error=exc,
                traceback=exc.__traceback__,
            )
        finally:
            if db is not None:
                try:
                    db.close()
                except BaseException as close_error:
                    if outcome is None or outcome.error is None:
                        outcome = _RuntimeKeyDeliveryOutcome(
                            result=None,
                            receipt=None if outcome is None else outcome.receipt,
                            error=close_error,
                            traceback=close_error.__traceback__,
                        )
                    elif is_process_control_exception(close_error):
                        outcome = _RuntimeKeyDeliveryOutcome(
                            result=None,
                            receipt=outcome.receipt,
                            error=close_error,
                            traceback=close_error.__traceback__,
                        )
                    else:
                        logger.warning(
                            "Failed to close runtime-key worker session after a "
                            "delivery failure",
                            exc_info=(
                                type(close_error),
                                close_error,
                                close_error.__traceback__,
                            ),
                        )
        assert outcome is not None
        return outcome

    async def create_agent(
        self,
        *,
        user_id: int,
        is_admin: bool,
        spec: AgentCreateSpec,
        actor: ConfigActor | None = None,
    ) -> AgentCreateSnapshot:
        await _validate_agent_knowledge_bases(
            knowledge_bases=spec.knowledge_bases,
            tool_categories=spec.tool_categories,
            user_id=user_id,
            is_admin=is_admin,
        )
        try:
            result = await self._run_runtime_key_delivery(
                lambda: self._create_agent_with_retry_sync(
                    user_id=user_id,
                    spec=spec,
                    actor=actor,
                )
            )
        except AgentLLMSettingsConflictError as exc:
            # Raised by the agent insert before anything is staged: no row,
            # version or runtime key was written.
            raise _llm_settings_conflict_error(exc) from exc
        assert result is not None
        return result

    @staticmethod
    def _create_agent_with_retry_sync(
        *,
        user_id: int,
        spec: AgentCreateSpec,
        actor: ConfigActor | None = None,
    ) -> _RuntimeKeyDeliveryOutcome[AgentCreateSnapshot]:
        attempts = PREFIX_COLLISION_RETRIES if spec.generate_runtime_key else 1
        for attempt in range(attempts):
            # Generate key material and its verifier before Session creation
            # so this work never pins a pool checkout.
            candidate = (
                generate_api_key(None, kind=ApiKeyKind.AGENT)
                if spec.generate_runtime_key
                else None
            )

            def create_attempt(
                service: AgentManagementService,
                candidate: ApiKeyCandidate | None = candidate,
            ) -> AgentCreateSnapshot:
                agent, key_response = service.create_agent_with_optional_key(
                    user_id=user_id,
                    name=spec.name,
                    description=spec.description,
                    instructions=spec.instructions,
                    execution_mode=spec.execution_mode,
                    models=spec.model_mapping(),
                    knowledge_bases=list(spec.knowledge_bases),
                    skills=list(spec.skills),
                    tool_categories=list(spec.tool_categories),
                    suggested_prompts=list(spec.suggested_prompts),
                    prompt_context_fields=[
                        dict(item) for item in spec.prompt_context_fields
                    ],
                    tool_choice=spec.tool_choice,
                    reasoning_effort=spec.reasoning_effort,
                    generate_runtime_key=spec.generate_runtime_key,
                    runtime_key_candidate=candidate,
                    template_id=spec.template_id,
                    actor=actor,
                )
                agent_snapshot = _agent_response_snapshot(
                    service.store.agent_to_response_dict(agent)
                )
                return AgentCreateSnapshot(
                    agent=agent_snapshot,
                    api_key=_runtime_key_snapshot(key_response),
                )

            outcome = AgentManagementRuntime._run_runtime_key_session_operation(
                create_attempt
            )
            if (
                isinstance(outcome.error, KeyRotationConflict)
                and candidate is not None
                and _is_runtime_key_prefix_collision(outcome.error)
                and attempt + 1 < attempts
            ):
                continue
            return outcome
        error = KeyRotationConflict(
            "Failed to generate a unique runtime key prefix after retrying."
        )
        return _RuntimeKeyDeliveryOutcome(
            result=None,
            receipt=None,
            error=error,
            traceback=error.__traceback__,
        )

    async def _spec_from_template(
        self,
        *,
        template_id: str,
        name: str | None,
        description: str | None,
        instructions: str | None,
        execution_mode: str | None,
        models: dict[str, Any] | None,
        knowledge_bases: list[str] | None,
        skills: list[str] | None,
        tool_categories: list[str] | None,
        suggested_prompts: list[str] | None,
        generate_runtime_key: bool,
        tool_choice: str | None = None,
        reasoning_effort: str | None = None,
    ) -> AgentCreateSpec:
        """Resolve a template (async I/O) into a detached create spec."""
        if self.template_manager is None:
            raise TemplateNotFoundError(template_id)
        template = await self.template_manager.get_template(template_id)
        if template is None:
            raise TemplateNotFoundError(template_id)
        if template.get("type", "agent") != "agent":
            raise WorkforceTemplateNotSupportedError(template_id)

        agent_config = template.get("agent_config") or {}
        final_description = description
        if final_description is None:
            descriptions = template.get("descriptions") or {}
            if isinstance(descriptions, dict):
                final_description = descriptions.get("en") or ""
            elif isinstance(descriptions, str):
                final_description = descriptions

        return AgentCreateSpec.from_values(
            name=name or template.get("name") or template_id,
            description=final_description,
            template_id=template_id,
            instructions=(
                instructions
                if instructions is not None
                else agent_config.get("instructions")
            ),
            execution_mode=execution_mode or agent_config.get("execution_mode"),
            models=models if models is not None else agent_config.get("models"),
            knowledge_bases=(
                knowledge_bases
                if knowledge_bases is not None
                else agent_config.get("knowledge_bases") or []
            ),
            skills=(
                skills
                if skills is not None
                else _string_list_elements(agent_config.get("skills"))
            ),
            tool_categories=(
                tool_categories
                if tool_categories is not None
                else _string_list_elements(agent_config.get("tool_categories"))
            ),
            suggested_prompts=(
                suggested_prompts
                if suggested_prompts is not None
                else agent_config.get("suggested_prompts") or []
            ),
            generate_runtime_key=generate_runtime_key,
            tool_choice=tool_choice,
            reasoning_effort=reasoning_effort,
        )

    async def create_agent_from_template_v1_request(
        self,
        request: V1AgentTemplateCreateRequest,
        *,
        user_id: int,
        is_admin: bool,
        actor: ConfigActor | None = None,
    ) -> AgentCreateSnapshot:
        """Create an agent from a ``POST /v1/agents/from-template`` body.

        Every request field is read here, so an entry point (this repository's
        route or an embedding application's) cannot accept a field and then
        drop it. The template manager is the one this runtime was built with.
        """
        return await self.create_agent_from_template(
            user_id=user_id,
            is_admin=is_admin,
            actor=actor,
            template_id=request.template_id,
            name=request.name,
            description=request.description,
            instructions=request.instructions,
            execution_mode=request.execution_mode,
            models=request.models,
            knowledge_bases=request.knowledge_bases,
            skills=request.skills,
            tool_categories=request.tool_categories,
            suggested_prompts=request.suggested_prompts,
            generate_runtime_key=request.generate_runtime_key,
            tool_choice=request.tool_choice,
            reasoning_effort=request.reasoning_effort,
        )

    async def create_agent_from_template(
        self,
        *,
        user_id: int,
        is_admin: bool,
        template_id: str,
        name: str | None,
        description: str | None,
        instructions: str | None,
        execution_mode: str | None,
        models: dict[str, Any] | None,
        knowledge_bases: list[str] | None,
        skills: list[str] | None,
        tool_categories: list[str] | None,
        suggested_prompts: list[str] | None,
        generate_runtime_key: bool,
        actor: ConfigActor | None = None,
        tool_choice: str | None = None,
        reasoning_effort: str | None = None,
    ) -> AgentCreateSnapshot:
        spec = await self._spec_from_template(
            template_id=template_id,
            name=name,
            description=description,
            instructions=instructions,
            execution_mode=execution_mode,
            models=models,
            knowledge_bases=knowledge_bases,
            skills=skills,
            tool_categories=tool_categories,
            suggested_prompts=suggested_prompts,
            generate_runtime_key=generate_runtime_key,
            tool_choice=tool_choice,
            reasoning_effort=reasoning_effort,
        )
        return await self.create_agent(
            user_id=user_id,
            is_admin=is_admin,
            spec=spec,
            actor=actor,
        )

    async def resolve_agent_from_template(
        self,
        *,
        user_id: int,
        is_admin: bool,
        template_id: str,
        name: str | None = None,
        actor: ConfigActor | None = None,
    ) -> tuple[AgentResponseSnapshot, bool]:
        """Atomic server-side get-or-create keyed on (user_id, template_id,
        origin=template_quick_access).

        Backs flows with reuse semantics (the /task template quick-access):
        return the caller's own existing quick-access agent for this
        template as-is, or create and publish a fresh one. Unlike the plain
        create path this never raises on a duplicate default name; it
        disambiguates server-side instead. Reuse never republishes a found
        agent that isn't currently published - see
        :meth:`_resolve_agent_from_template_sync` for why.

        Contrast with :meth:`create_agent_from_template`, which is a pure
        create used by flows that deliberately mint multiple instances of one
        template under user-chosen names (workforce workers, via the plain
        ``origin=user`` ``POST /from-template``); those agents are invisible
        to this method's reuse query (origin-scoped, see
        AGENT_TEMPLATE_QUICK_ACCESS_UNIQUE_INDEX) and a DB-level uniqueness
        constraint on plain (user_id, template_id) would have broken them, so
        the constraint backing this method's idempotency is scoped to the
        quick-access origin specifically.

        ``name`` is create-only: it seeds the name for a freshly minted
        agent (disambiguated server-side on collision) but is not consulted
        on the reuse path. A caller passing a different ``name`` on a repeat
        call for a template it already has a quick-access agent for gets
        that existing agent back under its original name, silently -- the
        response's ``agent.name`` is the source of truth for what a caller
        should reconcile against.

        Returns the detached agent snapshot and whether it was newly created.
        """
        spec = await self._spec_from_template(
            template_id=template_id,
            name=name,
            description=None,
            instructions=None,
            execution_mode=None,
            models=None,
            knowledge_bases=None,
            skills=None,
            tool_categories=None,
            suggested_prompts=None,
            # The quick-access flow talks to the agent through the normal
            # chat session, never through a runtime API key.
            generate_runtime_key=False,
        )
        await _validate_agent_knowledge_bases(
            knowledge_bases=spec.knowledge_bases,
            tool_categories=spec.tool_categories,
            user_id=user_id,
            is_admin=is_admin,
        )
        return await run_db_io_cancellation_safe(
            lambda: self._resolve_agent_from_template_sync(
                user_id=user_id,
                template_id=template_id,
                spec=spec,
                actor=actor,
            )
        )

    @staticmethod
    def _resolve_agent_from_template_sync(
        *,
        user_id: int,
        template_id: str,
        spec: AgentCreateSpec,
        actor: ConfigActor | None = None,
    ) -> tuple[AgentResponseSnapshot, bool]:
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            service = AgentManagementService(db)
            # Sticky: once a TemplateQuickAccessRaceError is seen, it is never
            # overwritten by a later DuplicateAgentNameError - retry
            # exhaustion must surface 409 even when a later attempt's
            # collision happened to be a plain name collision instead,
            # otherwise the two are indistinguishable to the caller (PR
            # review finding m6).
            last_error: (
                DuplicateAgentNameError | TemplateQuickAccessRaceError | None
            ) = None
            for _ in range(TEMPLATE_RESOLVE_RACE_RETRIES):
                # Strictly the caller's own rows (user_id filter, not the
                # team-wide owned_agent_clause): this path may publish what it
                # finds, and publishing a teammate's in-progress draft on this
                # user's behalf is exactly the bug this server-side resolve
                # exists to prevent (PR review finding F1). Also strictly
                # scoped to the quick-access origin (PR review finding B4):
                # without it, this query could adopt (and publish) an
                # unrelated agent the workforce-builder UI built from the
                # same template under a user-chosen name, since that flow
                # writes template_id too. Lowest id wins so concurrent
                # duplicates resolve deterministically (F3).
                existing = (
                    db.query(Agent)
                    .filter(
                        Agent.user_id == user_id,
                        Agent.template_id == template_id,
                        Agent.origin == AgentOrigin.TEMPLATE_QUICK_ACCESS.value,
                    )
                    .order_by(Agent.id)
                    .first()
                )
                if existing is not None:
                    # Deliberately does not auto-publish a found draft (PR
                    # review finding B3): status/published_at alone can't
                    # distinguish "never published yet" (the create-then-
                    # publish below failed) from "the user explicitly
                    # unpublished it" - both look identical. Silently
                    # republishing on an unrelated later call would revert
                    # that choice with zero visible signal. Returning it
                    # as-is is honest either way; the response's own
                    # status/published_at fields tell the caller the truth.
                    return (
                        _agent_response_snapshot(
                            service.store.agent_to_response_dict(existing)
                        ),
                        False,
                    )

                candidate_name = resolve_unique_agent_name(
                    db, user_id=user_id, name=spec.name
                )
                try:
                    agent, _ = service.create_agent_with_optional_key(
                        user_id=user_id,
                        name=candidate_name,
                        description=spec.description,
                        instructions=spec.instructions,
                        execution_mode=spec.execution_mode,
                        models=spec.model_mapping(),
                        knowledge_bases=list(spec.knowledge_bases),
                        skills=list(spec.skills),
                        tool_categories=list(spec.tool_categories),
                        suggested_prompts=list(spec.suggested_prompts),
                        generate_runtime_key=False,
                        template_id=template_id,
                        origin=AgentOrigin.TEMPLATE_QUICK_ACCESS.value,
                        actor=actor,
                    )
                except (DuplicateAgentNameError, TemplateQuickAccessRaceError) as exc:
                    # A concurrent request inserted between our select and our
                    # insert. DuplicateAgentNameError means it took the exact
                    # name we picked; TemplateQuickAccessRaceError means it
                    # won this same (user, template)'s quick-access row even
                    # under a *different*, disambiguated name - the case the
                    # name-collision-only retry used to miss entirely (PR
                    # review findings B1/B2). Either way, re-select: if it was
                    # this template's quick-access agent we reuse it, else
                    # resolve_unique_agent_name picks a fresh name next pass.
                    if not isinstance(last_error, TemplateQuickAccessRaceError):
                        last_error = exc
                    db.rollback()
                    continue

                # Publish in a second commit. If this fails the create still
                # stands as an unpublished draft; per the note on the reuse
                # branch above, a later resolve call now returns it as-is
                # rather than silently republishing it.
                agent = (
                    service.store.publish_agent(user_id, int(agent.id), actor=actor)
                    or agent
                )
                return (
                    _agent_response_snapshot(
                        service.store.agent_to_response_dict(agent)
                    ),
                    True,
                )
            raise last_error or DuplicateAgentNameError(spec.name)

    async def rotate_agent_runtime_key(
        self,
        *,
        user_id: int,
        agent_id: int,
    ) -> RuntimeKeySnapshot | None:
        return await self._run_runtime_key_delivery(
            lambda: self._rotate_agent_runtime_key_with_retry_sync(
                user_id=user_id,
                agent_id=agent_id,
            )
        )

    @staticmethod
    def _rotate_agent_runtime_key_with_retry_sync(
        *,
        user_id: int,
        agent_id: int,
    ) -> _RuntimeKeyDeliveryOutcome[RuntimeKeySnapshot]:
        for attempt in range(PREFIX_COLLISION_RETRIES):
            candidate = generate_api_key(None, kind=ApiKeyKind.AGENT)

            def rotate_attempt(
                service: AgentManagementService,
                candidate: ApiKeyCandidate = candidate,
            ) -> RuntimeKeySnapshot | None:
                response = service.generate_agent_runtime_key(
                    user_id=user_id,
                    agent_id=agent_id,
                    runtime_key_candidate=candidate,
                )
                return _runtime_key_snapshot(response)

            outcome = AgentManagementRuntime._run_runtime_key_session_operation(
                rotate_attempt
            )
            if (
                isinstance(outcome.error, KeyRotationConflict)
                and _is_runtime_key_prefix_collision(outcome.error)
                and attempt + 1 < PREFIX_COLLISION_RETRIES
            ):
                continue
            return outcome
        error = KeyRotationConflict(
            "Failed to generate a unique runtime key prefix after retrying."
        )
        return _RuntimeKeyDeliveryOutcome(
            result=None,
            receipt=None,
            error=error,
            traceback=error.__traceback__,
        )

    async def add_agent_runtime_key(
        self,
        *,
        user_id: int,
        credential_ref: str,
        agent_id: int,
        label: str | None,
    ) -> AddedRuntimeKeySnapshot | None:
        """Add a runtime key to an agent the user can manage; no other key of
        the agent changes.

        Returns ``None`` when the user cannot manage the agent. A key that was
        written but not delivered, because the response failed or the caller
        was cancelled, is then revoked by compensation when possible;
        compensation can fail or find the key paused, and the key then stays.
        Raises :class:`~.api_keys.KeyRotationConflict` when no unique key
        prefix was found.

        ``credential_ref`` names the credential the request was made with. It
        is written to one log line for every key row that was staged and whose
        commit was attempted; ``committed=unknown`` means the compensation
        line that follows decides what became of the key.
        """
        return await self._run_runtime_key_delivery(
            lambda: self._add_agent_runtime_key_with_retry_sync(
                user_id=user_id,
                credential_ref=credential_ref,
                agent_id=agent_id,
                label=label,
            )
        )

    @staticmethod
    def _add_agent_runtime_key_with_retry_sync(
        *,
        user_id: int,
        credential_ref: str,
        agent_id: int,
        label: str | None,
    ) -> _RuntimeKeyDeliveryOutcome[AddedRuntimeKeySnapshot]:
        for attempt in range(PREFIX_COLLISION_RETRIES):
            candidate = generate_api_key(None, kind=ApiKeyKind.AGENT)

            def add_attempt(
                service: AgentManagementService,
                candidate: ApiKeyCandidate = candidate,
            ) -> AddedRuntimeKeySnapshot | None:
                return service.add_agent_runtime_key(
                    user_id=user_id,
                    agent_id=agent_id,
                    label=label,
                    runtime_key_candidate=candidate,
                )

            outcome = AgentManagementRuntime._run_runtime_key_session_operation(
                add_attempt
            )
            receipt = outcome.receipt
            if receipt is not None:
                # A receipt means the key row was written and a commit was
                # attempted. When the error is not None, the commit may or may
                # not have happened; the compensation lines that follow, keyed
                # by the same key id, settle what became of the key.
                logger.info(
                    "runtime key added: credential=%s user_id=%d agent_id=%d "
                    "key_id=%d key_prefix=%s label=%r committed=%s",
                    credential_ref,
                    user_id,
                    agent_id,
                    receipt.key_id,
                    receipt.key_prefix,
                    label,
                    "yes" if outcome.error is None else "unknown",
                )
            if (
                isinstance(outcome.error, KeyRotationConflict)
                and _is_runtime_key_prefix_collision(outcome.error)
                and attempt + 1 < PREFIX_COLLISION_RETRIES
            ):
                continue
            return outcome
        error = KeyRotationConflict(
            "Failed to generate a unique runtime key prefix after retrying."
        )
        return _RuntimeKeyDeliveryOutcome(
            result=None,
            receipt=None,
            error=error,
            traceback=error.__traceback__,
        )

    async def _run_runtime_key_delivery(
        self,
        operation: Callable[[], _RuntimeKeyDeliveryOutcome[_RuntimeKeyResultT]],
    ) -> _RuntimeKeyResultT | None:
        """Settle key delivery before exposing cancellation or worker failure."""

        worker = asyncio.create_task(asyncio.to_thread(operation))
        outcome, cancellation = await await_task_settlement(worker)
        with propagate_deferred_cancellation(cancellation):
            compensation_error: BaseException | None = None
            if outcome.receipt is not None and (
                cancellation is not None or outcome.error is not None
            ):
                compensation_error = await self._compensate_runtime_key(outcome.receipt)

            if outcome.error is not None:
                error = outcome.error.with_traceback(outcome.traceback)
                if compensation_error is not None:
                    error.add_note(
                        "Runtime-key compensation also failed: "
                        f"{type(compensation_error).__name__}: {compensation_error}"
                    )
                raise error
            if compensation_error is not None:
                # Compensation only runs without a worker error when caller
                # cancellation was captured. Raising here lets the shared
                # boundary preserve that cancellation with this failure as its
                # cause.
                raise compensation_error
        return outcome.result

    @staticmethod
    def _compensate_runtime_key_sync(
        receipt: RuntimeKeyReceipt,
    ) -> _RuntimeKeyCompensationResult:
        """Fence a failed transition and restore only its replaced key rows."""

        SessionLocal = get_session_local()
        with SessionLocal() as db:
            now = datetime.now(timezone.utc)
            agent_exists = acquire_runtime_key_transition_fence(
                db,
                receipt.agent_id,
            )
            new_key_revoked = 0
            prior_keys_restored = 0
            if agent_exists:
                revoke_result = cast(
                    "CursorResult[Any]",
                    db.execute(
                        update(AgentApiKey)
                        .where(
                            AgentApiKey.id == receipt.key_id,
                            AgentApiKey.agent_id == receipt.agent_id,
                            AgentApiKey.key_prefix == receipt.key_prefix,
                            AgentApiKey.revoked_at.is_(None),
                            AgentApiKey.paused_at.is_(None),
                        )
                        .values(revoked_at=now, updated_at=now)
                        .execution_options(synchronize_session=False)
                    ),
                )
                new_key_revoked = max(int(revoke_result.rowcount or 0), 0)
                if (
                    new_key_revoked == 1
                    and receipt.replaced_key_ids
                    and receipt.rotation_timestamp is not None
                ):
                    restore_result = cast(
                        "CursorResult[Any]",
                        db.execute(
                            update(AgentApiKey)
                            .where(
                                AgentApiKey.agent_id == receipt.agent_id,
                                AgentApiKey.id.in_(receipt.replaced_key_ids),
                                AgentApiKey.revoked_at == receipt.rotation_timestamp,
                            )
                            .values(revoked_at=None, updated_at=now)
                            .execution_options(synchronize_session=False)
                        ),
                    )
                    prior_keys_restored = max(
                        int(restore_result.rowcount or 0),
                        0,
                    )
            db.commit()

        result = _RuntimeKeyCompensationResult(
            new_key_revoked=new_key_revoked,
            prior_keys_restored=prior_keys_restored,
        )
        logger.info(
            "Compensated undelivered runtime key id=%s agent_id=%s prefix=%s "
            "(new_key_revoked=%d, prior_keys_restored=%d, expected_prior=%d)",
            receipt.key_id,
            receipt.agent_id,
            receipt.key_prefix,
            result.new_key_revoked,
            result.prior_keys_restored,
            len(receipt.replaced_key_ids),
        )
        return result

    async def _compensate_runtime_key(
        self,
        receipt: RuntimeKeyReceipt,
    ) -> BaseException | None:
        """Run exact revocation in a fresh worker-owned Session."""

        worker = asyncio.create_task(
            asyncio.to_thread(self._compensate_runtime_key_sync, receipt)
        )
        try:
            _result, cancellation = await await_task_settlement(worker)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            if is_process_control_exception(exc):
                raise
            logger.warning(
                "Failed to compensate undelivered runtime key "
                "id=%s agent_id=%s prefix=%s",
                receipt.key_id,
                receipt.agent_id,
                receipt.key_prefix,
                exc_info=True,
            )
            return exc
        with propagate_deferred_cancellation(cancellation):
            pass
        return None
