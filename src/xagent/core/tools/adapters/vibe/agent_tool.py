"""
Agent Tool - Convert published agents into callable tools
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Type, cast
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from .....config import get_agent_pattern_for_execution_mode, get_uploads_dir
from .....web.services.agent_store import AgentStore, UnsharedConnectorsError
from .....web.services.agent_versions import ConfigActor
from .....web.services.model_service import (
    _get_visible_user_ids,
    _is_model_visible_to_user,
)

# ``WebToolConfig`` is referenced as a module-level name in ``run_json_async``
# so the nested sub-agent's config is constructed via the module attribute
# (which also keeps it patchable in tests).
from .....web.tools.config import WebToolConfig
from ....agent.checkpoint import ExecutionEventPersistenceError
from ....agent.llm_settings import read_agent_llm_field
from ....agent.result import NO_OUTPUT_PLACEHOLDER, NO_RESPONSE_PLACEHOLDER
from ....agent.voice_policy import apply_output_voice
from ....guardrails.output import bind_output_review_agent
from ....task_runtime import FILE_OPERATION_ACCESS_VERSION_KEY
from ....tracing import create_agent_tracer
from ....utils.type_check import ensure_list
from ...core.document_search import find_missing_knowledge_bases
from ...user_interaction import tool_result_waits_for_user
from .agent_tool_names import gen_agent_tool_name, parse_agent_tool_id
from .base import (
    AGENT_CONFIG_UNASSIGNABLE_CATEGORIES,
    AbstractBaseTool,
    ToolCategory,
    ToolVisibility,
)
from .config import (
    NESTED_DELEGATION_NOT_APPROVABLE_REASON,
    run_with_tool_runtime_cleanup,
)
from .mcp_approval_gate import (
    current_tool_call_execution_context,
    has_approval_gate_for_source,
)

logger = logging.getLogger(__name__)
MAX_AGENT_NAME_LENGTH = 200


def _assignable_tool_categories() -> list[str]:
    """What the model may assign; connectors are never model-writable."""
    return [
        cat.value
        for cat in ToolCategory
        if cat.value not in AGENT_CONFIG_UNASSIGNABLE_CATEGORIES
        and cat is not ToolCategory.MCP
    ]


_BUILDER_CONNECTOR_ERROR = (
    "are connectors, which the user manages in the agent builder; do not pass them."
)


def _is_connector_category(category: str) -> bool:
    # Untrimmed on purpose: ToolSelectionSpec.from_raw treats " mcp" as inert.
    return category == ToolCategory.MCP.value or category.startswith("mcp:")


def resolve_llm_tool_categories(raw: Any, connector_error: str) -> list[str]:
    """Raises ``ValueError`` for the model instead of silently dropping bad entries."""
    choices = _assignable_tool_categories()
    parsed = ensure_list(raw)
    if parsed is None:
        raise ValueError(
            f"tool_categories must be a list of category names, got {raw!r}. "
            f"Choose from: {', '.join(choices)}."
        )
    selected: list[str] = []
    invalid: list[str] = []
    connectors: list[str] = []
    for category in parsed:
        name = category.strip()
        if _is_connector_category(name):
            connectors.append(category)
        elif name not in choices:
            invalid.append(category)
        elif name not in selected:
            selected.append(name)
    problems: list[str] = []
    if invalid:
        problems.append(
            f"tool_categories {invalid!r} are not assignable. "
            f"Choose from: {', '.join(choices)}."
        )
    if connectors:
        problems.append(f"{connectors!r} {connector_error}")
    if problems:
        raise ValueError(" ".join(problems) + " Nothing was saved.")
    return selected


_STORED_TOOL_CATEGORIES_FIELD = Field(
    default=None,
    description=(
        "Stored non-connector tool categories; only meaningful when status is "
        "``success``. ``null`` means unconfigured (every default tool)."
    ),
)


def without_connector_categories(categories: Any) -> list[str] | None:
    parsed = ensure_list(categories)
    if parsed is None:
        return None
    return [c for c in parsed if not _is_connector_category(c)]


class _DelegatedAgentDatabaseTraceHandler:
    """Persist child-agent traces in the parent task history."""

    # Stores the event through the task's database handler; see
    # ``TraceHandler.is_durable_trace_store``.
    is_durable_trace_store = True

    def __init__(
        self,
        *,
        task_id: int,
        build_id: str,
        metadata: Mapping[str, Any],
    ) -> None:
        from .....web.tracing import task_database_handler

        self.task_id = task_id
        self.build_id = build_id
        self.metadata = dict(metadata)
        self._handler = task_database_handler(task_id, build_id=build_id)

    async def handle_event(self, event: Any) -> None:
        original_data = event.data
        base_data = original_data if isinstance(original_data, dict) else {}
        event.data = {**base_data, **self.metadata}
        try:
            await self._handler.handle_event(event)
        finally:
            event.data = original_data

    async def commit_event(self, event: Any) -> None:
        original_data = event.data
        event.data = {**(original_data or {}), **self.metadata}
        try:
            await cast(Any, self._handler).commit_event(event)
        finally:
            event.data = original_data

    async def commit_pair(self, first: Any, second: Any) -> None:
        original_data = (first.data, second.data)
        first.data = {**(original_data[0] or {}), **self.metadata}
        second.data = {**(original_data[1] or {}), **self.metadata}
        try:
            await cast(Any, self._handler).commit_pair(first, second)
        finally:
            first.data, second.data = original_data

    async def load_latest_checkpoint(
        self, execution_id: str
    ) -> Optional[dict[str, Any]]:
        return await self._handler.load_latest_checkpoint(execution_id)


class _DelegatedAgentTaskEventTraceHandler:
    """Broadcast safe child-agent traces on the parent task stream."""

    def __init__(
        self,
        *,
        task_id: int,
        metadata: Mapping[str, Any],
        event_backed: bool = False,
    ) -> None:
        from .....web.services.task_event_trace_handler import TaskEventTraceHandler

        self.task_id = task_id
        self.event_backed = event_backed
        self.metadata = dict(metadata)
        self._handler = TaskEventTraceHandler(task_id)

    async def handle_event(self, event: Any) -> None:
        # V2 root streams contain root facts only. The authorized worker drawer
        # reads this delegated scope directly from its durable events.
        if self.event_backed:
            return
        original_data = event.data
        base_data = original_data if isinstance(original_data, dict) else {}
        event.data = {**base_data, **self.metadata}
        try:
            await self._handler.handle_event(event)
        finally:
            event.data = original_data


def _normalize_agent_ids(agent_ids: Any) -> Optional[list[int]]:
    if agent_ids is None:
        return None

    if isinstance(agent_ids, (str, int)):
        values = [agent_ids]
    else:
        try:
            values = list(agent_ids)
        except TypeError:
            values = [agent_ids]

    normalized: list[int] = []
    seen: set[int] = set()
    for raw_agent_id in values:
        try:
            agent_id = int(raw_agent_id)
        except (TypeError, ValueError):
            continue
        if agent_id in seen:
            continue
        normalized.append(agent_id)
        seen.add(agent_id)
    return normalized


def _coerce_db_task_id(task_id: Any) -> Optional[int]:
    if task_id is None:
        return None

    if isinstance(task_id, bool):
        return None

    if isinstance(task_id, int):
        return task_id

    if not isinstance(task_id, str):
        return None

    normalized = task_id.strip()
    if normalized.isdecimal():
        return int(normalized)

    for prefix in ("web_task_", "task_"):
        if normalized.startswith(prefix):
            task_id_value = normalized.removeprefix(prefix)
            return int(task_id_value) if task_id_value.isdecimal() else None

    return None


def _apply_agent_visibility_filters(
    query: Any,
    agent_model: Any,
    *,
    user_id: int,
    allowed_agent_ids: Optional[list[int]],
    allow_cross_user_agent_ids: bool,
    db: Any,
) -> Any | None:
    from .....web.services.agent_team_scope import (
        get_agent_team_scope,
        owned_agent_clause,
    )

    normalized_allowed_agent_ids = _normalize_agent_ids(allowed_agent_ids)
    if normalized_allowed_agent_ids is not None:
        if not normalized_allowed_agent_ids:
            return None
        query = query.filter(agent_model.id.in_(normalized_allowed_agent_ids))

    # Cross-user execution is only valid for explicit allowlists. Global
    # discovery and direct execution stay scoped to what the user owns, which
    # under a team scope means team-visible agents (admins-only stay hidden).
    # The skip condition lives in one helper so callers that must re-check
    # rows admitted without ownership read the same decision.
    if not _visibility_filters_skip_ownership(
        allowed_agent_ids, allow_cross_user_agent_ids
    ):
        query = query.filter(
            owned_agent_clause(user_id, get_agent_team_scope(db, user_id))
        )

    query = _exclude_private_workforce_manager_agents(query, agent_model)

    return query


def _visibility_filters_skip_ownership(
    allowed_agent_ids: Optional[list[int]],
    allow_cross_user_agent_ids: bool,
) -> bool:
    """Whether ``_apply_agent_visibility_filters`` admits a row without the
    live ``owned_agent_clause`` for these arguments.

    The filter itself branches on this helper: an explicit allowlist
    together with cross-user execution (a workforce run's snapshot
    allowlist). A row loaded that way was authorized when the allowlist was
    built, not re-checked when it is read.
    """
    return bool(allow_cross_user_agent_ids) and (
        _normalize_agent_ids(allowed_agent_ids) is not None
    )


def _exclude_private_workforce_manager_agents(query: Any, agent_model: Any) -> Any:
    from .....web.models.agent import AgentOrigin

    return query.filter(
        agent_model.origin != AgentOrigin.WORKFORCE_GENERATED_MANAGER.value
    )


def _apply_owned_agent_tool_filters(
    query: Any, agent_model: Any, *, user_id: int, db: Any
) -> Any:
    from .....web.services.agent_team_scope import (
        get_agent_team_scope,
        owned_agent_clause,
    )

    query = query.filter(owned_agent_clause(user_id, get_agent_team_scope(db, user_id)))
    query = _exclude_private_workforce_manager_agents(query, agent_model)
    return query


def _normalize_agent_tool_overrides(
    overrides: Optional[Mapping[Any, Any]],
) -> dict[int, dict[str, Any]]:
    if not isinstance(overrides, Mapping):
        return {}

    normalized: dict[int, dict[str, Any]] = {}
    for raw_agent_id, raw_override in overrides.items():
        if not isinstance(raw_override, Mapping):
            continue
        try:
            agent_id = int(raw_agent_id)
        except (TypeError, ValueError):
            continue
        normalized[agent_id] = dict(raw_override)
    return normalized


def _truthy_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return bool(value)


def _string_override(overrides: Mapping[str, Any], *keys: str) -> Optional[str]:
    for key in keys:
        value = overrides.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


@dataclass(frozen=True)
class PublishedAgentToolQueryPolicy:
    """Detached, normalized policy for published-agent enumeration."""

    injected_agent_ids: tuple[int, ...] | None
    call_stack: tuple[int, ...]
    excluded_agent_ids: tuple[int, ...]
    include_draft: bool
    draft_agent_ids: tuple[int, ...]
    enable_global_agent_tools: bool
    allow_cross_user_agent_ids: bool

    @property
    def query_required(self) -> bool:
        if self.injected_agent_ids is not None:
            return bool(self.injected_agent_ids)
        return self.enable_global_agent_tools


@dataclass(frozen=True)
class PublishedAgentToolRecord:
    """ORM-free fields needed to construct one published-agent tool."""

    id: int
    name: str
    description: str | None
    instructions: str | None
    status: str


def _resolve_published_agent_tool_policy(
    *,
    excluded_agent_id: Optional[int],
    include_draft: bool,
    draft_agent_ids_to_include: Optional[list[int]],
    allowed_agent_ids: Optional[list[int]],
    agent_tool_overrides: Optional[Mapping[Any, Any]],
    enable_global_agent_tools: bool,
    allow_cross_user_agent_ids: bool,
    agent_call_stack: Optional[list[int]],
) -> tuple[PublishedAgentToolQueryPolicy, dict[int, dict[str, Any]]]:
    normalized_overrides = _normalize_agent_tool_overrides(agent_tool_overrides)
    normalized_injected_agent_ids = _normalize_agent_ids(allowed_agent_ids)
    normalized_call_stack = _normalize_agent_ids(agent_call_stack) or []
    excluded_agent_ids = set(normalized_call_stack)

    if excluded_agent_id is not None:
        try:
            excluded_agent_ids.add(int(excluded_agent_id))
        except (TypeError, ValueError):
            pass

    if (
        normalized_injected_agent_ids is None
        and not enable_global_agent_tools
        and normalized_overrides
    ):
        normalized_injected_agent_ids = list(normalized_overrides.keys())

    if normalized_injected_agent_ids is not None:
        normalized_injected_agent_ids = [
            agent_id
            for agent_id in normalized_injected_agent_ids
            if agent_id not in excluded_agent_ids
        ]

    normalized_draft_agent_ids = _normalize_agent_ids(draft_agent_ids_to_include) or []
    normalized_draft_agent_ids = [
        agent_id
        for agent_id in normalized_draft_agent_ids
        if agent_id not in excluded_agent_ids
    ]

    return (
        PublishedAgentToolQueryPolicy(
            injected_agent_ids=(
                tuple(normalized_injected_agent_ids)
                if normalized_injected_agent_ids is not None
                else None
            ),
            call_stack=tuple(normalized_call_stack),
            excluded_agent_ids=tuple(sorted(excluded_agent_ids)),
            include_draft=include_draft,
            draft_agent_ids=tuple(normalized_draft_agent_ids),
            enable_global_agent_tools=enable_global_agent_tools,
            allow_cross_user_agent_ids=allow_cross_user_agent_ids,
        ),
        normalized_overrides,
    )


def build_published_agent_tool_query_policy(
    *,
    excluded_agent_id: Optional[int] = None,
    include_draft: bool = False,
    draft_agent_ids_to_include: Optional[list[int]] = None,
    allowed_agent_ids: Optional[list[int]] = None,
    agent_tool_overrides: Optional[Mapping[Any, Any]] = None,
    enable_global_agent_tools: bool = True,
    allow_cross_user_agent_ids: bool = False,
    agent_call_stack: Optional[list[int]] = None,
) -> PublishedAgentToolQueryPolicy:
    """Normalize construction inputs into an immutable worker-safe policy."""

    policy, _ = _resolve_published_agent_tool_policy(
        excluded_agent_id=excluded_agent_id,
        include_draft=include_draft,
        draft_agent_ids_to_include=draft_agent_ids_to_include,
        allowed_agent_ids=allowed_agent_ids,
        agent_tool_overrides=agent_tool_overrides,
        enable_global_agent_tools=enable_global_agent_tools,
        allow_cross_user_agent_ids=allow_cross_user_agent_ids,
        agent_call_stack=agent_call_stack,
    )
    return policy


async def _missing_knowledge_bases_for_user(
    knowledge_bases: Optional[list[str]], db: Any, user_id: int
) -> list[str]:
    requested = ensure_list(knowledge_bases)
    if not requested:
        return []

    from .....web.models.user import User

    user = db.query(User).filter(User.id == user_id).first()
    return await find_missing_knowledge_bases(
        requested,
        user_id=user_id,
        is_admin=bool(user.is_admin) if user else False,
    )


class CreateAgentToolArgs(BaseModel):
    """Arguments for creating a new agent."""

    name: str = Field(description="Name of the agent to create")
    description: str = Field(
        description=(
            "IMPORTANT: Description of when to use this agent (e.g., 'Use this "
            "agent for data analysis tasks involving CSV files'). This helps users "
            "understand the agent's purpose and when to call it. Write this in the "
            "same natural language as the current output language policy unless the user "
            "explicitly asks for another language."
        )
    )
    instructions: str = Field(
        description=(
            "System instructions/prompt for the agent. Write persisted "
            "user-facing prose in the same natural language as the current output "
            "language policy unless the user explicitly asks for another language."
        )
    )
    tool_categories: Optional[list[str]] = Field(
        default=None,
        description="List of tool categories to allow (e.g., ['file', 'knowledge']). If None, all tools are available",
    )
    knowledge_bases: Optional[list[str]] = Field(
        default=None,
        description="List of knowledge base names or IDs to associate with this agent. (optional)",
    )
    skills: Optional[list[str]] = Field(
        default=None,
        description="List of skill names to allow. If None, all skills are available",
    )
    execution_mode: Optional[str] = Field(
        default="balanced",
        description="Execution mode for the agent: 'flash', 'balanced' (default), 'think', or 'auto'.",
    )

    @field_validator("tool_categories", "knowledge_bases", "skills", mode="before")
    @classmethod
    def parse_stringified_lists(cls, v: Any) -> Any:
        if isinstance(v, str):
            parsed = ensure_list(v)
            if parsed is not None:
                return parsed
        return v


class CreateAgentToolResult(BaseModel):
    """Result from creating a new agent."""

    agent_id: int = Field(description="The ID of the created agent")
    agent_name: str = Field(description="The name of the created agent")
    tool_name: str = Field(
        description="The tool name that can be used to call this agent"
    )
    markdown_link: str = Field(
        description="Markdown link to the agent (e.g., '[Agent Name](agent://123)')"
    )
    status: str = Field(description="Creation status")
    message: str = Field(description="Detailed message about the created agent")
    tool_categories: Optional[list[str]] = _STORED_TOOL_CATEGORIES_FIELD


class UpdateAgentToolArgs(BaseModel):
    """Arguments for updating an existing agent."""

    agent_id: int = Field(description="ID of the agent to update")
    name: Optional[str] = Field(
        default=None, description="New name for the agent (optional)"
    )
    description: Optional[str] = Field(
        default=None,
        description="New description of when to use this agent (optional)",
    )
    instructions: Optional[str] = Field(
        default=None,
        description="New system instructions/prompt for the agent (optional)",
    )
    tool_categories: Optional[list[str]] = Field(
        default=None,
        description="New list of tool categories to allow (optional). If None, existing value is kept",
    )
    knowledge_bases: Optional[list[str]] = Field(
        default=None,
        description="New list of knowledge base IDs or names to associate with this agent. (optional). If None, existing value is kept",
    )
    skills: Optional[list[str]] = Field(
        default=None,
        description="New list of skill names to allow (optional). If None, existing value is kept",
    )
    execution_mode: Optional[str] = Field(
        default=None,
        description="New execution mode for the agent: 'flash', 'balanced', 'think', or 'auto'.",
    )

    @field_validator("tool_categories", "knowledge_bases", "skills", mode="before")
    @classmethod
    def parse_stringified_lists(cls, v: Any) -> Any:
        if isinstance(v, str):
            parsed = ensure_list(v)
            if parsed is not None:
                return parsed
        return v


class BuilderPageAgent:
    """The agent the agent builder page has open, as one builder connection knows it.

    All writes go through ``follow``; ``follow_created`` calls it only when no
    agent is open. The builder chat calls ``follow`` with the page's agent id
    at the start of every message. When the page has no agent open and
    ``create_agent`` succeeds, the page enters the new agent, so
    ``follow_created`` makes that agent the open one for the rest of the turn.
    This holds because the page does not run the user's own Create while a
    turn is running. Nothing else changes it: an update of some other agent
    never moves it. Anything that is not a positive ``int`` (``bool``
    included) means no agent.
    """

    def __init__(self) -> None:
        self._agent_id: int | None = None

    @property
    def agent_id(self) -> int | None:
        return self._agent_id

    def follow(self, agent_id: Any) -> None:
        self._agent_id = (
            agent_id
            if isinstance(agent_id, int)
            and not isinstance(agent_id, bool)
            and agent_id > 0
            else None
        )

    def follow_created(self, agent_id: int) -> None:
        if self._agent_id is None:
            self.follow(agent_id)


class UpdateAgentToolResult(BaseModel):
    """Result from updating an agent."""

    agent_id: int = Field(description="The ID of the updated agent")
    agent_name: str = Field(description="The name of the updated agent")
    tool_name: str = Field(
        description="The tool name that can be used to call this agent"
    )
    markdown_link: str = Field(
        description="Markdown link to the agent (e.g., '[Agent Name](agent://123)')"
    )
    status: str = Field(
        description=(
            "Update status: 'success' (saved), 'proposed' (placed in the agent "
            "builder's editor for the agent the user has open; NOT saved until "
            "the user clicks Update), or 'error'"
        )
    )
    message: str = Field(description="Detailed message about the updated agent")
    tool_categories: Optional[list[str]] = Field(
        default=None,
        description=(
            "Stored non-connector tool categories; only meaningful when status is "
            "``success`` or ``proposed`` (on ``proposed``, the categories placed in "
            "the editor). ``null`` means unconfigured (every default tool)."
        ),
    )
    proposed: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Only with status 'proposed': the validated, normalised values "
            "(name, description, instructions, knowledge_bases, skills, "
            "execution_mode, tool_categories) that were placed in the editor. "
            "Only the fields that were given are present."
        ),
    )


class ListAgentsToolArgs(BaseModel):
    """Arguments for listing agents."""

    status_filter: Optional[str] = Field(
        default=None,
        description="Filter by agent status: 'draft', 'published', or 'archived'. If None, shows all agents",
    )


class AgentInfo(BaseModel):
    """Information about a single agent."""

    agent_id: int = Field(description="Agent ID")
    name: str = Field(description="Agent name")
    description: str = Field(description="Agent description")
    status: str = Field(description="Agent status: draft, published, or archived")
    tool_name: str = Field(description="Tool name to call this agent")
    markdown_link: str = Field(description="Markdown link to the agent")
    execution_mode: str = Field(
        description="Execution mode: flash, balanced, think, or auto"
    )
    knowledge_bases: Optional[list[str]] = Field(
        default=None, description="Associated knowledge bases"
    )
    tool_categories: Optional[list[str]] = Field(
        default=None, description="Allowed tool categories"
    )
    skills: Optional[list[str]] = Field(default=None, description="Allowed skills")


class ListAgentsToolResult(BaseModel):
    """Result from listing agents."""

    agents: list[AgentInfo] = Field(description="List of agents")
    total_count: int = Field(description="Total number of agents")
    status: str = Field(description="List status")
    message: str = Field(description="Detailed message")


class AgentToolArgs(BaseModel):
    """Arguments for agent tool."""

    task: str = Field(description="The task to delegate to the agent")


class AgentToolResult(BaseModel):
    """Declared return shape of ``AgentTool``.

    ``response``/``file_outputs`` are the happy-path fields and the only ones
    this model is ever constructed with. The classification fields document
    the classified-failure envelope: those returns are hand-built dicts
    (``_classified_failure`` is the constructor of record), never instances
    of this model, but ``return_type()`` is the tool's declared output
    contract — a consumer that model-validates and re-dumps a tool result
    must not be able to strip the classification keys and leave a bare
    ``response`` that ``tool_result_succeeded`` reads as a success. They stay
    ``None`` on the happy path and are dropped by
    ``model_dump(exclude_none=True)``.
    """

    response: str = Field(description="The agent's response")
    file_outputs: Optional[list[dict[str, Any]]] = Field(
        default=None, description="Files generated by the delegated agent"
    )
    success: Optional[bool] = Field(
        default=None, description="Whether the delegated execution succeeded"
    )
    is_error: Optional[bool] = Field(
        default=None, description="Whether the result represents an error"
    )
    status: Optional[str] = Field(
        default=None, description="Delegated execution status classification"
    )
    failure_code: Optional[str] = Field(
        default=None, description="Allowlisted public tool failure classification"
    )
    error: Optional[str] = Field(
        default=None, description="Public-safe failure message when available"
    )
    output: Optional[str] = Field(
        default=None, description="Model-facing text when execution did not succeed"
    )


class ListAvailableSkillsArgs(BaseModel):
    query: Optional[str] = Field(
        default=None, description="Optional search query to filter skills"
    )


class ListAvailableSkillsResult(BaseModel):
    skills: list[str] = Field(description="List of available skill names")


class ListAvailableSkillsTool(AbstractBaseTool):
    """Tool for listing available skills."""

    category: ToolCategory = ToolCategory.AGENT

    def __init__(
        self,
        db: Any = None,
        user_id: Optional[int] = None,
        task_id: Optional[str] = None,
        workspace_base_dir: Optional[str] = None,
    ):
        self._visibility = ToolVisibility.PUBLIC

    @property
    def name(self) -> str:
        return "list_available_skills"

    @property
    def description(self) -> str:
        return "List all available skills that can be assigned to an agent."

    def args_type(self) -> Type[BaseModel]:
        return ListAvailableSkillsArgs

    def return_type(self) -> Type[BaseModel]:
        return ListAvailableSkillsResult

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        raise NotImplementedError("Only supports async execution.")

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        import os

        skills_dir = os.path.join(
            os.path.dirname(__file__), "../../../../skills/builtin"
        )
        available_skills = []
        if os.path.exists(skills_dir):
            for skill_dir in os.listdir(skills_dir):
                skill_path = os.path.join(skills_dir, skill_dir)
                if os.path.isdir(skill_path):
                    available_skills.append(skill_dir)
        return ListAvailableSkillsResult(skills=available_skills).model_dump()


class ListToolCategoriesArgs(BaseModel):
    query: Optional[str] = Field(
        default=None, description="Optional search query to filter categories"
    )


class ListToolCategoriesResult(BaseModel):
    categories: list[str] = Field(description="List of available tool categories")


class ListToolCategoriesTool(AbstractBaseTool):
    """Tool for listing available tool categories."""

    category: ToolCategory = ToolCategory.AGENT

    def __init__(
        self,
        db: Any = None,
        user_id: Optional[int] = None,
        task_id: Optional[str] = None,
        workspace_base_dir: Optional[str] = None,
    ):
        self._visibility = ToolVisibility.PUBLIC

    @property
    def name(self) -> str:
        return "list_tool_categories"

    @property
    def description(self) -> str:
        return "List all available tool categories that can be assigned to an agent."

    def args_type(self) -> Type[BaseModel]:
        return ListToolCategoriesArgs

    def return_type(self) -> Type[BaseModel]:
        return ListToolCategoriesResult

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        raise NotImplementedError("Only supports async execution.")

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        return ListToolCategoriesResult(
            categories=_assignable_tool_categories()
        ).model_dump()


class CreateAgentTool(AbstractBaseTool):
    """
    Tool for creating a new draft agent during task execution.

    This allows agents to dynamically create new agents with specific capabilities
    by defining their name, instructions, and allowed tools/skills.
    """

    # Agent tools belong to the AGENT category
    category: ToolCategory = ToolCategory.AGENT

    def __init__(
        self,
        session_factory: Any,
        user_id: int,
        task_id: Optional[str] = None,
        workspace_base_dir: Optional[str] = None,
        page_agent: Optional[BuilderPageAgent] = None,
    ):
        """
        Initialize the create agent tool.

        Args:
            session_factory: Callable that returns a new SQLAlchemy session; a
                fresh session is opened per call and closed in ``finally``.
            user_id: User ID for ownership and model access
            task_id: Task ID for context
            workspace_base_dir: Base directory for workspace files
            page_agent: The agent builder page this tool serves, or ``None``
                outside the builder.
        """
        self._session_factory = session_factory
        self._user_id = user_id
        self._task_id = task_id
        if workspace_base_dir is None:
            workspace_base_dir = str(get_uploads_dir())
        self._workspace_base_dir = workspace_base_dir
        self._page_agent = page_agent
        self._visibility = ToolVisibility.PUBLIC

    @property
    def name(self) -> str:
        """Tool name."""
        return "create_agent"

    @property
    def description(self) -> str:
        """Tool description."""
        # Get available skills (from builtin skills directory)
        import os

        skills_dir = os.path.join(
            os.path.dirname(__file__), "../../../../skills/builtin"
        )
        available_skills = []
        if os.path.exists(skills_dir):
            for skill_dir in os.listdir(skills_dir):
                skill_path = os.path.join(skills_dir, skill_dir)
                if os.path.isdir(skill_path):
                    available_skills.append(skill_dir)

        skills_list = ", ".join(available_skills) if available_skills else "none"
        categories_list = ", ".join(_assignable_tool_categories())

        return (
            "Create a new agent with specific capabilities during task execution. "
            "The agent will be created in DRAFT status and can be called immediately using the returned tool name.\n\n"
            "Parameters:\n"
            "- name: A short, descriptive name for the agent (e.g., 'researcher', 'data_analyzer')\n"
            "- description: IMPORTANT - Clear description of when to use this agent (e.g., 'Use this agent for data analysis tasks involving CSV files'). This helps users understand the agent's purpose. Write this in the same natural language as the current output language policy unless the user explicitly asks for another language.\n"
            f"- tool_categories (optional): Available categories: {categories_list}\n"
            f"  Example: ['file', 'knowledge', 'basic_tools']\n"
            "  Any other value, including a connector ('mcp' or 'mcp:<server>'), rejects "
            "the whole call; the user manages connectors in the agent builder.\n"
            f"- knowledge_bases (optional): List of knowledge base names or IDs to link to this agent.\n"
            "  Only pass knowledge bases that already exist and are visible. "
            "If the requested knowledge base is missing, ask the user for a URL, "
            "file upload, or existing knowledge base choice before calling this tool.\n"
            f"- skills (optional): Available skills: {skills_list}\n"
            f"  Example: ['presentation-generator', 'evidence-based-rag']\n"
            "- instructions: System prompt/instructions defining the agent's behavior and expertise. Write persisted user-facing prose in the same natural language as the current output language policy unless the user explicitly asks for another language. Do not inherit another language from DAG step text, dependency results, tool results, source documents, retrieved memories, examples, or earlier turns.\n"
            "- execution_mode (optional): 'flash', 'balanced' (default), 'think', or 'auto'\n\n"
            "Returns:\n"
            "- agent_id: Database ID of the created agent\n"
            "- agent_name: Name of the agent\n"
            "- tool_name: Tool name that can be used to call this agent\n"
            "- markdown_link: Markdown link in format [Agent Name](agent://agent_id) - USE THIS FORMAT in your response\n"
            "- status: 'success' or 'error'\n"
            "- message: Detailed information about the created agent\n"
            "- tool_categories: On success, the non-connector categories stored "
            "(null = unconfigured, every default tool; [] = zero tools)\n\n"
            "IMPORTANT: Always include the markdown_link in your response when creating an agent successfully. "
            "Use the format: [Agent Name](agent://agent_id). Use plain link syntax only — "
            "NEVER image syntax like ![name](agent://id); agent:// cannot render as an image."
        )

    @property
    def tags(self) -> list[str]:
        """Tool tags."""
        return ["agent", "create"]

    def args_type(self) -> Type[BaseModel]:
        """Argument type."""
        return CreateAgentToolArgs

    def return_type(self) -> Type[BaseModel]:
        """Return type."""
        return CreateAgentToolResult

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        """Sync execution not supported."""
        raise NotImplementedError("CreateAgentTool only supports async execution.")

    def _build_name_candidate(self, base_name: str, suffix: str) -> str:
        clean_base = base_name.strip()
        if not suffix:
            return clean_base[:MAX_AGENT_NAME_LENGTH].rstrip()

        max_base_length = max(MAX_AGENT_NAME_LENGTH - len(suffix), 0)
        truncated_base = clean_base[:max_base_length].rstrip()
        if truncated_base:
            return f"{truncated_base}{suffix}"
        return suffix.strip()[:MAX_AGENT_NAME_LENGTH]

    def _resolve_available_agent_name(
        self, requested_name: str, db: Any
    ) -> tuple[str, Optional[str]]:
        from .....web.models.agent import Agent
        from .....web.services.agent_team_scope import (
            get_agent_team_scope,
            owned_agent_clause,
        )

        normalized_name = requested_name.strip()[:MAX_AGENT_NAME_LENGTH].rstrip()

        existing_names = {
            name
            for (name,) in db.query(Agent.name)
            .filter(
                owned_agent_clause(
                    self._user_id, get_agent_team_scope(db, self._user_id)
                )
            )
            .all()
        }

        if normalized_name not in existing_names:
            return normalized_name, None

        preferred_suffixes = [" Assistant", " V2", " Bot", " Workspace"]
        seen_candidates = {normalized_name}

        for suffix in preferred_suffixes:
            candidate = self._build_name_candidate(normalized_name, suffix)
            if candidate not in seen_candidates and candidate not in existing_names:
                return candidate, normalized_name
            seen_candidates.add(candidate)

        for index in range(2, 1000):
            candidate = self._build_name_candidate(normalized_name, f" {index}")
            if candidate not in seen_candidates and candidate not in existing_names:
                return candidate, normalized_name
            seen_candidates.add(candidate)

        fallback_candidate = self._build_name_candidate(
            normalized_name, f" {uuid4().hex[:8]}"
        )
        return fallback_candidate, normalized_name

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        """Create a new agent with the given configuration."""
        from .....web.models.agent import AgentStatus
        from .....web.models.user import UserDefaultModel, UserModel
        from .db_session import tool_session_scope

        with tool_session_scope(self._session_factory) as db:
            try:
                agent_name = args.get("name", "").strip()
                agent_description = args.get("description", "").strip()
                instructions = args.get("instructions", "").strip()

                if not agent_name:
                    return CreateAgentToolResult(
                        agent_id=0,
                        agent_name="",
                        tool_name="",
                        markdown_link="",
                        status="error",
                        message="Error: Agent name is required",
                    ).model_dump()

                if not agent_description:
                    return CreateAgentToolResult(
                        agent_id=0,
                        agent_name="",
                        tool_name="",
                        markdown_link="",
                        status="error",
                        message="Error: Agent description is required. Please describe when to use this agent.",
                    ).model_dump()

                if not instructions:
                    return CreateAgentToolResult(
                        agent_id=0,
                        agent_name="",
                        tool_name="",
                        markdown_link="",
                        status="error",
                        message="Error: Agent instructions are required",
                    ).model_dump()

                # ``is not None``, not truthiness: ``[]`` is the zero-tool agent, and
                # a falsy malformed value must be refused, not persisted as NULL.
                requested_categories = args.get("tool_categories")
                tool_categories: list[str] | None = None
                if requested_categories is not None:
                    try:
                        tool_categories = resolve_llm_tool_categories(
                            requested_categories, _BUILDER_CONNECTOR_ERROR
                        )
                    except ValueError as exc:
                        return CreateAgentToolResult(
                            agent_id=0,
                            agent_name="",
                            tool_name="",
                            markdown_link="",
                            status="error",
                            message=f"Error: {exc}",
                        ).model_dump()

                requested_agent_name = agent_name
                agent_name, auto_renamed_from = self._resolve_available_agent_name(
                    requested_agent_name, db
                )

                # Get user's default model configuration
                from .....web.models.model import Model as DBModel

                user_defaults = (
                    db.query(UserDefaultModel)
                    .join(DBModel, UserDefaultModel.model_id == DBModel.id)
                    .filter(
                        UserDefaultModel.user_id == self._user_id,
                        DBModel.is_active,
                    )
                    .all()
                )

                # Prepare models configuration
                models_config = {}
                for default in user_defaults:
                    if default.config_type in [
                        "general",
                        "small_fast",
                        "visual",
                        "compact",
                    ]:
                        if default.model:
                            try:
                                if not _is_model_visible_to_user(
                                    db, default.model.id, self._user_id
                                ):
                                    continue
                            except Exception:
                                pass
                        models_config[default.config_type] = default.model_id

                missing_types = [
                    t
                    for t in ["general", "small_fast", "visual", "compact"]
                    if t not in models_config
                ]
                if missing_types:
                    # Fill missing with visible users' shared defaults
                    visible_ids = _get_visible_user_ids(db, self._user_id)
                    admin_defaults = (
                        db.query(UserDefaultModel)
                        .join(
                            UserModel, UserDefaultModel.model_id == UserModel.model_id
                        )
                        .filter(
                            UserDefaultModel.config_type.in_(missing_types),
                            UserModel.is_shared.is_(True),
                            UserDefaultModel.user_id.in_(visible_ids),
                        )
                        .all()
                    )
                    for admin_default in admin_defaults:
                        if admin_default.config_type not in models_config:
                            models_config[admin_default.config_type] = (
                                admin_default.model_id
                            )

                execution_mode = args.get("execution_mode", "balanced")
                if execution_mode not in ["flash", "balanced", "think", "auto"]:
                    execution_mode = "balanced"

                knowledge_bases = ensure_list(args.get("knowledge_bases"))
                missing_kbs = await _missing_knowledge_bases_for_user(
                    knowledge_bases, db, self._user_id
                )
                if missing_kbs:
                    return CreateAgentToolResult(
                        agent_id=0,
                        agent_name="",
                        tool_name="",
                        markdown_link="",
                        status="error",
                        message=(
                            "Error: Knowledge base(s) not found or not visible to this user: "
                            + ", ".join(missing_kbs)
                        ),
                    ).model_dump()

                agent = AgentStore(db).create_agent(
                    user_id=self._user_id,
                    name=agent_name,
                    description=agent_description,
                    instructions=instructions,
                    execution_mode=execution_mode,
                    models=models_config if models_config else None,
                    knowledge_bases=knowledge_bases,
                    skills=ensure_list(args.get("skills")),
                    tool_categories=tool_categories,
                    status=AgentStatus.DRAFT,  # Create as DRAFT, not PUBLISHED
                    suggested_prompts=[],
                    actor=ConfigActor.user(self._user_id, entry_point="builder_tool"),
                )

                # Generate the tool name and markdown link
                tool_name = gen_agent_tool_name(agent.id, agent.name)
                markdown_link = f"[{agent_name}](agent://{agent.id})"

                rename_note = ""
                if auto_renamed_from:
                    rename_note = (
                        f"**Auto-renamed:** Requested name '{auto_renamed_from}' was already in use, "
                        f"so the agent was created as '{agent_name}'.\n\n"
                    )

                logger.info(
                    f"Created DRAFT agent '{agent_name}' (ID: {agent.id}) for user {self._user_id}"
                )

                if self._page_agent is not None:
                    self._page_agent.follow_created(int(agent.id))

                return CreateAgentToolResult(
                    agent_id=agent.id,
                    agent_name=agent_name,
                    tool_name=tool_name,
                    markdown_link=markdown_link,
                    status="success",
                    tool_categories=tool_categories,
                    message=(
                        f"✅ Agent created successfully\n\n"
                        f"{rename_note}"
                        f"**Agent Details:**\n"
                        f"- Agent ID: {agent.id}\n"
                        f"- Agent Name: {agent_name}\n"
                        f"- Tool Name: {tool_name}\n"
                        f"- Status: DRAFT (unpublished)\n\n"
                        f"**How to use this agent:**\n"
                        f"Include this link in your response: {markdown_link}\n"
                        f"Or use the tool: {tool_name}\n\n"
                        f"*The agent is ready to use and will be displayed as a clickable card.*"
                    ),
                ).model_dump()

            except Exception as e:
                error_msg = f"Error creating agent: {str(e)}"
                logger.error(error_msg, exc_info=True)
                return CreateAgentToolResult(
                    agent_id=0,
                    agent_name="",
                    tool_name="",
                    markdown_link="",
                    status="error",
                    message=error_msg,
                ).model_dump()


class UpdateAgentTool(AbstractBaseTool):
    """
    Tool for updating an existing agent during task execution.

    This allows agents to dynamically update agents with specific capabilities
    by modifying their name, description, instructions, and allowed tools/skills.
    """

    # Agent tools belong to the AGENT category
    category: ToolCategory = ToolCategory.AGENT

    def __init__(
        self,
        session_factory: Any,
        user_id: int,
        task_id: Optional[str] = None,
        workspace_base_dir: Optional[str] = None,
        page_agent: Optional[BuilderPageAgent] = None,
    ):
        """
        Initialize the update agent tool.

        Args:
            session_factory: Callable that returns a new SQLAlchemy session; a
                fresh session is opened per call and closed in ``finally``.
            user_id: User ID for ownership and access control
            task_id: Task ID for context
            workspace_base_dir: Base directory for workspace files
            page_agent: The agent builder page this tool serves, or ``None``
                outside the builder. An update of the agent the page has open
                is placed in the editor instead of being saved.
        """
        self._session_factory = session_factory
        self._user_id = user_id
        self._task_id = task_id
        if workspace_base_dir is None:
            workspace_base_dir = str(get_uploads_dir())
        self._workspace_base_dir = workspace_base_dir
        self._page_agent = page_agent
        self._visibility = ToolVisibility.PUBLIC

    @property
    def name(self) -> str:
        """Tool name."""
        return "update_agent"

    @property
    def description(self) -> str:
        """Tool description."""
        # Get available skills (from builtin skills directory)
        import os

        skills_dir = os.path.join(
            os.path.dirname(__file__), "../../../../skills/builtin"
        )
        available_skills = []
        if os.path.exists(skills_dir):
            for skill_dir in os.listdir(skills_dir):
                skill_path = os.path.join(skills_dir, skill_dir)
                if os.path.isdir(skill_path):
                    available_skills.append(skill_dir)

        skills_list = ", ".join(available_skills) if available_skills else "none"
        categories_list = ", ".join(_assignable_tool_categories())

        return (
            "Update an existing agent with specific capabilities during task execution. "
            "In the agent builder, an update of the agent the user has open is placed "
            "in the editor and not saved; the user saves it with Update. "
            "DRAFT and PUBLISHED agents can both be updated; the agent keeps its current status.\n\n"
            "Parameters:\n"
            "- agent_id: The ID of the agent to update (required)\n"
            "- name (optional): New name for the agent\n"
            "- description (optional): New description of when to use this agent\n"
            f"- tool_categories (optional): Available categories: {categories_list}\n"
            f"  Example: ['file', 'knowledge', 'basic_tools']\n"
            "  Replaces the agent's non-connector categories; any other value, including a "
            "connector ('mcp' or 'mcp:<server>'), rejects the whole call. The user manages "
            "connectors in the agent builder and they are kept automatically; do not pass them.\n"
            f"- knowledge_bases (optional): New list of knowledge base names or IDs to link to this agent.\n"
            "  Only pass knowledge bases that already exist and are visible. "
            "If the requested knowledge base is missing, ask the user for a URL, "
            "file upload, or existing knowledge base choice before calling this tool.\n"
            f"- skills (optional): Available skills: {skills_list}\n"
            f"  Example: ['presentation-generator', 'evidence-based-rag']\n"
            "- instructions (optional): New system prompt/instructions defining the agent's behavior\n"
            "- execution_mode (optional): 'flash', 'balanced', 'think', or 'auto'\n\n"
            "Returns:\n"
            "- agent_id: Database ID of the updated agent\n"
            "- agent_name: Name of the agent\n"
            "- tool_name: Tool name that can be used to call this agent\n"
            "- markdown_link: Markdown link in format [Agent Name](agent://agent_id)\n"
            "- status: 'success' (saved), 'proposed' (placed in the agent builder's "
            "editor, NOT saved; do not retry, ask the user to click Update), or 'error'\n"
            "- message: Detailed information about the updated agent\n"
            "- tool_categories: On success, the non-connector categories stored; "
            "on 'proposed', the categories placed in the editor "
            "(null = unconfigured, every default tool)\n\n"
            "IMPORTANT: Updating a PUBLISHED agent does not unpublish it. "
            "It remains PUBLISHED with the updated configuration."
        )

    @property
    def tags(self) -> list[str]:
        """Tool tags."""
        return ["agent", "update"]

    def args_type(self) -> Type[BaseModel]:
        """Argument type."""
        return UpdateAgentToolArgs

    def return_type(self) -> Type[BaseModel]:
        """Return type."""
        return UpdateAgentToolResult

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        """Sync execution not supported."""
        raise NotImplementedError("UpdateAgentTool only supports async execution.")

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        """Update an existing agent with the given configuration."""
        from .....web.models.agent import Agent, AgentStatus
        from .db_session import tool_session_scope

        with tool_session_scope(self._session_factory) as db:
            try:
                agent_id = args.get("agent_id")

                if not agent_id:
                    return UpdateAgentToolResult(
                        agent_id=0,
                        agent_name="",
                        tool_name="",
                        markdown_link="",
                        status="error",
                        message="Error: Agent ID is required",
                    ).model_dump()

                # Find the agent
                query = db.query(Agent).filter(Agent.id == agent_id)
                query = _apply_owned_agent_tool_filters(
                    query,
                    Agent,
                    user_id=self._user_id,
                    db=db,
                )
                agent = query.first()

                if not agent:
                    return UpdateAgentToolResult(
                        agent_id=0,
                        agent_name="",
                        tool_name="",
                        markdown_link="",
                        status="error",
                        message=f"Error: Agent with ID {agent_id} not found",
                    ).model_dump()

                if agent.status == AgentStatus.ARCHIVED:
                    return UpdateAgentToolResult(
                        agent_id=agent_id,
                        agent_name=agent.name,
                        tool_name=gen_agent_tool_name(agent.id, agent.name),
                        markdown_link=f"[{agent.name}](agent://{agent.id})",
                        status="error",
                        message=(
                            "Error: Archived agents cannot be updated. "
                            f"This agent is {agent.status.value.upper()}."
                        ),
                    ).model_dump()

                requested_categories = args.get("tool_categories")
                model_categories: list[str] | None = None
                if requested_categories is not None:
                    try:
                        model_categories = resolve_llm_tool_categories(
                            requested_categories, _BUILDER_CONNECTOR_ERROR
                        )
                    except ValueError as exc:
                        return UpdateAgentToolResult(
                            agent_id=0,
                            agent_name="",
                            tool_name="",
                            markdown_link="",
                            status="error",
                            message=f"Error: {exc}",
                        ).model_dump()

                # Track changes
                changes = []
                updates: dict[str, Any] = {}

                # Update name if provided
                new_name = args.get("name", "").strip() if args.get("name") else None
                if new_name:
                    # Check for duplicate name (exclude current agent)
                    existing = _apply_owned_agent_tool_filters(
                        db.query(Agent).filter(
                            Agent.name == new_name,
                            Agent.id != agent_id,
                        ),
                        Agent,
                        user_id=self._user_id,
                        db=db,
                    ).first()
                    if existing:
                        return UpdateAgentToolResult(
                            agent_id=0,
                            agent_name="",
                            tool_name="",
                            markdown_link="",
                            status="error",
                            message=f"Error: Agent with name '{new_name}' already exists",
                        ).model_dump()
                    updates["name"] = new_name
                    changes.append(f"name → '{new_name}'")

                # Update description if provided
                new_description = (
                    args.get("description", "").strip()
                    if args.get("description")
                    else None
                )
                if new_description:
                    updates["description"] = new_description
                    changes.append("description updated")

                # Update instructions if provided
                new_instructions = (
                    args.get("instructions", "").strip()
                    if args.get("instructions")
                    else None
                )
                if new_instructions:
                    updates["instructions"] = new_instructions
                    changes.append("instructions updated")

                if model_categories is not None:
                    changes.append(f"tool_categories → {model_categories}")

                # Update knowledge_bases if provided
                new_knowledge_bases = ensure_list(args.get("knowledge_bases"))
                if new_knowledge_bases is not None:
                    missing_kbs = await _missing_knowledge_bases_for_user(
                        new_knowledge_bases, db, self._user_id
                    )
                    if missing_kbs:
                        return UpdateAgentToolResult(
                            agent_id=0,
                            agent_name="",
                            tool_name="",
                            markdown_link="",
                            status="error",
                            message=(
                                "Error: Knowledge base(s) not found or not visible to this user: "
                                + ", ".join(missing_kbs)
                            ),
                        ).model_dump()
                    updates["knowledge_bases"] = new_knowledge_bases
                    changes.append(f"knowledge_bases → {new_knowledge_bases}")

                # Update skills if provided
                new_skills = ensure_list(args.get("skills"))
                if new_skills is not None:
                    updates["skills"] = new_skills
                    changes.append(f"skills → {new_skills}")

                # Update execution_mode if provided
                new_execution_mode = args.get("execution_mode")
                if new_execution_mode in ["flash", "balanced", "think", "auto"]:
                    updates["execution_mode"] = new_execution_mode
                    changes.append(f"execution_mode → {new_execution_mode}")

                # Check if there were any changes
                if not changes:
                    return UpdateAgentToolResult(
                        agent_id=agent_id,
                        agent_name=agent.name,
                        tool_name=gen_agent_tool_name(agent.id, agent.name),
                        markdown_link=f"[{agent.name}](agent://{agent.id})",
                        status="success",
                        tool_categories=without_connector_categories(
                            agent.tool_categories
                        ),
                        message=f"ℹ️ No updates were made to agent '{agent.name}' (ID: {agent_id}). "
                        f"Status: {agent.status.value.upper()}. "
                        f"All fields were the same or no values were provided.",
                    ).model_dump()

                # The agent open in the builder is edited through the form: the
                # values were validated above, but nothing is written and no
                # row is locked. The user saves them with Update.
                if self._page_agent is not None and self._page_agent.agent_id == int(
                    agent_id
                ):
                    proposed = dict(updates)
                    if model_categories is not None:
                        proposed["tool_categories"] = model_categories
                    return UpdateAgentToolResult(
                        agent_id=agent.id,
                        agent_name=str(agent.name),
                        tool_name=gen_agent_tool_name(agent.id, agent.name),
                        markdown_link=f"[{agent.name}](agent://{agent.id})",
                        status="proposed",
                        proposed=proposed,
                        tool_categories=(
                            model_categories
                            if model_categories is not None
                            else without_connector_categories(agent.tool_categories)
                        ),
                        message=(
                            "The changes are in the agent editor and are NOT saved. "
                            "The user saves them with the Update button. Do not call "
                            "update_agent again for these changes, do not tell the "
                            "user the agent is saved or ready to use, and do not "
                            "attach a link to this agent as a next step; ask the user "
                            "to review the editor and click Update.\n\n"
                            "**Changes placed in the editor:**\n"
                            + "\n".join(f"- {change}" for change in changes)
                        ),
                    ).model_dump()

                connector_note = ""
                if model_categories is not None:
                    # Re-read and lock after the awaits above: a builder save may
                    # have changed the connectors meanwhile.
                    db.refresh(agent, with_for_update=True)
                    connectors = list(
                        dict.fromkeys(
                            c
                            for c in ensure_list(agent.tool_categories) or []
                            if _is_connector_category(c)
                        )
                    )
                    updates["tool_categories"] = model_categories + connectors
                    if connectors:
                        connector_note = (
                            "\n\nThe agent's connectors were left unchanged; "
                            "the user manages them in the agent builder."
                        )

                try:
                    updated = AgentStore(db).update_agent_fields(
                        self._user_id,
                        agent_id,
                        updates,
                        actor=ConfigActor.user(
                            self._user_id, entry_point="builder_tool"
                        ),
                    )
                except UnsharedConnectorsError as exc:
                    missing = [
                        c for c in exc.connectors if c.get("reason") == "unresolved"
                    ]
                    unshared = [c for c in exc.connectors if c not in missing]
                    problems = [
                        f"{label}: {', '.join(str(c['name']) for c in found)}"
                        for label, found in (
                            ("not shared with the team", unshared),
                            ("not found", missing),
                        )
                        if found
                    ]
                    fix = (
                        "it grants every MCP server ('mcp'), so the user must share "
                        "these or change that grant"
                        if "mcp" in updates["tool_categories"]
                        else "the user must share or remove them"
                    )
                    return UpdateAgentToolResult(
                        agent_id=0,
                        agent_name="",
                        tool_name="",
                        markdown_link="",
                        status="error",
                        message=(
                            f"Error: this team agent's connectors are {'; '.join(problems)}. "
                            f"Nothing was saved: {fix} in the agent builder. Retry "
                            "without tool_categories to save the other fields."
                        ),
                    ).model_dump()

                if updated is None:
                    # Deleted, or no longer manageable by this user, since
                    # the read above; nothing was written.
                    return UpdateAgentToolResult(
                        agent_id=0,
                        agent_name="",
                        tool_name="",
                        markdown_link="",
                        status="error",
                        message=f"Error: Agent with ID {agent_id} not found",
                    ).model_dump()
                agent = updated

                # Generate the tool name and markdown link
                agent_name = str(agent.name)
                tool_name = gen_agent_tool_name(agent.id, agent.name)
                markdown_link = f"[{agent_name}](agent://{agent.id})"

                logger.info(
                    f"Updated {agent.status.value.upper()} agent '{agent_name}' (ID: {agent.id}) for user {self._user_id}: {', '.join(changes)}"
                )

                return UpdateAgentToolResult(
                    agent_id=agent.id,
                    agent_name=agent_name,
                    tool_name=tool_name,
                    markdown_link=markdown_link,
                    status="success",
                    tool_categories=without_connector_categories(agent.tool_categories),
                    message=(
                        f"✅ Agent updated successfully\n\n"
                        f"**Agent Details:**\n"
                        f"- Agent ID: {agent.id}\n"
                        f"- Agent Name: {agent.name}\n"
                        f"- Tool Name: {tool_name}\n"
                        f"- Status: {agent.status.value.upper()}\n\n"
                        f"**Changes Applied:**\n"
                        + "\n".join(f"- {change}" for change in changes)
                        + connector_note
                        + f"\n\n**How to use this agent:**\n"
                        f"Include this link in your response: {markdown_link}\n"
                        f"Or use the tool: {tool_name}\n\n"
                        f"*The agent keeps its current publication status and will reflect the updated changes on next execution.*"
                    ),
                ).model_dump()

            except Exception as e:
                error_msg = f"Error updating agent: {str(e)}"
                logger.error(error_msg, exc_info=True)
                return UpdateAgentToolResult(
                    agent_id=0,
                    agent_name="",
                    tool_name="",
                    markdown_link="",
                    status="error",
                    message=error_msg,
                ).model_dump()


class ListAgentsTool(AbstractBaseTool):
    """
    Tool for listing all agents belonging to the current user.

    This allows users to see all their agents, their status, and get agent IDs
    for use with other agent management tools.
    """

    # Agent tools belong to the AGENT category
    category: ToolCategory = ToolCategory.AGENT

    def __init__(
        self,
        session_factory: Any,
        user_id: int,
        task_id: Optional[str] = None,
        workspace_base_dir: Optional[str] = None,
    ):
        """
        Initialize the list agents tool.

        Args:
            session_factory: Callable that returns a new database session per call
            user_id: User ID for filtering user's agents
            task_id: Task ID for context
            workspace_base_dir: Base directory for workspace files
        """
        self._session_factory = session_factory
        self._user_id = user_id
        self._task_id = task_id
        if workspace_base_dir is None:
            workspace_base_dir = str(get_uploads_dir())
        self._workspace_base_dir = workspace_base_dir
        self._visibility = ToolVisibility.PUBLIC

    @property
    def name(self) -> str:
        """Tool name."""
        return "list_agents"

    @property
    def description(self) -> str:
        """Tool description."""
        return (
            "List all agents belonging to the current user with their details.\n\n"
            "Parameters:\n"
            "- status_filter (optional): Filter by agent status: 'draft', 'published', or 'archived'. "
            "If None, shows all agents\n\n"
            "Returns:\n"
            "- agents: List of agent information including:\n"
            "  - agent_id: Database ID (use this for update_agent)\n"
            "  - name: Agent name\n"
            "  - description: When to use this agent\n"
            "  - status: draft, published, or archived\n"
            "  - tool_name: Tool name to call this agent\n"
            "  - markdown_link: Markdown link [Agent Name](agent://id)\n"
            "  - execution_mode: flash, balanced, think, or auto\n"
            "  - tool_categories: Allowed tool categories\n"
            "  - skills: Allowed skills\n"
            "- total_count: Total number of agents\n"
            "- status: 'success' or 'error'\n"
            "- message: Detailed information\n\n"
            "Use this tool to discover available agents and get agent IDs for updating agents."
        )

    @property
    def tags(self) -> list[str]:
        """Tool tags."""
        return ["agent", "list"]

    def args_type(self) -> Type[BaseModel]:
        """Argument type."""
        return ListAgentsToolArgs

    def return_type(self) -> Type[BaseModel]:
        """Return type."""
        return ListAgentsToolResult

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        """Sync execution not supported."""
        raise NotImplementedError("ListAgentsTool only supports async execution.")

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        """List all agents for the current user."""
        from .....web.models.agent import Agent
        from .db_session import tool_session_scope

        try:
            status_filter = args.get("status_filter", "").strip().lower()
            if status_filter and status_filter not in [
                "draft",
                "published",
                "archived",
            ]:
                return ListAgentsToolResult(
                    agents=[],
                    total_count=0,
                    status="error",
                    message=f"Error: Invalid status_filter '{status_filter}'. Must be 'draft', 'published', or 'archived'",
                ).model_dump()

            with tool_session_scope(self._session_factory) as db:
                # Build query
                query = _apply_owned_agent_tool_filters(
                    db.query(Agent),
                    Agent,
                    user_id=self._user_id,
                    db=db,
                )

                # Apply status filter if provided
                if status_filter:
                    query = query.filter(Agent.status == status_filter)

                # Order by status (draft first) then by name
                agents = query.order_by(Agent.status, Agent.name).all()

                # Build agent info list
                agent_infos = []
                for agent in agents:
                    tool_name = gen_agent_tool_name(agent.id, agent.name)
                    markdown_link = f"[{agent.name}](agent://{agent.id})"

                    agent_info = AgentInfo(
                        agent_id=agent.id,
                        name=agent.name,
                        description=agent.description or "No description",
                        status=agent.status.value,
                        tool_name=tool_name,
                        markdown_link=markdown_link,
                        execution_mode=agent.execution_mode or "react",
                        knowledge_bases=agent.knowledge_bases,
                        tool_categories=agent.tool_categories,
                        skills=agent.skills if agent.skills else None,
                    )
                    agent_infos.append(agent_info.model_dump())

            total_count = len(agent_infos)
            filter_msg = (
                f" (filtered by status: {status_filter})" if status_filter else ""
            )

            logger.info(
                f"Listed {total_count} agents for user {self._user_id}{filter_msg}"
            )

            return ListAgentsToolResult(
                agents=agent_infos,
                total_count=total_count,
                status="success",
                message=(
                    f"✅ Found {total_count} agent(s){filter_msg}\n\n"
                    f"*DRAFT and PUBLISHED agents can be updated using update_agent. "
                    f"All agents can be called using their tool_name.*"
                ),
            ).model_dump()

        except Exception as e:
            error_msg = f"Error listing agents: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return ListAgentsToolResult(
                agents=[],
                total_count=0,
                status="error",
                message=error_msg,
            ).model_dump()


_DELEGATION_TRACE_TEXT_LIMIT = 2000

_NESTED_WAIT_UNSUPPORTED_MESSAGE = (
    "This delegated agent paused to ask the user a question. Nested agent "
    "calls cannot forward that interactive prompt, so the delegated task "
    "could not be completed automatically."
)

_GENERIC_CHILD_FAILURE_MESSAGE = "The delegated agent did not complete successfully."

_MISSING_CHILD_OUTPUT_MESSAGE = (
    "The delegated agent reported completion without returning any usable "
    "output, so there is no answer from it to use."
)

_CHILD_NO_ANSWER_MESSAGE = (
    "The delegated agent never produced an answer, so there is no result from "
    "it to use."
)


def _child_never_answered(result: dict[str, Any]) -> bool:
    """Whether the child's pattern ended without ever producing an answer.

    ``invalid_tool_protocol`` alone is not enough: it also covers provider
    protocol errors, mixed control calls, and a non-``final_answer`` tool on a
    forced turn, all of which predate the empty-answer guard and may follow a
    child that did produce text. For those the child's own ``error`` is the
    parent's only signal, so it must survive rather than being replaced by
    "never produced an answer". ReAct marks the empty-answer case explicitly
    (``ReActPattern._invalid_tool_protocol_result``); only that maps here.
    """

    if result.get("empty_final_answer") is True:
        return True
    # ``AgentExecutionAdapter._normalize_result`` keeps the pattern's own result
    # under ``agent_result`` and lifts this marker to the top level; a raw
    # pattern result carries it at the top level too.
    agent_result = result.get("agent_result")
    return isinstance(agent_result, dict) and (
        agent_result.get("empty_final_answer") is True
    )


# Recognized, not produced, here: ``AgentExecutionAdapter._normalize_result``
# and this module's own post-run default substitute these when a run left no
# text of its own behind on the normalized fallback surface. A completed
# child whose raw output equals one of these strings answered its task; only
# the fallback surface treats them as a missing answer (see
# ``_delegated_output_is_missing``).
_MISSING_OUTPUT_PLACEHOLDERS = frozenset(
    {NO_OUTPUT_PLACEHOLDER, NO_RESPONSE_PLACEHOLDER}
)


def _classified_failure(
    message: str, failure_code: Optional[str] = None
) -> dict[str, Any]:
    """Build the shared classified tool-failure envelope.

    Key order is contract, not style: ``OutputValueFilter`` truncates dicts
    by insertion order (output_filter.py:131-142), so the classification
    keys must be inserted first for the envelope to survive a small field
    budget. Every field is built fresh; the source child result is never
    splatted in, since it carries live objects (``agent_result``,
    ``context``) that must not leak into trace data or model observation.
    """

    failure: dict[str, Any] = {
        "success": False,
        "is_error": True,
        "status": "error",
    }
    if failure_code is not None:
        failure["failure_code"] = failure_code
    failure["error"] = message
    failure["output"] = message
    failure["response"] = message
    return failure


def _delegated_output_is_missing(value: Any, *, from_fallback: bool) -> bool:
    """Return whether a delegated child's output carries no usable answer.

    Falsy and whitespace-only values mean the child left nothing behind —
    the same test ``AgentExecutionAdapter._normalize_result`` applies at
    execution_adapter.py:362 before it backfills.

    The placeholder strings are only meaningful on the normalized fallback
    surface, where the execution layers substitute them for an absent answer
    (execution_adapter.py:366). Raw pre-backfill content is the model's own
    final answer, passed through verbatim (react.py:1673, 2605-2613), so a
    child asked to reply with that exact text answered its task and must not
    be classified as missing.
    """

    if not value:
        return True
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return True
        return from_fallback and stripped in _MISSING_OUTPUT_PLACEHOLDERS
    return False


def _delegated_child_final_output(result: Mapping[str, Any]) -> tuple[Any, bool]:
    """Return the child's own final output and whether it is the fallback value.

    ``_normalize_result`` keeps the raw pattern result under
    ``agent_result`` (execution_adapter.py:375) and, when the pattern's own
    output is falsy, replaces the normalized ``output`` with the last
    non-empty assistant message (execution_adapter.py:362-363, 399-409).
    That backfill can resurrect a mid-run preamble as if it were the answer,
    so an empty final answer would otherwise read as a completed response.

    Only ``output``/``response`` are read: both are answer surfaces the
    patterns set from their final answer (react.py:2605-2613,
    auto.py:573-581, dag.py:1224-1232). ``error`` is not consulted — on a
    completed result it is a diagnostic, not an answer. Nothing else is read
    from the raw result; it also carries live objects such as ``context``.

    Results without the raw envelope — hand-built dicts, and any producer
    that does not go through the adapter — fall back to the normalized
    ``output``.

    The second element is ``True`` when the raw envelope was absent and the
    normalized ``output`` was used instead. Only that surface may be judged
    against the placeholder sentinels; raw content is a model answer.
    """

    agent_result = result.get("agent_result")
    if isinstance(agent_result, dict):
        return agent_result.get("output", agent_result.get("response")), False
    return result.get("output"), True


def _nested_mcp_refusal_reason() -> Optional[str]:
    """Why a delegated run may not materialize MCP connectors, or ``None``.

    A delegated run must not dispatch connector writes that the delegating run
    would have had to get approved. The child builds its own execution context
    and inherits no ``task_source``, so the approval gate would see an unbound
    source and pass the call straight through -- an approval bypass the model
    itself can reach, just by calling this tool with a published agent whose
    persisted selection contains ``mcp:<server>``.

    Inheriting the parent's source instead would only move the problem: the
    gate would pause the child, and a paused child is classified as an
    unsupported nested interaction (see
    :func:`_classify_delegated_child_failure`), so the approval could never be
    resumed and the host would be left holding a dangling prompt. The
    connectors are therefore refused for the child instead.

    The parent source comes from the execution identity ReAct binds around
    this very tool call -- server-owned, never model-supplied. An unbound
    parent, or a parent whose source has no registration, yields ``None`` and
    changes nothing: this is scoped to the exact case where an approval was
    actually required.
    """

    parent_call = current_tool_call_execution_context()
    parent_source = parent_call.task_source if parent_call is not None else None
    if not has_approval_gate_for_source(parent_source):
        return None
    return NESTED_DELEGATION_NOT_APPROVABLE_REASON


def _classify_delegated_child_failure(
    result: Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    """Classify a delegated child result that must not reach the parent as a success.

    Runs before the child's ``output`` is read so a paused or failed child
    body never reaches the parent disguised as a completed answer. Returns
    ``None`` when the child result should follow the normal happy path
    (including results that carry neither ``status`` nor ``success`` at all —
    that absence must be inert, not treated as failure).

    The wait check runs first and uses the shared
    ``tool_result_waits_for_user`` predicate, so a whitespace- or
    case-variant of ``waiting_for_user`` still classifies as the
    unsupported-nested-interaction failure rather than falling through to
    the generic branch.
    """
    if not isinstance(result, dict):
        return None

    status = result.get("status")

    if tool_result_waits_for_user(result):
        return _classified_failure(
            _NESTED_WAIT_UNSUPPORTED_MESSAGE,
            failure_code="unsupported_nested_interaction",
        )

    # A delivered partial answer ends the child's run, not the delegated work.
    # In particular, iteration-limit delivery must not unlock a parent step
    # as though the child completed all of its requested actions.
    if result.get("completion_outcome") in ("partial", "blocked"):
        output = result.get("output")
        message = "The delegated task did not complete."
        if isinstance(output, str) and output.strip():
            message = f"{message}\n\n{output}"
        return _classified_failure(message)

    status_is_incomplete = isinstance(status, str) and status.lower() != "completed"
    if result.get("success") is False or status_is_incomplete:
        if _child_never_answered(result):
            return _classified_failure(
                _CHILD_NO_ANSWER_MESSAGE,
                failure_code="missing_delegated_output",
            )
        error_text = result.get("error")
        output_text = result.get("output")
        if isinstance(error_text, str) and error_text:
            message = error_text
        elif isinstance(output_text, str) and output_text:
            message = output_text
        else:
            message = _GENERIC_CHILD_FAILURE_MESSAGE
        return _classified_failure(message)

    if isinstance(status, str) and status.lower() == "completed":
        final_output, from_fallback = _delegated_child_final_output(result)
        if _delegated_output_is_missing(final_output, from_fallback=from_fallback):
            return _classified_failure(
                _MISSING_CHILD_OUTPUT_MESSAGE,
                failure_code="missing_delegated_output",
            )

    return None


class AgentTool(AbstractBaseTool):
    """
    Tool that wraps a published agent for execution.

    This allows published agents to be called as tools from other agents.
    """

    # Agent tools belong to the AGENT category
    category: ToolCategory = ToolCategory.AGENT

    def __init__(
        self,
        agent_id: int,
        agent_name: str,
        agent_description: str,
        session_factory: Any,
        user_id: int,
        task_id: Optional[str] = None,
        workspace_base_dir: Optional[str] = None,
        tool_name: Optional[str] = None,
        tool_description: Optional[str] = None,
        extra_system_prompt: Optional[str] = None,
        parent_task_id: Optional[str] = None,
        parent_tracer: Optional[Any] = None,
        agent_call_stack: Optional[list[int]] = None,
        delegation_allowed_agent_ids: Optional[list[int]] = None,
        agent_tool_overrides: Optional[Mapping[Any, Any]] = None,
        enable_global_agent_tools: bool = True,
        delegation_allow_cross_user_agent_ids: bool = False,
        target_allowed_agent_ids: Optional[list[int]] = None,
        target_allow_cross_user_agent_ids: bool = False,
        runtime_metadata: Optional[dict[str, Any]] = None,
        execution_scope: Optional[Any] = None,
        file_operation_access_version: Any = None,
        voice: Optional[str] = None,
        inherited_mcp_unavailable_reason: Optional[str] = None,
        excluded_model_ids: frozenset[str] = frozenset(),
        allowed_model_ids: frozenset[str] | None = None,
    ):
        """
        Initialize an agent tool.

        Args:
            agent_id: The database ID of the published agent
            agent_name: Name of the agent
            agent_description: Description of what this agent does
            session_factory: Session factory minting short-lived DB sessions
                for loading agent config and models
            user_id: User ID for model access
            task_id: Task ID for workspace isolation
            workspace_base_dir: Base directory for workspace files
            tool_name: Optional delegated tool name override. The target agent id
                remains bound to this tool independently of its public name.
            tool_description: Optional delegated tool description override
            extra_system_prompt: Optional system prompt appended during execution
            parent_task_id: Parent task ID for delegation metadata
            parent_tracer: Parent tracer that receives delegation summary events
            agent_call_stack: Active delegation stack for recursion prevention
            delegation_allowed_agent_ids: Agent IDs exposed to this delegated agent for nested agent calls
            agent_tool_overrides: Nested delegated agent tool overrides
            enable_global_agent_tools: Whether this delegated agent sees global agent tools
            delegation_allow_cross_user_agent_ids: Whether explicit nested agent IDs may cross users
            target_allowed_agent_ids: Agent IDs this tool may execute as its target
            target_allow_cross_user_agent_ids: Whether this tool may execute explicit cross-user target IDs
            runtime_metadata: Extra delegation metadata for tracing
            execution_scope: Parent execution scope inherited by the child
            file_operation_access_version: Server-derived parent File Operation
                policy version. ``None`` preserves legacy behavior.
            voice: Already-resolved onboarding output-voice preference,
                applied to this delegated agent's own system prompt and
                propagated into any further tool set it builds (see
                core.agent.voice_policy.apply_output_voice and
                BaseToolConfig.get_voice), so a task's chosen voice reaches
                every agent this user talks to, not just the top-level one.
            inherited_mcp_unavailable_reason: The MCP refusal reason the
                config that built this tool was itself refused under, if
                any (see BaseToolConfig.get_mcp_unavailable_reason). Propagated
                the same way ``voice`` is, so a refusal computed one hop up
                the delegation chain -- where the ReAct-bound execution
                context that ``_nested_mcp_refusal_reason`` reads was still
                populated -- keeps holding for every further hop, where that
                context is empty and the call would otherwise read as
                unregistered and dispatch ungated.
            excluded_model_ids: Media model ids the parent task excludes;
                forwarded to the child's tool config.
            allowed_model_ids: Media model ids the parent task allows, or
                None for no bound; forwarded to the child's tool config.
        """
        self._agent_id = agent_id
        self._agent_name = agent_name
        self._agent_description = agent_description
        self._tool_name = (
            tool_name.strip()
            if isinstance(tool_name, str) and tool_name.strip()
            else None
        )
        self._tool_description = tool_description
        self._extra_system_prompt = extra_system_prompt
        self._session_factory = session_factory
        self._user_id = user_id
        self._task_id = task_id or f"agent_tool_{agent_id}"
        self._parent_task_id = parent_task_id or task_id
        self._parent_tracer = parent_tracer
        self._delegation_allowed_agent_ids = _normalize_agent_ids(
            delegation_allowed_agent_ids
        )
        self._agent_tool_overrides = _normalize_agent_tool_overrides(
            agent_tool_overrides
        )
        self._enable_global_agent_tools = bool(enable_global_agent_tools)
        self._delegation_allow_cross_user_agent_ids = bool(
            delegation_allow_cross_user_agent_ids
        )
        self._target_allowed_agent_ids = _normalize_agent_ids(target_allowed_agent_ids)
        self._target_allow_cross_user_agent_ids = bool(
            target_allow_cross_user_agent_ids
        )
        self._runtime_metadata = dict(runtime_metadata or {})
        self._file_operation_access_version = file_operation_access_version
        self._voice = voice
        self._inherited_mcp_unavailable_reason = inherited_mcp_unavailable_reason
        self._excluded_model_ids = excluded_model_ids
        self._allowed_model_ids = allowed_model_ids
        self._sandbox: Any = None
        self._agent_call_stack = _normalize_agent_ids(agent_call_stack) or []
        if agent_id not in self._agent_call_stack:
            self._agent_call_stack.append(agent_id)
        if workspace_base_dir is None:
            workspace_base_dir = str(get_uploads_dir())
        self._workspace_base_dir = workspace_base_dir
        # Snapshot the parent turn's ExecutionScope at construction (the
        # resolver already ran for the parent turn; a nested call has no
        # Task row to re-resolve from). An explicitly passed scope wins over
        # the ambient contextvar so builds outside an activated turn
        # (pause/resume paths) still capture the parent's scope.
        from .....core.execution_scope import get_execution_scope

        self._execution_scope = (
            execution_scope if execution_scope is not None else get_execution_scope()
        )
        self._visibility = ToolVisibility.PUBLIC

    def with_sandbox(self, sandbox: Any, workspace: Any) -> "AgentTool":
        """Bind a task-local copy; delegated files stay under the parent's mount."""
        import copy

        bound = copy.copy(self)
        bound._sandbox = sandbox
        if workspace is not None:
            bound._workspace_base_dir = str(workspace.temp_dir)
        return bound

    @property
    def name(self) -> str:
        """Tool name."""
        return self._tool_name or gen_agent_tool_name(self._agent_id, self._agent_name)

    def matches_name(self, tool_name: str) -> bool:
        """Match current and historical names without exposing duplicate schemas."""
        return (
            self.name == tool_name or parse_agent_tool_id(tool_name) == self._agent_id
        )

    @property
    def description(self) -> str:
        """Tool description."""
        return self._tool_description or self._agent_description

    @property
    def tags(self) -> list[str]:
        """Tool tags."""
        return ["agent", "delegation"]

    def args_type(self) -> Type[BaseModel]:
        """Argument type."""
        return AgentToolArgs

    def return_type(self) -> Type[BaseModel]:
        """Return type."""
        return AgentToolResult

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        """Sync execution not supported."""
        raise NotImplementedError("AgentTool only supports async execution.")

    def _build_delegation_trace_data(
        self,
        status: str,
        execution_task_id: Optional[str] = None,
        output: Optional[str] = None,
        error: Optional[str] = None,
        file_outputs: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "event_type": f"workforce_delegation_{status}",
            "status": status,
            "agent_id": self._agent_id,
            "agent_name": self._agent_name,
            "tool_name": self.name,
        }
        data.update(self._runtime_metadata)
        if execution_task_id:
            data["worker_task_id"] = execution_task_id
        if output is not None:
            data["output"] = output[:_DELEGATION_TRACE_TEXT_LIMIT]
            data["output_length"] = len(output)
        if error is not None:
            data["error"] = error[:_DELEGATION_TRACE_TEXT_LIMIT]
        if file_outputs:
            data["file_outputs"] = file_outputs
        return data

    async def _trace_delegation(
        self,
        status: str,
        execution_task_id: Optional[str] = None,
        output: Optional[str] = None,
        error: Optional[str] = None,
        file_outputs: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        if (
            self._parent_tracer is None
            or self._parent_task_id is None
            or (
                not self._runtime_metadata
                and getattr(self._parent_tracer, "event_writer", None) is None
            )
        ):
            return

        trace_event = getattr(self._parent_tracer, "trace_event", None)
        if not callable(trace_event):
            return

        try:
            import inspect

            from .....core.agent.trace import (
                TraceAction,
                TraceCategory,
                TraceEventType,
                TraceScope,
            )

            if status not in {"start", "end", "error"}:
                return

            result = trace_event(
                TraceEventType(
                    TraceScope.TASK,
                    TraceAction.UPDATE,
                    TraceCategory.GENERAL,
                ),
                task_id=str(self._parent_task_id),
                data=self._build_delegation_trace_data(
                    status=status,
                    execution_task_id=execution_task_id,
                    output=output,
                    error=error,
                    file_outputs=file_outputs,
                ),
            )
            if inspect.isawaitable(result):
                await result
        except ExecutionEventPersistenceError:
            raise
        except Exception:
            logger.debug("Failed to emit workforce delegation trace", exc_info=True)

    def _create_child_execution_tracer(
        self,
        *,
        execution_task_id: str,
        agent_name: str,
        parent_db_task_id: Optional[int],
    ) -> Any:
        """Create a child-owned tracer for delegated agent internals."""
        metadata = {
            "source": "xagent-agent-tool-child",
            "task_id": execution_task_id,
            "worker_task_id": execution_task_id,
            "parent_task_id": self._parent_task_id or self._task_id,
            "parent_db_task_id": parent_db_task_id,
            "agent_id": self._agent_id,
            "agent_name": agent_name,
            "agent_call_stack": self._agent_call_stack,
        }
        metadata.update(self._runtime_metadata)
        handlers: list[Any] = []
        if parent_db_task_id is not None:
            handlers.append(
                _DelegatedAgentDatabaseTraceHandler(
                    task_id=parent_db_task_id,
                    build_id=execution_task_id,
                    metadata=metadata,
                )
            )
            handlers.append(
                _DelegatedAgentTaskEventTraceHandler(
                    task_id=parent_db_task_id,
                    metadata=metadata,
                    event_backed=handlers[0]._handler.authoritative,
                )
            )

        tracer = create_agent_tracer(
            handlers=handlers,
            task_id=execution_task_id,
            user_id=self._user_id,
            trace_name=f"xagent-agent-tool-{self._agent_id}",
            session_id=str(self._parent_task_id or self._task_id),
            tags=["xagent", "agent-tool", "nested-agent"],
            metadata=metadata,
        )

        if parent_db_task_id is not None and handlers[0]._handler.authoritative:
            tracer.event_writer = handlers[0].commit_event
            tracer.event_pair_writer = handlers[0].commit_pair
        return tracer

    def _resolve_delegated_output_path(self, workspace: Any, raw_path: str) -> Path:
        raw = raw_path.strip()
        path = Path(raw)
        # A delegated output is about to be registered as one of the parent
        # task's own files, so it resolves through the write-side entry: a
        # path inside the engine-owned subtree is refused there and skipped
        # by the caller like any other unresolvable path.
        if path.is_absolute():
            return Path(workspace.resolve_write_path(raw))

        first_part = Path(raw).parts[0] if Path(raw).parts else ""
        default_dir = (
            "workspace" if first_part in {"input", "output", "temp"} else "output"
        )
        return Path(workspace.resolve_write_path(raw, default_dir=default_dir))

    def _parent_owned_file_outputs(
        self, file_outputs: Any, workspace: Any, db: Any
    ) -> Optional[list[dict[str, Any]]]:
        if not isinstance(file_outputs, list):
            return None

        parent_db_task_id = _coerce_db_task_id(self._parent_task_id)
        if parent_db_task_id is None:
            if self._runtime_metadata:
                logger.warning(
                    "Skipping delegated file outputs without a parent DB task id: %s",
                    self._parent_task_id,
                )
                return []
            return file_outputs

        from .....core.file_ref import build_file_ref
        from .....web.models.uploaded_file import UploadedFile

        normalized_outputs: list[dict[str, Any]] = []

        for item in file_outputs:
            item_file_id = ""
            item_filename = ""
            raw_paths: list[str] = []

            if isinstance(item, str):
                raw_paths = [item]
            elif isinstance(item, dict):
                if isinstance(item.get("file_id"), str):
                    item_file_id = str(item["file_id"]).strip()
                if isinstance(item.get("filename"), str):
                    item_filename = str(item["filename"]).strip()
                for key in ("file_path", "download_path", "relative_path", "path"):
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        raw_paths.append(value)
            else:
                continue

            file_record = None
            if item_file_id:
                file_record = (
                    db.query(UploadedFile)
                    .filter(
                        UploadedFile.file_id == item_file_id,
                        UploadedFile.user_id == self._user_id,
                        UploadedFile.task_id == parent_db_task_id,
                    )
                    .first()
                )

            if file_record is None and workspace is not None:
                for raw_path in raw_paths:
                    # RuntimeError is what Path.resolve() raises for a
                    # symlink loop on the interpreters this project supports;
                    # OSError covers the OS-level failures resolve() can also
                    # raise, such as a path too long for the filesystem; such
                    # an output is skipped like any other that does not
                    # resolve, as the file tool's write resolver does.
                    try:
                        resolved_path = self._resolve_delegated_output_path(
                            workspace, raw_path
                        )
                    except (FileNotFoundError, ValueError, RuntimeError, OSError):
                        logger.debug(
                            "Failed to resolve delegated file output: %s",
                            raw_path,
                            exc_info=True,
                        )
                        continue

                    if not resolved_path.exists() or not resolved_path.is_file():
                        continue

                    try:
                        registered_file_id = workspace.register_file(
                            str(resolved_path),
                            db_session=db,
                        )
                    except (FileNotFoundError, ValueError):
                        logger.debug(
                            "Failed to register delegated file output: %s",
                            raw_path,
                            exc_info=True,
                        )
                        continue

                    file_record = (
                        db.query(UploadedFile)
                        .filter(
                            UploadedFile.file_id == registered_file_id,
                            UploadedFile.user_id == self._user_id,
                            UploadedFile.task_id == parent_db_task_id,
                        )
                        .first()
                    )
                    if file_record is not None:
                        break

            if file_record is None:
                logger.warning("Skipping unregistered delegated file output: %s", item)
                continue

            normalized_outputs.append(
                build_file_ref(
                    file_id=str(file_record.file_id),
                    filename=item_filename or str(file_record.filename),
                    mime_type=getattr(file_record, "mime_type", None),
                    size=getattr(file_record, "file_size", None),
                )
            )

        return normalized_outputs

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        """Execute the agent with the given task."""
        from contextlib import nullcontext

        from .....core.execution_scope import ExecutionScopeContext
        from .....web.models.agent import Agent
        from .....web.user_isolated_memory import UserContext
        from .db_session import tool_session_scope

        execution_task_id: Optional[str] = None
        try:
            from .....core.agent.service import AgentService
            from .....web.services.llm_utils import UserAwareModelStorage

            # ---- Phase 1: load agent config + resolve models in a
            # short-lived session that is CLOSED before the sub-agent runs.
            # The sub-agent has its own ReAct/DAG loop that may issue
            # concurrent tool calls; holding the parent session across it is
            # the core hazard, so we capture everything Phase 2/3 needs into
            # plain locals while the session is open and never touch the
            # detached ORM instance afterwards.
            default_llm = None
            fast_llm = None
            vision_llm = None
            compact_llm = None
            agent_name = ""
            agent_instructions = None
            agent_knowledge_bases = None
            agent_skills = None
            agent_tool_categories = None
            agent_models = None
            agent_execution_mode = None
            agent_tool_choice: Optional[str] = None
            agent_reasoning_effort: Optional[str] = None
            agent_creator_user_id: Optional[int] = None
            knowledge_base_team_id: Optional[int] = None

            with tool_session_scope(self._session_factory) as db:
                # Load agent from database - support both PUBLISHED and DRAFT
                agent = db.query(Agent).filter(
                    Agent.id == self._agent_id,
                    Agent.status.in_(["published", "draft"]),  # type: ignore[attr-defined]
                )
                agent = _apply_agent_visibility_filters(
                    agent,
                    Agent,
                    user_id=self._user_id,
                    allowed_agent_ids=self._target_allowed_agent_ids,
                    allow_cross_user_agent_ids=self._target_allow_cross_user_agent_ids,
                    db=db,
                )
                agent = agent.first() if agent is not None else None

                if not agent:
                    error_msg = f"Error: Agent {self._agent_id} not found"
                    await self._trace_delegation("error", error=error_msg)
                    return _classified_failure(error_msg)

                # Generate unique task ID for this execution
                execution_task_id = f"agent_{self._agent_id}_{uuid4().hex[:8]}"
                await self._trace_delegation(
                    "start", execution_task_id=execution_task_id
                )

                # Capture agent fields as plain locals before the session
                # closes (avoid detached-ORM access in Phase 2/3).
                agent_name = agent.name
                agent_instructions = agent.instructions
                agent_knowledge_bases = agent.knowledge_bases
                agent_skills = agent.skills
                agent_tool_categories = agent.tool_categories
                agent_models = agent.models
                agent_execution_mode = agent.execution_mode
                agent_tool_choice = read_agent_llm_field(
                    "tool_choice", agent.tool_choice, agent_id=agent.id
                )
                agent_reasoning_effort = read_agent_llm_field(
                    "reasoning_effort", agent.reasoning_effort, agent_id=agent.id
                )
                agent_creator_user_id = int(agent.user_id)

                # Knowledge bases resolve against the delegated agent's own
                # team, the same way a directly run agent's do -- but only
                # for a non-empty stored declaration. With no declaration
                # the search tool falls back to "everything visible", and a
                # team set there would add the team's whole knowledge-base
                # set to it; the direct-run path never exposes that set for
                # such an agent (it builds no knowledge tool for it), so the
                # team is left unset here and resolution stays keyed on the
                # runner, as before. An empty declaration builds no
                # knowledge tool at all, so it needs no team either.
                if agent.team_id is not None and agent_knowledge_bases:
                    from .....web.services.agent_access import can_user_run_agent_now

                    if _visibility_filters_skip_ownership(
                        self._target_allowed_agent_ids,
                        self._target_allow_cross_user_agent_ids,
                    ) and not can_user_run_agent_now(db, self._user_id, agent):
                        # The query above skipped the live ownership check
                        # (a workforce run's snapshot allowlist), and the
                        # runner can no longer run this agent directly: the
                        # agent may have moved teams, narrowed its
                        # visibility, or the runner may have left the team
                        # since the run started. Granting the agent's team
                        # here would read that team's documents on access
                        # nobody re-verified, and resolving its declared
                        # names against the runner would read the runner's
                        # own same-named collections instead. Running it
                        # without knowledge tools would hide that from the
                        # parent agent, the trace and the user, so the
                        # delegation fails visibly.
                        error_msg = (
                            f"Error: Agent {self._agent_id} declares team "
                            "knowledge bases, but the current user can no "
                            "longer run this agent"
                        )
                        await self._trace_delegation(
                            "error",
                            execution_task_id=execution_task_id,
                            error=error_msg,
                        )
                        return _classified_failure(error_msg)
                    knowledge_base_team_id = int(agent.team_id)

                # Resolve models
                storage = UserAwareModelStorage(db)

                from .agent_model_resolution import resolve_agent_model_llms

                default_llm, fast_llm, vision_llm, compact_llm = (
                    resolve_agent_model_llms(db, storage, agent_models, self._user_id)
                )
                # Keyed on the general slot, not on the whole mapping: an
                # agent carrying only e.g. {"compact": id} has an unset general
                # slot too. Anything else keeps failing closed when it will not
                # resolve -- a model *name* forwarded from template YAML (which
                # resolves by id only), or a payload that is not even a mapping,
                # which is a stated-but-corrupt config rather than an unset one.
                general_unset = agent_models is None or (
                    isinstance(agent_models, Mapping)
                    and not agent_models.get("general")
                )
                if general_unset and not default_llm:
                    from .....web.services.llm_utils import AutoModelUnavailableError

                    try:
                        default_llm, _, _, _ = storage.get_configured_defaults(
                            self._user_id, config_types=("general",)
                        )
                    except AutoModelUnavailableError:
                        logger.warning(
                            "Agent %s has no general model and no default is "
                            "configured for user %s; failing the delegation",
                            self._agent_id,
                            self._user_id,
                        )
                        default_llm = None
                    if default_llm is not None:
                        logger.info(
                            "Agent %s has no general model set; delegating on "
                            "the resolved default %s",
                            self._agent_id,
                            getattr(
                                default_llm, "model_name", type(default_llm).__name__
                            ),
                        )
            # ---- Phase 1 session closed here. ----

            if not default_llm:
                error_msg = f"Error: No valid model configured for agent {agent_name}"
                await self._trace_delegation(
                    "error", execution_task_id=execution_task_id, error=error_msg
                )
                return _classified_failure(error_msg)

            # ---- Phase 2: build the child config with the FACTORY (no live
            # parent session) and run the sub-agent. ----

            # Create tool config with allowed collections, skills, and tools
            class MinimalRequest:
                def __init__(self, user_id: int):
                    self.user = type("obj", (), {"id": user_id})()

            # Delegated-agent tool selection goes through the shared
            # ``ToolSelectionSpec.from_raw`` normalizer.
            # ``None`` → _SpecAll (unconfigured legacy agent, all built-in
            #            tools) — but WITHOUT the user-level Custom API
            #            registry: a delegated agent may only call Custom
            #            APIs it explicitly selected via an ``mcp:<server>``
            #            connector, never inherit every API the *user* has
            #            configured (issue #798).
            # ``[]``  → _SpecNone (agent explicitly saved with zero tools; its
            #            ``find_app_connection`` is never built for a child).
            # Non-empty list → _SpecByCategories (scoped to declared tools).
            from .selection_spec import (
                ToolSelectionSpec,
                should_load_mcp_server_configs,
            )

            tool_selection_spec = ToolSelectionSpec.from_raw(
                tool_categories=agent_tool_categories,
                exclude_custom_api_when_unconfigured=True,
            )

            parent_db_task_id = _coerce_db_task_id(self._parent_task_id)
            _scope_segments = (
                self._execution_scope.workspace_segments
                if self._execution_scope is not None
                else ()
            )
            _durable_storage_segments = (
                self._execution_scope.durable_storage_segments
                if self._execution_scope is not None
                else ()
            )
            tool_config = WebToolConfig(
                sandbox=self._sandbox,
                db=None,
                db_factory=self._session_factory,
                request=MinimalRequest(self._user_id),
                user_id=self._user_id,
                allowed_collections=agent_knowledge_bases
                if agent_knowledge_bases is not None
                else None,
                allowed_skills=agent_skills,
                tool_selection_spec=tool_selection_spec,
                # Keep MCP config loading aligned with the direct chat path.
                # _SpecAll still admits MCP at the final filter layer for
                # compatibility, but it does not opt into MCP server init.
                include_mcp_tools=should_load_mcp_server_configs(tool_selection_spec),
                # The connectors are refused rather than the parent's
                # task_source being inherited -- see
                # ``_nested_mcp_refusal_reason`` for why a paused child cannot
                # be the answer here. But the refusal itself must survive
                # past this one hop: this call site sees the live ReAct
                # binding only for the *first* delegation, because the
                # child's own execution context carries no task_source (see
                # ``execute_delegated_runtime`` below), so a grandchild
                # delegated from here would otherwise read the immediate
                # context as unbound and dispatch ungated. ``or
                # self._inherited_mcp_unavailable_reason`` makes a refusal
                # sticky for the rest of the chain once any ancestor hop
                # triggers it.
                mcp_unavailable_reason=(
                    _nested_mcp_refusal_reason()
                    or self._inherited_mcp_unavailable_reason
                ),
                allowed_agent_ids=self._delegation_allowed_agent_ids,
                agent_tool_overrides=self._agent_tool_overrides,
                enable_global_agent_tools=self._enable_global_agent_tools,
                allow_cross_user_agent_ids=self._delegation_allow_cross_user_agent_ids,
                parent_task_id=self._parent_task_id,
                parent_tracer=self._parent_tracer,
                agent_call_stack=self._agent_call_stack,
                voice=self._voice,
                task_id=execution_task_id,
                workspace_config={
                    "base_dir": self._workspace_base_dir,
                    "task_id": execution_task_id,
                    "db_task_id": parent_db_task_id,
                    FILE_OPERATION_ACCESS_VERSION_KEY: self._file_operation_access_version,
                    "scope_segments": _scope_segments,
                    "durable_storage_segments": _durable_storage_segments,
                },
                execution_scope=self._execution_scope,
                # Delegated sub-agents stay closed: identity here is restored
                # from a persisted workforce snapshot with no re-authorization
                # at consumption, so opening team connector visibility would
                # grant a team's connectors -- and the shared definition row's
                # credentials, for static-auth transports -- off a snapshot
                # nobody re-checks at delegation time. A spec naming a
                # team-only server resolves to an empty tool set, silently,
                # not an error; this is the deliberate scope this parameter
                # enforces, not an oversight.
                connector_team_id=None,
                # Knowledge-base scope is decided separately in Phase 1:
                # the delegated agent's own team, its creator and its stored
                # declaration -- the same three values the direct-run path
                # supplies. The team is unset for a personal agent or an
                # absent or empty declaration; a workforce allowlist hop
                # whose runner can no longer run the agent has already
                # failed in Phase 1.
                knowledge_base_team_id=knowledge_base_team_id,
                agent_creator_user_id=agent_creator_user_id,
                declared_knowledge_bases=agent_knowledge_bases,
                excluded_model_ids=self._excluded_model_ids,
                allowed_model_ids=self._allowed_model_ids,
            )

            async def execute_delegated_runtime() -> tuple[dict[str, Any], Any]:
                tracer = self._create_child_execution_tracer(
                    execution_task_id=execution_task_id,
                    agent_name=str(agent_name),
                    parent_db_task_id=parent_db_task_id,
                )

                # Create agent service. Memory stays disabled for sub-agent
                # runs: these are stateless one-shot executors, and any store
                # we hand them here would be discarded when the call returns —
                # the memory tools would report success while the note
                # silently evaporates (the pre-tool pipeline had the same
                # flaw, writing its end-of-run evaluation into a throwaway
                # InMemoryMemoryStore). Wire the parent's real store through
                # deliberately if sub-agent memory is ever wanted.
                agent_service = AgentService(
                    name=agent_name,
                    llm=default_llm,
                    fast_llm=fast_llm,
                    vision_llm=vision_llm,
                    compact_llm=compact_llm,
                    memory_enabled=False,
                    # One-shot delegated calls cannot forward or resume a
                    # user interaction. Keep failures available to the child
                    # for reporting instead of parking an unreachable run.
                    user_interaction_enabled=False,
                    tool_config=tool_config,
                    pattern=get_agent_pattern_for_execution_mode(agent_execution_mode),
                    id=execution_task_id,
                    enable_workspace=True,
                    workspace_base_dir=self._workspace_base_dir,
                    scope_segments=_scope_segments,
                    task_id=execution_task_id,
                    tracer=tracer,
                    agent_tool_choice=agent_tool_choice,
                    agent_reasoning_effort=agent_reasoning_effort,
                )

                # Build execution context
                execution_context: dict[str, Any] = {}
                system_prompts = []
                if agent_instructions:
                    system_prompts.append(agent_instructions)
                if self._extra_system_prompt:
                    system_prompts.append(self._extra_system_prompt)
                delegated_system_prompt = (
                    "\n\n".join(system_prompts) if system_prompts else None
                )
                delegated_system_prompt = apply_output_voice(
                    delegated_system_prompt, self._voice
                )
                if delegated_system_prompt:
                    execution_context["system_prompt"] = delegated_system_prompt

                # Execute task. Re-activate the parent turn's scope snapshot
                # around the nested run (no re-resolution — the nested call
                # has no Task row), so the sub-agent's memory/workspace
                # operations land in the parent's scope. A None snapshot
                # leaves the ambient turn context untouched.
                scope_context = (
                    ExecutionScopeContext(self._execution_scope)
                    if self._execution_scope is not None
                    else nullcontext()
                )
                with (
                    UserContext(self._user_id),
                    scope_context,
                    bind_output_review_agent(self._agent_id),
                ):
                    result = await agent_service.execute_task(
                        task=args["task"],
                        context=execution_context if execution_context else None,
                        task_id=execution_task_id,
                    )
                return result, agent_service

            result, agent_service = await run_with_tool_runtime_cleanup(
                execute_delegated_runtime,
                tool_config.close,
                logger=logger,
                cleanup_error_message=(
                    "Failed to close delegated agent tool runtime after execution"
                ),
            )

            # A child that paused for user input or failed outright must be
            # classified before ``output`` is ever read — otherwise a waiting
            # child's partial answer, or a failed child's error text, would
            # be read as ``output`` and returned to the parent as a normal
            # completed response.
            classified_failure = _classify_delegated_child_failure(result)
            if classified_failure is not None:
                # The child's file outputs are deliberately NOT registered
                # here. ``Workspace.register_file`` owns its own Session and
                # commits before returning (workspace.py:815, 846), so a
                # registration on this path would durably attach the failed
                # child's artifacts to the parent task and list them through
                # the task-scoped file endpoints as if the delegation had
                # produced them. The bytes stay in the child's workspace
                # directory, unregistered; nothing is deleted. Files the
                # child registered itself through its own tools during the
                # run are already committed and are out of this boundary's
                # reach.
                await self._trace_delegation(
                    "error",
                    execution_task_id=execution_task_id,
                    error=classified_failure["error"],
                )
                return classified_failure

            # ---- Phase 3: post-run file outputs in a fresh short-lived
            # session. Registering delegated outputs only flushes into the
            # session, so this owned session commits before closing to make
            # the parent-owned file records durable (the parent session used
            # to carry these to the request-level commit).
            output = result.get("output", NO_RESPONSE_PLACEHOLDER)
            with tool_session_scope(self._session_factory) as db:
                file_outputs = self._parent_owned_file_outputs(
                    result.get("file_outputs"), agent_service.workspace, db
                )
                db.commit()
            file_outputs = file_outputs if isinstance(file_outputs, list) else None
            logger.info(
                f"Agent tool {self.name} executed successfully, output length: {len(output)}"
            )
            await self._trace_delegation(
                "end",
                execution_task_id=execution_task_id,
                output=str(output),
                file_outputs=file_outputs,
            )
            return AgentToolResult(
                response=output,
                file_outputs=file_outputs,
            ).model_dump(exclude_none=True)

        except ExecutionEventPersistenceError:
            raise
        except Exception as e:
            error_msg = f"Error executing agent {self._agent_id}: {str(e)}"
            logger.error(error_msg, exc_info=True)
            await self._trace_delegation(
                "error", execution_task_id=execution_task_id, error=error_msg
            )
            return _classified_failure(error_msg)


def load_published_agent_tool_records(
    db: Any,
    *,
    user_id: int,
    policy: PublishedAgentToolQueryPolicy,
) -> list[PublishedAgentToolRecord]:
    """Load detached construction rows using the caller-owned DB session."""
    from .....web.models.agent import Agent, AgentStatus

    if not policy.query_required:
        return []

    normalized_injected_agent_ids = (
        list(policy.injected_agent_ids)
        if policy.injected_agent_ids is not None
        else None
    )
    if normalized_injected_agent_ids is not None:
        query = db.query(Agent).filter(
            Agent.status.in_(["published"]),  # type: ignore[attr-defined]
        )
        query = _apply_agent_visibility_filters(
            query,
            Agent,
            user_id=user_id,
            allowed_agent_ids=normalized_injected_agent_ids,
            allow_cross_user_agent_ids=policy.allow_cross_user_agent_ids,
            db=db,
        )
        if query is None:
            return []
    elif policy.include_draft:
        query = db.query(Agent).filter(
            Agent.status.in_(["published", "draft"]),  # type: ignore[attr-defined]
        )
        query = _apply_owned_agent_tool_filters(query, Agent, user_id=user_id, db=db)
    else:
        query = db.query(Agent).filter(Agent.status == "published")
        query = _apply_owned_agent_tool_filters(query, Agent, user_id=user_id, db=db)

    if policy.excluded_agent_ids:
        query = query.filter(Agent.id.notin_(policy.excluded_agent_ids))

    agents = query.all()

    if policy.draft_agent_ids:
        draft_agents = _apply_owned_agent_tool_filters(
            db.query(Agent).filter(
                Agent.id.in_(policy.draft_agent_ids),
                Agent.status == "draft",
            ),
            Agent,
            user_id=user_id,
            db=db,
        ).all()
        existing_ids = {agent.id for agent in agents}
        for draft_agent in draft_agents:
            if draft_agent.id not in existing_ids:
                agents.append(draft_agent)

    if normalized_injected_agent_ids is not None:
        agent_types = "selected PUBLISHED"
    else:
        agent_types = "PUBLISHED and DRAFT" if policy.include_draft else "PUBLISHED"
    logger.info(
        "Found %s %s agents (excluded: %s)",
        len(agents),
        agent_types,
        list(policy.excluded_agent_ids),
    )

    records: list[PublishedAgentToolRecord] = []
    for agent in agents:
        status = agent.status
        records.append(
            PublishedAgentToolRecord(
                id=int(agent.id),
                name=str(agent.name),
                description=agent.description,
                instructions=agent.instructions,
                status=(
                    status.value if isinstance(status, AgentStatus) else str(status)
                ),
            )
        )
    return records


def build_published_agent_tools_from_records(
    records: list[PublishedAgentToolRecord],
    *,
    session_factory: Any,
    user_id: int,
    task_id: Optional[str] = None,
    workspace_base_dir: Optional[str] = None,
    excluded_agent_id: Optional[int] = None,
    include_draft: bool = False,
    draft_agent_ids_to_include: Optional[list[int]] = None,
    allowed_agent_ids: Optional[list[int]] = None,
    agent_tool_overrides: Optional[Mapping[Any, Any]] = None,
    enable_global_agent_tools: bool = True,
    allow_cross_user_agent_ids: bool = False,
    parent_task_id: Optional[str] = None,
    parent_tracer: Optional[Any] = None,
    agent_call_stack: Optional[list[int]] = None,
    execution_scope: Optional[Any] = None,
    file_operation_access_version: Any = None,
    voice: Optional[str] = None,
    inherited_mcp_unavailable_reason: Optional[str] = None,
    excluded_model_ids: frozenset[str] = frozenset(),
    allowed_model_ids: frozenset[str] | None = None,
) -> list[AbstractBaseTool]:
    """Construct AgentTool instances from ORM-free worker results."""
    if workspace_base_dir is None:
        workspace_base_dir = str(get_uploads_dir())

    policy, normalized_overrides = _resolve_published_agent_tool_policy(
        excluded_agent_id=excluded_agent_id,
        include_draft=include_draft,
        draft_agent_ids_to_include=draft_agent_ids_to_include,
        allowed_agent_ids=allowed_agent_ids,
        agent_tool_overrides=agent_tool_overrides,
        enable_global_agent_tools=enable_global_agent_tools,
        allow_cross_user_agent_ids=allow_cross_user_agent_ids,
        agent_call_stack=agent_call_stack,
    )
    normalized_injected_agent_ids = (
        list(policy.injected_agent_ids)
        if policy.injected_agent_ids is not None
        else None
    )
    normalized_call_stack = list(policy.call_stack)
    tools: list[AbstractBaseTool] = []

    for agent in records:
        override = normalized_overrides.get(agent.id, {})
        description = agent.description or f"Call {agent.name} agent"
        if agent.instructions:
            instructions_preview = agent.instructions[:200]
            if len(agent.instructions) > 200:
                instructions_preview += "..."
            description += f". Instructions: {instructions_preview}"

        if agent.status == "draft":
            description = f"[DRAFT] {description}"

        tool_name = _string_override(override, "tool_name")
        tool_description = _string_override(override, "description", "tool_description")
        extra_system_prompt = _string_override(override, "extra_system_prompt")
        delegation_allowed_agent_ids = (
            _normalize_agent_ids(override.get("allowed_agent_ids"))
            if "allowed_agent_ids" in override
            else None
        )
        delegation_agent_tool_overrides = _normalize_agent_tool_overrides(
            override.get("agent_tool_overrides")
        )
        delegation_enable_global_agent_tools = _truthy_bool(
            override.get("enable_global_agent_tools"), True
        )
        delegation_allow_cross_user_agent_ids = _truthy_bool(
            override.get("allow_cross_user_agent_ids"), False
        )
        runtime_metadata = {
            key: override[key]
            for key in (
                "workforce_run_id",
                "workforce_id",
                "workforce_name",
                "worker_member_id",
                "worker_alias",
            )
            if key in override
        }

        tool = AgentTool(
            agent_id=agent.id,
            agent_name=agent.name,
            agent_description=tool_description or description,
            session_factory=session_factory,
            user_id=user_id,
            task_id=task_id,
            workspace_base_dir=workspace_base_dir,
            tool_name=tool_name,
            tool_description=tool_description,
            extra_system_prompt=extra_system_prompt,
            parent_task_id=parent_task_id,
            parent_tracer=parent_tracer,
            agent_call_stack=normalized_call_stack,
            delegation_allowed_agent_ids=delegation_allowed_agent_ids,
            agent_tool_overrides=delegation_agent_tool_overrides,
            enable_global_agent_tools=delegation_enable_global_agent_tools,
            delegation_allow_cross_user_agent_ids=delegation_allow_cross_user_agent_ids,
            target_allowed_agent_ids=normalized_injected_agent_ids,
            target_allow_cross_user_agent_ids=allow_cross_user_agent_ids,
            runtime_metadata=runtime_metadata,
            execution_scope=execution_scope,
            file_operation_access_version=file_operation_access_version,
            voice=voice,
            inherited_mcp_unavailable_reason=inherited_mcp_unavailable_reason,
            excluded_model_ids=excluded_model_ids,
            allowed_model_ids=allowed_model_ids,
        )
        tools.append(tool)
        logger.debug("Created agent tool: %s", tool.name)

    return tools


def get_published_agents_tools(
    session_factory: Any,
    user_id: int,
    task_id: Optional[str] = None,
    workspace_base_dir: Optional[str] = None,
    excluded_agent_id: Optional[int] = None,
    include_draft: bool = False,
    draft_agent_ids_to_include: Optional[list[int]] = None,
    allowed_agent_ids: Optional[list[int]] = None,
    agent_tool_overrides: Optional[Mapping[Any, Any]] = None,
    enable_global_agent_tools: bool = True,
    allow_cross_user_agent_ids: bool = False,
    parent_task_id: Optional[str] = None,
    parent_tracer: Optional[Any] = None,
    agent_call_stack: Optional[list[int]] = None,
    execution_scope: Optional[Any] = None,
    file_operation_access_version: Any = None,
    voice: Optional[str] = None,
    inherited_mcp_unavailable_reason: Optional[str] = None,
    excluded_model_ids: frozenset[str] = frozenset(),
    allowed_model_ids: frozenset[str] | None = None,
) -> list[AbstractBaseTool]:
    """
    Get tools for published (and optionally draft) agents.

    Args:
        session_factory: Session factory minting short-lived DB sessions
        user_id: User ID for model access
        task_id: Task ID for workspace isolation
        workspace_base_dir: Base directory for workspace files
        excluded_agent_id: Optional agent ID to exclude (to prevent self-calls)
        include_draft: Whether to include DRAFT agents (useful for dynamically created agents)
        draft_agent_ids_to_include: Specific DRAFT agent IDs to include (for agents created in current task)
        allowed_agent_ids: Explicit agent IDs that are allowed to be injected
        agent_tool_overrides: Per-agent tool metadata/runtime overrides
        enable_global_agent_tools: Whether to include globally visible published agents
        allow_cross_user_agent_ids: Whether explicit allowed IDs may cross users
        parent_task_id: Parent task ID for delegation metadata
        parent_tracer: Parent tracer for delegation summary events
        agent_call_stack: Active delegation stack for recursion prevention

    Returns:
        List of AgentTool instances
    """
    from .db_session import tool_session_scope

    try:
        policy = build_published_agent_tool_query_policy(
            excluded_agent_id=excluded_agent_id,
            include_draft=include_draft,
            draft_agent_ids_to_include=draft_agent_ids_to_include,
            allowed_agent_ids=allowed_agent_ids,
            agent_tool_overrides=agent_tool_overrides,
            enable_global_agent_tools=enable_global_agent_tools,
            allow_cross_user_agent_ids=allow_cross_user_agent_ids,
            agent_call_stack=agent_call_stack,
        )
        with tool_session_scope(session_factory) as db:
            records = load_published_agent_tool_records(
                db,
                user_id=user_id,
                policy=policy,
            )

        return build_published_agent_tools_from_records(
            records,
            session_factory=session_factory,
            user_id=user_id,
            task_id=task_id,
            workspace_base_dir=workspace_base_dir,
            excluded_agent_id=excluded_agent_id,
            include_draft=include_draft,
            draft_agent_ids_to_include=draft_agent_ids_to_include,
            allowed_agent_ids=allowed_agent_ids,
            agent_tool_overrides=agent_tool_overrides,
            enable_global_agent_tools=enable_global_agent_tools,
            allow_cross_user_agent_ids=allow_cross_user_agent_ids,
            parent_task_id=parent_task_id,
            parent_tracer=parent_tracer,
            agent_call_stack=agent_call_stack,
            execution_scope=execution_scope,
            file_operation_access_version=file_operation_access_version,
            voice=voice,
            inherited_mcp_unavailable_reason=inherited_mcp_unavailable_reason,
            excluded_model_ids=excluded_model_ids,
            allowed_model_ids=allowed_model_ids,
        )

    except Exception as e:
        logger.error(f"Failed to load agents as tools: {e}", exc_info=True)
        return []


# Register tool creator for auto-discovery
# Import at bottom to avoid circular import with factory
from .factory import register_tool  # noqa: E402

if TYPE_CHECKING:
    from xagent.web.tools.config import WebToolConfig


@register_tool(categories={"agent"}, selection_gate="published_agent")
async def create_agent_tools(config: "WebToolConfig") -> list[AbstractBaseTool]:
    """Create tools from published agents.

    Internal short-circuit on
    ``ToolSelectionSpec.includes_published_agent()`` skips the
    ``get_published_agents_tools`` DB enumeration when the spec sets
    ``published_agent_ids`` to an empty frozenset (explicit "no
    delegation"). Registry-level skip via ``categories={"agent"}``
    handles the case where the spec's category set doesn't include
    ``"agent"`` at all.
    """
    spec = (
        config.get_tool_selection_spec()
        if hasattr(config, "get_tool_selection_spec")
        else None
    )
    if spec is not None and not spec.includes_published_agent():
        return []
    if not config.get_enable_agent_tools():
        return []

    try:
        session_factory = config.get_session_factory()
        user_id = config.get_user_id()
        if not user_id:
            return []

        excluded_agent_id = config.get_excluded_agent_id() if config else None
        construction_kwargs: dict[str, Any] = dict(
            session_factory=session_factory,
            user_id=user_id,
            task_id=config.get_task_id(),
            workspace_base_dir=None,  # Will use get_uploads_dir() default
            excluded_agent_id=excluded_agent_id,
            include_draft=False,  # Only PUBLISHED agents by default
            allowed_agent_ids=config.get_allowed_agent_ids(),
            agent_tool_overrides=config.get_agent_tool_overrides(),
            enable_global_agent_tools=config.get_enable_global_agent_tools(),
            allow_cross_user_agent_ids=config.get_allow_cross_user_agent_ids(),
            parent_task_id=config.get_parent_task_id(),
            parent_tracer=config.get_parent_tracer(),
            agent_call_stack=config.get_agent_call_stack(),
            execution_scope=config.get_execution_scope()
            if hasattr(config, "get_execution_scope")
            else None,
            file_operation_access_version=(config.get_workspace_config() or {}).get(
                FILE_OPERATION_ACCESS_VERSION_KEY
            ),
            voice=config.get_voice(),
            inherited_mcp_unavailable_reason=config.get_mcp_unavailable_reason(),
            excluded_model_ids=config.get_excluded_model_ids(),
            allowed_model_ids=config.get_allowed_model_ids(),
        )
        records_getter = getattr(config, "get_published_agent_tool_records", None)
        records = records_getter() if callable(records_getter) else None
        if isinstance(records, (list, tuple)):
            return build_published_agent_tools_from_records(
                list(records),
                **construction_kwargs,
            )

        return get_published_agents_tools(**construction_kwargs)
    except Exception as e:
        logger.warning(f"Failed to create agent tools: {e}")
        return []


def _agent_management_tools_enabled(config: "WebToolConfig") -> bool:
    return config.get_enable_agent_tools() and config.get_enable_global_agent_tools()


@register_tool(categories={"agent"})
async def create_create_agent_tool(config: "WebToolConfig") -> list[AbstractBaseTool]:
    """Create the CreateAgentTool for dynamically creating agents."""
    if not _agent_management_tools_enabled(config):
        return []

    try:
        factory = config.get_session_factory()
        user_id = config.get_user_id()
        if not user_id:
            return []

        tool = CreateAgentTool(
            session_factory=factory,
            user_id=user_id,
            task_id=config.get_task_id(),
        )

        list_skills_tool = ListAvailableSkillsTool(
            user_id=user_id,
            task_id=config.get_task_id(),
        )

        list_categories_tool = ListToolCategoriesTool(
            user_id=user_id,
            task_id=config.get_task_id(),
        )

        logger.debug(
            f"Created CreateAgentTool and related list tools for user {user_id}"
        )
        return [tool, list_skills_tool, list_categories_tool]
    except Exception as e:
        logger.warning(f"Failed to create CreateAgentTool: {e}")
        return []


@register_tool(categories={"agent"})
async def create_update_agent_tool(config: "WebToolConfig") -> list[AbstractBaseTool]:
    """Create the UpdateAgentTool for dynamically updating agents."""
    if not _agent_management_tools_enabled(config):
        return []

    try:
        factory = config.get_session_factory()
        user_id = config.get_user_id()
        if not user_id:
            return []

        tool = UpdateAgentTool(
            session_factory=factory,
            user_id=user_id,
            task_id=config.get_task_id(),
            workspace_base_dir=None,  # Will use get_uploads_dir() default
        )
        logger.debug(f"Created UpdateAgentTool for user {user_id}")
        return [tool]
    except Exception as e:
        logger.warning(f"Failed to create UpdateAgentTool: {e}")
        return []


@register_tool(categories={"agent"})
async def create_list_agents_tool(config: "WebToolConfig") -> list[AbstractBaseTool]:
    """Create the ListAgentsTool for listing user's agents."""
    if not _agent_management_tools_enabled(config):
        return []

    try:
        factory = config.get_session_factory()
        user_id = config.get_user_id()
        if not user_id:
            return []

        tool = ListAgentsTool(
            session_factory=factory,
            user_id=user_id,
            task_id=config.get_task_id(),
            workspace_base_dir=None,  # Will use get_uploads_dir() default
        )
        logger.debug(f"Created ListAgentsTool for user {user_id}")
        return [tool]
    except Exception as e:
        logger.warning(f"Failed to create ListAgentsTool: {e}")
        return []
