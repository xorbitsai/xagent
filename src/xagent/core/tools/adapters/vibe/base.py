from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Mapping, Optional, Protocol, Type, runtime_checkable

from pydantic import BaseModel


class ToolVisibility(str, Enum):
    PUBLIC = "public"
    PRIVATE = "private"
    INTERNAL = "internal"


class ToolCategory(str, Enum):
    """Centralized enum for tool categories.

    All tools should declare their category using this enum to ensure
    consistency across the codebase and enable auto-discovery in the UI.
    """

    VISION = "vision"
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    KNOWLEDGE = "knowledge"
    FILE = "file"
    WEB_TOOLS = "web_tools"
    BASIC = "basic_tools"
    CODE_EXECUTION = "code_execution"
    BROWSER = "browser"
    PPT = "ppt"
    AGENT = "agent"
    MCP = "mcp"
    DATABASE = "database"
    SKILL = "skill"
    SSH = "ssh"
    OTHER = "other"


# Tool categories that users may not assign to an agent configuration.
# ``OTHER`` is an internal fallback bucket, never directly assignable.
# ``AGENT`` grants delegation to every published agent in the account;
# multi-agent orchestration is a Workforce concern, which injects its
# worker tools by explicit agent id / tool name instead (issue #802).
AGENT_CONFIG_UNASSIGNABLE_CATEGORIES: frozenset[str] = frozenset(
    {ToolCategory.OTHER.value, ToolCategory.AGENT.value}
)

# Categories granted by a per-agent binding the creator enforces itself. Not
# selectable in the builder's picker, so never gate them on a selection.
BINDING_AUTHORIZED_CATEGORIES: frozenset[str] = frozenset({ToolCategory.SSH.value})

# Tools available regardless of category selection for spec-driven
# (``ToolSelectionSpec``) configs: their creator registers with
# ``selection_gate="intrinsic"`` and ``compute_allowed_names`` admits their
# names outside the category match. A NONE (zero-tools) spec excludes them,
# except the names in ``ZERO_TOOLS_ADMITTED_TOOL_NAMES`` below. Legacy
# allow-list / per-user override paths do a plain name intersection and are not
# aware of this set, so they can still drop these.
# Intrinsic tools that exist only while a host has registered the hook behind
# them (``set_connector_resolver_hook``, ``set_result_card_source_resolver``).
# They are admitted like the others when present; with no hook the creator
# builds nothing. (``show_result_card`` is spelled out here because
# ``core.agent`` cannot be imported this early; a test pins it to
# ``RESULT_CARD_TOOL_NAME``.)
HOST_REGISTERED_INTRINSIC_TOOL_NAMES: frozenset[str] = frozenset(
    {"find_app_connection", "show_result_card"}
)
INTRINSIC_TOOL_NAMES: frozenset[str] = (
    frozenset({"get_current_time", "validate_local_time"})
    | HOST_REGISTERED_INTRINSIC_TOOL_NAMES
)

# The only intrinsic tool a zero-tools spec still gets: an agent saved with
# ``tool_categories == []``. The agent builder saves ``[]`` for a new agent by
# default, so in practice it means "nothing chosen yet", and
# ``find_app_connection`` is how such an agent's owner connects the first app
# from the chat. It gives no data access by itself: it only asks the owner to
# connect an app. Every other intrinsic tool stays excluded for such agents.
ZERO_TOOLS_ADMITTED_TOOL_NAMES: frozenset[str] = frozenset({"find_app_connection"})


class ToolMetadata(BaseModel):
    name: str
    description: Optional[str] = None
    tags: list[str] = []
    visibility: ToolVisibility = ToolVisibility.PRIVATE
    allow_users: Optional[list[str]] = None  # Explicitly allowed user IDs
    has_state: bool = False
    category: ToolCategory = ToolCategory.OTHER  # Default category
    # Normalized identity of the MCP server / Custom-API config a tool was
    # generated from (via ``normalize_mcp_server_name``), or ``None`` for
    # tools with no server origin. Set once at generation so server-scoped
    # selection (``ToolSelectionSpec.compute_allowed_names``) matches by
    # structured equality instead of re-parsing the tool name.
    source_server: Optional[str] = None
    # What kind of connector ``source_server`` names: ``"mcp"`` (an MCP server)
    # or ``"custom_api"`` (a user-defined Custom API), or ``None`` when the
    # tool has no connector origin. The same name can exist in both kinds.
    source_kind: Optional[str] = None
    # Optional logical group used by generic agent-control heuristics that
    # should treat related tools as one repeated action stream.
    decision_group: Optional[str] = None
    # Host-built account identity of this connector's authorization; opaque to
    # core and shown only beside the source in the connector inventory.
    account_identity: Optional[str] = None
    # Concurrent-execution semantics (consumed by the ReAct in-turn scheduler).
    # ``read_only`` is the stronger declaration: the tool is guaranteed not to
    # write the filesystem / DB / any shared state. ``concurrency_safe`` is the
    # only field the scheduler reads: it is safe to run this tool concurrently
    # with other concurrency-safe tools in the same turn (idempotent, no
    # process-global side effects, independent of other tools' results in the
    # same turn). ``read_only`` implies ``concurrency_safe`` (enforced where the
    # metadata is constructed).
    read_only: bool = False
    concurrency_safe: bool = False
    # What a *remote* MCP server's own annotations claimed about this tool's
    # writes, or None for any tool that is not an MCP tool. Deliberately not
    # folded into ``read_only`` above: that field is a local guarantee the
    # scheduler acts on (it implies ``concurrency_safe``), while this one is
    # an untrusted third-party hint that must never widen what the scheduler
    # is allowed to do. Kept as the declaration's three states rather than a
    # boolean so "the server said read-only" stays distinguishable from "the
    # server said nothing" -- see ``MCPWriteHint``. A consumer gating an
    # action must treat everything except an explicit read-only claim as a
    # write, and must not treat even that claim as a security fact.
    mcp_write_hint: Optional[str] = None
    # Whether a *remote* MCP server's annotations explicitly declare this
    # tool a non-idempotent write (see ``classify_non_idempotent_write`` in
    # the MCP adapter), or None for any tool that is not an MCP tool.
    # Consumed by the same-turn duplicate-write guard, which reads metadata
    # rather than the concrete adapter so wrappers that forward only
    # ``.metadata`` (e.g. the sandbox wrapper) keep the declaration.
    mcp_non_idempotent_write: Optional[bool] = None
    # The boolean argument that turns this MCP call into a check-only call
    # the host's approval gate runs before asking the user (see
    # ``MCPApprovalGateTool``), or None. Declared only by the host's own
    # table of built-in connector tools, never by a remote server, and kept
    # here because wrappers such as the sandbox wrapper forward ``.metadata``.
    mcp_approval_precheck_argument: Optional[str] = None
    # A local tool author's own declaration that repeating this tool with
    # identical arguments produces an additional external effect (a create,
    # a send, a submission). Opt-in via a ``non_idempotent = True`` attribute
    # on the tool; consumed by the same-turn duplicate-write guard. Distinct
    # from ``mcp_non_idempotent_write``: this is a first-party guarantee,
    # that is an untrusted remote hint.
    non_idempotent: bool = False


def _write_hint_value(tool: Any) -> Optional[str]:
    """Read a tool's MCP write hint as a plain string, if it has one.

    ``getattr`` rather than an isinstance check against the MCP adapter:
    this module is the common tool contract and must not import a concrete
    adapter, and a wrapper that delegates the attribute has to work exactly
    like the adapter itself. A tool without the attribute reports ``None``,
    meaning "not an MCP declaration" -- distinct from an MCP tool whose
    server declared nothing, which reports ``"undeclared"``.
    """
    hint = getattr(tool, "write_hint", None)
    if hint is None:
        return None
    value = getattr(hint, "value", None)
    return value if isinstance(value, str) else None


def _non_idempotent_write_value(tool: Any) -> Optional[bool]:
    """Read a tool's MCP non-idempotent-write declaration, if it has one.

    Same duck-typing contract as ``_write_hint_value``: ``None`` means "not
    an MCP declaration", distinct from an MCP tool whose annotations do not
    declare a non-idempotent write, which reports ``False``.
    """
    declared = getattr(tool, "non_idempotent_write", None)
    return declared if isinstance(declared, bool) else None


def _approval_precheck_argument_value(tool: Any) -> Optional[str]:
    declared = getattr(tool, "approval_precheck_argument", None)
    return declared if isinstance(declared, str) and declared else None


@runtime_checkable
class Tool(Protocol):
    @property
    def metadata(self) -> ToolMetadata: ...

    def args_type(self) -> Type[BaseModel]: ...
    def return_type(self) -> Type[BaseModel]: ...
    def state_type(self) -> Optional[Type[BaseModel]]: ...

    def is_async(self) -> bool: ...

    def return_value_as_string(self, value: Any) -> str: ...

    async def run_json_async(self, args: Mapping[str, Any]) -> Any: ...
    def run_json_sync(self, args: Mapping[str, Any]) -> Any: ...

    async def save_state_json(self) -> Mapping[str, Any]: ...
    async def load_state_json(self, state: Mapping[str, Any]) -> None: ...


class AbstractBaseTool(ABC, Tool):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @property
    def tags(self) -> list[str]:
        return []

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name=self.name,
            description=self.description,
            tags=self.tags,
            visibility=getattr(self, "_visibility", ToolVisibility.PRIVATE),
            allow_users=getattr(self, "_allow_users", None),
            has_state=self.state_type() is not None,
            category=getattr(self, "category", ToolCategory.OTHER),
            source_server=getattr(self, "source_server", None),
            source_kind=getattr(self, "source_kind", None),
            decision_group=getattr(self, "decision_group", None),
            read_only=getattr(self, "read_only", False),
            # read_only implies concurrency_safe; fall back to the explicit flag.
            concurrency_safe=(
                getattr(self, "concurrency_safe", False)
                or getattr(self, "read_only", False)
            ),
            # Populated from whatever the concrete tool exposes, so an MCP
            # adapter's declaration reaches the common contract without every
            # other tool having to know the field exists. Stored as the
            # enum's value (a plain string) to keep this module free of a
            # dependency on the MCP adapter.
            mcp_write_hint=_write_hint_value(self),
            mcp_non_idempotent_write=_non_idempotent_write_value(self),
            mcp_approval_precheck_argument=_approval_precheck_argument_value(self),
            # ``is True`` so a truthy non-boolean never enrolls a tool in the
            # duplicate-write guard by accident.
            non_idempotent=getattr(self, "non_idempotent", None) is True,
        )

    @abstractmethod
    def args_type(self) -> Type[BaseModel]: ...

    @abstractmethod
    def return_type(self) -> Type[BaseModel]: ...

    def state_type(self) -> Optional[Type[BaseModel]]:
        return None

    def return_value_as_string(self, value: Any) -> str:
        return str(value)

    def is_async(self) -> bool:
        return callable(getattr(self, "run_json_async", None))

    @abstractmethod
    def run_json_sync(self, args: Mapping[str, Any]) -> Any: ...

    @abstractmethod
    async def run_json_async(self, args: Mapping[str, Any]) -> Any: ...

    async def save_state_json(self) -> Mapping[str, Any]:
        return {}

    async def load_state_json(self, state: Mapping[str, Any]) -> None:
        pass

    async def setup(self, task_id: Optional[str] = None) -> None:
        """
        Setup method called when a task starts.

        Override this method to initialize resources (connections, sessions, etc.)
        for the duration of a task. This is called once per task execution.

        Args:
            task_id: Optional task identifier for resource tracking
        """
        pass

    async def teardown(self, task_id: Optional[str] = None) -> None:
        """
        Teardown method called when a task completes.

        Override this method to clean up resources (close connections, release sessions, etc.)
        that were created during setup. This is called once per task completion,
        even if the task failed or was interrupted.

        Args:
            task_id: Optional task identifier for resource tracking
        """
        pass
