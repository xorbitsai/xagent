"""
Tool Factory for xagent

Provides a unified interface for creating tools with proper workspace binding
and configuration management.
"""

# mypy: ignore-errors

import asyncio
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Optional,
)

from sqlalchemy.orm import Session

from .....config import get_sandbox_enabled, get_uploads_dir
from .....core.task_runtime import FILE_OPERATION_ACCESS_VERSION_KEY
from .....core.workspace import TaskWorkspace
from ...core.knowledge_base_scope import KnowledgeBaseScopeError
from ...tool_result_spill import (
    SPILL_READ_TOOL_NAME,
    SpillRunBudget,
    SpillTarget,
    spill_dir_for_workspace,
)
from .base import BINDING_AUTHORIZED_CATEGORIES, AbstractBaseTool, Tool
from .config import (
    ACTOR_STDIO_SESSION_RUNTIME_UNAVAILABLE_REASON,
    BaseToolConfig,
    MCPFailurePolicy,
    MCPUnavailableSummary,
    RequiredMCPUnavailableError,
    enforce_mcp_failure_policy,
    normalize_tool_allowlist,
    run_with_tool_runtime_cleanup,
)
from .connector_runtime import ConnectorRef, ConnectorRuntimeError
from .output_filter_wrapper import OutputFilteredToolWrapper
from .selection_spec import ToolSelectionSpec

if TYPE_CHECKING:
    from .....sandbox.base import Sandbox
    from .....web.services.actor_mcp_runtime import ActorMCPStdioSessionIdentity
    from .mcp_adapter import MCPServerLoadFailure

    ActorMCPStdioSessionConsumer = Callable[
        ...,
        Any,
    ]

logger = logging.getLogger(__name__)

__all__ = ["ToolFactory", "ToolRegistry", "register_tool"]

# Artifact `file/` references are authorized by this workspace-bound reader.
_ARTIFACT_FILE_TOOL_NAME = "read_file"


def _extension_tool_origin(
    origins: Mapping[str, str] | None,
    tool_name: str,
) -> str:
    """Attribute one contributed tool name to the provider that sent it.

    Tool policy matches the raw ``tool.name``, while ``tool_origins`` is keyed
    by the stripped name. Try the raw key first and fall back to the stripped
    one so a padded name is not reported as coming from an unknown provider.
    """

    resolved = origins or {}
    if tool_name in resolved:
        return resolved[tool_name]
    return resolved.get(tool_name.strip(), "unknown")


def _full_stored_contribution(contribution: Any) -> Any:
    """Resolve a stored contribution back to its full, pre-policy form.

    Non-contribution values (including ``None``) pass through untouched so a
    duck-typed config keeps working.
    """

    # Imported lazily: ``core.task_runtime`` is a leaf module, but the factory
    # is imported from it indirectly through provider packages.
    from .....core.task_runtime import (
        TaskRuntimeContribution,
        full_task_runtime_contribution,
    )

    if isinstance(contribution, TaskRuntimeContribution):
        return full_task_runtime_contribution(contribution)
    return contribution


class ToolRegistry:
    """
    Global registry for tool creators using decorator pattern.

    Tools are registered using @register_tool decorator and automatically
    discovered during create_all_tools().

    Each registration may declare the tool ``categories`` it produces so
    that ``create_registered_tools`` can skip the creator entirely when
    a :class:`ToolSelectionSpec` excludes those categories. Creators that
    produce tools across multiple categories or that produce categories
    dynamically (MCP / Custom API) should leave ``categories`` unset and
    short-circuit internally based on the spec. Published-agent
    delegation uses a creator-specific dispatch because workforce worker
    tools can be injected by exact name without enabling the whole
    ``agent`` category.
    """

    # (creator, declared_categories, selection_gate) — declared_categories is
    # None for dynamic creators that filter internally based on the spec.
    _tool_creators: list[tuple[Callable, frozenset[str] | None, str | None]] = []
    _modules_imported = False

    @classmethod
    def register(
        cls,
        creator: Callable | None = None,
        *,
        categories: set | None = None,
        selection_gate: str | None = None,
    ) -> Callable:
        """
        Register a tool creator function.

        The creator function will be called during create_all_tools()
        with the current config. Creators must not blanket-catch their own
        failures: ``create_registered_tools`` is the single enforcement point
        for the exception contract described in its docstring.

        Usage (bare decorator, no category metadata):
            @register_tool
            def create_my_tools(config: BaseToolConfig) -> List[Tool]:
                return [MyTool(...)]

        Usage (with categories — registry can skip this creator when a
        ToolSelectionSpec excludes all declared categories):
            @register_tool(categories={"basic_tools"})
            def create_basic_tools(config: BaseToolConfig) -> List[Tool]:
                return [BasicTool(...)]

        Usage (with a creator-specific selection gate):
            @register_tool(categories={"agent"}, selection_gate="published_agent")
            def create_agent_tools(config: BaseToolConfig) -> List[Tool]:
                return get_published_agents_tools(...)
        """
        declared = frozenset(categories) if categories else None

        def _do_register(fn: Callable) -> Callable:
            cls._tool_creators.append((fn, declared, selection_gate))
            return fn

        # Bare form: ``@register_tool`` (no parens) — ``creator`` is the
        # decorated callable; apply immediately.
        if creator is not None:
            return _do_register(creator)
        # Parameterized form: ``@register_tool(categories=...)`` —
        # ``creator`` is None; return the actual decorator.
        return _do_register

    @classmethod
    def preload_tool_modules(cls) -> None:
        """Import and register every tool module now, ahead of the first task.

        Task-executing processes call this during startup, before they claim
        task commands. The imports are synchronous and pull in heavy optional
        dependencies (document parsers, ML libraries). Left to the first
        ``create_registered_tools`` call, they would run on the event loop of a
        process that is already serving, and every other coroutine on that loop
        would wait until they finish.

        Callers run this on the event loop thread, the thread that performs the
        lazy import, so module import-time behaviour is unchanged.

        The cost depends on what the process has already imported. A standalone
        worker (``xagent.web.worker``) has loaded none of the heavy dependencies
        by then and pays the full import here, one to a few seconds. A process
        that runs ``xagent.web.app`` (a combined host or a standby) has already
        imported most of them through its API routes, so this adds tens of
        milliseconds.

        Same import path and failure policy as the lazy call: a failure is
        logged, the modules are not marked imported, and the next
        ``create_registered_tools`` call retries.
        """
        cls._import_tool_modules()

    @classmethod
    def _import_tool_modules(cls):
        """Import tool modules to trigger @register_tool decorator registration."""
        if cls._modules_imported:
            return

        try:
            # Import tool modules in priority order - these imports trigger
            # @register_tool decorators
            from . import (  # noqa: F401 - imports trigger @register_tool decorators
                a2a_agent_tool,
                agent_tool,
                ask_user_tool,
                audio_tool,
                basic_tools,
                browser_tools,
                current_time_tool,
                custom_api_factory,
                find_app_connection_tool,
                image_tool,
                knowledge_tools,
                mcp_tools,
                music_tool,
                pptx_render_tool,
                pptx_tool,
                result_card_tool,
                skill_tools,
                sound_effect_tool,
                sql_tool,
                ssh_tools,
                translate_json,
                video_tool,
                vision_tool,
                workspace_file_tool,
            )

            cls._modules_imported = True
            logger.info("Tool modules imported and registered")
        except Exception as e:
            logger.warning(f"Failed to import tool modules: {e}")

    @staticmethod
    def _should_run_creator(
        declared_cats: frozenset[str] | None,
        spec: ToolSelectionSpec | None,
        selection_gate: str | None,
    ) -> bool:
        if selection_gate == "intrinsic":
            # Always-available tool: assemble for every non-NONE spec; a
            # zero-tools agent gets nothing.
            return spec is None or not spec.is_none()

        if selection_gate == "intrinsic_zero_tools":
            # Same, but also for a zero-tools spec that admits it (see
            # ``ZERO_TOOLS_ADMITTED_TOOL_NAMES``).
            return (
                spec is None
                or not spec.is_none()
                or bool(spec.zero_tools_admitted_names())
            )

        if spec is None or declared_cats is None:
            return True

        # Creator-specific gates remain authoritative in ALL mode. Actor-marked
        # tasks use an ALL spec with published-agent dispatch explicitly
        # disabled, and the creator must not be reached at all.
        if selection_gate == "published_agent":
            return spec.includes_published_agent()

        if selection_gate == "mcp":
            # ``mcp:<server>`` scopes land in ``mcp_servers`` only, leaving
            # ``categories`` without ``"mcp"``. Dispatch must read the spec's
            # own MCP predicate (which honors both the plain ``"mcp"`` category
            # and a server scope) rather than the category intersection below,
            # or a server-only spec would skip the MCP creator entirely.
            return spec.includes_mcp()

        if spec.categories is None:
            return True

        # After the gates above: a creator carrying both a gate and a
        # binding-authorized category must honour its gate first.
        if declared_cats & BINDING_AUTHORIZED_CATEGORIES:
            return spec.includes_binding_authorized()

        return bool(declared_cats & spec.categories)

    @classmethod
    async def create_registered_tools(cls, config: BaseToolConfig) -> list[Tool]:
        """Create tools from all registered creators.

        When ``config.get_tool_selection_spec()`` returns a spec,
        creators whose declared categories don't intersect
        ``spec.categories`` are skipped at the registry level (no
        creator call, no I/O) -- except a creator declaring a
        ``BINDING_AUTHORIZED_CATEGORIES`` category, dispatched per
        ``spec.includes_binding_authorized()``. Creators with no declared
        categories (dynamic ones: MCP / Custom API / Image / Audio) are always
        dispatched and are responsible for
        short-circuiting internally based on the spec.

        Exception contract for creators: ``ConnectorRuntimeError``,
        ``RequiredMCPUnavailableError`` and ``KnowledgeBaseScopeError``
        propagate to the caller; any other exception is logged as a warning
        and that creator contributes no tools. Creators rely on this and must
        not catch broadly themselves.
        """
        # Import tool modules to trigger decorator registration; a no-op once
        # startup has preloaded them (see ``preload_tool_modules``).
        cls._import_tool_modules()

        spec: ToolSelectionSpec | None = (
            config.get_tool_selection_spec()
            if hasattr(config, "get_tool_selection_spec")
            else None
        )
        tools: list[Tool] = []
        for creator, declared_cats, selection_gate in cls._tool_creators:
            # Registry-level skip: declared categories known and no
            # intersection with the spec's allowed categories. The helper
            # keeps both exceptions (published-agent, binding-authorized)
            # in one place.
            if not cls._should_run_creator(declared_cats, spec, selection_gate):
                continue
            try:
                created_tools = await creator(config)
                tools.extend(created_tools)
            except ConnectorRuntimeError:
                raise
            except RequiredMCPUnavailableError:
                raise
            except KnowledgeBaseScopeError:
                # Defence in depth only (see knowledge_tools.py's own
                # narrowing): the team hook is never invoked while tools are
                # being built, so nothing today raises this here. Kept so a
                # future change that does resolve the team layer during tool
                # build cannot have the typed error silently swallowed by
                # the blanket handler below.
                raise
            except Exception as e:
                logger.warning(
                    f"Tool creator {creator.__name__} failed: {e}", exc_info=True
                )

        # Sort tools by category priority
        tools = cls._sort_tools_by_category(tools)
        return tools

    @classmethod
    def _sort_tools_by_category(cls, tools: list[Tool]) -> list[Tool]:
        """Sort tools by category priority.

        General helpers precede code execution, network tools, domain tools
        and the internal fallback category.
        """
        from .base import ToolCategory

        # Define category priority order
        category_order = {
            category: priority
            for priority, category in enumerate(
                (
                    ToolCategory.BASIC,
                    ToolCategory.CODE_EXECUTION,
                    ToolCategory.WEB_TOOLS,
                    ToolCategory.KNOWLEDGE,
                    ToolCategory.FILE,
                    ToolCategory.VISION,
                    ToolCategory.IMAGE,
                    ToolCategory.VIDEO,
                    ToolCategory.AUDIO,
                    ToolCategory.BROWSER,
                    ToolCategory.PPT,
                    ToolCategory.DATABASE,
                    ToolCategory.MCP,
                    ToolCategory.SKILL,
                    ToolCategory.AGENT,
                    ToolCategory.SSH,
                    ToolCategory.OTHER,
                )
            )
        }

        def get_tool_priority(tool: Tool) -> int:
            """Get priority for a tool based on its category."""
            tool_category = tool.metadata.category
            return category_order.get(tool_category, 99)

        return sorted(tools, key=get_tool_priority)


# Decorator for easy import
register_tool = ToolRegistry.register


class ToolFactory:
    """
    Unified tool factory that handles tool creation with proper workspace binding.

    Tool categories are self-describing - each tool declares its own category
    via the metadata.category field. No need for manual category mapping.
    """

    @staticmethod
    async def create_all_tools(
        config: BaseToolConfig,
        apply_user_override_filter: bool = True,
        additional_tools: Iterable[Tool] | None = None,
        additional_tool_origins: Mapping[str, str] | None = None,
    ) -> list[Tool]:
        """Create tools within the config's optional prepared-runtime boundary.

        Task runtime extensions may supply ``additional_tools``; they enter the
        pipeline before selection, user policy, sandbox, and output filtering.
        """
        prepare_factory_runtime = getattr(type(config), "prepare_factory_runtime", None)
        handoff_factory_runtime = getattr(type(config), "handoff_factory_runtime", None)
        release_factory_runtime = getattr(
            type(config), "release_prepared_factory_runtime", None
        )
        abort_factory_runtime = getattr(type(config), "abort_factory_runtime", None)
        body_failed = False

        async def build_tools() -> list[Tool]:
            nonlocal body_failed
            try:
                if callable(prepare_factory_runtime):
                    await prepare_factory_runtime(config)
                # Prepare one shared workspace before invoking any registered
                # creator.  In particular, MCP-only selections must receive
                # the same workspace as full tool selections regardless of
                # creator registration order.
                await ToolFactory.create_workspace_async(config)
                resolved_additional_tools = additional_tools
                if resolved_additional_tools is None:
                    contribution = (
                        config.get_task_runtime_contribution()
                        if isinstance(config, BaseToolConfig)
                        else None
                    )
                    # Start every rebuild from the full, pre-policy
                    # contribution. The stored value may be a view narrowed by
                    # an earlier turn's tool policy; re-narrowing it would make
                    # each filter permanent even after the policy widens again.
                    contribution = _full_stored_contribution(contribution)
                    resolved_additional_tools = getattr(contribution, "tools", ())
                    resolved_additional_tool_origins = (
                        dict(getattr(contribution, "tool_origins", ()))
                        if additional_tool_origins is None
                        else dict(additional_tool_origins)
                    )
                else:
                    resolved_additional_tool_origins = dict(
                        additional_tool_origins or {}
                    )
                resolved_additional_tools = tuple(resolved_additional_tools or ())
                prepared_kwargs: dict[str, Any] = {
                    "apply_user_override_filter": apply_user_override_filter
                }
                if resolved_additional_tools:
                    prepared_kwargs["additional_tools"] = resolved_additional_tools
                    prepared_kwargs["additional_tool_origins"] = (
                        resolved_additional_tool_origins
                    )
                return await ToolFactory._create_all_tools_prepared(
                    config,
                    **prepared_kwargs,
                )
            except BaseException:
                body_failed = True
                raise

        def finalize_runtime() -> None:
            if body_failed and callable(abort_factory_runtime):
                abort_factory_runtime(config)
                return
            finalizer = (
                handoff_factory_runtime
                if callable(handoff_factory_runtime)
                else release_factory_runtime
            )
            if callable(finalizer):
                finalizer(config)

        return await run_with_tool_runtime_cleanup(
            build_tools,
            finalize_runtime,
            logger=logger,
            cleanup_error_message="Failed to finalize tool-factory runtime",
        )

    @staticmethod
    async def _create_all_tools_prepared(
        config: BaseToolConfig,
        apply_user_override_filter: bool = True,
        additional_tools: Iterable[Tool] = (),
        additional_tool_origins: Mapping[str, str] | None = None,
    ) -> list[Tool]:
        """
        Create all tools based on configuration.

        This is the unified entry point for tool creation. All tools are discovered
        automatically via @register_tool decorators based on the provided configuration.

        Args:
            config: Tool configuration object
            apply_user_override_filter: If True (default), tools disabled by the
                per-user override hook are filtered out. Set to False for the
                display layer so that disabled tools remain visible with
                ``enabled=False``.

        Returns:
            List of configured tools
        """
        from ....task_runtime import (
            TaskRuntimeContribution,
            reconcile_task_runtime_contribution_tools,
        )

        # Auto-discover tools from @register_tool decorators
        tools = await ToolRegistry.create_registered_tools(config)
        core_tool_occurrences = Counter(id(tool) for tool in tools)
        # Snapshot the core name space BEFORE extension tools are merged into
        # ``tools`` below, so it can never include a contributed name.
        core_tool_names = {
            tool.name for tool in tools if isinstance(getattr(tool, "name", None), str)
        }
        candidate_extension_tools = list(additional_tools)
        # Identity guard baseline for reconciliation below: it must reflect what
        # the contribution actually handed over, before malformed tools are
        # dropped, otherwise dropping one tool would disable structured
        # reconciliation for every other provider.
        candidate_extension_occurrences = Counter(
            id(tool) for tool in candidate_extension_tools
        )
        runtime_config = config if isinstance(config, BaseToolConfig) else None
        # Resolved back to the full, pre-policy contribution: the stored value
        # may be a view narrowed by an earlier build, and reconciliation must
        # re-derive from the full one so a widened policy restores what a
        # previous, more restrictive policy removed.
        contribution = _full_stored_contribution(
            runtime_config.get_task_runtime_contribution()
            if runtime_config is not None
            else None
        )
        # The structured, provider-owned view of the very same objects that were
        # handed to this call. Resolved up front so the malformed-tool filter
        # below can attribute a rejected tool to the provider that really sent
        # it, and so reconciliation can match survivors by identity.
        structured_contribution = (
            contribution
            if isinstance(contribution, TaskRuntimeContribution)
            and contribution.provider_contributions
            and Counter(id(tool) for tool in contribution.tools)
            == candidate_extension_occurrences
            else None
        )
        # ``additional_tool_origins`` is keyed by tool NAME, so two providers
        # contributing the same name collapse into a single entry and every
        # name-keyed diagnostic is attributed to whichever provider was merged
        # last. Keep an identity-keyed queue in provider-registry order instead.
        extension_tool_providers: dict[int, list[str]] = {}
        if structured_contribution is not None:
            for (
                provider_name,
                provider_contribution,
            ) in structured_contribution.provider_contributions:
                for tool in provider_contribution.tools:
                    extension_tool_providers.setdefault(id(tool), []).append(
                        provider_name
                    )
        extension_tools: list[Tool] = []
        extension_names: set[str] = set()
        if candidate_extension_tools:
            for tool in candidate_extension_tools:
                name = getattr(tool, "name", None)
                if not isinstance(name, str) or not name.strip():
                    raise TypeError(
                        "Task runtime extension contributed a tool without a "
                        "non-empty string 'name' attribute"
                    )
                # ``TaskRuntimeContribution.tools`` is untyped, so a provider can
                # hand over a plain LangChain ``@tool`` function whose
                # ``metadata`` is ``None``. Category sorting and downstream
                # metadata consumers would then raise and take down the whole
                # task's tool build, including every core tool. Drop only the
                # malformed contribution.
                if getattr(getattr(tool, "metadata", None), "category", None) is None:
                    owners = extension_tool_providers.get(id(tool))
                    provider = (
                        owners.pop(0)
                        if owners
                        else _extension_tool_origin(additional_tool_origins, name)
                    )
                    logger.warning(
                        "Dropping task runtime extension tool '%s' from '%s' "
                        "because it has no usable 'metadata.category'",
                        name.strip(),
                        provider,
                    )
                    continue
                # Track the RAW name: every policy stage below matches on
                # ``tool.name`` as-is, so a stripped bookkeeping name would make
                # a surviving padded name look like it was filtered out.
                extension_names.add(name)
                extension_tools.append(tool)
        extension_tool_occurrences = Counter(id(tool) for tool in extension_tools)
        if extension_tools:
            # Keep colliding candidates through the name-policy stages. A tool
            # filtered by task/user policy cannot collide at execution time.
            tools.extend(extension_tools)
            tools = ToolRegistry._sort_tools_by_category(tools)

        # Name-level filter via the spec's ``compute_allowed_names``
        # dispatch. The three return shapes encode the three modes:
        #
        #   None             — ALL mode, keep every tool from the registry
        #   frozenset()      — NONE mode, drop every tool
        #   frozenset({...}) — BY_CATEGORIES mode, keep only matching names
        #                      (plus any workforce ``name_allowlist`` injection)
        #
        # Sealed-type dispatch — the three modes are mutually exclusive
        # and impossible to confuse, unlike the older raw list whose
        # ``None`` vs ``[]`` distinction was a runtime truthiness check.
        # Configs that don't carry a spec default to ALL (full set).
        spec = (
            config.get_tool_selection_spec()
            if hasattr(config, "get_tool_selection_spec")
            else None
        )
        if spec is not None:
            # Prefer the spec. If a legacy concrete ``allowed_tools`` list
            # is ALSO present, warn rather than silently intersecting with
            # a possibly-stale list (issue #539): the spec is the source
            # of truth once supplied.
            legacy_when_spec = (
                config.get_allowed_tools()
                if hasattr(config, "get_allowed_tools")
                else None
            )
            if legacy_when_spec is not None:
                logger.warning(
                    "Both a ToolSelectionSpec and a legacy allowed_tools "
                    "list are set on %s; using the spec and ignoring the "
                    "legacy list (%d name(s)).",
                    type(config).__name__,
                    len(legacy_when_spec),
                )
            # Task-runtime contributions are an ID-level scope the spec cannot
            # see on its own: a contributed tool keeps the default
            # ``ToolCategory.OTHER``, which is never present in a configured
            # category set, so a category spec would silently drop all of them.
            # Pass the contributed names so BY_CATEGORIES can admit them on the
            # task-scoped opt-in, exactly like an ``mcp:<server>`` scope.
            #
            # Names already claimed by a core tool are excluded: the filter
            # below matches on NAME only, so admitting such a name would also
            # admit the identically named CORE tool even when the agent's
            # category policy excludes its real category. The colliding
            # contribution gains nothing from the bypass anyway — the
            # reconciliation pass below drops the offending provider for the
            # name collision regardless.
            allowed_names = spec.compute_allowed_names(
                tools,
                extension_tool_names=frozenset(
                    tool.name
                    for tool in extension_tools
                    if tool.name not in core_tool_names
                ),
            )
        else:
            # Legacy contract: ``BaseToolConfig.get_allowed_tools()`` is
            # still a public accessor on non-WebToolConfig subclasses
            # (e.g. the standalone ``ToolConfig`` in
            # core/tools/adapters/vibe/config.py:201). A caller that
            # hasn't migrated to ToolSelectionSpec still expresses the
            # name allow-list there; honour it so legacy ``ToolConfig``
            # callers (third-party / standalone embedding) keep working.
            #   None       — no filter (full default set)
            #   []         — explicit zero tools
            #   [...]      — concrete name allow-list
            legacy_list = (
                config.get_allowed_tools()
                if hasattr(config, "get_allowed_tools")
                else None
            )
            allowed_names = None if legacy_list is None else frozenset(legacy_list)

        if allowed_names is not None:
            tools = [tool for tool in tools if tool.name in allowed_names]
            if allowed_names:
                logger.info(
                    f"Filtered tools to {len(tools)} allowed tools: {[t.name for t in tools]}"
                )

        # Filter out tools disabled by per-user hook policy (execution layer)
        if apply_user_override_filter:
            overrides = getattr(config, "get_user_tool_overrides", lambda: {})()
            if overrides:
                disabled_by_hook = {
                    name
                    for name, ov in overrides.items()
                    if ov and ov.get("enabled") is False
                }
                if disabled_by_hook:
                    tools = [
                        tool for tool in tools if tool.name not in disabled_by_hook
                    ]

            # Positive allowlist filter (execution layer). When the hook
            # returns a concrete list, keep only tools whose name is in it.
            # Applied to the already-built list — including dynamically loaded
            # MCP tools — so no tool-universe enumeration is needed. ``None``
            # means "no allowlist configured" and skips filtering; an empty
            # list is an explicit "no tools allowed".
            allowlist = normalize_tool_allowlist(
                getattr(config, "get_user_tool_allowlist", lambda: None)()
            )
            if allowlist is not None:
                allowed_by_hook = set(allowlist)
                tools = [tool for tool in tools if tool.name in allowed_by_hook]

        # Classify surviving occurrences, not just object identities. Two
        # providers are allowed to return the same tool object; a bare set of
        # ``id()`` values would collapse those contributions and could retain
        # the occurrence owned by a provider that reconciliation dropped.
        remaining_core_occurrences = core_tool_occurrences.copy()
        policy_surviving_core_tools: list[Tool] = []
        policy_surviving_extension_tools: list[Tool] = []
        for tool in tools:
            tool_id = id(tool)
            if remaining_core_occurrences[tool_id] > 0:
                remaining_core_occurrences[tool_id] -= 1
                policy_surviving_core_tools.append(tool)
            elif extension_tool_occurrences[tool_id] > 0:
                policy_surviving_extension_tools.append(tool)
        policy_surviving_extension_names = {
            tool.name for tool in policy_surviving_extension_tools
        }
        dropped_extension_names = extension_names - policy_surviving_extension_names
        if dropped_extension_names:
            dropped_by_provider: dict[str, list[str]] = {}
            for name in sorted(dropped_extension_names):
                provider = _extension_tool_origin(additional_tool_origins, name)
                dropped_by_provider.setdefault(provider, []).append(name.strip())
            logger.warning(
                "Task runtime extension tools were filtered by task tool policy: %s",
                "; ".join(
                    f"{provider}=[{', '.join(names)}]"
                    for provider, names in sorted(dropped_by_provider.items())
                ),
            )

        # Gate on the UNFILTERED candidate list, not on the names that survived
        # the malformed-tool filter: when every tool a provider contributed was
        # rejected there is nothing left in ``extension_names``, yet the stored
        # contribution still carries that provider's prompt environment and
        # modality preference and must be reconciled away too.
        if candidate_extension_tools:
            contribution_reconciled = False
            if structured_contribution is not None:
                # Match survivors by object identity. A tool this factory
                # rejected above must not be able to claim its name back and
                # evict a different provider's accepted tool of the same name.
                reconciled, conflicts = reconcile_task_runtime_contribution_tools(
                    structured_contribution,
                    available_tools=policy_surviving_extension_tools,
                    reserved_tool_names={
                        tool.name for tool in policy_surviving_core_tools
                    },
                )
                runtime_config.set_task_runtime_contribution(reconciled)

                accepted_extension_occurrences = Counter(
                    id(tool) for tool in reconciled.tools
                )
                remaining_core_occurrences = core_tool_occurrences.copy()
                retained_tools: list[Tool] = []
                for tool in tools:
                    tool_id = id(tool)
                    if remaining_core_occurrences[tool_id] > 0:
                        remaining_core_occurrences[tool_id] -= 1
                        retained_tools.append(tool)
                    elif accepted_extension_occurrences[tool_id] > 0:
                        accepted_extension_occurrences[tool_id] -= 1
                        retained_tools.append(tool)
                tools = retained_tools
                contribution_reconciled = True
                for conflict in conflicts:
                    logger.warning(
                        "Dropping task runtime extension '%s' because its "
                        "post-policy tool names collide: %s",
                        conflict.provider,
                        ", ".join(conflict.tool_names),
                    )
            # No name-only fallback: an unstructured contribution carries no
            # per-provider view to reconcile, and matching survivors by name
            # would let a tool this factory already rejected claim the name of
            # a different provider's accepted tool. Such a contribution falls
            # through to the duplicate-name guard below instead.

            if not contribution_reconciled:
                claimed_names = {tool.name for tool in policy_surviving_core_tools}
                for tool in policy_surviving_extension_tools:
                    name = tool.name
                    if name in claimed_names:
                        provider = _extension_tool_origin(additional_tool_origins, name)
                        raise ValueError(
                            f"Task runtime extension '{provider}' contributed "
                            f"duplicate tool '{name}'"
                        )
                    claimed_names.add(name)

        from .sandboxed_tool.sandbox_config import resolve_sandbox_config

        sandbox = config.get_sandbox()
        needs_sandbox = any(
            (policy := resolve_sandbox_config(tool)) is not None and policy.enabled
            for tool in tools
        )
        if (
            get_sandbox_enabled()
            and sandbox is None
            and needs_sandbox
            and apply_user_override_filter
        ):
            raise RuntimeError(
                "Configured sandbox is unavailable; backend execution is disabled."
            )

        # Wrap sandbox-enabled tools if sandbox is available
        sandbox = config.get_sandbox()
        if sandbox is not None:
            # The override/allowlist loads above may have re-opened a read
            # transaction on the config session after the MCP creator's
            # release; workspace setup below awaits sandbox exec (external
            # I/O), so release the pooled connection again first
            # (issue #889).
            release = getattr(config, "release_db_connection", None)
            if callable(release):
                release()
            workspace = (
                config.get_task_runtime_workspace()
                if isinstance(config, BaseToolConfig)
                else None
            )
            if workspace is None:
                workspace = await ToolFactory.create_workspace_async(config)
            if workspace is not None:
                directories = workspace.get_allowed_dirs()
                # Mount coverage is sufficient only when the backend-side
                # directories already exist. TaskWorkspace creates them in
                # its constructor; MockWorkspace deliberately does not, so it
                # must retain the historical in-sandbox mkdir fallback.
                directories_exist_on_backend_storage = all(
                    Path(directory).is_dir() for directory in directories
                )
                # Resolve on the concrete type: getattr(instance, ...) against
                # unittest.mock.Mock auto-creates an attribute and would make
                # an unimplemented capability look present. Instance-only
                # duck-typed capabilities intentionally keep the safe fallback.
                host_mount_check = getattr(
                    type(sandbox), "workspace_dirs_are_host_mounted", None
                )
                workspace_is_host_mounted = False
                if directories_exist_on_backend_storage and callable(host_mount_check):
                    try:
                        workspace_is_host_mounted = (
                            host_mount_check(sandbox, directories) is True
                        )
                    except Exception:
                        # This is an optimization probe. If it cannot prove
                        # coverage, preserve the pre-optimization behavior
                        # instead of failing task/tool creation.
                        logger.warning(
                            "Workspace host-mount coverage check failed; "
                            "falling back to sandbox directory setup",
                            exc_info=True,
                        )
                if not workspace_is_host_mounted:
                    from .sandboxed_tool.sandboxed_tool_wrapper import (
                        create_workspace_in_sandbox,
                        resolve_primary_sandbox,
                    )

                    setup_sandbox = resolve_primary_sandbox(sandbox)
                    await create_workspace_in_sandbox(setup_sandbox, workspace)
            from .agent_tool import AgentTool

            tools = [
                tool.with_sandbox(sandbox, workspace)
                if isinstance(tool, AgentTool)
                else tool
                for tool in tools
            ]
            tools = await ToolFactory._wrap_sandbox_tools(tools, sandbox)

        # Apply output filtering to all tools
        tools = ToolFactory._apply_output_filters(tools, config)

        logger.info(f"Created {len(tools)} tools from configuration")
        return tools

    @staticmethod
    def _apply_output_filters(tools: list[Tool], config: BaseToolConfig) -> list[Tool]:
        """Apply output filtering to all tools.

        Args:
            tools: Original tool list
            config: Tool configuration

        Returns:
            Tool list with output filtering applied
        """
        max_chars = config.get_max_output_length()
        max_fields = config.get_max_field_count()
        max_recursion = config.get_max_recursion_depth()
        spill_target = ToolFactory._resolve_spill_target(tools, max_chars)
        # One budget per tool-set construction, shared by reference with
        # every wrapper built below: the 64-file cap accumulates across every
        # tool result produced while this one set of tools is in use -- not
        # per tool, not per call, and not per run. It holds a lock, so it must
        # never be copied, deep-copied, asdict'ed or pickled -- see its
        # docstring in tool_result_spill.py.
        spill_run_budget = SpillRunBudget()

        filtered_tools: list[Tool] = []
        for tool in tools:
            # Only wrap AbstractBaseTool instances
            if isinstance(tool, AbstractBaseTool):
                is_spill_reader = tool.name == SPILL_READ_TOOL_NAME
                wrapper = OutputFilteredToolWrapper(
                    target_tool=tool,
                    max_chars=max_chars,
                    max_fields=max_fields,
                    max_recursion=max_recursion,
                    # The stored-result reader never spills its own output:
                    # its oversized-item shape carries content_preview, which
                    # is not an envelope field and would be replaced by the
                    # placeholder, so a read-back would return nothing.
                    spill_target=None if is_spill_reader else spill_target,
                    spill_run_budget=spill_run_budget,
                )
                filtered_tools.append(wrapper)
            else:
                # For non-AbstractBaseTool tools, keep as is
                filtered_tools.append(tool)

        filtered_tools = ToolFactory.sync_artifact_ref_permissions(filtered_tools)

        if filtered_tools:
            logger.debug(
                f"Applied output filtering to {len(filtered_tools)} tools "
                f"(max_chars={max_chars}, max_fields={max_fields}, max_recursion={max_recursion})"
            )

        return filtered_tools

    @staticmethod
    def sync_artifact_ref_permissions(tools: list[Tool]) -> list[Tool]:
        """Return copies bound to the authority of the tool set that will execute.

        An SDK allowlist can drop a reader after wrapping, and a wrapper may be
        shared by independently configured sets, so the passed wrappers are
        never rebound in place. Each clone's input spill root comes from the
        effective reader, leaving the writer's own spill target untouched.
        """
        unwrapped = [ToolFactory._unwrap_output_filter(tool) for tool in tools]
        file_workspace = ToolFactory._resolve_artifact_workspace(
            unwrapped, _ARTIFACT_FILE_TOOL_NAME
        )
        spill_workspace = ToolFactory._resolve_artifact_workspace(
            unwrapped, SPILL_READ_TOOL_NAME
        )
        workspace = file_workspace if file_workspace is not None else spill_workspace
        # Input spill refs read from the reader's directory, not the writer's.
        spill_root = (
            Path(spill_dir_for_workspace(spill_workspace.workspace_dir))
            if spill_workspace is not None
            else None
        )
        synced: list[Tool] = []
        for tool in tools:
            if not isinstance(tool, OutputFilteredToolWrapper):
                synced.append(tool)
                continue
            # The spill reader takes literal names, never references.
            is_spill_reader = tool.name == SPILL_READ_TOOL_NAME
            synced.append(
                tool.with_artifact_ref_permissions(
                    artifact_workspace=None if is_spill_reader else workspace,
                    allow_file_refs=file_workspace is not None and not is_spill_reader,
                    allow_spill_refs=spill_workspace is not None
                    and not is_spill_reader,
                    artifact_spill_root=None if is_spill_reader else spill_root,
                )
            )
        return synced

    @staticmethod
    def _unwrap_output_filter(tool: Tool) -> Tool:
        while isinstance(tool, OutputFilteredToolWrapper):
            tool = tool._target
        return tool

    @staticmethod
    def _resolve_artifact_workspace(
        tools: list[Tool], tool_name: str
    ) -> "TaskWorkspace | None":
        """Return the real task workspace the named reader is bound to, if any.

        Artifact references need exact task authority, so a mock workspace (the
        tool-listing endpoint) or a set without that task-bound reader gets
        none, and the reference kind it authorizes fails closed in the wrapper.
        Pass ``read_file`` for ``file/`` references and ``read_tool_result``
        for ``spill/`` references; each kind is authorized only by its own
        reader.
        """
        from .function import FunctionTool
        from .sandboxed_tool.sandbox_config import extract_bound_method_target

        for tool in tools:
            if getattr(tool, "name", None) != tool_name:
                continue
            if not isinstance(tool, FunctionTool):
                continue
            target = extract_bound_method_target(tool)
            if target is None:
                continue
            workspace = getattr(target[0], "workspace", None)
            if isinstance(workspace, TaskWorkspace):
                return workspace
        return None

    @staticmethod
    def _resolve_spill_target(
        tools: list[Tool], max_chars: int
    ) -> "SpillTarget | None":
        """Find this tool set's read_tool_result bound to a real task workspace.

        A stored result is only useful if the model can read it back, so the
        decision rests on the reader itself: a target is built only when the
        tool set contains a FunctionTool named SPILL_READ_TOOL_NAME whose
        function is a bound method on an instance exposing a `workspace`
        attribute (WorkspaceFileTools), looked at before any tool has been
        wrapped for output filtering, and only when that workspace is a
        TaskWorkspace. The tool-listing endpoint binds the file tools to a
        MockWorkspace, which never creates directories on disk, so it must
        not get a spill target. The directory comes from
        spill_dir_for_workspace, the same function the execution context and
        the stored-result reader use.

        No such reader means no spill target, and the tool set keeps today's
        truncation behavior unchanged: a deployment with no file tools, one
        whose tool policy removes read_tool_result by name (a legacy
        allowed_tools list, a per-user disabled-tools table or a per-user
        allowlist written before the reader existed, any of which can keep
        read_file while dropping the reader), or a tool set bound to a mock
        workspace. A tool with the reader's name that is not a FunctionTool
        -- a task runtime extension may contribute one when the file tools
        are disabled -- has no bound method to inspect, so it is treated the
        same as a reader not bound to a task workspace.
        """
        from .function import FunctionTool
        from .sandboxed_tool.sandbox_config import extract_bound_method_target

        found_reader = False
        for tool in tools:
            if getattr(tool, "name", None) != SPILL_READ_TOOL_NAME:
                continue
            found_reader = True
            if not isinstance(tool, FunctionTool):
                continue
            target = extract_bound_method_target(tool)
            if target is None:
                continue
            instance, _ = target
            workspace = getattr(instance, "workspace", None)
            if not isinstance(workspace, TaskWorkspace):
                continue
            return SpillTarget(
                spill_dir=spill_dir_for_workspace(workspace.workspace_dir),
                max_chars=max_chars,
            )
        if found_reader:
            logger.info(
                "Tool result spill disabled: read_tool_result is not bound "
                "to a task workspace (tools=%d)",
                len(tools),
            )
        else:
            logger.info(
                "Tool result spill disabled: no read_tool_result in the tool "
                "set (tools=%d)",
                len(tools),
            )
        return None

    @staticmethod
    async def _wrap_sandbox_tools(tools: list[Tool], sandbox: Any) -> list[Tool]:
        """Wrap sandbox-enabled tools with SandboxedToolWrapper.

        Args:
            tools: Original tool list
            sandbox: Sandbox instance

        Returns:
            Tool list with sandbox-enabled tools wrapped
        """
        from .sandboxed_tool.sandbox_config import resolve_sandbox_config
        from .sandboxed_tool.sandboxed_tool_wrapper import create_sandboxed_tool

        wrapped_tools: list[Tool] = []
        for tool in tools:
            sb_config = resolve_sandbox_config(tool)
            if sb_config is not None and sb_config.enabled:
                try:
                    wrapped = await create_sandboxed_tool(
                        tool=tool,
                        sandbox=sandbox,
                    )
                    wrapped_tools.append(wrapped)
                    logger.info(f"Wrapped tool '{tool.name}' with sandbox")
                except Exception as e:
                    logger.error(
                        "Failed to prepare sandboxed tool '%s'",
                        tool.name,
                        exc_info=True,
                    )
                    raise RuntimeError(
                        "Sandboxed tool could not be prepared; backend execution is disabled."
                    ) from e
            else:
                wrapped_tools.append(tool)
        return wrapped_tools

    # New unified tool creation methods
    @staticmethod
    async def create_workspace_async(
        config: BaseToolConfig,
        *,
        strict: bool = False,
    ) -> TaskWorkspace | None:
        """Build a task workspace without blocking an async tool creator."""

        workspace_getter = getattr(config, "get_task_runtime_workspace", None)
        workspace = workspace_getter() if callable(workspace_getter) else None
        if workspace is not None:
            return workspace
        workspace_config_getter = getattr(config, "get_workspace_config", None)
        if not callable(workspace_config_getter):
            return None
        workspace_config = workspace_config_getter()
        if strict:
            workspace = await asyncio.to_thread(
                ToolFactory.create_workspace,
                workspace_config,
                strict=True,
            )
        else:
            # Keep the ordinary call signature compatible with integrations
            # that monkeypatch the legacy one-argument factory.
            workspace = await asyncio.to_thread(
                ToolFactory.create_workspace,
                workspace_config,
            )
        workspace_setter = getattr(config, "set_task_runtime_workspace", None)
        if callable(workspace_setter):
            workspace_setter(workspace)
        return workspace

    @staticmethod
    def create_workspace(
        workspace_config: dict[str, Any] | None,
        *,
        strict: bool = False,
    ) -> TaskWorkspace | None:
        """Create a workspace from a tool configuration.

        Uses MockWorkspace for tool listing scenarios to avoid creating
        unnecessary directories on disk.
        """
        if not workspace_config:
            return None

        try:
            task_id = workspace_config.get("task_id")

            # Use MockWorkspace for tool listing scenarios
            # This avoids creating unnecessary directories on disk
            if task_id in ("tools_list", "_mock_", None):
                from ....workspace import MockWorkspace

                logger.debug(f"Using MockWorkspace for task_id='{task_id}'")
                return MockWorkspace(
                    id=task_id or "_mock_",
                    base_dir=workspace_config.get("base_dir") or str(get_uploads_dir()),
                )

            # Real task - create actual workspace.
            # IMPORTANT: forward `allowed_external_dirs` so that file tools can
            # access files outside the per-task workspace directory (e.g. the
            # user's upload directory). Otherwise read_file/read_csv_file will
            # reject every uploaded file as "outside the allowed directory".
            from ....workspace import WorkspaceManager

            workspace_manager = WorkspaceManager()
            workspace = workspace_manager.get_or_create_workspace(
                workspace_config.get("base_dir") or str(get_uploads_dir()),
                task_id or "default",
                allowed_external_dirs=workspace_config.get("allowed_external_dirs"),
                db_task_id=workspace_config.get("db_task_id"),
                scope_segments=tuple(workspace_config.get("scope_segments") or ()),
                durable_storage_segments=workspace_config.get(
                    "durable_storage_segments"
                ),
            )
            user_id = workspace_config.get("user_id")
            if isinstance(user_id, int):
                workspace.owner_user_id = user_id
            workspace.file_operation_access_version = workspace_config.get(
                FILE_OPERATION_ACCESS_VERSION_KEY
            )
            return workspace
        except Exception as e:
            logger.warning("Failed to create workspace: %s", e, exc_info=True)
            if strict:
                raise
            return None

    @staticmethod
    def _create_workspace(
        workspace_config: dict[str, Any] | None,
    ) -> TaskWorkspace | None:
        """Backward-compatible alias for callers on older core revisions."""

        return ToolFactory.create_workspace(workspace_config)

    @staticmethod
    def _create_unavailable_mcp_tool(
        *,
        server_name: object,
        server_id: object = None,
        reason: object = None,
        message: object = None,
        failure_code: object = None,
        cause_type: str | None = None,
        status_code: int | None = None,
    ) -> Tool:
        """Build the shared server-scoped unavailable MCP tool."""
        from ....agent.result import normalize_tool_failure_code
        from .mcp_adapter import UnavailableMCPTool

        kwargs: dict[str, Any] = {
            "server_name": server_name if isinstance(server_name, str) else "",
            "server_id": server_id,
            "failure_code": normalize_tool_failure_code(failure_code),
        }
        if isinstance(reason, str):
            kwargs["reason"] = reason
        if isinstance(message, str):
            kwargs["message"] = message
        kwargs["cause_type"] = cause_type
        kwargs["status_code"] = status_code
        return UnavailableMCPTool(**kwargs)

    @staticmethod
    def _mcp_connector_refs(
        configs_by_name: dict[str, dict[str, Any]],
    ) -> dict[str, ConnectorRef]:
        """Persisted connector identity per MCP server name.

        The approval gate needs the authoritative persisted server id, which
        the transport mapping handed to the loader deliberately does not
        carry (a sandbox guest must never receive host authorization
        identity). Both loader seams below build the mapping here so they
        cannot drift apart, and so the bool-safe positive-int check exists
        once: ``bool`` is an ``int`` subclass, and ``True`` would otherwise
        become connector id 1 -- some other tenant's server.
        """

        refs: dict[str, ConnectorRef] = {}
        for server_name, config in configs_by_name.items():
            server_id = config.get("id")
            if type(server_id) is not int or server_id <= 0:
                continue
            refs[server_name] = ConnectorRef("mcp", server_id)
        return refs

    @staticmethod
    def _mcp_account_identities(
        configs_by_name: dict[str, dict[str, Any]],
    ) -> dict[str, str]:
        """Host-rendered account identity per MCP server name."""
        return {
            server_name: config["account_identity"]
            for server_name, config in configs_by_name.items()
            if isinstance(config.get("account_identity"), str)
            and config["account_identity"]
        }

    @classmethod
    def _unavailable_mcp_tools_from_load_failures(
        cls,
        failures: tuple["MCPServerLoadFailure", ...],
        configs_by_name: dict[str, dict[str, Any]],
    ) -> list[Tool]:
        """Convert structured load failures to one unavailable tool per server.

        A failure without a ``cause_type`` reports its ``error_type`` as the
        cause, so the setup summary names the exception class whenever the
        loader caught one.
        """
        from .mcp_adapter import mcp_load_failure_message

        tools: list[Tool] = []
        seen_servers: set[str] = set()
        for failure in failures:
            if failure.server_name in seen_servers:
                continue
            seen_servers.add(failure.server_name)
            config = configs_by_name.get(failure.server_name, {})
            inner_config = config.get("config")
            server_id = config.get("id")
            if server_id is None and isinstance(inner_config, dict):
                server_id = inner_config.get("server_id")
            tools.append(
                cls._create_unavailable_mcp_tool(
                    server_name=failure.server_name,
                    server_id=server_id,
                    reason=failure.phase.value,
                    message=mcp_load_failure_message(failure.phase),
                    cause_type=failure.cause_type or failure.error_type,
                    status_code=failure.status_code,
                )
            )
        return tools

    @staticmethod
    def _mcp_unavailable_summaries(
        tools: Iterable[Tool],
    ) -> tuple[MCPUnavailableSummary, ...]:
        """Project unavailable tools into the shared strict-policy contract."""
        from .mcp_adapter import UnavailableMCPTool

        return tuple(
            MCPUnavailableSummary.from_values(
                tool.server_name,
                tool.unavailability_reason,
                cause_type=tool.unavailability_cause_type,
                status_code=tool.unavailability_status_code,
            )
            for tool in tools
            if isinstance(tool, UnavailableMCPTool)
        )

    @staticmethod
    async def _create_mcp_tools_from_configs(
        mcp_configs: list[dict[str, Any]],
        sandbox: Optional["Sandbox"] = None,
        workspace: Any | None = None,
        actor_stdio_session_identities: "Mapping[str, ActorMCPStdioSessionIdentity] | None" = None,
        actor_stdio_session_consumer: "ActorMCPStdioSessionConsumer | None" = None,
    ) -> list[Tool]:
        """Create MCP tools while keeping actor session identity host-only."""
        try:
            from .mcp_adapter import load_mcp_tools_as_agent_tools
            from .mcp_approval_gate import gate_mcp_tools

            unavailable_tools: list[Tool] = []
            normal_configs: list[dict[str, Any]] = []

            for config in mcp_configs:
                inner_config = config.get("config")
                if isinstance(inner_config, dict) and inner_config.get("unavailable"):
                    try:
                        server_name = config.get("name")
                        unavailable_tools.append(
                            ToolFactory._create_unavailable_mcp_tool(
                                server_name=server_name,
                                server_id=inner_config.get("server_id"),
                                reason=inner_config.get("reason"),
                                message=inner_config.get("message"),
                                failure_code=inner_config.get("failure_code"),
                            )
                        )
                    except Exception as e:
                        logger.warning(
                            "Failed to create unavailable MCP tool for server '%s': %s",
                            config.get("name", "<unknown>"),
                            type(e).__name__,
                        )
                    continue
                normal_configs.append(config)

            normal_tools: list[Tool] = []
            if normal_configs:
                connections: dict[str, Any] = {}
                configs_by_name: dict[str, dict[str, Any]] = {}
                session_requests: list[tuple[str, dict[str, Any], Any]] = []
                session_identities = actor_stdio_session_identities or {}
                try:
                    # Convert configs to connection format
                    for config in normal_configs:
                        inner_config = config.get("config")
                        if not isinstance(inner_config, dict):
                            logger.warning(
                                "MCP server config 'config' field for server "
                                "'%s' must be a dictionary, got %s",
                                config.get("name", "<unknown>"),
                                type(inner_config).__name__,
                            )
                            unavailable_tools.append(
                                ToolFactory._create_unavailable_mcp_tool(
                                    server_name=config.get("name"),
                                    server_id=config.get("id"),
                                    reason="invalid_config",
                                    message="MCP server configuration is unavailable.",
                                )
                            )
                            continue
                        server_name = config.get("name")
                        if not isinstance(server_name, str):
                            unavailable_tools.append(
                                ToolFactory._create_unavailable_mcp_tool(
                                    server_name=server_name,
                                    server_id=config.get("id"),
                                    reason="invalid_config",
                                    message="MCP server configuration is unavailable.",
                                )
                            )
                            continue
                        transport = config.get("transport")
                        if not isinstance(transport, str):
                            unavailable_tools.append(
                                ToolFactory._create_unavailable_mcp_tool(
                                    server_name=server_name,
                                    server_id=config.get("id"),
                                    reason="invalid_config",
                                    message="MCP server configuration is unavailable.",
                                )
                            )
                            continue
                        connection_config = {
                            "transport": transport,
                            **inner_config,
                        }
                        for runtime_key in (
                            "runtime_bindings",
                            "runtime_input_schema",
                            "connector_runtime",
                            "allow_delegated_authorization",
                            "signed_uploads",
                        ):
                            if runtime_key in config:
                                connection_config[runtime_key] = config[runtime_key]

                        # Fix args field if it's a string instead of list
                        if "args" in connection_config and isinstance(
                            connection_config["args"], str
                        ):
                            # Split args string to list, handling quoted arguments
                            import shlex

                            try:
                                connection_config["args"] = shlex.split(
                                    connection_config["args"]
                                )
                                logger.info(
                                    f"Converted args string to list: {connection_config['args']}"
                                )
                            except Exception as e:
                                logger.warning(f"Failed to parse args string: {e}")
                                # Fallback to simple split
                                connection_config["args"] = connection_config[
                                    "args"
                                ].split()

                        configs_by_name[server_name] = config
                        session_identity = session_identities.get(server_name)
                        if session_identity is not None:
                            if actor_stdio_session_consumer is None:
                                unavailable_tools.append(
                                    ToolFactory._create_unavailable_mcp_tool(
                                        server_name=server_name,
                                        server_id=config.get("id"),
                                        reason=ACTOR_STDIO_SESSION_RUNTIME_UNAVAILABLE_REASON,
                                        message=(
                                            "MCP server session runtime is unavailable."
                                        ),
                                    )
                                )
                                continue
                            session_requests.append(
                                (server_name, connection_config, session_identity)
                            )
                            continue
                        connections[server_name] = connection_config

                    for server_name, connection, identity in session_requests:
                        try:
                            consumed_tools = await actor_stdio_session_consumer(
                                server_name=server_name,
                                connection=connection,
                                session_identity=identity,
                                sandbox=sandbox,
                            )
                            # This consumer bypasses the generic MCP loader
                            # (it binds a host-only execution scope), so the
                            # loader's gate wrapping never sees these tools.
                            # They are ordinary dispatchable MCP adapters, so
                            # the wrapping has to happen here instead -- with
                            # the same persisted connector identity the
                            # loader route carries.
                            normal_tools.extend(
                                gate_mcp_tools(
                                    consumed_tools,
                                    connector_ref=ToolFactory._mcp_connector_refs(
                                        {server_name: configs_by_name[server_name]}
                                    ).get(server_name),
                                    account_identity=configs_by_name[server_name].get(
                                        "account_identity"
                                    ),
                                )
                            )
                        except ConnectorRuntimeError:
                            raise
                        except Exception as exc:
                            logger.warning(
                                "Actor stdio session consumer failed for server '%s' (%s)",
                                server_name,
                                type(exc).__name__,
                            )
                            unavailable_tools.append(
                                ToolFactory._create_unavailable_mcp_tool(
                                    server_name=server_name,
                                    server_id=configs_by_name[server_name].get("id"),
                                    reason=ACTOR_STDIO_SESSION_RUNTIME_UNAVAILABLE_REASON,
                                    message=(
                                        "MCP server session runtime is unavailable."
                                    ),
                                )
                            )

                    # Load MCP tools
                    if connections:
                        load_result = await load_mcp_tools_as_agent_tools(
                            connections,
                            connector_refs=ToolFactory._mcp_connector_refs(
                                configs_by_name
                            ),
                            account_identities=ToolFactory._mcp_account_identities(
                                configs_by_name
                            ),
                            sandbox=sandbox,
                            workspace=workspace,
                            # An agent build: reuse a recent stdio listing
                            # instead of spawning the server again (#3926).
                            discovery_cache=True,
                        )
                        normal_tools.extend(load_result.tools)
                        unavailable_tools.extend(
                            ToolFactory._unavailable_mcp_tools_from_load_failures(
                                load_result.failures,
                                configs_by_name,
                            )
                        )
                except ConnectorRuntimeError:
                    raise
                except Exception as e:
                    logger.warning("Failed to create MCP tools (%s)", type(e).__name__)
                    for server_name, config in configs_by_name.items():
                        unavailable_tools.append(
                            ToolFactory._create_unavailable_mcp_tool(
                                server_name=server_name,
                                server_id=config.get("id"),
                                reason="loader_failed",
                                message="MCP server tools could not be loaded.",
                            )
                        )

            return unavailable_tools + normal_tools
        except ConnectorRuntimeError:
            raise
        except Exception as e:
            logger.warning(f"Failed to create MCP tools: {e}")
            return []

    @classmethod
    async def create_mcp_tools(
        cls,
        db: Session,
        user_id: int | None = None,
        *,
        mcp_failure_policy: MCPFailurePolicy = MCPFailurePolicy.BEST_EFFORT,
    ):
        """Create MCP tools from database configuration.

        Args:
            db: Database session
            user_id: User ID for filtering MCP servers
            mcp_failure_policy: Caller-owned handling for unavailable servers

        Returns:
            List of MCP tools
        """
        try:
            from .....web.models.mcp import MCPServer, UserMCPServer
            from .....web.services.mcp_runtime import (
                build_mcp_runtime_connection,
                load_shared_env_overrides,
                load_user_env_overrides,
                load_user_env_sources,
            )
            from .mcp_adapter import (
                load_mcp_tools_as_agent_tools,
                model_visible_mcp_tools,
            )

            query = db.query(MCPServer)
            if user_id:
                query = query.join(
                    UserMCPServer, MCPServer.id == UserMCPServer.mcpserver_id
                ).filter(UserMCPServer.user_id == user_id, UserMCPServer.is_active)

            # This shared layer is resolved purely on user_id and is
            # outside team governance: the query above is already
            # restricted to the user's own active links, so no team-owned
            # server reaches it today, and this classmethod has no
            # production caller. Broadening either of those -- a caller in
            # src/, or a query that admits team-owned servers -- means this
            # path must first re-key the shared layer onto the governing
            # team the way the web tool-config loader does.
            user_env_overrides = load_user_env_overrides(db, user_id)
            shared_env_overrides = load_shared_env_overrides(db, user_id)
            env_source_overrides = load_user_env_sources(db, user_id)

            connections: dict[str, Any] = {}
            configs_by_name: dict[str, dict[str, Any]] = {}
            unavailable_tools: list[Tool] = []
            for server in query.all():
                if isinstance(server, tuple):
                    server = server[0]
                try:
                    build = await build_mcp_runtime_connection(
                        db,
                        server,
                        user_id=user_id,
                        user_env_overrides=user_env_overrides,
                        shared_env_overrides=shared_env_overrides,
                        env_source_overrides=env_source_overrides,
                    )
                except ConnectorRuntimeError:
                    raise
                except Exception as e:
                    logger.warning(
                        "MCP runtime connection build failed for server '%s' (%s)",
                        getattr(server, "name", "<unknown>"),
                        type(e).__name__,
                    )
                    unavailable_tools.append(
                        cls._create_unavailable_mcp_tool(
                            server_name=getattr(server, "name", ""),
                            server_id=getattr(server, "id", None),
                            reason="runtime_connection_failed",
                            message="MCP server configuration is unavailable.",
                        )
                    )
                    continue
                if build.connection is not None:
                    server_name = str(server.name)
                    connections[server_name] = build.connection
                    configs_by_name[server_name] = {
                        "id": getattr(server, "id", None),
                        "name": server_name,
                    }
                    continue
                diagnostic = build.diagnostic or {}
                logger.warning(
                    "MCP runtime connection unavailable for server '%s' (%s)",
                    getattr(server, "name", "<unknown>"),
                    diagnostic.get("code", "runtime_connection_unavailable"),
                )
                unavailable_tools.append(
                    cls._create_unavailable_mcp_tool(
                        server_name=getattr(server, "name", ""),
                        server_id=getattr(server, "id", None),
                        reason=diagnostic.get("code", "runtime_connection_unavailable"),
                        message="MCP server configuration is unavailable.",
                    )
                )

            if not connections:
                enforce_mcp_failure_policy(
                    mcp_failure_policy,
                    cls._mcp_unavailable_summaries(unavailable_tools),
                )
                return unavailable_tools

            # Load MCP tools
            try:
                load_result = await load_mcp_tools_as_agent_tools(
                    connections,
                    connector_refs=ToolFactory._mcp_connector_refs(configs_by_name),
                )
            except ConnectorRuntimeError:
                raise
            except Exception as e:
                logger.warning(
                    "Failed to create MCP tools from database (%s)", type(e).__name__
                )
                unavailable_tools.extend(
                    cls._create_unavailable_mcp_tool(
                        server_name=server_name,
                        server_id=config.get("id"),
                        reason="loader_failed",
                        message="MCP server tools could not be loaded.",
                    )
                    for server_name, config in configs_by_name.items()
                )
                enforce_mcp_failure_policy(
                    mcp_failure_policy,
                    cls._mcp_unavailable_summaries(unavailable_tools),
                )
                return unavailable_tools

            unavailable_tools.extend(
                cls._unavailable_mcp_tools_from_load_failures(
                    load_result.failures,
                    configs_by_name,
                )
            )
            enforce_mcp_failure_policy(
                mcp_failure_policy,
                cls._mcp_unavailable_summaries(unavailable_tools),
            )
            return model_visible_mcp_tools(unavailable_tools + list(load_result.tools))
        except ConnectorRuntimeError:
            raise
        except RequiredMCPUnavailableError:
            raise
        except Exception as e:
            logger.warning(
                "Failed to create MCP tools from database (%s)", type(e).__name__
            )
            enforce_mcp_failure_policy(
                mcp_failure_policy,
                [MCPUnavailableSummary.from_values(None, "config_load_failed")],
            )
            return []

    @classmethod
    def _create_mcp_tools(
        cls,
        db,
        user_id: int,
        *,
        mcp_failure_policy: MCPFailurePolicy = MCPFailurePolicy.BEST_EFFORT,
    ):
        """Synchronous wrapper for create_mcp_tools.

        Args:
            db: Database session
            user_id: User ID for filtering MCP servers

        Returns:
            List of MCP tools
        """
        import asyncio

        try:
            # Run async method in event loop
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # If we're already in an event loop, we need to create a new one
                import queue
                import threading

                result_queue = queue.Queue()

                def run_async():
                    try:
                        new_loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(new_loop)
                        result = new_loop.run_until_complete(
                            cls.create_mcp_tools(
                                db,
                                user_id,
                                mcp_failure_policy=mcp_failure_policy,
                            )
                        )
                        result_queue.put(result)
                    except Exception as e:
                        result_queue.put(e)
                    finally:
                        new_loop.close()

                thread = threading.Thread(target=run_async)
                thread.start()
                thread.join()

                result = result_queue.get()
                if isinstance(result, Exception):
                    raise result
                return result
            else:
                # If no event loop is running, use the current one
                return loop.run_until_complete(
                    cls.create_mcp_tools(
                        db,
                        user_id,
                        mcp_failure_policy=mcp_failure_policy,
                    )
                )
        except RequiredMCPUnavailableError:
            raise
        except Exception as e:
            logger.warning(f"Failed to create MCP tools (sync wrapper): {e}")
            return []
