"""MCP tools registration using @register_tool decorator."""

import hashlib
import json
import logging
import time
from typing import TYPE_CHECKING, Any, List

from ....utils.setup_metrics import mcp_setup
from .config import (
    MCPConfigLoadError,
    MCPToolLoadSummary,
    MCPUnavailableSummary,
    enforce_mcp_failure_policy,
)
from .connector_runtime import ConnectorRuntimeError
from .factory import register_tool

if TYPE_CHECKING:
    from .config import BaseToolConfig

logger = logging.getLogger(__name__)


def _stable_server_names(values: Any) -> tuple[str, ...]:
    """Return exact-string server identities once, preserving input order."""
    from .selection_spec import normalize_mcp_server_name

    names: list[str] = []
    seen: set[str] = set()
    for value in values:
        name = value if type(value) is str else "MCP server"
        key = normalize_mcp_server_name(name)
        if key not in seen:
            names.append(name)
            seen.add(key)
    return tuple(names)


def _apply_stdio_output_limit_env(
    mcp_configs: list[dict[str, Any]],
    config: "BaseToolConfig",
    *,
    exempt_server_names: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Mirror this process's output-length budget into stdio child env vars.

    ``OutputFilteredToolWrapper`` (see factory.py) truncates a stdio MCP
    tool's result in THIS process using ``config.get_max_output_length()``.
    Builtin connectors under ``xagent.web.tools.mcp`` size their own
    bounded, valid-JSON output against the *same-named* env var read inside
    their own subprocess. ``_create_stdio_session`` launches that subprocess
    with a minimal, explicitly-built env (credentials + caller id only)
    rather than inheriting this process's environment, so the two budgets
    can silently disagree and the wrapper's blind slice can then cut valid
    JSON produced by the child mid-structure.

    ``_apply_output_filters`` (factory.py) computes ``max_chars`` once from
    ``config.get_max_output_length()`` and applies it uniformly to every
    tool -- there is no per-server override on the parent side. A config's
    own env can still carry an explicit, narrower cap for one connector
    (e.g. an operator deliberately limiting a noisy one to 4096 chars via
    its ``UserMCPServer.env``/global env, on a deployment whose parent
    budget defaults to 50k) -- that's a legitimate, self-imposed limit on
    what the CHILD produces, orthogonal to the parent/child alignment
    problem this function exists to fix, and it never risks corrupting
    anything: the parent's slice point only matters once a response is
    already at or beyond it, so a child bounded to less than the parent's
    budget is never touched by the parent's filter at all. So a
    pre-existing value is preserved exactly when it validates as a
    positive integer AT OR BELOW the parent's effective value; anything
    else (missing, not a positive integer, or larger than the parent's
    budget) is replaced with the parent's effective value -- a larger
    existing value in particular would otherwise let the parent's blind
    slice cut a child response sized to a bigger, unaligned budget.

    ``exempt_server_names`` must list every server that bypasses the
    generic MCP loader for its own actor/execution-scoped session consumer
    (e.g. chrome-devtools via ``bind_chrome_execution_scope``): that path
    fail-closes on any unexpected env key, so injecting into it would take
    down the connector instead of just fixing its output budget.

    Returns a new list (stdio entries needing an env change are shallow
    copies); ``mcp_configs`` and its dicts are never mutated in place, since
    they may be the same objects a config's own request-scoped cache holds
    onto and returns again on a later call within this request.
    """
    from .....config import TOOL_MAX_OUTPUT_LENGTH

    # Lazy and computed at most once: some BaseToolConfig implementations
    # used in practice (e.g. a fixture built for a non-stdio-only test)
    # don't define get_max_output_length() at all, and the old, per-entry
    # call site never reached it when there were no stdio entries to act
    # on -- calling it unconditionally up front would call it even then.
    effective_value: int | None = None

    result: list[dict[str, Any]] = []
    for cfg in mcp_configs:
        server_name = cfg.get("name")
        inner_config = cfg.get("config")
        if (
            cfg.get("transport") != "stdio"
            or (isinstance(server_name, str) and server_name in exempt_server_names)
            or not isinstance(inner_config, dict)
            or inner_config.get("unavailable")
        ):
            result.append(cfg)
            continue
        existing_env = inner_config.get("env")
        if existing_env is not None and not isinstance(existing_env, dict):
            logger.warning(
                "Stdio MCP server %r has a non-dict env (%s); skipping "
                "output-limit mirroring for it",
                server_name,
                type(existing_env).__name__,
            )
            result.append(cfg)
            continue
        if effective_value is None:
            effective_value = config.get_max_output_length()
        env = dict(existing_env or {})
        existing = env.get(TOOL_MAX_OUTPUT_LENGTH)
        parsed: int | None = None
        if isinstance(existing, str) or (
            isinstance(existing, int) and not isinstance(existing, bool)
        ):
            try:
                parsed = int(existing)
            except (TypeError, ValueError):
                parsed = None
        if parsed is not None and 0 < parsed <= effective_value:
            env[TOOL_MAX_OUTPUT_LENGTH] = str(parsed)
        else:
            if existing is not None:
                logger.warning(
                    "Stdio MCP server %r had a %s override (%r) that isn't a "
                    "valid, positive value at or below the parent's own "
                    "effective budget (%s); replacing it with the effective "
                    "value",
                    server_name,
                    TOOL_MAX_OUTPUT_LENGTH,
                    existing,
                    effective_value,
                )
            env[TOOL_MAX_OUTPUT_LENGTH] = str(effective_value)
        result.append({**cfg, "config": {**inner_config, "env": env}})
    return result


def _select_config_load_failures(
    error: MCPConfigLoadError,
    spec: Any,
) -> tuple[MCPUnavailableSummary, ...]:
    """Apply MCP server selection before enforcing config-load failures."""
    if spec is None:
        return error.summaries

    scoped = spec.scoped_mcp_servers()
    if scoped == frozenset():
        return ()
    if scoped is None:
        return error.summaries

    from .selection_spec import normalize_mcp_server_name

    by_name = {
        normalize_mcp_server_name(summary.server_name): summary
        for summary in error.summaries
    }
    return tuple(
        by_name.get(
            name,
            MCPUnavailableSummary.from_values(name, "config_load_failed"),
        )
        for name in sorted(scoped)
    )


def _build_mcp_load_summary(
    mcp_configs: List[dict[str, Any]],
    tools: List[Any],
    *,
    requested_servers: tuple[str, ...] | None = None,
    forced_failure_reason: str | None = None,
) -> MCPToolLoadSummary:
    """Build the single safe summary owned by the selected MCP boundary."""
    from .mcp_adapter import UnavailableMCPTool
    from .selection_spec import normalize_mcp_server_name

    requested = (
        requested_servers
        if requested_servers is not None
        else _stable_server_names(config.get("name") for config in mcp_configs)
    )
    display_by_normalized = {
        normalize_mcp_server_name(name): name for name in requested
    }

    loaded: list[str] = []
    loaded_keys: set[str] = set()
    failures_by_key: dict[str, MCPUnavailableSummary] = {}
    successful_tool_count = 0

    for tool in tools:
        if isinstance(tool, UnavailableMCPTool):
            failure = MCPUnavailableSummary.from_values(
                tool.server_name,
                tool.unavailability_reason,
                cause_type=tool.unavailability_cause_type,
                status_code=tool.unavailability_status_code,
            )
            key = normalize_mcp_server_name(failure.server_name)
            failures_by_key.setdefault(key, failure)
            continue

        successful_tool_count += 1
        source_server = getattr(getattr(tool, "metadata", None), "source_server", None)
        if source_server is None:
            source_server = getattr(tool, "source_server", None)
        if type(source_server) is not str:
            continue
        key = normalize_mcp_server_name(source_server)
        name = display_by_normalized.get(key)
        if name is not None and key not in loaded_keys:
            loaded.append(name)
            loaded_keys.add(key)

    if forced_failure_reason is not None:
        for name in requested:
            key = normalize_mcp_server_name(name)
            failures_by_key.setdefault(
                key,
                MCPUnavailableSummary.from_values(name, forced_failure_reason),
            )

    failures: list[MCPUnavailableSummary] = []
    emitted_failure_keys: set[str] = set()
    for name in requested:
        key = normalize_mcp_server_name(name)
        requested_failure = failures_by_key.get(key)
        if requested_failure is None and key not in loaded_keys:
            requested_failure = MCPUnavailableSummary.from_values(
                name, "no_tools_returned"
            )
        if requested_failure is not None and key not in emitted_failure_keys:
            failures.append(requested_failure)
            emitted_failure_keys.add(key)

    for key, failure in failures_by_key.items():
        if key not in emitted_failure_keys:
            failures.append(failure)
            emitted_failure_keys.add(key)

    return MCPToolLoadSummary(
        requested_servers=requested,
        loaded_servers=tuple(loaded),
        failures=tuple(failures),
        successful_tool_count=successful_tool_count,
    )


async def _emit_mcp_load_summary(
    config: "BaseToolConfig", summary: MCPToolLoadSummary
) -> None:
    try:
        emitter = getattr(config, "emit_mcp_load_summary", None)
        if not callable(emitter):
            return
        await emitter(summary)
    except Exception as exc:
        logger.warning(
            "Failed to emit MCP load summary (%s)",
            type(exc).__name__,
        )


def _apply_disabled_builtin_mcp_operations(
    config: "BaseToolConfig",
    mcp_configs: List[dict[str, Any]],
    tools: List[Any],
) -> List[Any]:
    """Drop the gated operations this execution context declares disabled.

    A gate's trusted actor catalog app id takes precedence; otherwise a config's
    top-level integer ``id``/``builtin_app_id`` pair identifies the builtin for
    its connector ref. Matches use the loaded adapter's real identity - never a
    model-facing alias or fingerprint. Tools of the same name loaded from
    another builtin are therefore left alone.
    """

    getter = getattr(config, "get_disabled_builtin_mcp_operations", None)
    disabled = getter() if callable(getter) else frozenset()
    if not disabled:
        return tools

    builtin_app_ids = {
        cfg["id"]: cfg["builtin_app_id"]
        for cfg in mcp_configs
        if type(cfg.get("id")) is int
        and type(cfg.get("builtin_app_id")) is str
        and cfg["builtin_app_id"]
    }

    # Lazy: the loader/factory paths import this module before the gate.
    from .mcp_approval_gate import MCPApprovalGateTool

    kept: List[Any] = []
    for tool in tools:
        if isinstance(tool, MCPApprovalGateTool):
            builtin_app_id = tool.catalog_app_id
            if builtin_app_id is None:
                ref = tool.connector_ref
                if ref is not None and ref.connector_type == "mcp":
                    builtin_app_id = builtin_app_ids.get(ref.connector_id)
            if (
                builtin_app_id is not None
                and (builtin_app_id, tool.adapter_operation_id) in disabled
            ):
                continue
        kept.append(tool)
    return kept


async def _finish_mcp_setup(
    config: "BaseToolConfig",
    summary: MCPToolLoadSummary,
    tools: List[Any],
) -> List[Any]:
    """Emit once, enforce the caller-owned setup policy, then drop records
    that are not offered to the model."""
    from .mcp_adapter import model_visible_mcp_tools

    await _emit_mcp_load_summary(config, summary)
    enforce_mcp_failure_policy(config.get_mcp_failure_policy(), summary.failures)
    return model_visible_mcp_tools(tools)


# A rebuild of the same tool config shortly after a build (for example a host
# installing per-turn tools and invalidating the agent) must not pay for a
# second full MCP handshake round. Every fence that forces a fresh config read
# also discards the entry (``discard_mcp_load_reuse``); the window is only a
# safety net so tokens inside the loaded tools cannot go stale across turns.
_MCP_LOAD_REUSE_SECONDS = 60.0
_MCP_LOAD_CACHE_ATTR = "_mcp_load_reuse_entry"
_clock = time.monotonic


def _json_default(value: Any) -> str:
    # Callables (such as the connector runtime refresh hook) carry a memory
    # address in their repr, which would make every key unique.
    return "<callable>" if callable(value) else repr(value)


def _mcp_load_reuse_key(
    mcp_configs: List[dict[str, Any]],
    sandbox: Any,
    session_identities: Any,
    catalog_ids: dict[str, str] | None = None,
) -> str | None:
    """Digest of everything the load depends on; never logged or persisted.

    Returns ``None`` (no reuse) when the inputs cannot be digested.
    """
    try:
        identities = sorted(
            (str(name), repr(getattr(identity, "key", identity)))
            for name, identity in (session_identities or {}).items()
        )
        payload = json.dumps(
            [mcp_configs, identities, catalog_ids],
            sort_keys=True,
            default=_json_default,
        )
    except Exception:
        return None
    return hashlib.sha256(f"{id(sandbox)}|{payload}".encode()).hexdigest()


_MCP_LOAD_GENERATION_ATTR = "_mcp_load_reuse_generation"


def _reuse_generation(config: Any) -> int:
    return getattr(config, _MCP_LOAD_GENERATION_ATTR, 0)


def discard_mcp_load_reuse(config: Any) -> None:
    """Forget the MCP load a config remembered for reuse, if any.

    Also bumps a generation, so a load that was already in flight when a fence
    fired cannot write its (now stale) result back afterwards.
    """
    try:
        setattr(config, _MCP_LOAD_GENERATION_ATTR, _reuse_generation(config) + 1)
        setattr(config, _MCP_LOAD_CACHE_ATTR, None)
    except Exception:  # a config that rejects attributes never reuses
        logger.debug("MCP load reuse entry could not be cleared", exc_info=True)


def _reusable_mcp_load(config: Any, key: str | None) -> tuple[List[Any], Any] | None:
    entry = getattr(config, _MCP_LOAD_CACHE_ATTR, None)
    if not entry:
        return None
    stored_key, stored_at, tools, summary = entry
    if (
        key is not None
        and stored_key == key
        and _clock() - stored_at <= (_MCP_LOAD_REUSE_SECONDS)
    ):
        return list(tools), summary
    discard_mcp_load_reuse(config)
    return None


def _declared_unavailable_names(mcp_configs: List[dict[str, Any]]) -> set[str]:
    """Servers the config itself declares unavailable (for example OAuth not
    connected). They are part of the key, so they do not need a retry."""
    from .selection_spec import normalize_mcp_server_name

    return {
        normalize_mcp_server_name(cfg.get("name", ""))
        for cfg in mcp_configs
        if isinstance(cfg.get("config"), dict) and cfg["config"].get("unavailable")
    }


def _remember_mcp_load(
    config: Any,
    key: str | None,
    tools: List[Any],
    summary: Any,
    *,
    generation: int,
    mcp_configs: List[dict[str, Any]],
) -> None:
    from .selection_spec import normalize_mcp_server_name

    if key is None or generation != _reuse_generation(config):
        return  # a fence fired while the load was in flight
    # Only a load without real failures is worth replaying: a failed server
    # must be retried and a required-policy failure must not outlive the
    # outage. A server the config declares unavailable is not a load failure.
    declared = _declared_unavailable_names(mcp_configs)
    if any(
        normalize_mcp_server_name(failure.server_name) not in declared
        for failure in summary.failures
    ):
        return
    try:
        setattr(config, _MCP_LOAD_CACHE_ATTR, (key, _clock(), list(tools), summary))
    except Exception:  # a config that rejects attributes just never reuses
        logger.debug("MCP load reuse entry could not be stored", exc_info=True)


@register_tool(categories={"mcp"}, selection_gate="mcp")
@mcp_setup.measure()
async def create_mcp_tools(config: "BaseToolConfig") -> List[Any]:
    """Create MCP tools from configuration.

    Registry dispatch goes through ``selection_gate="mcp"`` ->
    ``spec.includes_mcp()`` (see ``ToolRegistry._should_run_creator``),
    not the plain category intersection: a ``mcp:<server>`` scope lands
    in ``mcp_servers`` only and leaves ``categories`` without ``"mcp"``,
    so a category-only gate would skip this creator for server-only specs.

    Internal short-circuit via ``ToolSelectionSpec.includes_mcp()``:
    when the spec excludes MCP this creator returns early WITHOUT calling
    ``config.get_mcp_server_configs()`` — that call goes through the
    MCP server scan / DB lookup / per-server session-initialize path
    which dominates the 25-30s setup window for tasks that don't
    actually want MCP tools (see issue #427). The check is redundant with
    the dispatch gate but kept as defense and to cover the spec=None path.
    """
    spec = (
        config.get_tool_selection_spec()
        if hasattr(config, "get_tool_selection_spec")
        else None
    )
    if spec is not None and not spec.includes_mcp():
        return []
    try:
        mcp_configs = await config.get_mcp_server_configs()
    except MCPConfigLoadError as error:
        failures = _select_config_load_failures(error, spec)
        if not failures:
            return []

        from .factory import ToolFactory

        tools = [
            ToolFactory._create_unavailable_mcp_tool(
                server_name=failure.server_name,
                reason=failure.reason,
                message="MCP server configuration is unavailable.",
            )
            for failure in failures
        ]
        summary = MCPToolLoadSummary(
            requested_servers=tuple(failure.server_name for failure in failures),
            failures=failures,
            successful_tool_count=0,
        )
        return await _finish_mcp_setup(config, summary, tools)
    requested_without_configs: tuple[str, ...] = ()
    if not mcp_configs and spec is not None:
        scoped = spec.scoped_mcp_servers()
        if scoped:
            requested_without_configs = _stable_server_names(sorted(scoped))
    if not mcp_configs:
        summary = _build_mcp_load_summary(
            [], [], requested_servers=requested_without_configs
        )
        return await _finish_mcp_setup(config, summary, [])

    # Pre-build per-server restriction comes from the single policy method
    # ``spec.scoped_mcp_servers()`` so it stays consistent with the parent/
    # child rule ``compute_allowed_names`` applies post-build:
    #   - frozenset(): MCP not selected -> initialize nothing.
    #   - None: no restriction (plain "mcp" parent, or ALL) -> keep all.
    #   - non-empty: keep only those servers.
    # Dropping configs here matters because ``_create_mcp_tools_from_configs``
    # performs the actual session initialization (network I/O). The config
    # ``name`` is folded through the same ``normalize_mcp_server_name`` SSOT
    # as the scoped keys, so case / whitespace / hyphen never drop a server.
    if spec is not None:
        scoped = spec.scoped_mcp_servers()
        if scoped == frozenset():
            return []
        if scoped is not None:
            from .selection_spec import normalize_mcp_server_name

            mcp_configs = [
                cfg
                for cfg in mcp_configs
                if normalize_mcp_server_name(cfg.get("name", "")) in scoped
            ]
            if not mcp_configs:
                requested_servers = _stable_server_names(sorted(scoped))
                summary = _build_mcp_load_summary(
                    [], [], requested_servers=requested_servers
                )
                return await _finish_mcp_setup(config, summary, [])

    # Everything DB-backed is loaded at this point; what follows is pure
    # network I/O against remote MCP servers (initialize + list-tools, with
    # retries). Release the config session's pooled connection first so a
    # slow or hung server doesn't pin a pool slot in ``idle in transaction``
    # for the whole handshake (issue #889).
    release = getattr(config, "release_db_connection", None)
    if callable(release):
        release()

    try:
        from .factory import ToolFactory

        # Actor/execution-scoped stdio sessions (e.g. chrome-devtools)
        # bypass the generic MCP loader for their own session consumer,
        # which fail-closes on any env key it didn't itself put there — so
        # they must be resolved (and exempted) before mirroring the
        # output-limit env var below. Both steps sit inside this try block
        # on purpose: if either raises, the whole call must degrade to the
        # same "loader_failed" fallback as any other dispatch failure
        # (fail closed) rather than silently treating every stdio server as
        # if it weren't actor-scoped (fail open).
        identity_getter = getattr(
            config, "get_actor_mcp_stdio_session_identities", None
        )
        session_identities = identity_getter() if callable(identity_getter) else {}
        mcp_configs = _apply_stdio_output_limit_env(
            mcp_configs, config, exempt_server_names=frozenset(session_identities)
        )

        consumer_getter = getattr(config, "get_actor_mcp_stdio_session_consumer", None)
        session_consumer = consumer_getter() if callable(consumer_getter) else None
        workspace_getter = getattr(config, "get_task_runtime_workspace", None)
        runtime_workspace = workspace_getter() if callable(workspace_getter) else None
        if not callable(
            getattr(runtime_workspace, "stage_file_for_external_upload", None)
        ):
            runtime_workspace = None
        create_kwargs: dict[str, Any] = {"sandbox": config.get_sandbox()}
        if runtime_workspace is not None:
            create_kwargs["workspace"] = runtime_workspace
        if session_identities:
            create_kwargs.update(
                actor_stdio_session_identities=session_identities,
                actor_stdio_session_consumer=session_consumer,
            )
        catalog_getter = getattr(config, "get_actor_mcp_stdio_catalog_ids", None)
        catalog_ids = catalog_getter() if callable(catalog_getter) else {}
        if catalog_ids:
            create_kwargs["actor_stdio_catalog_ids"] = catalog_ids
        reuse_generation = _reuse_generation(config)
        reuse_key = _mcp_load_reuse_key(
            mcp_configs, create_kwargs["sandbox"], session_identities, catalog_ids
        )
        reused = _reusable_mcp_load(config, reuse_key)
        if reused is not None:
            logger.debug("Reusing MCP tools loaded moments ago")
            tools = reused[0]
        else:
            tools = await ToolFactory._create_mcp_tools_from_configs(
                mcp_configs, **create_kwargs
            )
    except ConnectorRuntimeError:
        summary = _build_mcp_load_summary(
            mcp_configs,
            [],
            forced_failure_reason="runtime_connection_failed",
        )
        await _emit_mcp_load_summary(config, summary)
        raise
    except Exception as e:
        logger.warning("Failed to create MCP tools (%s)", type(e).__name__)
        tools = []
        summary = _build_mcp_load_summary(
            mcp_configs,
            tools,
            forced_failure_reason="loader_failed",
        )
    else:
        # Keep the loader summary stable across policy changes. Even a fully
        # hidden server loaded successfully. Filter the task's tools below.
        if reused is not None:
            summary = reused[1]
        else:
            summary = _build_mcp_load_summary(mcp_configs, tools)
            _remember_mcp_load(
                config,
                reuse_key,
                tools,
                summary,
                generation=reuse_generation,
                mcp_configs=mcp_configs,
            )

    tools = _apply_disabled_builtin_mcp_operations(config, mcp_configs, tools)
    return await _finish_mcp_setup(config, summary, tools)
