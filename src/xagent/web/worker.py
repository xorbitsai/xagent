"""HTTP-free shared execution host: ``python -m xagent.web.worker``.

Embedding deployments can call run_worker(initialize_host=...) to register the
same trusted runtime providers, resolvers and admission checks as their web host.
"""

from __future__ import annotations

import asyncio
import logging
import signal
from collections.abc import Awaitable, Callable

from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from dotenv import load_dotenv

from ..config import (
    get_shared_task_execution_enabled,
    get_standby_enabled,
    get_task_auto_resume_poll_seconds,
    get_task_execution_role,
    get_task_lease_recovery_batch_size,
    get_task_lease_recovery_interval_seconds,
    validate_encryption_config,
    validate_task_execution_host_config,
)
from ..core.tools.adapters.vibe.factory import ToolRegistry
from ..core.tools.core.RAG_tools.storage.vector_backend import (
    lock_deployment_kb_engine,
)
from ..core.tracing.langfuse import flush_langfuse, initialize_langfuse
from ..db.config import create_alembic_config
from ..skills.utils import create_skill_manager
from ..templates.utils import create_template_manager
from .dynamic_memory_store import admit_memory_storage_at_startup
from .models.database import configure_db, get_engine
from .runtime_telemetry import (
    start_process_runtime_telemetry,
    stop_process_runtime_telemetry,
)
from .sandbox_manager import check_sandbox_static_readiness, get_sandbox_manager
from .services.chrome_mcp_runtime import shutdown_chrome_execution_session_pool
from .services.conversation_storage_rollout import (
    report_unobserved_execution_events,
    validate_conversation_storage_rollout_at_startup,
)
from .services.execution_scope_snapshot import register_execution_scope_snapshot_loader
from .services.interaction_rollout import validate_interaction_rollout_at_startup
from .services.local_browser_runtime import (
    register_local_browser_runtime,
    unregister_local_browser_runtime,
)
from .services.process_diagnostics import (
    start_process_diagnostics,
    stop_process_diagnostics,
)
from .services.task_auto_resume import run_task_auto_resume_loop
from .services.task_command_execution import execute_durable_task_command
from .services.task_command_transport import (
    start_task_command_dispatcher,
    stop_task_command_dispatcher,
    supervise_task_command_dispatcher,
)
from .services.task_coordinator_runtime import close_task_coordinators
from .services.task_event_bridge import start_task_event_bridge, stop_task_event_bridge
from .services.task_execution import background_task_manager
from .services.task_lease_recovery import run_task_lease_recovery_loop
from .services.task_lease_service import wait_for_heartbeat_manager_idle
from .services.task_runtime import shutdown_task_runtime_hook_executor
from .services.turn_settlement import drain_turn_settlement_hooks

logger = logging.getLogger(__name__)


def validate_worker_schema() -> None:
    """Inspect the deployed revision; worker replicas never execute migrations."""
    engine = get_engine()
    expected = set(
        ScriptDirectory.from_config(create_alembic_config(engine)).get_heads()
    )
    with engine.connect() as connection:
        actual = set(MigrationContext.configure(connection).get_current_heads())
    if actual != expected:
        raise RuntimeError(
            "Worker database schema does not match this release; run migrations before starting workers"
        )


async def run_worker(
    *,
    initialize_host: Callable[[], Awaitable[None]] | None = None,
    stop: asyncio.Event | None = None,
) -> None:
    if get_standby_enabled():
        # Without a host that activates it, a standby worker would never claim.
        # A host with its own control channel (the SaaS pool) wraps this loop.
        raise ValueError(
            "XAGENT_STANDBY is not supported by the core worker entry point"
        )
    validate_encryption_config()
    from ..core.model.network_policy import ModelNetworkPolicy
    from ..core.tools.core.mcp.http import MCPNetworkPolicy
    from .xinference_integration import register_xinference_mcp_credentials

    ModelNetworkPolicy()
    MCPNetworkPolicy()
    validate_task_execution_host_config()
    if not get_shared_task_execution_enabled() or get_task_execution_role() != "worker":
        raise ValueError(
            "The worker entry point requires shared execution and the worker role"
        )
    configure_db()
    await asyncio.to_thread(validate_worker_schema)
    from .services.encryption_key_rotation import validate_stored_encryption_keys

    await asyncio.to_thread(validate_stored_encryption_keys)
    validate_interaction_rollout_at_startup()
    validate_conversation_storage_rollout_at_startup()
    await asyncio.to_thread(lock_deployment_kb_engine)
    tool_wait_task = None
    recovery = None
    auto_resume = None
    sandbox = None
    idle_sweep = None
    diagnostics = None
    telemetry = None
    stop = stop if stop is not None else asyncio.Event()
    try:
        if initialize_host is not None:
            await initialize_host()
        register_xinference_mcp_credentials()
        register_local_browser_runtime()
        register_execution_scope_snapshot_loader()
        initialize_langfuse()
        telemetry = start_process_runtime_telemetry()
        report_unobserved_execution_events(telemetry_started=telemetry is not None)
        await create_skill_manager().initialize()
        await create_template_manager().initialize()
        # Admit persistent memory before this worker starts accepting tasks.
        #
        # This process never runs the FastAPI startup sequence, so this is its
        # only admission. Without it the worker would serve no persistent
        # memory at all: acquisition is deliberately startup-only, because
        # admission's repair path rewrites the memory table and a request-time
        # claim of quiescence fences no other worker. Blocking database and
        # LanceDB work, so it runs off the event loop; it never raises, because
        # memory must not be able to abort a worker boot.
        await asyncio.to_thread(admit_memory_storage_at_startup)
        sandbox = get_sandbox_manager()
        if sandbox is not None:
            await check_sandbox_static_readiness(sandbox)
            await sandbox.cleanup()
            await sandbox.warmup()
            from ..config import get_sandbox_idle_ttl

            if get_sandbox_idle_ttl() is not None:
                idle_sweep = asyncio.create_task(sandbox.run_idle_sweep_loop())
        # Before this worker claims a task; see ToolRegistry.preload_tool_modules.
        ToolRegistry.preload_tool_modules()
        await start_task_event_bridge()
        from .services.tool_waits import start_tool_wait_refresh

        tool_wait_task = start_tool_wait_refresh()
        background_task_manager.start_accepting()
        recovery = asyncio.create_task(
            run_task_lease_recovery_loop(
                poll_interval_seconds=get_task_lease_recovery_interval_seconds(),
                batch_size=get_task_lease_recovery_batch_size(),
            )
        )
        auto_resume = asyncio.create_task(
            run_task_auto_resume_loop(
                poll_interval_seconds=get_task_auto_resume_poll_seconds()
            )
        )
        start_task_command_dispatcher(execute_durable_task_command)
        diagnostics = start_process_diagnostics()
        logger.info("Shared task worker ready")
        await supervise_task_command_dispatcher(execute_durable_task_command, stop)
    finally:
        # The diagnostics line keeps reporting while execution drains, and is
        # stopped even when a shutdown step fails.
        try:
            # Stop every claim path first. Finalizers retain the bridge and
            # runtime resources until execution and its heartbeats have drained.
            await stop_task_command_dispatcher()
            if tool_wait_task is not None:
                tool_wait_task.cancel()
                await asyncio.gather(tool_wait_task, return_exceptions=True)
            if auto_resume is not None:
                auto_resume.cancel()
                await asyncio.gather(auto_resume, return_exceptions=True)
            if recovery is not None:
                recovery.cancel()
                await asyncio.gather(recovery, return_exceptions=True)
            await close_task_coordinators()
            await background_task_manager.shutdown()
            await drain_turn_settlement_hooks()
            await wait_for_heartbeat_manager_idle()
            await stop_task_event_bridge()
            if idle_sweep is not None:
                idle_sweep.cancel()
                await asyncio.gather(idle_sweep, return_exceptions=True)
            shutdown_task_runtime_hook_executor()
            unregister_local_browser_runtime()
            try:
                await shutdown_chrome_execution_session_pool()
            except Exception:
                logger.exception("Failed to drain Chrome execution sessions")
            if sandbox is not None:
                await sandbox.cleanup()
            flush_langfuse()
        finally:
            try:
                await stop_process_diagnostics(diagnostics)
            finally:
                # Last, so metrics recorded while execution drained are flushed.
                await stop_process_runtime_telemetry(telemetry)


async def _main() -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    try:
        await run_worker(stop=stop)
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)


if __name__ == "__main__":
    load_dotenv()
    from .logging_config import setup_logging

    setup_logging(force=True)
    asyncio.run(_main())
