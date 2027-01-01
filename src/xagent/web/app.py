import asyncio
import contextvars
import faulthandler
import functools
import importlib
import json
import logging
import mimetypes
import os
import random
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import PurePosixPath
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.sessions import SessionMiddleware
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..config import (
    get_agent_runtime,
    get_background_job_sweep_interval_seconds,
    get_composio_missing_account_interval_seconds,
    get_composio_reconcile_interval_seconds,
    get_cors_origins,
    get_environment,
    get_external_upload_dirs,
    get_file_storage_startup_sync_enabled,
    get_gmail_watch_enabled,
    get_gmail_watch_renewal_interval_seconds,
    get_orphan_upload_sweep_interval_seconds,
    get_session_secret,
    get_shared_task_execution_enabled,
    get_task_auto_resume_poll_seconds,
    get_task_cleanup_retry_interval_seconds,
    get_task_lease_recovery_batch_size,
    get_task_lease_recovery_interval_seconds,
    get_taskless_upload_ttl_seconds,
    get_temp_file_cleanup_shutdown_timeout_seconds,
    get_trigger_dispatcher_batch_size,
    get_trigger_dispatcher_enabled,
    get_trigger_dispatcher_interval_seconds,
    get_trigger_dispatcher_startup_jitter_seconds,
    get_uploaded_file_recovery_batch_size,
    get_uploaded_file_recovery_interval_seconds,
    get_uploaded_file_recovery_stale_seconds,
    get_uploads_dir,
)
from ..core.execution_scope import (
    ExecutionScopeAuthorityError,
    ExecutionScopeResolverContractError,
)
from ..core.file_storage import StorageKeyScopeError
from ..core.tools.core.document_cache import prune_expired_documents
from ..core.tracing.langfuse import flush_langfuse, initialize_langfuse
from .api.a2a import router as a2a_router
from .api.admin_execution_events import router as admin_execution_events_router
from .api.admin_interaction_rollout import router as admin_interaction_rollout_router
from .api.admin_mcp import admin_mcp_router
from .api.admin_memory_embedding_authority import (
    OPENAPI_COMPONENT_SCHEMAS as ADMIN_MEMORY_AUTHORITY_SCHEMAS,
)
from .api.admin_memory_embedding_authority import (
    router as admin_memory_embedding_authority_router,
)
from .api.admin_users import router as admin_users_router
from .api.admin_widget_voice import router as admin_widget_voice_router
from .api.agent_api_keys import router as agent_api_keys_router
from .api.agents import operations_router as agent_operations_router
from .api.agents import router as agents_router
from .api.auth import auth_router
from .api.channel import router as channel_router
from .api.chat import chat_router
from .api.cloud_storage import cloud_router
from .api.computer import computer_router
from .api.conversation_logs import router as conversation_logs_router
from .api.custom_api import custom_api_router
from .api.deployment_config import router as deployment_config_router
from .api.execution_budget import router as execution_budget_router
from .api.files import file_router
from .api.jobs import jobs_router
from .api.kb import kb_router
from .api.mcp import mcp_router
from .api.me import router as me_router
from .api.memory import MemoryManagementRouter
from .api.model import model_router
from .api.monitor import monitor_router
from .api.personal_api_keys import router as personal_api_keys_router
from .api.progress_ws import progress_ws_router
from .api.share import share_router
from .api.shopify_webhooks import router as shopify_webhooks_router
from .api.skill_hub import router as skill_hub_router
from .api.skills import router as skills_router
from .api.speech import speech_router
from .api.system import system_router
from .api.templates import router as templates_router
from .api.tools import tools_router
from .api.triggers import router as triggers_router
from .api.v1 import v1_router
from .api.v1.errors import V1ApiError, V1ErrorCode, v1_api_error_handler
from .api.websocket import ws_router
from .api.widget import widget_router
from .api.workforces import router as workforces_router
from .auth_config import validate_auth_config
from .browser_security import is_widget_page
from .content_security import is_active_content_type
from .dynamic_memory_store import get_memory_store
from .logging_config import setup_logging
from .models.database import complete_standby_db_init, init_db, init_db_standby
from .oauth_handoff import router as oauth_handoff_router
from .runtime_telemetry import (
    start_process_runtime_telemetry,
    stop_process_runtime_telemetry,
)
from .services.a2a_protocol import A2AApiError, a2a_api_error_handler, a2a_error
from .services.connector_team_scope import (
    ConnectorHookSessionBoundaryError,
    connector_hook_session_boundary_error_handler,
)
from .services.conversation_storage_rollout import (
    report_unobserved_execution_events,
    validate_conversation_storage_rollout_at_startup,
)
from .services.db_runtime import caller_is_cancelling
from .services.generation import start_allowed, tick_allowed, wait_tick
from .services.interaction_rollout import (
    get_interaction_rollout_policy,
    is_native_schema_ready,
    mark_native_schema_ready,
    validate_interaction_rollout_at_startup,
)
from .services.local_browser_runtime import (
    register_local_browser_runtime,
    unregister_local_browser_runtime,
)
from .services.ops_signals import (
    INTERACTION_ROLLOUT_SCHEMA_ABSENT,
    clear_degradation,
    register_degradation,
)
from .services.orphan_upload_gc import run_orphan_upload_gc_loop
from .services.release_hold import release_hold
from .services.skill_runtime import (
    SkillRuntimeSessionBoundaryError,
    skill_runtime_session_boundary_error_handler,
)
from .services.standby import standby
from .services.task_auto_resume import run_task_auto_resume_loop
from .services.task_interaction_schema import interaction_requests_table_exists
from .services.task_lease_recovery import run_task_lease_recovery_loop
from .services.uploaded_file_recovery import (
    run_uploaded_file_compensation_recovery_loop,
)
from .services.writer_workers import (
    drain_workers,
    run_tracked,
    run_tracked_in,
    run_tracked_to_completion,
)
from .startup_admission import run_host_startup_admissions
from .xinference_integration import register_xinference_mcp_credentials
from .xinference_integration import router as xinference_integration_router

# Configure logging when running under gunicorn/uwsgi (no __main__.py)
setup_logging()  # Uses XAGENT_LOG_LEVEL env var or defaults to INFO

logger = logging.getLogger(__name__)

__all__ = ["app"]


class PublicWidgetCORSMiddleware:
    """Allow credential-free widget calls from customer embedding origins."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not str(scope.get("path", "")).startswith(
            "/api/widget/"
        ):
            await self.app(scope, receive, send)
            return

        request_headers = Headers(scope=scope)
        origin = request_headers.get("origin")
        if not origin:
            await self.app(scope, receive, send)
            return

        if scope.get("method") == "OPTIONS" and request_headers.get(
            "access-control-request-method"
        ):
            response = Response(
                status_code=200,
                headers={
                    "Access-Control-Allow-Origin": origin,
                    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                    "Access-Control-Allow-Headers": request_headers.get(
                        "access-control-request-headers", ""
                    ),
                    "Access-Control-Max-Age": "600",
                    "Vary": "Origin",
                },
            )
            await response(scope, receive, send)
            return

        async def send_widget_response(message: Message) -> None:
            if message["type"] == "http.response.start":
                response_headers = MutableHeaders(scope=message)
                response_headers["Access-Control-Allow-Origin"] = origin
                if "access-control-allow-credentials" in response_headers:
                    del response_headers["access-control-allow-credentials"]
                response_headers.add_vary_header("Origin")
            await send(message)

        await self.app(scope, receive, send_widget_response)


@contextmanager
def _startup_phase(name: str) -> Iterator[None]:
    """Log a begin/end pair with duration around a startup phase.

    A slow phase awaited inline with no logs makes a multi-minute stall look
    like a fast start. One line in, one line out per phase (never per
    loop/tick) makes the next slow start obvious. A failing phase still logs
    its end line before the error propagates.
    """
    logger.info("startup phase begin: %s", name)
    started = time.monotonic()
    try:
        yield
    except asyncio.CancelledError:
        # WHY: CancelledError is a BaseException, so the Exception handler
        # below misses it and the terminal line would be dropped.
        logger.error(
            "startup phase cancelled: %s (after %.2fs)",
            name,
            time.monotonic() - started,
        )
        raise
    except Exception:
        logger.error(
            "startup phase failed: %s (after %.2fs)", name, time.monotonic() - started
        )
        raise
    else:
        logger.info("startup phase done: %s (%.2fs)", name, time.monotonic() - started)


# Ensure web, uploads directory exists before configuring static files
uploads_dir = get_uploads_dir()
uploads_dir.mkdir(parents=True, exist_ok=True)
# Validate deployment-owned external roots independently of whether a sandbox
# backend is enabled or supports runtime-spec readiness. Otherwise an ambiguous
# path can pass health checks and fail only when the first task reads it.
get_external_upload_dirs()


# FastAPI app creation here
_is_production_environment = get_environment() != "development"
app = FastAPI(
    title="xagent",
    description="The Agent Operating System",
    redirect_slashes=False,
    docs_url=None if _is_production_environment else "/docs",
    redoc_url=None if _is_production_environment else "/redoc",
    openapi_url=None if _is_production_environment else "/openapi.json",
)

# Track background migration task for graceful shutdown cleanup.
_migration_task: asyncio.Task[None] | None = None
_uploaded_file_reconcile_task: asyncio.Task[None] | None = None
# How long a retire waits for detached writer threads and admitted socket
# writes to settle before it fails and leaves the host to its fallback.
RETIRE_SETTLE_SECONDS = 30.0
_file_storage_startup_sync_task: asyncio.Task[Any] | None = None
_trigger_dispatcher_task: asyncio.Task[Any] | None = None
_task_command_dispatcher_task: asyncio.Task[Any] | None = None
_sandbox_idle_sweep_task: asyncio.Task[None] | None = None
_sandbox_warmup_task: asyncio.Task[None] | None = None
_sandbox_deferred_stops_task: asyncio.Task[None] | None = None
SANDBOX_DEFERRED_STOPS_TASK_NAME = "sandbox-deferred-stops"
SANDBOX_WARMUP_TASK_NAME = "sandbox-warmup"

FILE_STORAGE_STARTUP_SYNC_EXEMPT_PATHS = frozenset({"/health", "/ready"})
FILE_STORAGE_STARTUP_SYNC_RETRY_INTERVAL_SECONDS = 5.0
FILE_STORAGE_STARTUP_SYNC_GATE_POLL_INTERVAL_SECONDS = 0.25
# One attempt is logged every progress interval. If it makes no progress (no
# file or batch completed) for the dump threshold, every thread's stack is
# dumped; after the stall window it is cancelled and retried from where it got
# to. A long scan that keeps completing work is never cancelled.
FILE_STORAGE_STARTUP_SYNC_PROGRESS_INTERVAL_SECONDS = 30.0
FILE_STORAGE_STARTUP_SYNC_DUMP_AFTER_SECONDS = 60.0
FILE_STORAGE_STARTUP_SYNC_STALL_SECONDS = 600.0
FILE_STORAGE_STARTUP_SYNC_CANCEL_GRACE_SECONDS = 10.0

# Path prefixes the host app keeps answering while the startup sync runs, so
# control endpoints (a release host's lifecycle probe) never wait on file I/O.
_file_storage_startup_sync_exempt_prefixes: set[str] = set()
_file_storage_sync_executor: ThreadPoolExecutor | None = None


def register_file_storage_startup_sync_exempt_prefix(prefix: str) -> None:
    """Let requests under ``prefix`` bypass the startup file storage sync gate."""
    normalized = str(prefix or "").strip()
    if not normalized.startswith("/"):
        raise ValueError("exempt prefix must start with '/'")
    _file_storage_startup_sync_exempt_prefixes.add(normalized)


def _is_file_storage_startup_sync_exempt(path: str) -> bool:
    if path in FILE_STORAGE_STARTUP_SYNC_EXEMPT_PATHS:
        return True
    return any(
        path.startswith(prefix) for prefix in _file_storage_startup_sync_exempt_prefixes
    )


def _get_file_storage_sync_executor() -> ThreadPoolExecutor:
    """Small dedicated pool: a stuck sync cannot starve ``asyncio.to_thread``."""
    global _file_storage_sync_executor
    if _file_storage_sync_executor is None:
        _file_storage_sync_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="startup-file-sync"
        )
    return _file_storage_sync_executor


def get_file_storage_startup_sync_status(app_instance: FastAPI) -> dict[str, Any]:
    """Cheap, non-blocking view of the startup sync for host lifecycle reports.

    ``state`` is ``disabled`` | ``pending`` | ``running`` | ``failed`` | ``done``;
    ``gating`` says whether client requests currently wait on it.
    """
    state = app_instance.state
    task = getattr(state, "file_storage_startup_sync_task", None)
    error = getattr(state, "file_storage_startup_sync_error", None)
    completed = bool(getattr(state, "file_storage_startup_sync_completed", False))
    started = getattr(state, "file_storage_startup_sync_started_at", None)
    finished = getattr(state, "file_storage_startup_sync_finished_at", None)
    if not get_file_storage_startup_sync_enabled():
        name = "disabled"
    elif error is not None:
        name = "failed"
    elif completed:
        name = "done"
    elif task is not None and not task.done():
        name = "running"
    else:
        name = "pending"
    elapsed: float | None = None
    if started is not None:
        elapsed = round(
            (finished if finished is not None else time.monotonic()) - started, 3
        )
    status: dict[str, Any] = {
        "state": name,
        "elapsed_seconds": elapsed,
        "gating": bool(getattr(state, "file_storage_startup_sync_gating", True)),
    }
    if error is not None:
        status["error"] = type(error).__name__
    return status


# Carries the attempt's cancel/progress control into the sync thread without
# widening the signature hosts and tests patch.
_file_storage_sync_control: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "file_storage_sync_control", default=None
)


def run_startup_file_storage_sync() -> None:
    """Synchronize DB-registered local files into durable S3 storage."""
    control = _file_storage_sync_control.get()
    if not get_file_storage_startup_sync_enabled():
        logger.info("Startup file storage sync is disabled")
        return

    from .services.startup_file_storage_sync import (
        sync_registered_files_to_durable_storage,
    )

    if control is None:
        result = sync_registered_files_to_durable_storage()
    else:
        result = sync_registered_files_to_durable_storage(control=control)
        if result.locked:
            # An earlier attempt's thread is still inside the sync (it was
            # cancelled at its deadline but has not reached a checkpoint).
            # Reporting success here would mark the sync complete.
            raise RuntimeError(
                "Startup file storage sync is still running from a previous attempt"
            )
    if result.failed:
        raise RuntimeError(
            f"Startup file storage sync failed for {result.failed} registered file(s)"
        )


def _dump_all_thread_stacks(reason: str) -> None:
    logger.error("Dumping all thread stacks to stderr: %s", reason)
    try:
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
    except Exception:  # noqa: BLE001
        logger.exception("Could not dump thread stacks")


async def _run_bounded_file_storage_sync_attempt(resume: Any = None) -> None:
    """One sync attempt with progress logs, a stack dump and a stall timeout."""
    from .services.startup_file_storage_sync import StartupSyncControl

    control = StartupSyncControl(resume)
    started = time.monotonic()

    def _attempt() -> None:
        token = _file_storage_sync_control.set(control)
        try:
            run_startup_file_storage_sync()
        finally:
            _file_storage_sync_control.reset(token)

    future = asyncio.ensure_future(
        run_tracked_in(_get_file_storage_sync_executor(), _attempt)
    )
    dumped = False
    try:
        while True:
            done, _ = await asyncio.wait(
                {future},
                timeout=FILE_STORAGE_STARTUP_SYNC_PROGRESS_INTERVAL_SECONDS,
            )
            if done:
                return future.result()
            now = time.monotonic()
            elapsed = now - started
            idle = now - control.last_progress
            logger.warning(
                "Startup file storage sync still running: elapsed=%.0fs "
                "no_progress=%.0fs scanned=%s phase=%s",
                elapsed,
                idle,
                control.scanned,
                control.phase,
            )
            if not dumped and idle >= FILE_STORAGE_STARTUP_SYNC_DUMP_AFTER_SECONDS:
                dumped = True
                _dump_all_thread_stacks(
                    f"startup file storage sync made no progress for {idle:.0f}s"
                )
            if idle >= FILE_STORAGE_STARTUP_SYNC_STALL_SECONDS:
                control.cancel.set()
                done, _ = await asyncio.wait(
                    {future}, timeout=FILE_STORAGE_STARTUP_SYNC_CANCEL_GRACE_SECONDS
                )
                if done:
                    future.exception()  # cancelled at a checkpoint; retrieve it
                raise TimeoutError(
                    "Startup file storage sync made no progress for "
                    f"{idle:.0f}s (scanned={control.scanned} phase={control.phase})"
                )
    except BaseException:
        control.cancel.set()
        raise


async def _run_file_storage_startup_sync_with_retries(
    app_instance: FastAPI,
    *,
    retry_interval_seconds: float,
) -> None:
    app_instance.state.file_storage_startup_sync_started_at = time.monotonic()
    app_instance.state.file_storage_startup_sync_finished_at = None
    from .services.startup_file_storage_sync import StartupSyncResume

    resume = StartupSyncResume()  # survives retries: a stall does not rescan
    while True:
        try:
            await _run_bounded_file_storage_sync_attempt(resume)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            app_instance.state.file_storage_startup_sync_error = exc
            app_instance.state.file_storage_startup_sync_completed = False
            logger.error(
                "Startup file storage sync failed; retrying in %s seconds: %s",
                retry_interval_seconds,
                exc,
                exc_info=True,
            )
            await asyncio.sleep(retry_interval_seconds)
        else:
            app_instance.state.file_storage_startup_sync_error = None
            app_instance.state.file_storage_startup_sync_completed = True
            app_instance.state.file_storage_startup_sync_finished_at = time.monotonic()
            return


def start_file_storage_startup_sync_task(
    app_instance: FastAPI,
    *,
    retry_interval_seconds: float | None = None,
    gating: bool = True,
) -> asyncio.Task[Any] | None:
    """Start durable file storage startup sync without blocking app startup.

    ``gating=False`` runs the same sync in the background while client
    requests and ``/ready`` proceed; only a standby whose read-only preflight
    found nothing to write uses it.
    """
    global _file_storage_startup_sync_task

    app_instance.state.file_storage_startup_sync_task = None
    app_instance.state.file_storage_startup_sync_error = None
    app_instance.state.file_storage_startup_sync_gating = gating
    app_instance.state.file_storage_startup_sync_started_at = None
    app_instance.state.file_storage_startup_sync_finished_at = None

    if not get_file_storage_startup_sync_enabled():
        logger.info("Startup file storage sync is disabled")
        app_instance.state.file_storage_startup_sync_completed = True
        return None

    resolved_retry_interval_seconds = (
        FILE_STORAGE_STARTUP_SYNC_RETRY_INTERVAL_SECONDS
        if retry_interval_seconds is None
        else retry_interval_seconds
    )
    task = asyncio.create_task(
        _run_file_storage_startup_sync_with_retries(
            app_instance,
            retry_interval_seconds=resolved_retry_interval_seconds,
        )
    )
    _file_storage_startup_sync_task = task
    app_instance.state.file_storage_startup_sync_task = task
    app_instance.state.file_storage_startup_sync_completed = False

    def _record_file_storage_sync_result(done_task: asyncio.Task[Any]) -> None:
        try:
            done_task.result()
        except asyncio.CancelledError:
            app_instance.state.file_storage_startup_sync_error = None
            app_instance.state.file_storage_startup_sync_completed = False
        except Exception as exc:  # noqa: BLE001
            app_instance.state.file_storage_startup_sync_error = exc
            app_instance.state.file_storage_startup_sync_completed = False
            logger.error("Startup file storage sync failed: %s", exc, exc_info=True)
        else:
            app_instance.state.file_storage_startup_sync_error = None
            app_instance.state.file_storage_startup_sync_completed = True
            if app_instance.state.file_storage_startup_sync_finished_at is None:
                app_instance.state.file_storage_startup_sync_finished_at = (
                    time.monotonic()
                )

    task.add_done_callback(_record_file_storage_sync_result)
    logger.info("Started background startup file storage sync task")
    return task


async def _run_trigger_dispatcher(
    *,
    poll_interval_seconds: int,
    batch_size: int,
    startup_jitter_seconds: int = 0,
) -> None:
    if startup_jitter_seconds > 0:
        # Runs before the loop below's first tick, which otherwise fires
        # immediately on startup -- see
        # get_trigger_dispatcher_startup_jitter_seconds for why that's a
        # problem right after a container restart.
        delay = random.uniform(0, startup_jitter_seconds)
        logger.info(
            "Trigger dispatcher delaying first tick by %.1fs past startup",
            delay,
        )
        await asyncio.sleep(delay)

    from .models.database import get_session_local
    from .services.gmail_triggers import scan_due_gmail_watch_renewals
    from .services.kb_recrawl import scan_due_recrawl_schedules
    from .services.triggers import (
        dispatch_pending_trigger_runs,
        scan_due_scheduled_triggers,
    )
    from .services.workforce_runtime import (
        WorkforceRunPauseTarget,
        pause_workforce_tasks_after_archive,
        reap_stale_preview_workforce_runs,
    )

    def _scan_due_scheduled_triggers_tick() -> int:
        # Scan in-process so scheduled triggers fire without a Celery
        # beat/worker. Idempotent with the Celery beat scan (unique run key +
        # next_run_at advanced in one committed txn), so running both is safe.
        SessionLocal = get_session_local()
        db = SessionLocal()
        try:
            return len(scan_due_scheduled_triggers(db))
        finally:
            db.close()

    def _reap_stale_preview_workforce_runs_tick() -> list[WorkforceRunPauseTarget]:
        # This is the third of three trigger-scan entrypoints (alongside the
        # Celery Beat and BackgroundJob-driven variants) -- runs in-process
        # for the same reason _scan_due_scheduled_triggers_tick does: a
        # deployment without Celery Beat must still reap abandoned
        # workforce-builder preview runs, not silently skip it.
        SessionLocal = get_session_local()
        db = SessionLocal()
        try:
            return reap_stale_preview_workforce_runs(db)
        finally:
            db.close()

    def _scan_due_gmail_watch_renewals_tick() -> int:
        SessionLocal = get_session_local()
        db = SessionLocal()
        try:
            return scan_due_gmail_watch_renewals(db)
        finally:
            db.close()

    def _sweep_gmail_provisioning_tick() -> int:
        from ..config import get_gmail_pubsub_project_id
        from .services.gmail_provisioning import sweep_gmail_provisioning

        if not get_gmail_pubsub_project_id():
            return 0
        SessionLocal = get_session_local()
        db = SessionLocal()
        try:
            return sweep_gmail_provisioning(db)
        finally:
            db.close()

    from .services.release_hold import release_hold

    loop = asyncio.get_running_loop()
    next_gmail_watch_scan_at = 0.0
    next_preview_run_reap_at = 0.0
    next_recrawl_scan_at = 0.0
    tick_paused = False
    while True:
        if not await tick_allowed("trigger-dispatcher"):
            await wait_tick("trigger-dispatcher", poll_interval_seconds)
            continue
        # Trigger production pauses at the tick boundary while a planned
        # restart holds new execution: a tick already past this point runs to
        # its end (and is counted until then), a later one neither scans due
        # schedules nor starts PENDING runs. Those stay PENDING for this
        # process after an abort, or for its successor.
        tick = None if release_hold.closed else release_hold.track("trigger_tick")
        if (tick is None) != tick_paused:
            tick_paused = tick is None
            logger.info(
                "Trigger dispatcher %s new runs",
                "paused before starting" if tick_paused else "resumed starting",
            )
        try:
            now = loop.time()
            if now >= next_gmail_watch_scan_at:
                try:
                    if get_gmail_watch_enabled():
                        renewed = await run_tracked(_scan_due_gmail_watch_renewals_tick)
                        if renewed:
                            logger.info(
                                "Trigger dispatcher renewed %s Gmail watch(es)",
                                renewed,
                            )
                        swept = await run_tracked(_sweep_gmail_provisioning_tick)
                        if swept:
                            logger.info(
                                "Trigger dispatcher retried %s Gmail registration(s)",
                                swept,
                            )
                finally:
                    next_gmail_watch_scan_at = (
                        now + get_gmail_watch_renewal_interval_seconds()
                    )

            if tick is not None:
                processed = await run_tracked(_scan_due_scheduled_triggers_tick)
                if processed:
                    logger.info(
                        "Trigger dispatcher processed %s due schedule(s)", processed
                    )

            # Gated on its own, much coarser timer (matching the Gmail
            # watch-renewal gating above): the staleness threshold this
            # sweep acts on is hours-scale (get_workforce_preview_run_stale_
            # seconds, default 7200s), so checking on every dispatcher tick
            # (as low as a few seconds, get_trigger_dispatcher_interval_
            # seconds) is unnecessary load with no corresponding benefit.
            if now >= next_preview_run_reap_at:
                try:
                    reaped_pause_targets = await run_tracked(
                        _reap_stale_preview_workforce_runs_tick
                    )
                    if reaped_pause_targets:
                        await pause_workforce_tasks_after_archive(
                            reaped_pause_targets, reason="preview-reap"
                        )
                        logger.info(
                            "Trigger dispatcher paused %s orphaned preview "
                            "workforce run(s)",
                            len(reaped_pause_targets),
                        )
                finally:
                    next_preview_run_reap_at = (
                        now + get_background_job_sweep_interval_seconds()
                    )

            if tick is not None:
                SessionLocal = get_session_local()
                db = SessionLocal()
                try:
                    started = await dispatch_pending_trigger_runs(db, limit=batch_size)
                    if started:
                        logger.info(
                            "Trigger dispatcher started %s trigger run(s)", started
                        )
                finally:
                    db.close()

            # After the trigger dispatch, with its own error handling, so a
            # failing scan never delays or fails it. The scan's own steps run
            # tracked on its own two-thread pool; the collection listing and the
            # usage gate do not.
            if tick is not None and now >= next_recrawl_scan_at:
                try:
                    recrawls = await scan_due_recrawl_schedules()
                    if recrawls:
                        logger.info(
                            "Trigger dispatcher queued %s scheduled website import(s)",
                            recrawls,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Scheduled website import scan failed: %s", exc, exc_info=True
                    )
                finally:
                    next_recrawl_scan_at = (
                        now + get_background_job_sweep_interval_seconds()
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Trigger dispatcher tick failed: %s", exc, exc_info=True)
        finally:
            if tick is not None:
                tick.release()

        await asyncio.sleep(poll_interval_seconds)


def start_trigger_dispatcher_task(app_instance: FastAPI) -> asyncio.Task[Any] | None:
    """Start backend-side trigger execution dispatcher."""
    global _trigger_dispatcher_task

    app_instance.state.trigger_dispatcher_task = None
    if not get_trigger_dispatcher_enabled():
        logger.info("Trigger dispatcher is disabled")
        return None
    if os.getenv("PYTEST_CURRENT_TEST"):
        logger.info("Skipping trigger dispatcher (test environment)")
        return None
    if not start_allowed("trigger-dispatcher"):
        return None

    poll_interval_seconds = get_trigger_dispatcher_interval_seconds()
    batch_size = get_trigger_dispatcher_batch_size()
    startup_jitter_seconds = get_trigger_dispatcher_startup_jitter_seconds()
    task = asyncio.create_task(
        _run_trigger_dispatcher(
            poll_interval_seconds=poll_interval_seconds,
            batch_size=batch_size,
            startup_jitter_seconds=startup_jitter_seconds,
        )
    )
    _trigger_dispatcher_task = task
    app_instance.state.trigger_dispatcher_task = task
    logger.info(
        "Started trigger dispatcher task (interval=%ss, batch_size=%s, "
        "startup_jitter=%ss)",
        poll_interval_seconds,
        batch_size,
        startup_jitter_seconds,
    )
    return task


def start_task_lease_recovery_task(
    app_instance: FastAPI,
) -> asyncio.Task[Any] | None:
    """Start automatic expired task-lease recovery for this backend process."""

    from .services.task_execution_host import consumes_task_commands

    if not consumes_task_commands():
        return None
    if not start_allowed("task-lease-recovery"):
        return None

    existing_task = cast(
        asyncio.Task[Any] | None,
        getattr(
            app_instance.state,
            "task_lease_recovery_task",
            None,
        ),
    )
    if existing_task is not None:
        if not existing_task.done():
            return existing_task
        try:
            failure = existing_task.exception()
        except asyncio.CancelledError:
            failure = None
        if failure is not None:
            logger.error(
                "Previous task lease recovery loop failed",
                exc_info=failure,
            )
        app_instance.state.task_lease_recovery_task = None

    if os.getenv("PYTEST_CURRENT_TEST"):
        logger.info("Skipping task lease recovery loop (test environment)")
        app_instance.state.task_lease_recovery_task = None
        return None

    poll_interval_seconds = get_task_lease_recovery_interval_seconds()
    batch_size = get_task_lease_recovery_batch_size()
    task = asyncio.create_task(
        run_task_lease_recovery_loop(
            poll_interval_seconds=poll_interval_seconds,
            batch_size=batch_size,
        )
    )
    app_instance.state.task_lease_recovery_task = task
    logger.info(
        "Started task lease recovery loop (interval=%ss, batch_size=%s)",
        poll_interval_seconds,
        batch_size,
    )
    return task


async def stop_task_lease_recovery_task(app_instance: FastAPI) -> None:
    """Cancel and drain this process's task lease recovery loop."""

    task = getattr(app_instance.state, "task_lease_recovery_task", None)
    app_instance.state.task_lease_recovery_task = None
    if task is not None and not task.done():
        logger.info("Cancelling task lease recovery loop...")
        task.cancel()
    if task is not None:
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(
                "Task lease recovery loop stopped after failure",
                exc_info=exc,
            )


def start_task_auto_resume_task(
    app_instance: FastAPI,
) -> asyncio.Task[Any] | None:
    """Start the auto-resume sweeper beside lease recovery in this process."""

    from .services.task_execution_host import consumes_task_commands

    if not consumes_task_commands():
        return None
    if not start_allowed("task-auto-resume"):
        return None

    existing_task = cast(
        asyncio.Task[Any] | None,
        getattr(app_instance.state, "task_auto_resume_task", None),
    )
    if existing_task is not None:
        if not existing_task.done():
            return existing_task
        try:
            failure = existing_task.exception()
        except asyncio.CancelledError:
            failure = None
        if failure is not None:
            logger.error("Previous auto-resume sweeper loop failed", exc_info=failure)
        app_instance.state.task_auto_resume_task = None

    if os.getenv("PYTEST_CURRENT_TEST"):
        logger.info("Skipping auto-resume sweeper loop (test environment)")
        app_instance.state.task_auto_resume_task = None
        return None

    poll_interval_seconds = get_task_auto_resume_poll_seconds()
    task = asyncio.create_task(
        run_task_auto_resume_loop(poll_interval_seconds=poll_interval_seconds)
    )
    app_instance.state.task_auto_resume_task = task
    logger.info(
        "Started auto-resume sweeper loop (interval=%ss)", poll_interval_seconds
    )
    return task


async def stop_task_auto_resume_task(app_instance: FastAPI) -> None:
    """Cancel and drain this process's auto-resume sweeper loop."""

    task = getattr(app_instance.state, "task_auto_resume_task", None)
    app_instance.state.task_auto_resume_task = None
    if task is not None and not task.done():
        logger.info("Cancelling auto-resume sweeper loop...")
        task.cancel()
    if task is not None:
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error("Auto-resume sweeper loop stopped after failure", exc_info=exc)


def start_uploaded_file_recovery_task(
    app_instance: FastAPI,
) -> asyncio.Task[Any] | None:
    """Start stale uploaded-file compensation recovery for this process."""

    existing_task = cast(
        asyncio.Task[Any] | None,
        getattr(app_instance.state, "uploaded_file_recovery_task", None),
    )
    if existing_task is not None:
        if not existing_task.done():
            return existing_task
        try:
            failure = existing_task.exception()
        except asyncio.CancelledError:
            failure = None
        if failure is not None:
            logger.error(
                "Previous uploaded-file recovery loop failed",
                exc_info=failure,
            )
        app_instance.state.uploaded_file_recovery_task = None

    if os.getenv("PYTEST_CURRENT_TEST"):
        logger.info("Skipping uploaded-file recovery loop (test environment)")
        return None

    poll_interval_seconds = get_uploaded_file_recovery_interval_seconds()
    stale_after_seconds = get_uploaded_file_recovery_stale_seconds()
    batch_size = get_uploaded_file_recovery_batch_size()
    task = asyncio.create_task(
        run_uploaded_file_compensation_recovery_loop(
            poll_interval_seconds=poll_interval_seconds,
            stale_after_seconds=stale_after_seconds,
            batch_size=batch_size,
        )
    )
    app_instance.state.uploaded_file_recovery_task = task
    logger.info(
        "Started uploaded-file recovery loop "
        "(interval=%ss, stale_after=%ss, batch_size=%s)",
        poll_interval_seconds,
        stale_after_seconds,
        batch_size,
    )
    return task


async def stop_uploaded_file_recovery_task(app_instance: FastAPI) -> None:
    """Cancel and drain this process's uploaded-file recovery loop."""

    task = getattr(app_instance.state, "uploaded_file_recovery_task", None)
    app_instance.state.uploaded_file_recovery_task = None
    if task is not None and not task.done():
        logger.info("Cancelling uploaded-file recovery loop...")
        task.cancel()
    if task is not None:
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(
                "Uploaded-file recovery loop stopped after failure",
                exc_info=exc,
            )


def start_orphan_upload_gc_task(
    app_instance: FastAPI,
) -> asyncio.Task[Any] | None:
    """Start the orphan task-less-upload GC loop for this process (#973).

    Runs in-app (like the uploaded-file recovery loop) so every supported
    deployment reaps abandoned task-less public uploads — the GC must not
    depend on an optional Celery worker while Gunicorn-only deployments keep
    accepting task-less uploads.
    """

    existing_task = cast(
        asyncio.Task[Any] | None,
        getattr(app_instance.state, "orphan_upload_gc_task", None),
    )
    if existing_task is not None:
        if not existing_task.done():
            return existing_task
        try:
            failure = existing_task.exception()
        except asyncio.CancelledError:
            failure = None
        if failure is not None:
            logger.error(
                "Previous orphan upload GC loop failed",
                exc_info=failure,
            )
        app_instance.state.orphan_upload_gc_task = None

    if os.getenv("PYTEST_CURRENT_TEST"):
        logger.info("Skipping orphan upload GC loop (test environment)")
        return None

    poll_interval_seconds = get_orphan_upload_sweep_interval_seconds()
    ttl_seconds = get_taskless_upload_ttl_seconds()
    task = asyncio.create_task(
        run_orphan_upload_gc_loop(
            poll_interval_seconds=poll_interval_seconds,
            ttl_seconds=ttl_seconds,
        )
    )
    app_instance.state.orphan_upload_gc_task = task
    logger.info(
        "Started orphan upload GC loop (interval=%ss, ttl=%ss)",
        poll_interval_seconds,
        ttl_seconds,
    )
    return task


async def stop_orphan_upload_gc_task(app_instance: FastAPI) -> None:
    """Cancel and drain this process's orphan upload GC loop."""

    task = getattr(app_instance.state, "orphan_upload_gc_task", None)
    app_instance.state.orphan_upload_gc_task = None
    if task is not None and not task.done():
        logger.info("Cancelling orphan upload GC loop...")
        task.cancel()
    if task is not None:
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(
                "Orphan upload GC loop stopped after failure",
                exc_info=exc,
            )


#: How often the read_file document cache is swept. Fixed on purpose: it is
#: the granularity of the retention bound ``document_cache`` documents (an
#: entry lives at most the longer of its two lifetimes, plus roughly this),
#: not a tuning knob.
DOCUMENT_CACHE_PRUNE_INTERVAL_SECONDS = 60 * 60


async def run_document_cache_prune_loop(interval_seconds: float) -> None:
    """Sweep expired read_file document cache entries until cancelled.

    A serving generation takes its first pass as soon as the loop starts, then
    one per interval; a standby generation waits out the tick guard below
    first -- at most one interval, or until this generation starts serving --
    so its first pass comes after that wait. The pass itself is
    ``document_cache.prune_expired_documents``: it walks the cache root,
    deletes entries older than any valid lifetime, deletes the temporary files
    a killed write left behind once they are an hour old, and removes the
    directories it empties. That is what keeps the text of a task nobody
    deleted from staying on disk indefinitely. It is filesystem work over a
    directory that can be large, so it runs in a worker thread. A pass that
    raises is logged and the next one follows the same interval: a sweep that
    stopped at its first error would leave expired text behind exactly as no
    sweep would.
    """

    while True:
        if not await tick_allowed("document-cache-prune"):
            await wait_tick("document-cache-prune", interval_seconds)
            continue
        try:
            await run_tracked(prune_expired_documents)
        except Exception:  # noqa: BLE001
            logger.exception("Document cache prune failed")
        await asyncio.sleep(interval_seconds)


def start_document_cache_prune_task(
    app_instance: FastAPI,
) -> asyncio.Task[Any] | None:
    """Start the loop that sweeps expired parsed-document text.

    Runs in-app like the sibling singleton loops. Guarded under pytest for the
    same reason they are: it deletes files under the real storage root, and a
    developer's ``.env`` can point that root anywhere.
    """

    existing_task = getattr(app_instance.state, "document_cache_prune_task", None)
    if existing_task is not None and not existing_task.done():
        return cast(asyncio.Task[Any], existing_task)
    if os.getenv("PYTEST_CURRENT_TEST"):
        logger.info("Skipping document cache prune loop (test environment)")
        return None

    task = asyncio.create_task(
        run_document_cache_prune_loop(DOCUMENT_CACHE_PRUNE_INTERVAL_SECONDS)
    )
    app_instance.state.document_cache_prune_task = task
    logger.info(
        "Started document cache prune loop (interval=%ss)",
        DOCUMENT_CACHE_PRUNE_INTERVAL_SECONDS,
    )
    return task


async def stop_document_cache_prune_task(app_instance: FastAPI) -> None:
    """Cancel and drain this process's document cache prune loop."""

    task = getattr(app_instance.state, "document_cache_prune_task", None)
    app_instance.state.document_cache_prune_task = None
    if task is not None and not task.done():
        logger.info("Cancelling document cache prune loop...")
        task.cancel()
    if task is not None:
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(
                "Document cache prune loop stopped after failure",
                exc_info=exc,
            )


def start_composio_reconcile_task(
    app_instance: FastAPI,
) -> asyncio.Task[Any] | None:
    """Start the loop that removes unbound Composio accounts (#3548).

    Only runs when an app's Composio config is complete and
    XAGENT_COMPOSIO_RECONCILE_INTERVAL_SECONDS is set. Each pass lists xagent's
    accounts in the Facebook and Instagram auth configs and deletes those no
    stored grant in this database uses.
    """
    from .composio_auth import _configured_apps, run_reconcile_loop

    existing_task = cast(
        asyncio.Task[Any] | None,
        getattr(app_instance.state, "composio_reconcile_task", None),
    )
    if existing_task is not None and not existing_task.done():
        return existing_task
    app_instance.state.composio_reconcile_task = None
    if os.getenv("PYTEST_CURRENT_TEST"):
        logger.info("Skipping Composio reconcile loop (test environment)")
        return None
    if not _configured_apps():
        return None
    interval_seconds = get_composio_reconcile_interval_seconds()
    if interval_seconds is None:
        return None
    stop_event = threading.Event()
    app_instance.state.composio_reconcile_stop = stop_event
    task = asyncio.create_task(
        run_reconcile_loop(interval_seconds=interval_seconds, stop_event=stop_event)
    )
    app_instance.state.composio_reconcile_task = task
    logger.info("Started Composio reconcile loop (interval=%ss)", interval_seconds)
    return task


async def stop_composio_reconcile_task(app_instance: FastAPI) -> None:
    """Stop this process's Composio reconcile loop.

    The stop event reaches a pass running in its worker thread, which returns
    at its next request boundary; the cancel ends the awaiting coroutine.
    """
    stop_event = getattr(app_instance.state, "composio_reconcile_stop", None)
    app_instance.state.composio_reconcile_stop = None
    if stop_event is not None:
        stop_event.set()
    task = getattr(app_instance.state, "composio_reconcile_task", None)
    app_instance.state.composio_reconcile_task = None
    if task is not None and not task.done():
        task.cancel()
    if task is not None:
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error("Composio reconcile loop stopped after failure", exc_info=exc)


def start_composio_missing_account_task(
    app_instance: FastAPI,
) -> asyncio.Task[Any] | None:
    """Start the loop that tombstones grants whose Composio account is gone.

    Runs by default whenever an app's Composio config is complete; each pass
    looks up the accounts this database's grants name and clears the grant
    when Composio answers 404 ConnectedAccount_ResourceNotFound. A pass clears
    a few missing accounts, up to a fixed number of lookups, and resumes where
    the previous pass stopped in this process. When at least three lookups answer
    missing and more than half of the pass's lookups do, it writes nothing and
    logs a warning: a key that cannot see the accounts does not clear them, but
    neither does a mass deletion, which needs an operator. With fewer than three
    grants the breaker cannot trip. It reads only this database's grants and
    deletes nothing in Composio, so it does not need the orphan cleanup's
    opt-in.
    """
    from .composio_auth import _configured_apps, run_missing_account_loop

    existing_task = cast(
        asyncio.Task[Any] | None,
        getattr(app_instance.state, "composio_missing_account_task", None),
    )
    if existing_task is not None and not existing_task.done():
        return existing_task
    app_instance.state.composio_missing_account_task = None
    if os.getenv("PYTEST_CURRENT_TEST"):
        logger.info("Skipping Composio missing-account loop (test environment)")
        return None
    if not _configured_apps():
        return None
    interval_seconds = get_composio_missing_account_interval_seconds()
    if interval_seconds <= 0:
        return None
    stop_event = threading.Event()
    app_instance.state.composio_missing_account_stop = stop_event
    task = asyncio.create_task(
        run_missing_account_loop(
            interval_seconds=interval_seconds, stop_event=stop_event
        )
    )
    app_instance.state.composio_missing_account_task = task
    logger.info(
        "Started Composio missing-account loop (interval=%ss)", interval_seconds
    )
    return task


async def stop_composio_missing_account_task(app_instance: FastAPI) -> None:
    """Stop this process's Composio missing-account loop.

    The stop event reaches a pass running in its worker thread, which returns
    at its next request boundary; the cancel ends the awaiting coroutine.
    """
    stop_event = getattr(app_instance.state, "composio_missing_account_stop", None)
    app_instance.state.composio_missing_account_stop = None
    if stop_event is not None:
        stop_event.set()
    task = getattr(app_instance.state, "composio_missing_account_task", None)
    app_instance.state.composio_missing_account_task = None
    if task is not None and not task.done():
        task.cancel()
    if task is not None:
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(
                "Composio missing-account loop stopped after failure", exc_info=exc
            )


def start_task_cleanup_retry_task(
    app_instance: FastAPI,
) -> asyncio.Task[Any] | None:
    """Start the retry driver for cleanup task deletions still owe (#2587).

    Unlike the retention purge this runs in every deployment: on-demand task
    and account deletion record obligations on any store, and a directory left
    by a failed removal is owed whether or not retention is configured. Several
    replicas running it is safe -- its claim is a compare-and-set.

    Guarded under pytest like the sibling loops; a test that means to exercise
    the starter opts in through ``task_cleanup_retry_allowed_in_tests``.
    """

    from .models.database import get_session_local
    from .services.task_cleanup_obligations import run_cleanup_obligation_loop

    existing_task = cast(
        asyncio.Task[Any] | None,
        getattr(app_instance.state, "task_cleanup_retry_task", None),
    )
    if existing_task is not None:
        if not existing_task.done():
            return existing_task
        try:
            failure = existing_task.exception()
        except asyncio.CancelledError:
            failure = None
        if failure is not None:
            logger.error("Previous task cleanup retry loop failed", exc_info=failure)
        app_instance.state.task_cleanup_retry_task = None

    if os.getenv("PYTEST_CURRENT_TEST") and not getattr(
        app_instance.state, "task_cleanup_retry_allowed_in_tests", False
    ):
        logger.info("Skipping task cleanup retry loop (test environment)")
        return None

    poll_interval_seconds = get_task_cleanup_retry_interval_seconds()
    task = asyncio.create_task(
        run_cleanup_obligation_loop(
            get_session_local(), poll_interval_seconds=poll_interval_seconds
        )
    )
    app_instance.state.task_cleanup_retry_task = task
    logger.info("Started task cleanup retry loop (interval=%ss)", poll_interval_seconds)
    return task


async def stop_task_cleanup_retry_task(app_instance: FastAPI) -> None:
    """Cancel and drain this process's task cleanup retry loop.

    Cancelling is enough here, unlike the purge: an interrupted release keeps
    its claim until the lease lapses and is then retried, and the release is
    idempotent.
    """

    task = getattr(app_instance.state, "task_cleanup_retry_task", None)
    app_instance.state.task_cleanup_retry_task = None
    if task is not None and not task.done():
        logger.info("Cancelling task cleanup retry loop...")
        task.cancel()
    if task is not None:
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(
                "Task cleanup retry loop stopped after failure",
                exc_info=exc,
            )


#: How long shutdown waits for the retention purge loop to stop on its own
#: before cancelling it. One task's purge has to finish first, and a purge is
#: a handful of indexed deletes -- not a bound anyone should have to tune, so
#: it is a constant rather than another environment variable.
RETENTION_PURGE_STOP_GRACE_SECONDS = 10.0


def start_retention_purge_task(
    app_instance: FastAPI,
) -> asyncio.Task[Any] | None:
    """Start the conversation/trace retention purge loop, if configured (#2563).

    Returns ``None`` -- having started nothing -- in every deployment that has
    not opted in, which is all of them until the policy decision in #2567 is
    made. The loop is also the only thing that reads the configured periods, so
    a deployment with none configured pays nothing for this call.

    The loop itself refuses to run against anything but PostgreSQL, because the
    row lock its eligibility check depends on is a no-op elsewhere; it logs the
    refusal and returns rather than retrying something configuration cannot fix.
    Guarded under pytest like the five sibling loops. The dialect refusal was
    argued as making the guard unnecessary -- a test suite runs on SQLite, so
    the loop would end itself on its first batch -- but ``tests/conftest.py``
    loads a developer's ``.env`` with ``override=True``, so a machine with
    both a retention period and a PostgreSQL ``DATABASE_URL`` configured would
    have run a real, deleting sweep against it. The guard costs one line and
    removes the need for the argument.
    """

    from .models.database import get_session_local
    from .services.task_retention_purge import (
        retention_purge_configured,
        run_retention_purge_loop,
    )

    existing_task = cast(
        asyncio.Task[Any] | None,
        getattr(app_instance.state, "retention_purge_task", None),
    )
    if existing_task is not None:
        if not existing_task.done():
            return existing_task
        # Same reporting the neighbouring starters do: a loop that died took
        # its traceback with it, and this is the last place to say so.
        try:
            failure = existing_task.exception()
        except asyncio.CancelledError:
            failure = None
        if failure is not None:
            logger.error("Previous retention purge loop failed", exc_info=failure)
        app_instance.state.retention_purge_task = None

    if not retention_purge_configured():
        return None
    if os.getenv("PYTEST_CURRENT_TEST") and not getattr(
        app_instance.state, "retention_purge_allowed_in_tests", False
    ):
        logger.info("Skipping retention purge loop (test environment)")
        return None

    stop_event = asyncio.Event()
    app_instance.state.retention_purge_stop = stop_event
    task = asyncio.create_task(
        run_retention_purge_loop(get_session_local(), stop_event=stop_event)
    )
    app_instance.state.retention_purge_task = task
    logger.info("Started retention purge loop")
    return task


def start_tool_wait_task(app_instance: FastAPI) -> None:
    """Each process publishes to its own local reader, including SaaS workers."""
    from .services.tool_waits import start_tool_wait_refresh

    task = getattr(app_instance.state, "tool_wait_task", None)
    if task is None or task.done():
        app_instance.state.tool_wait_task = start_tool_wait_refresh(
            getattr(app_instance.state, "tool_wait_coordinator", None)
        )


async def stop_tool_wait_task(app_instance: FastAPI) -> None:
    task = getattr(app_instance.state, "tool_wait_task", None)
    if task is not None:
        app_instance.state.tool_wait_task = None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def start_tool_duration_prune_task(
    app_instance: FastAPI,
) -> asyncio.Task[Any] | None:
    """Start the loop that deletes expired tool duration rows.

    Guarded under pytest because it deletes rows and a developer's ``.env`` can
    point ``DATABASE_URL`` anywhere.
    """
    from .models.database import get_session_local
    from .services.tool_durations import run_tool_duration_prune_loop

    existing = getattr(app_instance.state, "tool_duration_prune_task", None)
    if existing is not None and not existing.done():
        return cast(asyncio.Task[Any], existing)
    if os.getenv("PYTEST_CURRENT_TEST"):
        logger.info("Skipping tool duration prune loop (test environment)")
        return None

    stop_event = asyncio.Event()
    app_instance.state.tool_duration_prune_stop = stop_event
    task = asyncio.create_task(
        run_tool_duration_prune_loop(get_session_local(), stop_event=stop_event)
    )
    app_instance.state.tool_duration_prune_task = task
    logger.info("Started tool duration prune loop")
    return task


async def stop_tool_duration_prune_task(app_instance: FastAPI) -> None:
    """Signal the prune loop to stop, cancel it and wait for the cancel to land.

    The signal is what ends the batches: they run in a worker thread that a
    cancel does not stop, and the thread checks the signal between batches.
    This does not wait for the batch in flight, because shutdown calls it
    before tearing down sandboxes. The thread stays counted by ``run_tracked``
    until it returns, so ``retire_writers`` with a settle time still waits for
    it.

    A cancellation of the caller is passed on; only the loop's own
    cancellation is absorbed.
    """
    stop_event = getattr(app_instance.state, "tool_duration_prune_stop", None)
    if stop_event is not None:
        stop_event.set()
    task = getattr(app_instance.state, "tool_duration_prune_task", None)
    app_instance.state.tool_duration_prune_stop = None
    app_instance.state.tool_duration_prune_task = None
    if task is None:
        return
    if not task.done():
        logger.info("Cancelling tool duration prune loop...")
        task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        if caller_is_cancelling():
            raise
    except Exception as exc:
        logger.error("Tool duration prune loop stopped after failure", exc_info=exc)


def start_browser_session_sweep_task(app_instance: FastAPI) -> asyncio.Task[Any] | None:
    """Renew the enforcement lease and sweep browser logins.

    Runs on every replica. While the idle policy is enabled it renews this
    replica's enforcement lease and records current admins' roles every few
    seconds (so a switch-off or demotion cannot revive expired logins) and
    revokes idle-expired logins every minute; old rows are pruned either way.
    Each step is an idempotent conditional write.
    """
    from .browser_idle import run_browser_session_sweep_loop
    from .models.database import get_session_local

    existing = getattr(app_instance.state, "browser_session_sweep_task", None)
    if existing is not None and not existing.done():
        return cast(asyncio.Task[Any], existing)
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    stop_event = asyncio.Event()
    app_instance.state.browser_session_sweep_stop = stop_event
    task = asyncio.create_task(
        run_browser_session_sweep_loop(get_session_local(), stop_event=stop_event)
    )
    app_instance.state.browser_session_sweep_task = task
    return task


async def stop_browser_session_sweep_task(app_instance: FastAPI) -> None:
    stop_event = getattr(app_instance.state, "browser_session_sweep_stop", None)
    if stop_event is not None:
        stop_event.set()
    task = getattr(app_instance.state, "browser_session_sweep_task", None)
    app_instance.state.browser_session_sweep_stop = None
    app_instance.state.browser_session_sweep_task = None
    if task is None:
        return
    try:
        await asyncio.wait_for(task, timeout=10)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        task.cancel()
    except Exception as exc:
        logger.error("Browser session sweep stopped after failure", exc_info=exc)


async def stop_retention_purge_task(app_instance: FastAPI) -> None:
    """Ask the retention purge loop to stop, give it a moment, then cancel it.

    The signal is not a courtesy. A sweep runs its batch in a worker thread, so
    cancelling the loop's task would *detach* that thread rather than end it,
    leaving deletes running while the process tries to exit. The stop event
    reaches inside the batch, which checks it between tasks and returns.

    The grace window is bounded because between-tasks is not instant: one
    task's purge has to finish first.

    What cancelling does *not* do is stop that worker. ``task.cancel()`` ends
    the awaiting coroutine; the thread ``asyncio.to_thread`` handed the batch
    to keeps running and can still commit the task it is on. That is why the
    stop event is set at the top of shutdown rather than here -- it is the
    only thing that reaches inside the batch -- and why the cancel is a
    backstop for the await, not a way to abort work in flight.
    """

    stop_event = getattr(app_instance.state, "retention_purge_stop", None)
    if stop_event is not None:
        stop_event.set()
    app_instance.state.retention_purge_stop = None

    task = getattr(app_instance.state, "retention_purge_task", None)
    app_instance.state.retention_purge_task = None
    if task is None:
        return
    if not task.done():
        try:
            await asyncio.wait_for(
                asyncio.shield(task), timeout=RETENTION_PURGE_STOP_GRACE_SECONDS
            )
            return
        except asyncio.TimeoutError:
            logger.info("Cancelling retention purge loop after stop grace period...")
            task.cancel()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error("Retention purge loop stopped after failure", exc_info=exc)
            return
    try:
        await task
    except asyncio.CancelledError:
        pass
    except Exception as exc:
        logger.error("Retention purge loop stopped after failure", exc_info=exc)


def start_temp_file_cleanup_task(
    app_instance: FastAPI,
) -> asyncio.Task[Any] | None:
    """Start the background orphaned temp-file cleanup sweep for this process.

    This walks the entire uploads tree and can take minutes on a large tree,
    so it runs in the background (fire-and-forget scheduling like the
    uploaded-files reconcile step) instead of being awaited inline, letting
    the lifespan finish and /health open immediately regardless of tree size.

    Unlike that reconcile task, this one is tracked on app_instance.state and
    stopped at shutdown: the threading.Event lets the walk unwind
    cooperatively so a mid-sweep restart does not block process exit on the
    executor thread. Extracted into its own function (matching
    start_orphan_upload_gc_task above) so the pytest gate below can be
    exercised directly in a test without also spinning up the other
    startup_event background loops.
    """

    existing_cleanup_task = cast(
        asyncio.Task[Any] | None,
        getattr(app_instance.state, "temp_file_cleanup_task", None),
    )
    if existing_cleanup_task is not None and not existing_cleanup_task.done():
        # WHY: never schedule a second concurrent walk -- it would orphan the
        # in-flight one and discard its only stop handle. An already-signalled
        # generation is unwinding, not sweeping, so say so instead of "running".
        existing_stop = getattr(app_instance.state, "temp_file_cleanup_stop", None)
        if existing_stop is not None and existing_stop.is_set():
            logger.warning(
                "Previous orphaned temp-file cleanup is still unwinding after a "
                "shutdown signal; this startup gets no sweep"
            )
        else:
            logger.debug(
                "Orphaned temp-file cleanup already running; not scheduling another"
            )
        return existing_cleanup_task

    if os.getenv("PYTEST_CURRENT_TEST"):
        # The sweep walks the real uploads tree, which tests must not trigger.
        logger.info("Skipping orphaned temp-file cleanup (test environment)")
        return None

    temp_file_cleanup_stop = threading.Event()
    app_instance.state.temp_file_cleanup_stop = temp_file_cleanup_stop

    async def run_temp_file_cleanup_background() -> None:
        from .services.storage_maintenance import cleanup_orphaned_temp_files

        started = time.monotonic()
        logger.info("Background orphaned temp-file cleanup started")
        try:
            # Deliberately not ``run_tracked``: the walk deletes temp files, it
            # is not a database writer, and a host's retire must not wait on a
            # minutes-long sweep. ``_stop_runtime_loops`` sets its stop event.
            cleaned_count = await asyncio.to_thread(
                cleanup_orphaned_temp_files, stop_event=temp_file_cleanup_stop
            )
        except Exception:  # noqa: BLE001
            # WHY: keep the traceback (exc_info) even at WARNING -- the sweep
            # runs unattended, so a failure has no other surface.
            logger.warning(
                "Background orphaned temp-file cleanup failed after %.2fs",
                time.monotonic() - started,
                exc_info=True,
            )
            return
        # WHY: this reports duration/count only, and deliberately does NOT
        # re-read temp_file_cleanup_stop to label the run interrupted. Shutdown
        # sets that flag as its first statement, so it can flip between the
        # walk finishing and this coroutine being resumed -- and the walk can
        # also complete its last directory after the flag is set. Either way a
        # completed sweep would be logged as truncated. cleanup_orphaned_temp_files
        # tracks that state internally and logs it authoritatively.
        logger.info(
            "Background orphaned temp-file cleanup finished in %.2fs "
            "(removed %d file(s))",
            time.monotonic() - started,
            cleaned_count,
        )

    task = asyncio.create_task(run_temp_file_cleanup_background())
    app_instance.state.temp_file_cleanup_task = task
    logger.info("Scheduled background orphaned temp-file cleanup")
    return task


async def wait_for_file_storage_startup_sync(app_instance: FastAPI) -> None:
    """Wait until durable file storage startup sync has completed successfully."""
    if not getattr(app_instance.state, "file_storage_startup_sync_gating", True):
        return
    while True:
        error = getattr(app_instance.state, "file_storage_startup_sync_error", None)
        if error is not None:
            raise error

        task = getattr(app_instance.state, "file_storage_startup_sync_task", None)
        if task is None:
            return

        if task.done():
            try:
                await task
            except Exception as exc:  # noqa: BLE001
                app_instance.state.file_storage_startup_sync_error = exc
                app_instance.state.file_storage_startup_sync_completed = False
                raise

            error = getattr(app_instance.state, "file_storage_startup_sync_error", None)
            if error is not None:
                raise error
            return

        try:
            await asyncio.wait_for(
                asyncio.shield(task),
                timeout=FILE_STORAGE_STARTUP_SYNC_GATE_POLL_INTERVAL_SECONDS,
            )
        except TimeoutError:
            continue
        except Exception as exc:  # noqa: BLE001
            app_instance.state.file_storage_startup_sync_error = exc
            app_instance.state.file_storage_startup_sync_completed = False
            raise


class FileStorageStartupSyncGateMiddleware:
    """Gate client traffic until durable file storage startup sync completes."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        scope_type = scope.get("type")
        if scope_type not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path") or "")
        if _is_file_storage_startup_sync_exempt(path):
            await self.app(scope, receive, send)
            return
        if scope_type == "http" and str(scope.get("method") or "").upper() == "OPTIONS":
            await self.app(scope, receive, send)
            return

        app_instance = scope.get("app")
        if isinstance(app_instance, FastAPI):
            try:
                await wait_for_file_storage_startup_sync(app_instance)
            except Exception:
                if scope_type == "websocket":
                    await send(
                        {
                            "type": "websocket.close",
                            "code": 1013,
                            "reason": "Startup file storage sync failed",
                        }
                    )
                    return

                response = JSONResponse(
                    status_code=503,
                    content={"detail": "Startup file storage sync failed"},
                )
                await response(scope, receive, send)
                return

        await self.app(scope, receive, send)


@app.get("/health")
async def health_check() -> dict[str, Any]:
    """Health check endpoint for container probes.

    Active degraded-mode signals ride along for monitoring to alert on;
    the status stays "ok" so probes keep passing while degraded. Only
    signal names are exposed — /health is unauthenticated, and the detail
    strings describe security-relevant misconfiguration; those stay in the
    logs and the in-process registry.
    """
    from .services.ops_signals import active_degradations

    payload: dict[str, Any] = {"status": "ok"}
    degradations = active_degradations()
    if degradations:
        payload["degradations"] = sorted(degradations)
    return payload


@app.get("/ready")
async def readiness_check() -> JSONResponse:
    """Readiness check for startup file storage sync and, in native
    interaction-rollout mode, task_interaction_requests schema presence.

    The interaction-rollout segment below is a one-way latch: once the
    schema has been observed present, this endpoint never queries for it
    again for the lifetime of the process (the table is only ever added,
    never dropped, so a stale "present" reading cannot happen). In legacy
    or read mode the schema check and the database query it would trigger
    are skipped entirely -- zero added query. The frozen policy read
    above the mode check always runs regardless of mode, including its
    RuntimeError-if-uninitialized contract (see
    ``get_interaction_rollout_policy``'s docstring); that read is cheap
    (no I/O once the policy is frozen at startup) but it is not skipped.
    """
    task = getattr(app.state, "file_storage_startup_sync_task", None)
    error = getattr(app.state, "file_storage_startup_sync_error", None)
    if not getattr(app.state, "file_storage_startup_sync_gating", True):
        task = None
        error = None

    if error is not None:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "detail": "Startup file storage sync failed"},
        )
    if task is not None and not task.done():
        return JSONResponse(
            status_code=503,
            content={
                "status": "starting",
                "detail": "Startup file storage sync running",
            },
        )

    policy = get_interaction_rollout_policy()
    if policy.mode == "native" and not is_native_schema_ready():
        # If the database itself is unreachable here (connection refused,
        # timeout), that exception propagates out of this route unhandled
        # and FastAPI turns it into a 500 -- asymmetric with the deliberate
        # 503 below for "database reachable, schema not yet migrated".
        # Accepted: a 500 still fails the readiness probe the same way a
        # 503 would, and folding "database unreachable" into that same
        # typed 503 would misreport a connectivity outage as a pending
        # migration.
        #
        # get_session_local is imported here rather than hoisted with the
        # policy/schema imports above: tests replace
        # database_module.get_session_local itself with a stub session
        # factory (see tests/web/test_interaction_rollout_observability.py),
        # and this import must re-resolve that name from the module on
        # every call for the replacement to take effect. A module-level
        # import would bind the original function once at process start
        # and keep calling it through that binding, silently defeating the
        # test's monkeypatch.
        from .models.database import get_session_local

        SessionLocal = get_session_local()
        db = SessionLocal()
        try:
            schema_present = interaction_requests_table_exists(db)
        finally:
            db.close()

        if not schema_present:
            # This endpoint is unauthenticated -- the detail below
            # deliberately does not name the missing table.
            register_degradation(
                INTERACTION_ROLLOUT_SCHEMA_ABSENT,
                "task_interaction_requests table not present",
            )
            return JSONResponse(
                status_code=503,
                content={
                    "status": "error",
                    "detail": "Interaction rollout schema not ready",
                },
            )

        mark_native_schema_ready()
        clear_degradation(INTERACTION_ROLLOUT_SCHEMA_ABSENT)

    return JSONResponse(status_code=200, content={"status": "ready"})


# Add global exception handler
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Handle request validation errors, especially those containing binary data.

    Path-aware response shape so the SDK envelope contract holds:

      - ``/v1/*``: rewrite to ``{"error": {"code": "invalid_input",
        "message": "..."}}`` so SDK clients can switch on
        ``body.error.code`` for 422 the same way they do for 401/404/409.
        FastAPI raises ``RequestValidationError`` before the endpoint
        runs, so the v1 endpoints themselves never see this -- the
        handler is the only place to translate.
      - ``/api/*`` and other paths: keep the existing
        ``{"detail": [sanitized_errors]}`` shape that the web UI and
        in-house clients already parse.
    """
    # Path only: the query string can carry credentials (a stale client's
    # ?token=, a file ticket). Error locations/types only: ``str(exc)`` and a
    # formatted traceback both echo the rejected input values, which may be
    # secrets from a body or query.
    logger.error(
        "Validation error in %s %s: %s",
        request.method,
        request.url.path,
        [(error.get("loc"), error.get("type")) for error in exc.errors()],
    )

    if request.url.path.startswith("/api/a2a/"):
        errors = exc.errors()
        first = errors[0] if errors else {}
        msg = first.get("msg") or "Invalid A2A request"
        loc = ".".join(str(part) for part in first.get("loc", []))
        return await a2a_api_error_handler(
            request,
            a2a_error(
                "invalid_argument",
                f"{msg} ({loc})" if loc else str(msg),
                status_code=400,
                details={"field": loc},
            ),
        )

    if request.url.path.startswith("/v1/"):
        # Take the first validation error as the human message; full
        # list isn't echoed to keep the response surface small and
        # avoid leaking internal field path patterns. Server log above
        # has the full detail for debugging.
        errors = exc.errors()
        first = errors[0] if errors else {}
        msg = first.get("msg") or "Invalid request body"
        loc = ".".join(str(p) for p in first.get("loc", []) if p not in (None, "body"))
        if loc:
            msg = f"{msg} ({loc})"
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "invalid_input", "message": msg}},
        )

    # Sanitize error details to remove binary data and non-serializable objects
    sanitized_errors = []
    for error in exc.errors():
        sanitized_error = {}
        for key, value in error.items():
            # Try to serialize each value to check if it's JSON-serializable
            try:
                json.dumps(value)
                sanitized_error[key] = value
            except (TypeError, ValueError):
                # If not serializable, convert to string representation
                if key == "ctx" and isinstance(value, dict):
                    # Special handling for ctx dict - sanitize each sub-value
                    sanitized_ctx = {}
                    for ctx_key, ctx_value in value.items():
                        if isinstance(ctx_value, Exception):
                            sanitized_ctx[ctx_key] = str(ctx_value)
                        else:
                            try:
                                json.dumps(ctx_value)
                                sanitized_ctx[ctx_key] = ctx_value
                            except (TypeError, ValueError):
                                sanitized_ctx[ctx_key] = str(ctx_value)
                    sanitized_error[key] = sanitized_ctx
                else:
                    sanitized_error[key] = str(value)
        sanitized_errors.append(sanitized_error)

    return JSONResponse(
        status_code=422,
        content={"detail": sanitized_errors},
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> Any:
    """Global exception handler.

    For ``/v1/*`` paths (the SDK surface) we MUST return the stable
    ``{"error": {"code", "message"}}`` envelope -- anything else
    violates the contract documented in web/api/v1/errors.py and would
    confuse SDK clients that key off ``body.error.code``.

    For non-``/v1/*`` paths the original behavior is preserved: log
    the traceback and re-raise so FastAPI's default ``{"detail": ...}``
    handler runs (matching what /api/* callers and the web UI already
    expect).
    """
    import traceback

    # Path only: never log the query string, which can carry credentials.
    logger.error(
        "Unhandled exception in %s %s: %s", request.method, request.url.path, exc
    )
    logger.error(f"Traceback: {traceback.format_exc()}")

    if request.url.path.startswith("/api/a2a/"):
        logger.error("Unhandled A2A API error", exc_info=exc)
        return await a2a_api_error_handler(
            request,
            a2a_error(
                "internal",
                "Internal server error.",
                status_code=500,
            ),
        )

    if request.url.path.startswith("/v1/"):
        # Sanitize: never echo str(exc) -- it can leak SQL error
        # wording, table names, or storage backend identity. The full
        # traceback already went to the server log above.
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "Internal server error.",
                }
            },
        )

    # Non-/v1/* paths: original behavior unchanged. Re-raise so
    # FastAPI's default exception handling produces the {"detail": ...}
    # response the web UI / legacy clients depend on.
    raise exc


STORAGE_NAMESPACE_AUTHORITY_MESSAGE = "Storage namespace authority violation."


async def storage_namespace_authority_error_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Answer a storage namespace containment/authority fault once, app-wide.

    ``StorageKeyScopeError`` (a storage key outside the prefix its handle is
    bound to), ``ExecutionScopeAuthorityError`` (the scope resolver and a
    task's persisted snapshot disagree about the task's namespace) and
    ``ExecutionScopeResolverContractError`` (a resolver broke its return
    contract, or a persisted snapshot cannot be decoded at all) are permanent
    server-side configuration/authority faults. Registering them
    here instead of at each file endpoint keeps one classification for every
    route that touches durable storage -- and keeps them out of the retryable
    503 that ``DurableStorageOperationError`` maps to, since retrying a
    containment violation can never succeed.

    Status is 500: the fault is on the server, in its own namespace
    configuration or in a task's persisted scope, and there is nothing for the
    client to correct or retry. 503 would tell operators and clients to wait
    and retry a condition that is stable until someone changes the
    configuration, and no 4xx applies because the request itself is
    well-formed and authorized.

    The response body names the fault and nothing else. Scope segments,
    storage prefixes, and tenant identifiers can encode end-user identity, and
    ``str(exc)`` carries them; that detail belongs in the server-side log line
    below, which records the full traceback.

    ``/v1/*`` keeps the SDK's ``{"error": {"code", "message"}}`` envelope (see
    web/api/v1/errors.py) -- those endpoints reach durable storage while
    resolving a turn's attachments, and a bare ``{"detail": ...}`` there would
    break clients that switch on ``body.error.code``. Every other path gets
    FastAPI's default ``{"detail": ...}`` shape.

    Only HTTP scopes get a response. Starlette routes websocket exceptions
    through the same handler table, and websocket file attachments do reach
    durable storage, but a websocket connection cannot receive an HTTP
    response -- so those scopes re-raise and stay owned by the connection
    handler that established them.
    """
    logger.error(
        "Storage namespace authority violation for %s",
        request.url.path,
        exc_info=exc,
    )
    if request.scope.get("type") != "http":
        raise exc
    if request.url.path.startswith("/v1/"):
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": V1ErrorCode.INTERNAL_ERROR.value,
                    "message": STORAGE_NAMESPACE_AUTHORITY_MESSAGE,
                }
            },
        )
    return JSONResponse(
        status_code=500,
        content={"detail": STORAGE_NAMESPACE_AUTHORITY_MESSAGE},
    )


app.add_exception_handler(
    StorageKeyScopeError, storage_namespace_authority_error_handler
)
# Covers ExecutionScopeAbstentionMismatchError too: Starlette matches a
# handler by walking the raised exception's MRO.
app.add_exception_handler(
    ExecutionScopeAuthorityError, storage_namespace_authority_error_handler
)
# A resolver that broke its return contract, or a persisted snapshot that
# cannot be decoded, is the same permanent authority fault: nothing about the
# request can be corrected or retried into working.
app.add_exception_handler(
    ExecutionScopeResolverContractError, storage_namespace_authority_error_handler
)

# /v1/* SDK surface uses a stable {"error": {"code", "message"}} envelope
# distinct from FastAPI's default {"detail": "..."} shape used by /api/*.
# Typed V1ApiError raises pass through this handler so endpoints can
# choose their own HTTP status (401 / 404 / 409 / 429).
# See web/api/v1/errors.py for the contract.
app.add_exception_handler(V1ApiError, v1_api_error_handler)  # type: ignore[arg-type]
app.add_exception_handler(A2AApiError, a2a_api_error_handler)  # type: ignore[arg-type]
app.add_exception_handler(
    SkillRuntimeSessionBoundaryError,
    cast(Any, skill_runtime_session_boundary_error_handler),
)
app.add_exception_handler(
    ConnectorHookSessionBoundaryError,
    cast(Any, connector_hook_session_boundary_error_handler),
)


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # Cross-origin clients read retry hints and streaming audio metadata.
    expose_headers=["Retry-After", "X-Audio-Format", "X-Audio-Sample-Rate"],
)
app.add_middleware(PublicWidgetCORSMiddleware)
app.add_middleware(SessionMiddleware, secret_key=get_session_secret(), same_site="lax")
app.add_middleware(FileStorageStartupSyncGateMiddleware)


def _security_header_values(path: str) -> dict[str, str]:
    """Return headers appropriate for an API, preview, upload, or SPA path."""
    widget_page = is_widget_page(path)
    is_upload = path == "/uploads" or path.startswith("/uploads/")
    is_api = path == "/api" or path.startswith("/api/")
    is_preview = path.startswith(("/api/files/preview/", "/api/files/public/preview/"))
    headers = {
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "strict-origin-when-cross-origin",
    }
    if is_api or is_upload:
        frame_ancestors = "'self'" if is_upload or is_preview else "'none'"
        # OAuth callback pages run inline popup feedback. Other API/upload
        # responses do not need scripts. Never enable eval for either path.
        script_sources = (
            "'self' 'unsafe-inline'" if path.startswith("/api/auth/") else "'none'"
        )
        headers["Content-Security-Policy"] = (
            "default-src 'self'; base-uri 'self'; object-src 'none'; "
            f"frame-ancestors {frame_ancestors}; img-src 'self' data: blob: https:; "
            "font-src 'self' data: https:; style-src 'self' 'unsafe-inline' https:; "
            f"script-src {script_sources}; connect-src 'self' https: wss:; form-action 'none'"
        )
    if not widget_page and not is_upload and not is_preview:
        headers["X-Frame-Options"] = "DENY"
    return headers


class SecurityHeadersMiddleware:
    """Add browser headers without buffering or completing failed streams."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_response(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in _security_header_values(scope["path"]).items():
                    headers.setdefault(name, value)
            await send(message)

        await self.app(scope, receive, send_response)


app.add_middleware(SecurityHeadersMiddleware)


current_dir = os.path.dirname(os.path.abspath(__file__))


# For static files
_BLOCKED_UPLOAD_EXTENSIONS = frozenset(
    {
        ".html",
        ".htm",
        ".xhtml",
        ".xht",
        ".xsl",
        ".xslt",
        ".mathml",
        ".svg",
        ".svgz",
        ".xml",
        ".rdf",
        ".atom",
        ".rss",
    }
)
# Directories of the legacy public mount: agent logos, and the images an owner
# uploads for the embedded widget's appearance (shown on customer pages).
_PUBLIC_UPLOAD_DIRS = frozenset({"agent_logos", "widget_appearance"})


def _blocked_upload_extension(path: str) -> bool:
    media_type, _encoding = mimetypes.guess_type(path)
    if is_active_content_type(media_type):
        return True
    return PurePosixPath(path).suffix.lower() in _BLOCKED_UPLOAD_EXTENSIONS


def _is_public_upload_path(path: str) -> bool:
    """Only agent logos and widget appearance images are safe to expose through
    the legacy static mount."""
    path = path.replace(os.sep, "/")
    parts = path.split("/")
    return (
        len(parts) == 2
        and parts[0] in _PUBLIC_UPLOAD_DIRS
        and parts[1] not in {"", ".", ".."}
        and "\\" not in path
    )


class SafeUploadsStaticFiles(StaticFiles):
    """Serve only non-active agent logos and widget appearance images from the
    legacy public mount.

    User files live below the same storage root but must be served through the
    authenticated file API, which enforces ownership and public-share tokens.
    """

    async def get_response(self, path: str, scope: Scope) -> Any:
        if not _is_public_upload_path(path) or _blocked_upload_extension(path):
            return PlainTextResponse("Not found", status_code=404)
        return await super().get_response(path, scope)


app.mount(
    "/uploads",
    SafeUploadsStaticFiles(directory=str(uploads_dir)),
    name="uploads",
)

# memory management router with dynamic memory store
memory_router = MemoryManagementRouter(get_memory_store).get_router()

# API routers
app.include_router(auth_router)

app.include_router(oauth_handoff_router)
app.include_router(chat_router)
app.include_router(cloud_router)
app.include_router(computer_router)
app.include_router(conversation_logs_router)
app.include_router(file_router)
app.include_router(jobs_router)
app.include_router(kb_router)
app.include_router(me_router)
app.include_router(personal_api_keys_router)
app.include_router(model_router)
app.include_router(speech_router)
app.include_router(ws_router)
app.include_router(monitor_router)
app.include_router(progress_ws_router)
app.include_router(memory_router)
app.include_router(mcp_router)
app.include_router(custom_api_router)
app.include_router(deployment_config_router)
app.include_router(tools_router)
app.include_router(admin_users_router)
app.include_router(admin_interaction_rollout_router)
app.include_router(admin_execution_events_router)
app.include_router(execution_budget_router)
app.include_router(admin_memory_embedding_authority_router)
app.include_router(admin_widget_voice_router)
app.include_router(admin_mcp_router)
app.include_router(skills_router)
app.include_router(skill_hub_router)
app.include_router(system_router)
app.include_router(templates_router)
app.include_router(agents_router)
app.include_router(agent_operations_router)
app.include_router(agent_api_keys_router)
app.include_router(a2a_router)
app.include_router(triggers_router)
app.include_router(workforces_router)
app.include_router(channel_router, prefix="/api/channels", tags=["Channels"])
app.include_router(widget_router)
register_xinference_mcp_credentials()
app.include_router(xinference_integration_router)
app.include_router(share_router)
app.include_router(shopify_webhooks_router)
# Public SDK surface, mounted under /v1. Auth via xag_* API key,
# error envelope {"error": {"code", "message"}}. See web/api/v1/.
app.include_router(v1_router)


#: Schemas no route signature declares, so the framework never walks them.
#: A route that reads its own body declares its ``requestBody`` by hand and
#: references a component; without registering that component here, the served
#: document would carry a ``$ref`` that resolves to nothing.
DECLARED_OPENAPI_COMPONENT_SCHEMAS: dict[str, Any] = {
    **ADMIN_MEMORY_AUTHORITY_SCHEMAS,
}

_assembled_openapi = app.openapi


def openapi_with_declared_components() -> dict[str, Any]:
    """The assembled document, plus the schemas it cannot infer.

    Merged rather than overwritten: where the framework already inferred a
    definition from a response model, that one stays authoritative and only
    the genuinely missing definitions are added.
    """
    schema = _assembled_openapi()
    components = schema.setdefault("components", {}).setdefault("schemas", {})
    for name, definition in DECLARED_OPENAPI_COMPONENT_SCHEMAS.items():
        components.setdefault(name, definition)
    # ``app.openapi`` caches and returns that same dict, so the merge above
    # has already landed in the cache; this only covers the first call, which
    # populates it.
    app.openapi_schema = schema
    return schema


app.openapi = openapi_with_declared_components  # type: ignore[method-assign]


def start_runtime_performance_monitor(app_instance: FastAPI) -> None:
    """Start one event-loop lag sampler for the current app lifespan."""

    existing = getattr(app_instance.state, "runtime_performance_task", None)
    if existing is not None and not existing.done():
        return
    from .api.websocket import manager

    app_instance.state.runtime_performance_task = start_process_runtime_telemetry(
        websocket_connections=manager.connection_count
    )


async def stop_runtime_performance_monitor(app_instance: FastAPI) -> None:
    task = getattr(app_instance.state, "runtime_performance_task", None)
    app_instance.state.runtime_performance_task = None
    await stop_process_runtime_telemetry(task)


def start_app_process_diagnostics(app_instance: FastAPI) -> None:
    """Start this process's diagnostics line once per app lifespan; never raises."""

    from .services.process_diagnostics import start_process_diagnostics

    existing = getattr(app_instance.state, "process_diagnostics_task", None)
    if existing is not None and not existing.done():
        return
    app_instance.state.process_diagnostics_task = start_process_diagnostics()


async def stop_app_process_diagnostics(app_instance: FastAPI) -> None:
    from .services.process_diagnostics import stop_process_diagnostics

    task = getattr(app_instance.state, "process_diagnostics_task", None)
    app_instance.state.process_diagnostics_task = None
    await stop_process_diagnostics(task)


async def _admit_database_and_host(app_instance: FastAPI, *, bound: bool) -> None:
    """Migrate and seed, admit the host, then validate the trace backend.

    ``bound`` is a standby that already bound its engine and passed the
    read-only checks: it completes the deferred half instead of ``init_db``.
    """
    # Blocking (migrations, key validation, schema seed): off the event loop so
    # lifecycle requests keep being answered, and never cut short by a cancel
    # that would leave the schema half-initialized.
    with _startup_phase("database init"):
        await run_tracked_to_completion(complete_standby_db_init if bound else init_db)

    # Host checks may rely on the fully migrated database. Nothing below this
    # boundary may admit tasks or launch a writer/dispatcher until every check
    # has passed. An exception deliberately aborts startup unchanged.
    with _startup_phase("host admission"):
        await run_host_startup_admissions(app_instance)

    # Validate the default-on async trace backend before opening task ingress.
    from .services.trace_database import get_trace_database_runtime

    with _startup_phase("trace database init"):
        get_trace_database_runtime()


async def _open_admission() -> None:
    """Standby activation: let this process admit and claim execution."""
    release_hold.reopen()


async def _run_file_storage_preflight(app_instance: FastAPI) -> None:
    """Standby: classify registered files read-only, before activation.

    The result lets activation skip the gated write pass when every file is
    already durable. Any failure leaves no result, which activation reads as
    "unknown" and answers with the full gated sync.
    """
    from .services.startup_file_storage_sync import (
        StartupSyncControl,
        preflight_registered_files,
    )

    control = StartupSyncControl()
    app_instance.state.file_storage_preflight_control = control
    app_instance.state.file_storage_preflight_result = None
    try:
        result = await asyncio.get_running_loop().run_in_executor(
            _get_file_storage_sync_executor(),
            functools.partial(preflight_registered_files, control=control),
        )
    except asyncio.CancelledError:
        control.cancel.set()
        raise
    except Exception:  # noqa: BLE001
        logger.exception(
            "Standby file storage preflight failed; activation will run the full sync"
        )
        return
    app_instance.state.file_storage_preflight_result = result


def _start_file_storage_preflight(app_instance: FastAPI) -> None:
    app_instance.state.file_storage_preflight_task = None
    app_instance.state.file_storage_preflight_result = None
    if not get_file_storage_startup_sync_enabled():
        return
    app_instance.state.file_storage_preflight_task = asyncio.create_task(
        _run_file_storage_preflight(app_instance)
    )


def _file_storage_sync_should_gate(app_instance: FastAPI) -> bool:
    """Whether client requests wait for the post-activation sync.

    Only a standby whose preflight finished before activation and found every
    registered file already durable (or unreachable locally, which the sync
    skips) starts the sync in the background. Anything else -- a normal start,
    a preflight that is unfinished, failed or found files to write -- keeps the
    gate: those files must be durable before clients are served, as before.
    """
    if getattr(app_instance.state, "file_storage_preflight_task", None) is None:
        return True
    result = getattr(app_instance.state, "file_storage_preflight_result", None)
    return result is None or not result.clean


async def _start_local_runtime_loops(app_instance: FastAPI) -> None:
    # Reopen process-local task admission before any trigger, command, or
    # channel ingress can create background execution work for this lifespan.
    from .services.community_telemetry import start_community_telemetry_task
    from .services.task_execution import background_task_manager
    from .services.triggers import accept_host_trigger_runs

    accept_host_trigger_runs()
    if not get_shared_task_execution_enabled():
        background_task_manager.start_accepting()

    if _file_storage_sync_should_gate(app_instance):
        start_file_storage_startup_sync_task(app_instance)
    else:
        logger.info(
            "Standby preflight found every registered file durable; the startup "
            "file storage sync runs in the background without gating requests"
        )
        start_file_storage_startup_sync_task(app_instance, gating=False)
    if not get_shared_task_execution_enabled():
        start_trigger_dispatcher_task(app_instance)
        start_task_lease_recovery_task(app_instance)
        start_task_auto_resume_task(app_instance)
    start_uploaded_file_recovery_task(app_instance)
    start_orphan_upload_gc_task(app_instance)
    start_document_cache_prune_task(app_instance)
    start_retention_purge_task(app_instance)
    start_tool_duration_prune_task(app_instance)
    # Combined hosts can claim work, and split web serves inline previews.
    start_tool_wait_task(app_instance)
    start_browser_session_sweep_task(app_instance)
    start_task_cleanup_retry_task(app_instance)
    start_community_telemetry_task(app_instance)


async def _initialize_database_and_admit_runtime(app_instance: FastAPI) -> None:
    """Prepare the database, admit the host, then open runtime work ingress.

    A standby process binds the database read-only here and defers every
    write, the admission hold and the background loops to activation, in the
    order a normal start runs them.
    """
    if standby.standby:
        with _startup_phase("database bind (standby)"):
            init_db_standby()
        # Keep built-in task-runtime providers scoped to the application
        # lifespan; registration only, no I/O.
        register_local_browser_runtime()
        standby.defer(
            "database and host admission",
            functools.partial(_admit_database_and_host, app_instance, bound=True),
        )
        standby.defer("open admission", _open_admission)
        standby.defer(
            "local runtime loops",
            functools.partial(_start_local_runtime_loops, app_instance),
        )
        _start_file_storage_preflight(app_instance)
        return

    await _admit_database_and_host(app_instance, bound=False)

    # Keep built-in task-runtime providers scoped to the application lifespan.
    # Register even when disabled so task creation receives a precise 403
    # instead of an ambiguous "unknown extension" error.
    register_local_browser_runtime()

    await _start_local_runtime_loops(app_instance)


async def _start_shared_task_runtime(app_instance: FastAPI) -> None:
    """Open shared ingress only after runtime resources and the bridge are ready."""
    from .api.websocket import manager
    from .services.task_command_execution import execute_durable_task_command
    from .services.task_command_transport import (
        start_task_command_dispatcher,
        stop_task_command_dispatcher,
    )
    from .services.task_coordinator_runtime import close_task_coordinators
    from .services.task_event_bridge import (
        start_task_event_bridge,
        stop_task_event_bridge,
    )
    from .services.task_execution import background_task_manager
    from .services.triggers import shutdown_host_trigger_runs

    global _task_command_dispatcher_task, _trigger_dispatcher_task
    await start_task_event_bridge(
        deliver=manager.deliver_shared_event,
        stream_status=manager.shared_stream_status,
    )
    try:
        manager.start_stream_reconciliation()
        background_task_manager.start_accepting()
        start_trigger_dispatcher_task(app_instance)
        start_task_lease_recovery_task(app_instance)
        start_task_auto_resume_task(app_instance)
        _task_command_dispatcher_task = start_task_command_dispatcher(
            execute_durable_task_command
        )
        app_instance.state.task_command_dispatcher_task = _task_command_dispatcher_task
    except BaseException:
        await stop_task_command_dispatcher()
        await stop_task_auto_resume_task(app_instance)
        await stop_task_lease_recovery_task(app_instance)
        if _trigger_dispatcher_task is not None:
            _trigger_dispatcher_task.cancel()
            await asyncio.gather(_trigger_dispatcher_task, return_exceptions=True)
            _trigger_dispatcher_task = None
        await close_task_coordinators()
        await background_task_manager.shutdown()
        await shutdown_host_trigger_runs()
        await manager.stop_stream_reconciliation()
        await stop_task_event_bridge()
        raise


async def _run_or_defer(name: str, step: Callable[[], Awaitable[None]]) -> None:
    """Run a startup step now, or postpone it to activation in standby."""
    if standby.standby:
        standby.defer(name, step)
    else:
        await step()


def _lancedb_auto_migrate() -> bool:
    return os.getenv("LANCEDB_AUTO_MIGRATE", "true").lower() == "true"


async def _admit_memory_and_lancedb() -> None:
    """Memory admission, LanceDB migrations and the background reconciles."""
    global _migration_task, _uploaded_file_reconcile_task
    # Admit persistent memory storage before anything is allowed to use it.
    # Startup is the only moment at which this process is guaranteed to have no
    # memory writers, and no store is published unless admission succeeds.
    # Quiescing the rest of the fleet is the operator's job: the supported
    # procedure is an all-worker restart, never a rolling one.
    from .dynamic_memory_store import admit_memory_storage_at_startup

    with _startup_phase("memory storage admission"):
        # Off the loop thread, where its database reads would give up after the
        # event-loop lock bound and leave memory unavailable until a restart.
        # To completion: a cancelled activation must not leave it half done.
        # On standby activation it is, like database init, under the per-step
        # timeout, and a step exceeding it fails activation.
        await run_tracked_to_completion(admit_memory_storage_at_startup)

    # Auto-migrate LanceDB tables if needed (for multi-tenancy support)
    # Controlled by LANCEDB_AUTO_MIGRATE environment variable (default: true)
    auto_migrate = _lancedb_auto_migrate()

    try:
        from ..core.tools.core.RAG_tools.kb.collection_handle import (
            ledger_holds_vectors,
        )
        from ..core.tools.core.RAG_tools.LanceDB.schema_manager import (
            check_table_needs_migration,
        )
        from ..providers.vector_store.lancedb import get_connection_from_env

        conn = get_connection_from_env()

        # Check if any tables need migration
        needs_migration = False
        tables_to_check = [
            "chunks",
            "documents",
            "parses",
            "ingestion_runs",
            "prompt_templates",
        ]
        tables_need_migration_list = []

        for table_name in tables_to_check:
            if check_table_needs_migration(conn, table_name):
                logger.warning(
                    "Table '%s' needs migration (missing user_id field)",
                    table_name,
                )
                tables_need_migration_list.append(table_name)
                needs_migration = True

        # Check embeddings tables (use shared compat helper)
        if not needs_migration and ledger_holds_vectors():
            try:
                from ..core.tools.core.RAG_tools.utils.lancedb_query_utils import (
                    list_embeddings_table_names,
                )

                for table_name in list_embeddings_table_names(conn):
                    if check_table_needs_migration(conn, table_name):
                        logger.warning(
                            "Table '%s' needs migration (missing user_id field)",
                            table_name,
                        )
                        tables_need_migration_list.append(table_name)
                        needs_migration = True
            except Exception as e:
                logger.warning("Could not check embeddings tables: %s", e)

        if needs_migration:
            if tables_need_migration_list:
                logger.warning(
                    "Tables requiring migration: %s",
                    ", ".join(tables_need_migration_list),
                )

            if auto_migrate:
                # Run migration in background to avoid blocking startup
                logger.info("=" * 60)
                logger.info("STARTING BACKGROUND LANCEDB MIGRATION")
                logger.info("=" * 60)
                logger.info(
                    "Tables requiring migration: %s",
                    ", ".join(tables_need_migration_list),
                )

                async def run_migration_background() -> None:
                    from ..migrations.lancedb.backfill_user_id import backfill_all

                    try:
                        result = await run_tracked(backfill_all, dry_run=False)
                        logger.info("=" * 60)
                        logger.info("BACKGROUND LANCEDB MIGRATION COMPLETED")
                        logger.info("=" * 60)
                        logger.info(
                            "Migration results: chunks=%s backfilled, embeddings=%s backfilled",
                            result.get("chunks", {}).get("backfilled", 0),
                            result.get("embeddings", {}).get("backfilled", 0),
                        )

                        # Log any skipped records
                        chunks_skipped = result.get("chunks", {}).get("skipped", 0)
                        embeddings_skipped = result.get("embeddings", {}).get(
                            "skipped", 0
                        )
                        if chunks_skipped > 0 or embeddings_skipped > 0:
                            logger.warning(
                                "Some records were skipped (no matching document): chunks=%s, embeddings=%s",
                                chunks_skipped,
                                embeddings_skipped,
                            )
                    except Exception as e:
                        logger.error("=" * 60)
                        logger.error("BACKGROUND LANCEDB MIGRATION FAILED")
                        logger.error("=" * 60)
                        logger.error("Error: %s", e, exc_info=True)
                        logger.warning(
                            "Some features may not work correctly. "
                            "Please run migration manually: python -m xagent.migrations.lancedb.backfill_user_id"
                        )

                # Start background task without awaiting, but keep a reference
                # so shutdown can cancel/await it gracefully.
                _migration_task = asyncio.create_task(run_migration_background())
            else:
                logger.warning(
                    "LANCEDB_AUTO_MIGRATE is disabled. "
                    "Migration will NOT run automatically. "
                    "To enable automatic migration, set LANCEDB_AUTO_MIGRATE=true. "
                    "To run migration manually: python -m xagent.migrations.lancedb.backfill_user_id"
                )
        else:
            logger.info("LanceDB tables are up to date, no migration needed")
    except Exception as e:
        logger.warning(
            "Could not check LanceDB migration status: %s. "
            "Application will continue, but some features may not work correctly.",
            e,
        )

    # Auto-fix file_id nullability and backfill documents table if needed
    # Controlled by LANCEDB_AUTO_MIGRATE environment variable (default: false)
    if auto_migrate:
        try:
            from ..providers.vector_store.lancedb import get_connection_from_env

            conn = get_connection_from_env()

            # Fix file_id nullability before any backfill (must run first since
            # the backfill reads the table and will crash if file_id is
            # non-nullable with null values)
            try:
                from ..migrations.lancedb.fix_file_id_nullable import (
                    fix_file_id_nullable,
                )

                fix_result = fix_file_id_nullable(dry_run=False, conn=conn)
                if fix_result.get("fixed"):
                    logger.info(
                        "Auto-fixed file_id column to nullable in documents table"
                    )
            except Exception as e:
                logger.warning("Could not fix file_id nullability: %s", e)

            # Check if documents table exists and needs backfill
            documents_table = None
            try:
                from ..core.tools.core.RAG_tools.LanceDB.schema_manager import (
                    _safe_close_table,
                )
                from ..core.tools.core.RAG_tools.utils.lancedb_query_utils import (
                    query_to_list,
                )

                documents_table = conn.open_table("documents")

                # Check for empty string file_id values
                empty_file_id_count = len(
                    query_to_list(
                        documents_table.search().where("file_id = ''").limit(1)
                    )
                )

                # Check for NULL user_id values
                null_user_id_count = len(
                    query_to_list(
                        documents_table.search().where("user_id IS NULL").limit(1)
                    )
                )

                if empty_file_id_count > 0 or null_user_id_count > 0:
                    logger.info("=" * 60)
                    logger.info("STARTING BACKGROUND DOCUMENTS TABLE BACKFILL")
                    logger.info("=" * 60)
                    if empty_file_id_count > 0:
                        logger.info("Found empty string file_id values to backfill")
                    if null_user_id_count > 0:
                        logger.info("Found NULL user_id values to backfill")

                    async def run_documents_backfill_background() -> None:
                        from ..migrations.lancedb.backfill_documents_file_id import (
                            backfill_all,
                        )

                        try:
                            result = await run_tracked(
                                backfill_all, dry_run=False, conn=conn
                            )
                            logger.info("=" * 60)
                            logger.info("DOCUMENTS TABLE BACKFILL COMPLETED")
                            logger.info("=" * 60)

                            file_id_result = result.get("file_id", {})
                            user_id_result = result.get("user_id", {})

                            if file_id_result.get("updated", 0) > 0:
                                logger.info(
                                    "file_id backfill: %d rows updated",
                                    file_id_result.get("updated", 0),
                                )
                            if user_id_result.get("updated", 0) > 0:
                                logger.info(
                                    "user_id backfill: %d rows updated",
                                    user_id_result.get("updated", 0),
                                )

                            if file_id_result.get("error"):
                                logger.warning(
                                    "file_id backfill error: %s",
                                    file_id_result.get("error"),
                                )
                            if user_id_result.get("error"):
                                logger.warning(
                                    "user_id backfill error: %s",
                                    user_id_result.get("error"),
                                )
                        except Exception as e:
                            logger.error("=" * 60)
                            logger.error("DOCUMENTS TABLE BACKFILL FAILED")
                            logger.error("=" * 60)
                            logger.error("Error: %s", e, exc_info=True)
                            logger.warning(
                                "Some features may not work correctly. "
                                "Please run backfill manually: python -m xagent.migrations.lancedb.backfill_documents_file_id"
                            )

                    # Start background task
                    _migration_task = asyncio.create_task(
                        run_documents_backfill_background()
                    )
                else:
                    logger.info("Documents table backfill not needed")
            except Exception as e:
                # Documents table might not exist yet
                logger.debug("Could not check documents table: %s", e)
            finally:
                _safe_close_table(documents_table)
        except Exception as e:
            logger.warning(
                "Could not check documents table backfill status: %s. "
                "Application will continue.",
                e,
            )

    # Periodic collection metadata rebuild to keep cache in sync
    async def run_metadata_rebuild_background() -> None:
        import os

        interval_hours = float(os.getenv("XAGENT_METADATA_REBUILD_INTERVAL_HOURS", "6"))
        interval_seconds = interval_hours * 3600
        while True:
            try:
                await asyncio.sleep(interval_seconds)
                from xagent.core.tools.core.RAG_tools.management.collection_manager import (
                    rebuild_collection_metadata,
                )

                await rebuild_collection_metadata()
                logger.info("Periodic collection metadata rebuild completed")
            except Exception as e:
                logger.warning("Collection metadata rebuild failed: %s", e)

    if not os.getenv("PYTEST_CURRENT_TEST"):
        app.state.metadata_rebuild_task = asyncio.create_task(
            run_metadata_rebuild_background()
        )
        logger.info(
            "Started background collection metadata rebuild task (interval=%sh)",
            os.getenv("XAGENT_METADATA_REBUILD_INTERVAL_HOURS", "6"),
        )
    else:
        logger.info("Skipping background metadata rebuild (test environment)")

    # Reconcile uploaded_files when auto migration is enabled.
    # Keep this under the same migration toggle for consistent startup behavior.
    # Run in background after app starts serving to avoid blocking startup.
    if auto_migrate:

        async def run_uploaded_file_reconcile_background() -> None:
            from .services.kb_file_service import reconcile_uploaded_files

            pending_migration_task = _migration_task
            if pending_migration_task and not pending_migration_task.done():
                try:
                    await pending_migration_task
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        "Documents table backfill did not complete before uploaded files reconcile: %s",
                        e,
                    )

            try:
                from ..migrations.lancedb.backfill_uploaded_file_links import (
                    backfill_all as backfill_uploaded_file_links,
                )

                link_result = await run_tracked(
                    backfill_uploaded_file_links, dry_run=False
                )
                logger.info("Uploaded file links backfill completed: %s", link_result)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "Uploaded file links backfill failed before reconcile: %s",
                    e,
                    exc_info=True,
                )

            def _run_uploaded_file_reconcile() -> None:
                from .models.database import get_session_local

                session_local = get_session_local()
                db = session_local()
                try:
                    result = reconcile_uploaded_files(
                        db,
                        user_id=-1,
                        is_admin=True,
                        stale_ttl_hours=24 * 7,
                        delete_stale=False,
                    )
                    logger.info("Uploaded files reconcile completed: %s", result)
                finally:
                    db.close()

            try:
                await run_tracked(_run_uploaded_file_reconcile)
            except Exception as e:  # noqa: BLE001
                logger.warning("Uploaded files reconcile failed: %s", e)

        # Start background task without awaiting
        _uploaded_file_reconcile_task = asyncio.create_task(
            run_uploaded_file_reconcile_background()
        )
        logger.info("Started background uploaded files reconcile task")


async def _run_sandbox_warmup(sandbox_mgr: Any) -> None:
    with _startup_phase("sandbox warmup (background)"):
        try:
            await sandbox_mgr.warmup()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Sandbox warmup failed")


async def _run_deferred_sandbox_stops(sandbox_mgr: Any) -> None:
    try:
        await sandbox_mgr.drain_deferred_stops()
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Deferred sandbox stops failed")


async def _start_sandbox_runtime(sandbox_mgr: Any) -> None:
    # cleanup() quiesce can be awaited inline for minutes with no logs.
    # Time each sub-phase so the next slow start names the exact one; the
    # quiesce summary breaks it down further.
    from ..config import get_sandbox_startup_cleanup_timeout_seconds
    from .sandbox_manager import bounded_quiesce

    # Thirteen processes share one Docker daemon during a release, so the
    # quiesce gets a budget after which it issues no further stops. It is a
    # limit on scheduling more cleanup, never a cancel: abandoning an issued
    # stop would release its same-name lock while the daemon call still runs.
    # A container left running keeps the previous generation's exec
    # processes, so the deferred names are stopped by a background task after
    # activation (and by the first reconcile that would reuse one, whichever
    # comes first). The legacy cleanup, for backends that do not reconcile,
    # ignores the budget and must finish (or fail activation at the step
    # bound).
    with _startup_phase("sandbox cleanup"):
        with bounded_quiesce(get_sandbox_startup_cleanup_timeout_seconds()):
            await sandbox_mgr.cleanup()

    global _sandbox_deferred_stops_task
    deferred = getattr(sandbox_mgr, "_deferred_stops", None)
    if isinstance(deferred, set) and deferred:
        _sandbox_deferred_stops_task = asyncio.create_task(
            _run_deferred_sandbox_stops(sandbox_mgr)
        )
        _sandbox_deferred_stops_task.set_name(SANDBOX_DEFERRED_STOPS_TASK_NAME)

    # The image warmup only pre-pulls and pre-creates; nothing waits on it, so it
    # runs after admission opens instead of inside the activation budget.
    global _sandbox_warmup_task
    _sandbox_warmup_task = asyncio.create_task(_run_sandbox_warmup(sandbox_mgr))
    _sandbox_warmup_task.set_name(SANDBOX_WARMUP_TASK_NAME)
    logger.info("Sandbox manager initialized; warmup started in the background")

    from ..config import get_sandbox_idle_ttl

    if get_sandbox_idle_ttl() is not None:
        global _sandbox_idle_sweep_task
        _sandbox_idle_sweep_task = asyncio.create_task(
            sandbox_mgr.run_idle_sweep_loop()
        )
        logger.info("Started sandbox idle sweep task")


def _preload_channel_modules() -> None:
    """Import the chat channel modules without constructing or starting anything.

    The Feishu and Telegram modules pull in large SDKs (``lark_oapi``,
    ``aiogram``) that cost several seconds to import, which would otherwise
    block the event loop inside standby activation. Importing has no side
    effect beyond ``sys.modules``; the managers are still built and started by
    :func:`_start_commands_and_channels`.
    """
    for name in (
        ".channels.feishu.bot",
        ".channels.slack.bot",
        ".channels.telegram.bot",
    ):
        importlib.import_module(name, package=__package__)


async def _preload_channel_modules_in_standby() -> None:
    """Warm the channel imports while still a standby; failures surface at activation.

    WHY on the event loop thread, not ``asyncio.to_thread``: ``lark_oapi.ws.client``
    binds a module-level ``loop`` from ``asyncio.get_event_loop()`` at import time
    and later schedules the Feishu receive loop on it. Imported from a worker
    thread it would bind a fresh loop that never runs, and Feishu would stop
    receiving messages. A standby serves no traffic, so blocking its loop for
    the few seconds of the import costs nothing; activation, which runs inside
    the release's write pause, no longer pays it.
    """
    try:
        with _startup_phase("channel module preload (standby)"):
            _preload_channel_modules()
    except Exception:
        # WHY: activation imports the same modules inside its own try/except and
        # logs the failure there; a warmup miss must not fail the standby.
        logger.warning("Channel module preload failed in standby", exc_info=True)


def _preload_tool_modules_for_task_execution() -> None:
    """Import every tool module before this process can execute a task.

    Gated on ``consumes_task_commands()``: a combined host imports them before
    uvicorn serves requests, a standby while still a standby, so activation
    does not pay the import. Why and how: ``ToolRegistry.preload_tool_modules``.

    A web-only host never executes tasks and skips this. Its first tool-catalog
    request (``GET /api/tools/available``) still imports the tool modules
    lazily, on the serving event loop. That import is small: importing this
    module has already loaded most of the heavy dependencies they use.
    """
    from ..core.tools.adapters.vibe.factory import ToolRegistry
    from .services.task_execution_host import consumes_task_commands

    if not consumes_task_commands():
        return
    with _startup_phase("tool module preload"):
        ToolRegistry.preload_tool_modules()


async def _start_commands_and_channels() -> None:
    """Command dispatch (and shared runtime) plus the configured chat channels."""
    # Recover accepted-but-unfinished task commands only after the runtime,
    # skill/template managers, tracing, and sandbox services are ready.
    from .services.task_command_execution import execute_durable_task_command
    from .services.task_command_transport import start_task_command_dispatcher

    global _task_command_dispatcher_task
    if get_shared_task_execution_enabled():
        await _start_shared_task_runtime(app)
    else:
        _task_command_dispatcher_task = start_task_command_dispatcher(
            execute_durable_task_command
        )
        app.state.task_command_dispatcher_task = _task_command_dispatcher_task
    logger.info("Task command dispatch configured")

    # Start the managers in every generation. Their sync guards every intake
    # path, including channel CRUD, and keeps a non-serving manager dormant.
    if not start_allowed("chat-channels"):
        return

    # Start configured chat channels.
    try:
        from .channels.feishu.bot import get_feishu_channel
        from .channels.slack.bot import get_slack_channel
        from .channels.telegram.bot import get_telegram_channel

        telegram_channel = get_telegram_channel()
        if telegram_channel.enabled:
            logger.info("Initializing Telegram channel manager...")
            app.state.telegram_task = asyncio.create_task(telegram_channel.start())
            logger.info(
                "Telegram channel manager scheduled; connection status follows in manager logs"
            )

        feishu_channel = get_feishu_channel()
        if feishu_channel.enabled:
            logger.info("Initializing Feishu channel manager...")
            app.state.feishu_task = asyncio.create_task(feishu_channel.start())
            logger.info(
                "Feishu channel manager scheduled; connection status follows in manager logs"
            )

        slack_channel = get_slack_channel()
        if slack_channel.enabled:
            logger.info("Initializing Slack channel manager...")
            app.state.slack_task = asyncio.create_task(slack_channel.start())
            logger.info(
                "Slack channel manager scheduled; connection status follows in manager logs"
            )
    except Exception as e:
        logger.error(f"Failed to start chat channel managers: {e}", exc_info=True)


async def _start_late_tasks() -> None:
    """Temp-file cleanup and the Composio loops, deliberately started last."""
    auto_migrate = _lancedb_auto_migrate()
    # Kept under the same migration toggle as the uploaded-files reconcile above;
    # see start_temp_file_cleanup_task for the backgrounding/shutdown rationale.
    #
    # WHY LAST: a startup exception skips Starlette's ``async with`` teardown, so
    # shutdown_event -- the only place the sweep's stop flag is set -- never runs.
    # Scheduling before a step that can raise (sandbox static readiness raises on
    # a mount conflict) leaves the walk sweeping the whole uploads tree in an
    # executor thread that asyncio.run()'s teardown joins, untimed before 3.12.
    # WARN: anything appended below must not raise, or must set the flag itself;
    # test_failed_startup_leaves_no_unsignaled_temp_file_cleanup pins this.
    if auto_migrate:
        start_temp_file_cleanup_task(app)
    # Last for the same reason: a Composio pass runs in an executor thread
    # that only its stop event (set by shutdown_event) can end.
    start_composio_reconcile_task(app)
    start_composio_missing_account_task(app)


async def _stop_runtime_loops(*, keep_command_dispatcher: bool = False) -> None:
    """Stop the background loops and dispatchers startup (or activation) started.

    Shared by shutdown and by a failed standby activation, which must not leave
    the claim paths it already started running. Finish-only mode keeps the
    command dispatcher (``keep_command_dispatcher``): it applies the commands of
    tasks this process still owns.
    """
    from .services.community_telemetry import stop_community_telemetry_task

    global \
        _file_storage_startup_sync_task, \
        _migration_task, \
        _uploaded_file_reconcile_task, \
        _task_command_dispatcher_task, \
        _trigger_dispatcher_task, \
        _sandbox_idle_sweep_task, \
        _sandbox_warmup_task, \
        _sandbox_deferred_stops_task

    # The temp-file walk runs in a thread a task cancel cannot stop; its stop
    # event is what ends it (see ``start_temp_file_cleanup_task``).
    temp_file_cleanup_stop = getattr(app.state, "temp_file_cleanup_stop", None)
    if temp_file_cleanup_stop is not None:
        temp_file_cleanup_stop.set()

    if _task_command_dispatcher_task is not None and not keep_command_dispatcher:
        from .services.task_command_transport import stop_task_command_dispatcher

        await stop_task_command_dispatcher()
        _task_command_dispatcher_task = None

    await stop_community_telemetry_task(app)
    await stop_orphan_upload_gc_task(app)
    await stop_document_cache_prune_task(app)
    await stop_composio_reconcile_task(app)
    await stop_composio_missing_account_task(app)
    await stop_retention_purge_task(app)
    await stop_tool_wait_task(app)
    await stop_tool_duration_prune_task(app)
    await stop_browser_session_sweep_task(app)
    await stop_task_cleanup_retry_task(app)
    await stop_uploaded_file_recovery_task(app)
    await stop_task_auto_resume_task(app)
    await stop_task_lease_recovery_task(app)

    if _sandbox_idle_sweep_task and not _sandbox_idle_sweep_task.done():
        logger.info("Cancelling sandbox idle sweep task...")
        _sandbox_idle_sweep_task.cancel()
        with suppress(asyncio.CancelledError):
            await _sandbox_idle_sweep_task
    _sandbox_idle_sweep_task = None

    if (
        _sandbox_deferred_stops_task is not None
        and not _sandbox_deferred_stops_task.done()
    ):
        _sandbox_deferred_stops_task.cancel()
        with suppress(asyncio.CancelledError):
            await _sandbox_deferred_stops_task
    _sandbox_deferred_stops_task = None

    if _sandbox_warmup_task is not None and not _sandbox_warmup_task.done():
        _sandbox_warmup_task.cancel()
        with suppress(asyncio.CancelledError):
            await _sandbox_warmup_task
    _sandbox_warmup_task = None

    preflight_task = getattr(app.state, "file_storage_preflight_task", None)
    if preflight_task is not None and not preflight_task.done():
        preflight_task.cancel()
        with suppress(asyncio.CancelledError):
            await preflight_task
    app.state.file_storage_preflight_task = None

    if _file_storage_startup_sync_task and not _file_storage_startup_sync_task.done():
        logger.info("Cancelling background startup file storage sync task...")
        _file_storage_startup_sync_task.cancel()
        with suppress(asyncio.CancelledError):
            await _file_storage_startup_sync_task
    _file_storage_startup_sync_task = None

    if _trigger_dispatcher_task and not _trigger_dispatcher_task.done():
        logger.info("Cancelling trigger dispatcher task...")
        _trigger_dispatcher_task.cancel()
        with suppress(asyncio.CancelledError):
            await _trigger_dispatcher_task
    _trigger_dispatcher_task = None

    if _migration_task and not _migration_task.done():
        logger.info("Cancelling background LanceDB migration task...")
        _migration_task.cancel()
        with suppress(asyncio.CancelledError):
            await _migration_task
    _migration_task = None

    if _uploaded_file_reconcile_task and not _uploaded_file_reconcile_task.done():
        logger.info("Cancelling uploaded files reconcile task...")
        _uploaded_file_reconcile_task.cancel()
        with suppress(asyncio.CancelledError):
            await _uploaded_file_reconcile_task
    _uploaded_file_reconcile_task = None

    # Cancel metadata rebuild background task
    if hasattr(app.state, "metadata_rebuild_task"):
        task = app.state.metadata_rebuild_task
        if task and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


async def _stop_chat_channels(*, raise_errors: bool) -> None:
    """Cancel the chat channel tasks and stop each channel.

    Every channel is stopped even if an earlier one fails. ``raise_errors``
    decides what a failure means: the writer retire re-raises (it must not
    publish success beside a channel that may still accept messages), while
    shutdown and the standby abort log it and carry on with their teardown.
    """
    errors: list[Exception] = []
    channel_tasks = [
        task
        for name in ("telegram_task", "feishu_task", "slack_task")
        if (task := getattr(app.state, name, None)) is not None
    ]
    for task in channel_tasks:
        task.cancel()
    await asyncio.gather(*channel_tasks, return_exceptions=True)

    stops: list[tuple[str, Callable[[], Awaitable[None]]]] = []
    try:
        from .channels.feishu.bot import get_feishu_channel
        from .channels.slack.bot import get_slack_channel
        from .channels.telegram.bot import get_telegram_channel

        telegram_channel = get_telegram_channel()
        if telegram_channel.enabled:
            stops.append(("Telegram", telegram_channel.stop))
        stops.append(("Feishu", get_feishu_channel().stop))
        stops.append(("Slack", get_slack_channel().stop))
    except Exception as e:
        errors.append(e)
        logger.error("Failed to look up chat channels: %s", e, exc_info=True)
    for name, stop in stops:
        try:
            await stop()
            logger.info("%s channel stopped successfully", name)
        except Exception as e:
            errors.append(e)
            logger.error("Failed to stop the %s channel: %s", name, e, exc_info=True)
    if errors and raise_errors:
        raise errors[0]


async def _abort_standby_activation() -> None:
    """A failed activation must not leave an open hold or running claim paths.

    Stops what the already-run activation steps started: the loops and
    dispatchers, any chat channel, and (shared execution) the event bridge.
    The process is then stopped by its host; a failed standby is never retried.
    """
    release_hold.seal("standby activation failed")
    await _stop_runtime_loops()
    temp_file_cleanup_stop = getattr(app.state, "temp_file_cleanup_stop", None)
    if temp_file_cleanup_stop is not None:
        temp_file_cleanup_stop.set()
    cleanup_task = getattr(app.state, "temp_file_cleanup_task", None)
    if cleanup_task is not None:
        cleanup_task.cancel()
        await asyncio.gather(cleanup_task, return_exceptions=True)
    # The abort keeps stopping the remaining parts, so a failed channel stop is
    # logged here, not raised (the process is stopped by its host afterwards).
    await _stop_chat_channels(raise_errors=False)
    if get_shared_task_execution_enabled():
        from .api.websocket import manager
        from .services.task_event_bridge import stop_task_event_bridge

        try:
            await manager.stop_stream_reconciliation()
            await stop_task_event_bridge()
        except Exception:
            logger.exception(
                "Failed to stop the task event bridge after a failed activation"
            )


# initial database and skill manager
@app.on_event("startup")
async def startup_event() -> None:
    global _uploaded_file_reconcile_task, _writers_retired
    # A new lifespan starts new writers; the next retire must stop them.
    _writers_retired = False
    _uploaded_file_reconcile_task = None
    release_hold.reset_writers_retired()
    from ..config import (
        get_standby_enabled,
        get_task_execution_role,
        validate_activation_timeouts,
        validate_task_execution_host_config,
    )

    # Strict getters read again at activation: a malformed value must stop the
    # boot here, not fail every activation after the old generation retired.
    validate_activation_timeouts()
    if get_standby_enabled():
        standby.begin()
        standby.on_failure(_abort_standby_activation)
        release_hold.seal("standby")
    validate_auth_config()
    from ..core.model.network_policy import ModelNetworkPolicy
    from ..core.tools.core.mcp.http import MCPNetworkPolicy

    ModelNetworkPolicy()  # Fail before admitting work if operator policy is invalid.
    MCPNetworkPolicy()
    from .services.auth_attempts import validate_auth_attempt_storage

    await asyncio.to_thread(validate_auth_attempt_storage)
    validate_task_execution_host_config()
    if get_task_execution_role() == "worker":
        raise ValueError("Use python -m xagent.web.worker for the worker role")
    logger.info("Agent runtime configured: %s", get_agent_runtime())
    validate_interaction_rollout_at_startup()
    validate_conversation_storage_rollout_at_startup()
    from ..core.tools.core.RAG_tools.storage.vector_backend import (
        lock_deployment_kb_engine,
    )

    lock_deployment_kb_engine()
    await _initialize_database_and_admit_runtime(app)

    # Persisted ExecutionScope snapshots (workforce sub-tasks) keep a
    # sub-task scoped across process restarts. With no resolver registered
    # they are the sole answer; with one registered they are a
    # corroborating candidate (see
    # xagent.core.execution_scope.resolve_execution_scope).
    from ..core.execution_scope import execution_scope_resolver_registered
    from .services.execution_scope_snapshot import (
        register_execution_scope_snapshot_loader,
    )

    register_execution_scope_snapshot_loader()
    # This reflects only whether a resolver is registered at this point in
    # startup; it is not re-evaluated afterward. An embedder that registers
    # its resolver later (e.g. from its own startup hook running after this
    # one) leaves this line reporting "snapshot-only" even once a resolver
    # is in fact authoritative -- the mode itself is live and re-checked on
    # every resolution (see resolve_execution_scope), only this log line is
    # a startup-time snapshot of it.
    logger.info(
        "Execution scope authority mode at startup: %s",
        "resolver-authoritative (snapshot is a corroborating candidate)"
        if execution_scope_resolver_registered()
        else "snapshot-only (no resolver registered yet)",
    )

    from .services.trigger_rate_limit import warn_if_rate_limits_are_per_process

    warn_if_rate_limits_are_per_process()

    from .services.trigger_providers.gmail import (
        warn_if_gmail_oidc_verification_degraded,
        warn_if_gmail_watch_registration_degraded,
    )

    warn_if_gmail_oidc_verification_degraded()
    warn_if_gmail_watch_registration_degraded()

    initialize_langfuse()

    # Initialize skill manager
    from ..skills.utils import create_skill_manager

    skill_manager = create_skill_manager()
    with _startup_phase("skill manager init"):
        await skill_manager.initialize()
    app.state.skill_manager = skill_manager
    logger.info(
        f"Skill manager initialized with {len(await skill_manager.list_skills())} skills"
    )

    # Initialize template manager
    from ..templates.utils import create_template_manager

    template_manager = create_template_manager()
    with _startup_phase("template manager init"):
        await template_manager.initialize()
    app.state.template_manager = template_manager
    logger.info(
        f"Template manager initialized with {len(await template_manager.list_templates())} templates"
    )

    await _run_or_defer("memory and LanceDB admission", _admit_memory_and_lancedb)

    # Warmup sandbox manager
    from .sandbox_manager import check_sandbox_static_readiness, get_sandbox_manager

    # WHY: the getter can construct the backend service and inventory
    # containers on a cold process, so a hang here needs its own phase line.
    with _startup_phase("sandbox manager init"):
        sandbox_mgr = get_sandbox_manager()
    if sandbox_mgr:
        # Readiness runs before cleanup/warmup and is deliberately not
        # wrapped in try/except: a static SANDBOX_VOLUMES/code-mount/
        # external-upload-dir conflict must fail startup outright rather
        # than surface later as a per-task SandboxRuntimeConflictError.
        # This also resolves and caches the backend-capability probe as a
        # side effect, so cleanup() below reads the cached value instead of
        # resolving it again. It only reads, so a standby runs it too.
        with _startup_phase("sandbox static readiness"):
            await check_sandbox_static_readiness(sandbox_mgr)
        # cleanup() removes containers the serving process may still own, so
        # a standby leaves it (and the warmup that follows) to activation.
        await _run_or_defer(
            "sandbox cleanup and warmup",
            functools.partial(_start_sandbox_runtime, sandbox_mgr),
        )
    else:
        logger.info("Sandbox manager not available (disabled or init failed)")

    _preload_tool_modules_for_task_execution()
    if standby.standby:
        await _preload_channel_modules_in_standby()
    await _run_or_defer("command dispatch and channels", _start_commands_and_channels)

    await _run_or_defer("temp-file cleanup and Composio loops", _start_late_tasks)
    start_runtime_performance_monitor(app)
    report_unobserved_execution_events(
        telemetry_started=getattr(app.state, "runtime_performance_task", None)
        is not None
    )
    start_app_process_diagnostics(app)


_writers_retired = False
_retire_writers_lock: asyncio.Lock | None = None


async def retire_writers(
    *,
    settle_seconds: float | None = None,
    raise_on_stop_error: bool = True,
) -> bool:
    """Stop the background writers listed here; the web server keeps serving.

    The guarantee is exactly the lists below: the tracked set plus the
    audited allowlist in ``tests/web/test_blocking_call_inventory.py``. A
    thread or task that is in neither is not covered, whatever it does.

    **Stopped (tasks cancelled and awaited):** command dispatcher and its
    detached prompt dispatches, orphan-upload GC, document cache prune,
    Composio reconcile and missing-account, retention purge, tool duration
    prune, task-cleanup retry, uploaded-file recovery and reconcile,
    auto-resume, lease recovery, community telemetry, sandbox idle sweep,
    startup file-storage sync, LanceDB migration, trigger dispatcher, chat
    channels.

    **Fenced:** socket-owned writes. After the fence no WebSocket handler
    starts a write (message/start commands, builder turns, ASR sessions,
    missing-task chat, preview), and ``dispatch_task_command_promptly`` only
    wakes the dispatcher. Writes admitted before the fence are cancelled
    (long-running ones) and waited for. Pause/resume/cancel commands pass the
    fence and enqueue their durable row, but nothing applies them here: the
    socket answers ``task_command_queued`` ("applied after the restart"), not
    ``task_command_accepted``.

    **Waited for before success (tracked threads, audited list):**
    startup file-storage sync, uploaded-file reconcile, gmail watch renewal
    and provisioning sweep (including its provisioning thread), scheduled-
    trigger scan, preview-run reaper, trigger run start and pending-run scan
    (``services/triggers``), the LanceDB user-id, documents and
    uploaded-file-link backfills, the retention-purge batch, the tool duration
    prune, task-cleanup retry (workspace removal, live-id check, claim,
    settle), the document cache sweep, community telemetry reports, the
    Composio reconcile and missing-account passes, socket command enqueue,
    channel input acceptance/claim/staging threads (Feishu, Slack, Telegram,
    shared channel execution) and the blocking calls a builder chat turn makes
    through ``xagent.core.utils.blocking.run_blocking`` (knowledge-base
    ingestion and the knowledge-base coordinator, LanceDB metadata-table
    creation).

    **Not covered -- the host must quiesce these itself:** HTTP producers
    (the API routes, including the A2A, triggers, MCP and file routes, and
    webhook ingress), writers owned by running executions (task
    coordinators and their tool threads, ``background_task_manager``, which
    ``execution_status()`` reports), and the same knowledge-base coordinator
    calls when they are made from an HTTP route or an execution instead of a
    builder turn. Direct callers of ``dispatch_one_task_command`` (for
    example ``api/a2a.py``) are HTTP producers and are not fenced. The temp-
    file walk is stopped through its own event and is not waited for. A host
    that must see no write at all stops routing HTTP traffic here first.

    Success is published only once the tracked work has really settled: the
    fence goes up first, and after the stops this waits for the prompt
    dispatches, the worker threads cancelled tasks left behind and every
    socket write admitted before the fence. If one does not settle within
    ``settle_seconds`` (default ``RETIRE_SETTLE_SECONDS``) the function raises, so the host takes its fallback
    instead of starting migrations beside a live writer. A failed channel
    stop raises too (``raise_on_stop_error``).

    ``settle_seconds=0`` is the shutdown form: it raises the fence and does
    the stops, skips every wait and publishes nothing (``writers_retired()``
    stays false), because waiting cannot stop a thread and shutdown has its
    own drains. It also does not queue behind a host retire that is already
    running: that retire owns the stops, the fence is up, and shutdown goes
    straight on to its own teardown.

    Returns whether this call ran the stops itself (``False`` when it found
    them already done or in progress), so shutdown runs them only when this
    call did not.

    Idempotent and safe to call concurrently: the first caller does the work,
    later ones wait for it and return. A step that raises leaves the function
    unfinished (the caller sees the error) and every step is itself a no-op
    once done, so calling again continues where it stopped. The later
    ``shutdown_event`` calls this too and skips it once it completed.
    """
    global _retire_writers_lock, _writers_retired

    if settle_seconds is None:
        settle_seconds = RETIRE_SETTLE_SECONDS
    if _retire_writers_lock is None:
        _retire_writers_lock = asyncio.Lock()
    if settle_seconds <= 0 and _retire_writers_lock.locked():
        logger.info("Writer retire already in progress; shutdown does not wait for it")
        return False
    async with _retire_writers_lock:
        if _writers_retired:
            return False
        # Fence first: no socket write is admitted from here on, and the ones
        # already admitted are asked to wind down. They are waited for below.
        release_hold.mark_writers_retired()
        await _stop_runtime_loops()
        # Chat channels stop before task finalizers drain.
        await _stop_chat_channels(raise_errors=raise_on_stop_error)
        if settle_seconds <= 0:
            return True

        # Cancelling a task that awaits a worker thread does not stop the
        # thread, and an admitted socket write or a detached prompt dispatch
        # is not a task this function owns.
        from .services.task_command_transport import drain_prompt_dispatches

        if not await drain_prompt_dispatches(settle_seconds):
            raise RuntimeError("detached command dispatches did not settle")
        if not await drain_workers(settle_seconds):
            raise RuntimeError("background writer threads did not settle")
        if not await release_hold.drain_socket_writes(settle_seconds):
            raise RuntimeError("socket writes did not settle")
        _writers_retired = True
        return True


_begin_finishing_lock: asyncio.Lock | None = None


async def begin_finishing() -> None:
    """Let this process only finish the runs it owns; one-way and idempotent.

    Used while two backend generations overlap during a release: the serving
    generation takes all new work, this one finishes what it started.

    **Stopped:** every claim path for new work -- trigger dispatcher, auto-resume
    sweeper, lease recovery, chat channels, the maintenance loops and the other
    loops ``_stop_runtime_loops`` stops -- and every new execution (the release
    hold is closed for good; ``release_hold.begin_finishing``).

    **Kept:** running executions and their lease heartbeats, the event bridge,
    socket writes, and the command dispatcher, which claims only commands of
    tasks whose lease this process holds (controls included, see
    ``_command_routing_predicate``). A lease is released normally once its run
    ends, so the next command of that task is claimed by the serving generation.

    Requires shared task execution and an activated process (not a standby);
    otherwise it raises before changing anything.
    ``finishing_status_async()`` reports when this process is idle. Unlike
    ``retire_writers`` nothing waits for runs to end. Safe next to it and to
    shutdown: every step is idempotent. A step that raises leaves the process
    finishing (the claim restriction is already up); calling again continues.
    """
    if not get_shared_task_execution_enabled():
        # Finish-only mode relies on shared execution: runs are durable and
        # owned by a lease, so stopping chat intake cannot cancel one. Without
        # it a channel turn runs inside the channel's own task, which the
        # channel stop cancels. Refused before anything is changed.
        raise RuntimeError(
            "begin_finishing requires shared task execution "
            "(XAGENT_SHARED_TASK_EXECUTION_ENABLED)"
        )
    if standby.standby:
        # A standby has not activated: activation would reopen admission (which
        # finish-only mode ignores) but still start the loops that have no
        # ``release_hold`` gate (lease recovery, auto-resume, the trigger
        # dispatcher). Refused before anything is changed.
        raise RuntimeError("begin_finishing is refused on a standby process")
    global _begin_finishing_lock
    if _begin_finishing_lock is None:
        _begin_finishing_lock = asyncio.Lock()
    async with _begin_finishing_lock:
        # Fence first: from here on no claim takes a task this process does not own.
        release_hold.begin_finishing()
        await _stop_runtime_loops(keep_command_dispatcher=True)
        await _stop_chat_channels(raise_errors=True)


def writers_retired() -> bool:
    """Whether :func:`retire_writers` has completed in this process."""
    return _writers_retired


@app.on_event("shutdown")
async def shutdown_event() -> None:
    # A standby that never activated owns nothing shared: it must not clean up
    # sandboxes (or anything else) the serving process still runs.
    was_standby = standby.standby
    # A next lifespan in this process starts from a clean standby ledger, and
    # steps a never-activated standby postponed are dropped with it.
    standby.reset()

    # WHY: signal the background temp-file cleanup walk to unwind before any other
    # teardown runs. It sweeps in an executor thread that a task cancel cannot
    # stop, and asyncio.run()'s teardown joins that thread at loop close, so if an
    # earlier shutdown step hangs (e.g. an unresponsive flush_langfuse) the walk
    # would keep running and block process exit — the exact F1 regression this
    # guards against. Setting the flag first is unconditional and cannot hang.
    temp_file_cleanup_stop = getattr(app.state, "temp_file_cleanup_stop", None)
    if temp_file_cleanup_stop is not None:
        temp_file_cleanup_stop.set()

    # WHY: same shape and same reason as the flag above. The purge runs its
    # batch in a to_thread worker, which a later task cancel cannot stop, so
    # the signal has to be set before any step that can hang -- otherwise an
    # unresponsive flush_langfuse leaves the sweep deleting while the process
    # tries to exit. Setting it is unconditional and cannot hang; the draining
    # happens later, in stop_retention_purge_task.
    retention_purge_stop = getattr(app.state, "retention_purge_stop", None)
    if retention_purge_stop is not None:
        retention_purge_stop.set()
    # The tool duration prune deletes in a worker thread for the same reason.
    tool_duration_prune_stop = getattr(app.state, "tool_duration_prune_stop", None)
    if tool_duration_prune_stop is not None:
        tool_duration_prune_stop.set()

    flush_langfuse()

    # Stops the writers (the same step a host may run earlier, then skipped).
    # Shutdown does not wait for the tracked threads: waiting cannot stop them,
    # and it would only spend the grace period the coordinator drain and the
    # sandbox cleanup below need. A failed stop must not skip those either:
    # this is the last chance to run them.
    stops_ran = False
    try:
        stops_ran = await retire_writers(settle_seconds=0, raise_on_stop_error=False)
    except Exception:
        logger.exception("Retiring the writers failed at shutdown; continuing teardown")
    # The retire above returns early after a completed host retire (channel
    # CRUD can restart bots afterwards) and while a host retire still holds the
    # lock mid-stop (which may yet fail). Both stops are idempotent, so shutdown
    # always runs them: this is the last chance.
    try:
        if not stops_ran:
            await _stop_runtime_loops()
            await _stop_chat_channels(raise_errors=False)
    except Exception:
        logger.exception("Stopping loops and channels failed at shutdown")

    # All producers are stopped. Drain task-owned finalizers and their shared
    # lease heartbeats before tearing down the sandboxes those tasks may use.
    from .services.task_coordinator_runtime import close_task_coordinators
    from .services.task_execution import background_task_manager
    from .services.task_lease_service import wait_for_heartbeat_manager_idle
    from .services.triggers import shutdown_host_trigger_runs
    from .services.turn_settlement import drain_turn_settlement_hooks

    # The diagnostics line keeps reporting while execution drains, and is
    # stopped even when a shutdown step below fails.
    try:
        await close_task_coordinators()
        await background_task_manager.shutdown()
        await shutdown_host_trigger_runs()
        await drain_turn_settlement_hooks()
        await wait_for_heartbeat_manager_idle()
        from .api.websocket import manager

        # Disconnect delivery checks read the database; stop them before the
        # database runtime closes.
        await manager.stop_delivery_checks()
        if get_shared_task_execution_enabled():
            from .services.task_event_bridge import stop_task_event_bridge

            await manager.stop_stream_reconciliation()
            await stop_task_event_bridge()

        from .services.trace_database import close_trace_database_runtime

        await close_trace_database_runtime()

        # Export task-finalization metrics and post-drain gauges before stopping
        # telemetry. Exporter shutdown must not delay cancellation of live tasks.
        await stop_runtime_performance_monitor(app)
    finally:
        await stop_app_process_diagnostics(app)

    from .services.task_runtime import shutdown_task_runtime_hook_executor

    shutdown_task_runtime_hook_executor()
    unregister_local_browser_runtime()

    from .services.chrome_mcp_runtime import shutdown_chrome_execution_session_pool

    try:
        await shutdown_chrome_execution_session_pool()
    except Exception:
        logger.error("Failed to drain Chrome execution sessions", exc_info=True)

    # Shutdown all sandboxes
    from .sandbox_manager import get_sandbox_manager

    sandbox_mgr = get_sandbox_manager()
    if sandbox_mgr and not was_standby:
        await sandbox_mgr.cleanup()

    # Wait briefly for the background orphaned temp-file cleanup to unwind (its
    # stop flag was already set at the top of this handler). This runs LAST on
    # purpose: the wait has no ordering dependency on anything above -- the stop
    # signal is already delivered and this only collects the task -- so putting
    # it here donates every preceding teardown step's duration to the walk as
    # free grace time, and keeps its timeout off the critical path of lease
    # draining and sandbox cleanup, which must finish inside the orchestrator's
    # termination grace period.
    #
    # Use asyncio.wait rather than asyncio.wait_for: wait_for's cancellation only
    # kills the awaiting coroutine, not the executor thread doing the real work,
    # so cancelling early buys nothing. It also keeps the walk collectable after
    # this wait -- on the timeout branch the completion/failure log is lost
    # either way, since asyncio.run()'s teardown cancels the pending task and
    # CancelledError is a BaseException the coroutine's handler does not catch.
    if hasattr(app.state, "temp_file_cleanup_task"):
        cleanup_task = app.state.temp_file_cleanup_task
        if cleanup_task and not cleanup_task.done():
            timeout = get_temp_file_cleanup_shutdown_timeout_seconds()
            done, _pending = await asyncio.wait({cleanup_task}, timeout=timeout)
            if not done:
                logger.warning(
                    "Orphaned temp-file cleanup still running %ss after stop "
                    "signal; the executor thread will unwind at its next "
                    "stop-check boundary",
                    timeout,
                )
        # WHY: only release the handles once the task is actually finished.
        # Clearing them while the walk is still running would discard its only
        # stop handle and let a re-entrant startup schedule a second concurrent
        # sweep over the same tree -- exactly what the guard in
        # start_temp_file_cleanup_task exists to prevent.
        if cleanup_task is None or cleanup_task.done():
            app.state.temp_file_cleanup_task = None
            app.state.temp_file_cleanup_stop = None


from ..config import get_frontend_dist_dir  # noqa: E402

# Serve the built frontend static export (single-process / pip deployment).
# Registered last so the SPA catch-all only receives paths unmatched by the API
# routers above. If the export is absent (e.g. the multi-container Docker
# deployment where Next.js serves the frontend), the backend stays API-only.
from .frontend_static import mount_frontend  # noqa: E402

mount_frontend(app, get_frontend_dist_dir())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
