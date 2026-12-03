"""Best-effort reporting for opted-in community deployments."""

from __future__ import annotations

import asyncio
import logging
import re
from contextlib import suppress
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

import httpx
from packaging.version import Version
from pydantic import UUID4, AwareDatetime, BaseModel
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from ...config import (
    COMMUNITY_TELEMETRY_INTERVAL_SECONDS,
    get_celery_enabled,
    get_community_telemetry_enabled,
    get_community_telemetry_endpoint,
)
from ..models.database import create_database_engine, get_optional_session_local
from ..models.system_setting import SETUP_COMPLETED_SETTING_KEY, SystemSetting
from ..models.user import User
from .writer_workers import run_tracked

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)

_STATE_KEY = "community_telemetry"
# A claim outlives the HTTP timeout and expires before the next Beat tick.
_CLAIM_DURATION = timedelta(minutes=4)
_HTTP_TIMEOUT_SECONDS = 5.0


class _Event(BaseModel):
    event: Literal["install", "heartbeat"]
    version: str
    sent_at: AwareDatetime


class _State(BaseModel):
    instance_id: UUID4
    installed_at: AwareDatetime | None = None
    install_sent: bool = False
    last_heartbeat_on: date | None = None
    pending: _Event | None = None
    retry_after: AwareDatetime | None = None


def _release_version() -> str:
    # Package metadata is set for both release and nightly images. Drop local
    # build identifiers and normalize e.g. 0.0.dev20261203 to three components.
    release = Version(version("xagent-ai"))
    public_version = release.public
    if len(release.release) < 3:
        base = release.base_version
        public_version = (
            base + ".0" * (3 - len(release.release)) + public_version[len(base) :]
        )
    if len(public_version) > 64 or not re.fullmatch(
        r"[0-9]+\.[0-9]+\.[0-9]+[A-Za-z0-9.+-]*", public_version
    ):
        raise ValueError("Unsupported community telemetry version")
    return public_version


def _initialize_state(db: Session) -> None:
    setup = db.scalar(
        select(SystemSetting).where(SystemSetting.key == SETUP_COMPLETED_SETTING_KEY)
    )
    installed_at = None
    if setup is not None and str(setup.value).lower() == "true":
        created_at = cast(datetime | None, setup.created_at)
        if created_at is not None:
            # SQLite discards the timezone on this UTC server-default value.
            installed_at = (
                created_at.replace(tzinfo=timezone.utc)
                if created_at.tzinfo is None
                else created_at.astimezone(timezone.utc)
            )
    elif db.scalar(select(User.id).limit(1)) is None:
        # Older deployments can have accounts without the explicit setup marker.
        return
    state = _State(instance_id=uuid4(), installed_at=installed_at)
    insert = (
        sqlite_insert if db.get_bind().dialect.name == "sqlite" else postgresql_insert
    )
    db.execute(
        insert(SystemSetting)
        .values(key=_STATE_KEY, value=state.model_dump_json())
        .on_conflict_do_nothing(index_elements=["key"])
    )


def _replace_state(db: Session, expected: str, replacement: str) -> bool:
    result = db.execute(
        update(SystemSetting)
        .where(SystemSetting.key == _STATE_KEY, SystemSetting.value == expected)
        .values(value=replacement)
    )
    return cast(CursorResult[Any], result).rowcount == 1


def _claim_event(
    db: Session, now: datetime, release_version: str
) -> tuple[_State, _Event] | None:
    query = select(SystemSetting.value).where(SystemSetting.key == _STATE_KEY)
    previous = db.scalar(query)
    if previous is None:
        _initialize_state(db)
        previous = db.scalar(query)
    if previous is None:
        return None

    state = _State.model_validate_json(previous)
    if state.retry_after is not None and state.retry_after > now:
        return None

    event = state.pending
    if event is None:
        if not state.install_sent:
            event = _Event(event="install", version=release_version, sent_at=now)
        elif state.last_heartbeat_on is None or state.last_heartbeat_on < now.date():
            event = _Event(event="heartbeat", version=release_version, sent_at=now)
        else:
            return None

    state.pending = event
    state.retry_after = now + _CLAIM_DURATION
    if not _replace_state(db, previous, state.model_dump_json()):
        return None
    return state, event


def _report_next(
    sessions: sessionmaker[Session], endpoint: str, release_version: str
) -> bool:
    with sessions.begin() as db:
        claim = _claim_event(db, datetime.now(timezone.utc), release_version)
    if claim is None:
        return False

    state, event = claim
    payload = {"schema_version": 1, "instance_id": str(state.instance_id)}
    payload.update(event.model_dump(mode="json"))
    if (
        event.event == "install"
        and state.installed_at is not None
        and state.installed_at <= event.sent_at
    ):
        payload["installed_at"] = state.installed_at.isoformat()

    # Don't hold a transaction across the network. A lost response leaves the
    # event pending with its original UTC timestamp for receiver deduplication.
    with httpx.stream(
        "POST",
        endpoint,
        json=payload,
        timeout=_HTTP_TIMEOUT_SECONDS,
        follow_redirects=False,
    ) as response:
        if response.status_code != 204:
            logger.debug(
                "Community telemetry receiver returned HTTP %s", response.status_code
            )
            return False

    claimed_value = state.model_dump_json()
    state.pending = None
    state.retry_after = None
    if event.event == "install":
        state.install_sent = True
    else:
        state.last_heartbeat_on = event.sent_at.date()
    with sessions.begin() as db:
        return _replace_state(db, claimed_value, state.model_dump_json())


def report_once() -> None:
    """Send at most an installation and a heartbeat per scheduled check."""
    if not get_community_telemetry_enabled():
        return

    engine = None
    try:
        endpoint = get_community_telemetry_endpoint()
        release_version = _release_version()
        sessions = get_optional_session_local()
        if sessions is None:
            # Beat may run before the web service finishes migrations. The
            # next tick can try again once those existing tables are ready.
            engine = create_database_engine()
            sessions = sessionmaker(bind=engine)

        if _report_next(sessions, endpoint, release_version):
            _report_next(sessions, endpoint, release_version)
    except (
        SQLAlchemyError,
        httpx.HTTPError,
        httpx.InvalidURL,
        ValueError,
        ImportError,
    ) as exc:
        logger.debug("Community telemetry delayed (%s)", type(exc).__name__)
    finally:
        if engine is not None:
            engine.dispose()


async def _run_community_telemetry_loop() -> None:
    while not get_celery_enabled() and get_community_telemetry_enabled():
        try:
            await run_tracked(report_once)
        except Exception as exc:
            logger.debug("Community telemetry check failed (%s)", type(exc).__name__)
        await asyncio.sleep(COMMUNITY_TELEMETRY_INTERVAL_SECONDS)


def start_community_telemetry_task(app: FastAPI) -> asyncio.Task[None] | None:
    """Run the reporter in the web process when jobs use no Celery worker."""
    if get_celery_enabled() or not get_community_telemetry_enabled():
        return None
    task: asyncio.Task[None] | None = getattr(
        app.state, "community_telemetry_task", None
    )
    if task is None or task.done():
        task = asyncio.create_task(_run_community_telemetry_loop())
        app.state.community_telemetry_task = task
    return task


async def stop_community_telemetry_task(app: FastAPI) -> None:
    task: asyncio.Task[None] | None = getattr(
        app.state, "community_telemetry_task", None
    )
    app.state.community_telemetry_task = None
    if task is not None:
        task.cancel()
        # An in-flight report stays accounted for by the writer tracker.
        with suppress(asyncio.CancelledError):
            await task
