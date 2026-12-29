"""Admin controls for new tasks and diagnostics for existing V2 tasks.

Admin-authenticated. The response never carries event payloads
or other free text; see ``services.execution_event_diagnostics``.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from ..auth_dependencies import get_current_user
from ..models.database import get_db
from ..models.system_setting import SystemSetting
from ..models.user import User
from ..services.conversation_storage_rollout import (
    ROLLOUT_KEY,
    StorageRollout,
    load_conversation_storage_policy,
    read_storage_rollout,
)
from ..services.execution_event_diagnostics import task_execution_event_diagnostics
from ..services.task_runtime import registered_task_extensions, task_extension_defaults

router = APIRouter(
    prefix="/api/admin/execution-events", tags=["admin-execution-events"]
)
logger = logging.getLogger(__name__)


@router.get("/tasks/{task_id}")
def get_task_execution_event_diagnostics(
    task_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Event counts, runs, open tool attempts and recovery state for a task.

    A plain ``def`` so FastAPI runs it in the threadpool: the session is
    synchronous. A database failure returns 503, never zeroed sections --
    an empty event log and an unreadable one must stay distinguishable. The
    log line carries the task id and exception class only, since a
    SQLAlchemy message can embed statement parameters.
    """
    if not current_user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")

    try:
        diagnostics = task_execution_event_diagnostics(db, task_id)
    except SQLAlchemyError as exc:
        logger.warning(
            "Execution event diagnostics failed for task %s: %s",
            task_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503, detail="Execution event diagnostics unavailable"
        ) from None
    if diagnostics is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return diagnostics


class RolloutSource(StrEnum):
    ENVIRONMENT = "environment"
    DATABASE = "database"


class RolloutStatus(BaseModel):
    source: RolloutSource
    enabled: bool
    percentages: dict[str, int]
    owner_allowlist_active: bool
    extension_opt_in: bool


def _rollout_status(override: StorageRollout | None) -> RolloutStatus:
    policy = load_conversation_storage_policy()
    restricted = policy.owner_user_ids is not None
    if override is not None:
        return RolloutStatus(
            source=RolloutSource.DATABASE,
            enabled=override.enabled,
            percentages=override.percentages,
            owner_allowlist_active=restricted,
            extension_opt_in=False,
        )
    # Extension opt-in applies only to requests naming that extension. It
    # must never be presented as 100% of all web chat traffic.
    extensions = task_extension_defaults(registered_task_extensions()).execution_events
    return RolloutStatus(
        source=RolloutSource.ENVIRONMENT,
        enabled=bool(policy.entries or extensions),
        percentages={entry: 100 for entry in sorted(policy.entries)},
        owner_allowlist_active=restricted,
        extension_opt_in=extensions,
    )


@router.get("/rollout")
def get_rollout(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RolloutStatus:
    """Return this database's policy for newly created tasks."""
    if not current_user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    return _rollout_status(read_storage_rollout(db))


@router.put("/rollout")
def replace_rollout(
    settings: StorageRollout,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RolloutStatus:
    """Replace all percentages. Omitted entries are off, including extensions."""
    if not current_user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    actor = int(current_user.id)
    # A compare-and-set keeps the audit's previous value accurate on both
    # SQLite and PostgreSQL. The unique key protects concurrent first writes.
    previous = db.scalar(
        select(SystemSetting.value).where(SystemSetting.key == ROLLOUT_KEY)
    )
    before = _rollout_status(
        StorageRollout.model_validate_json(previous) if previous is not None else None
    )
    after = _rollout_status(settings)
    conflict = "Rollout changed concurrently; reload and retry"
    if previous is None:
        db.add(SystemSetting(key=ROLLOUT_KEY, value=settings.model_dump_json()))
    else:
        updated = db.scalar(
            update(SystemSetting)
            .where(SystemSetting.key == ROLLOUT_KEY, SystemSetting.value == previous)
            .values(value=settings.model_dump_json())
            .returning(SystemSetting.id)
        )
        if updated is None:
            db.rollback()
            raise HTTPException(status_code=409, detail=conflict)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail=conflict) from exc
    logger.info(
        "execution_event_rollout_updated actor_id=%s at=%s before=%s after=%s",
        actor,
        datetime.now(timezone.utc).isoformat(),
        before.model_dump_json(),
        after.model_dump_json(),
    )
    return after
