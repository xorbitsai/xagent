"""Native clarification publication for the finalizers that settle a waiting run.

``publish_native_clarification_no_commit`` is called by exactly three
finalizers: ``_finalize_task_execution_result_isolated`` and
``_finalize_resumed_task`` (``task_execution.py``) and
``finalize_managed_task_lease_result`` (``managed_task_lease.py``). Each keeps
its own entry conditions and its own late-result exit, and calls this function
once, in its settlement transaction, when the round settles
``WAITING_FOR_USER`` on a version-one task.

The caller owns the transaction: this function never commits or rolls back.
The caller's transaction already holds the task row's lock when it calls:
the two task-execution finalizers through their settlement lock read, the
managed-lease finalizer through its fenced lease-release ``UPDATE``.

Collaborators are looked up as attributes of their own modules when the
function runs, so it always calls what those modules currently export.

Two cases are not handled here and must be resolved before native
publication is enabled on any deployment (#4389): a resumed run that
waits again without a publishable question leaves the answered question's
row active, and the read surface keeps showing it; and a resumed run that
rests paused cannot be resumed while that row is active.
"""

from __future__ import annotations

import enum
import logging
from collections.abc import Mapping
from typing import Any

from sqlalchemy import update
from sqlalchemy.orm import Session

from ..models.task import Task
from ..models.task_interaction import INTERACTION_PROTOCOL_VERSION
from . import (
    chat_history_service,
    interaction_rollout,
    task_clarification_draft,
    task_interaction_anchor,
    task_interaction_service,
    task_lease_service,
)

logger = logging.getLogger(__name__)


class NativeClarificationPublication(enum.Enum):
    """What ``publish_native_clarification_no_commit`` did.

    ``SKIPPED``: nothing was written; the caller settles the round as it
    would without publication. ``PUBLISHED``: ``create()`` returned
    ``CreateCreated`` and the marker and the relabel are staged. ``DISCARD``:
    the draft resolution says the lease no longer owns the task; nothing was
    written, and the caller must roll back and take its late-result exit.
    """

    SKIPPED = "skipped"
    PUBLISHED = "published"
    DISCARD = "discard"


def publish_native_clarification_no_commit(
    db: Session,
    *,
    task: Task,
    lease: task_lease_service.TaskLease,
    result: Mapping[str, Any],
) -> NativeClarificationPublication:
    """Publish this waiting round's clarification as a native interaction row.

    Asks the rollout policy first; any answer but ``ALLOWED`` returns
    ``SKIPPED`` before any query. When allowed, resolves the resume anchor and
    the clarification draft, creates the row through ``create()`` as the
    system principal, then sets ``tasks.interaction_protocol_version`` to 1
    and relabels the task's transcript question rows, all in the caller's
    transaction.

    Returns ``SKIPPED`` when the policy does not allow publication, the draft
    is not publishable, or ``create()`` returns anything but
    ``CreateCreated``; ``PUBLISHED`` when it returns ``CreateCreated``; and
    ``DISCARD`` for a fail-closed draft whose reason discards the settlement.

    Exceptions from the collaborators propagate unchanged. An
    ``InteractionOwnerStateError`` from ``create()`` is logged with the task
    and run first.
    """
    if (
        interaction_rollout.evaluate_native_publication(db, task)
        is not interaction_rollout.NativePublicationDecision.ALLOWED
    ):
        return NativeClarificationPublication.SKIPPED
    task_id = int(task.id)
    publication_now = task_lease_service.utc_now()
    anchor = task_interaction_anchor.resolve_interaction_anchor(db, task)
    resolution = task_clarification_draft.resolve_publishable_clarification(
        result,
        task=task,
        lease=lease,
        anchor=anchor,
        now=publication_now,
    )
    if (
        isinstance(resolution, task_clarification_draft.FailClosed)
        and resolution.discards_settlement
    ):
        # Defense in depth: unreachable from the three current callers. The
        # two task-execution finalizers lock the task row filtered on the
        # lease's runner, attempt and run; the managed-lease finalizer calls
        # only after its lease release, fenced on the same three columns,
        # matched exactly one row, and under a task coordinator that release
        # keeps them. The row each passes therefore satisfies the three checks
        # behind discards_settlement. A caller without such a fence discards
        # its settlement here instead of publishing under a lease that no
        # longer owns the task.
        logger.warning(
            "Discarding the result of task %s run %s: "
            "clarification ownership check failed (%s)",
            task_id,
            lease.run_id,
            resolution.reason,
        )
        return NativeClarificationPublication.DISCARD
    if not isinstance(resolution, task_clarification_draft.Publishable):
        return NativeClarificationPublication.SKIPPED
    assert anchor is not None  # Publishable implies one
    try:
        outcome = task_interaction_service.create(
            db,
            task_id=task_id,
            principal=task_interaction_service.InteractionPrincipal(
                kind=task_interaction_service.InteractionPrincipalKind.SYSTEM,
                user_id=None,
                is_admin=False,
                auth_mode=None,
            ),
            envelope=task_interaction_service.CreateInteractionEnvelope(
                kind="clarification",
                protocol_version=INTERACTION_PROTOCOL_VERSION,
                request_idempotency_key=resolution.request_idempotency_key,
                values=resolution.request_payload,
            ),
            system_context=task_interaction_service.SystemWriteContext(
                task=task,
                lease=lease,
                anchor=anchor,
                now=publication_now,
                expires_at=resolution.expires_at,
            ),
        )
    except task_interaction_service.InteractionOwnerStateError:
        logger.exception(
            "Task %s run %s: the pending writes of its "
            "waiting_for_user settlement failed to flush "
            "while publishing its clarification",
            task_id,
            lease.run_id,
        )
        raise
    if not isinstance(outcome, task_interaction_service.CreateCreated):
        return NativeClarificationPublication.SKIPPED
    # The marker UPDATE is a statement of its own. It shares the caller's
    # transaction with the caller's other task-row writes, so its position
    # among them is a shape rule, not a correctness requirement: they commit
    # or roll back together.
    db.execute(
        update(Task)
        .where(Task.id == task_id)
        .values(interaction_protocol_version=1)
        .execution_options(synchronize_session=False)
    )
    chat_history_service.supersede_legacy_question_rows(db, task_id=task_id)
    return NativeClarificationPublication.PUBLISHED
