"""Roll an agent back to one of its versions, and preview what that changes.

The web routes and ``/v1`` share :func:`rollback_agent` and
:func:`preview_rollback`. Each takes a ``run`` callable that runs a
synchronous step in a Session; both surfaces pass
:func:`run_in_worker_session`, which runs it in a worker thread with its
own Session, so both go through the same steps:

1. Before the row lock, with the values of version N: the agent must be one
   the user may edit and version N must exist; the connector names the user
   can see are read (the team list hook is never called under the row lock);
   the knowledge bases the user cannot see are looked up (asynchronous).
2. In one transaction (rollback) or one read (preview): the row is read with
   the editing predicate (locked, for a rollback), version N is read again,
   and :func:`plan_rollback` decides the new content and lists what refuses
   it. The plan is made in ``apply_agent_change``'s ``change`` callback, so a
   team check that ends the transaction raises ``SessionBoundaryError``, as it
   does in a save's ``validate``. A ``/v1`` rollback (``check_slot_models``) then also refuses, under
   the same lock, a model slot it would set to a model the key holder or the
   agent's owner cannot put there, as ``PATCH /v1/agents/{id}`` does
   (``_check_slot_models``); the web rollback, like the web save, does not.
3. Rollback only: ``apply_agent_change`` writes the new content as a
   ``rollback`` version restored from N, or nothing when it equals the
   current content; the function commits, then clears the agent's cached
   detail. Any failure rolls the transaction back before it propagates.

Who may roll back is who may save: ``OwnedBy`` with the caller's current
team scope, the predicate of ``AgentStore.update_agent_fields``. Everyone
else gets "not found", like a save.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from sqlalchemy import select
from sqlalchemy.orm import Session

from ...core.tools.adapters.vibe.agent_model_resolution import AGENT_MODEL_KEYS
from ...core.tools.adapters.vibe.selection_spec import normalize_mcp_server_name
from ...core.utils.type_check import ensure_list
from ..models.agent import Agent, AgentOrigin
from ..models.database import get_session_local
from ..models.model import Model as DBModel
from .agent_management import (
    _KNOWLEDGE_TOOL_NOT_ENABLED,
    KnowledgeBasesNotVisibleError,
    KnowledgeToolNotEnabledError,
    _check_slot_models,
    _relabel_unshared,
    _selected_connector_names,
    require_knowledge_tool,
    require_visible_knowledge_bases,
)
from .agent_store import clean_tool_categories
from .agent_team_scope import (
    get_agent_team_scope,
    owned_agent_clause,
    team_id_of,
    validate_team_agent_connectors,
    validate_team_agent_knowledge_bases,
)
from .agent_versions import (
    ROLLBACK_VERSION_KIND,
    VERSIONED_FIELDS,
    ConfigActor,
    OwnedBy,
    apply_agent_change,
    canonical_text,
    canonical_value,
    current_version_no,
    same_value,
    version_content,
)
from .db_runtime import run_db_io_cancellation_safe
from .hot_path_cache import invalidate_agent_cache
from .mcp_server_management import HolderConnectorNames, holder_connector_names

_T = TypeVar("_T")
SyncRunner = Callable[[Callable[[Session], _T]], Awaitable[_T]]

_AGENTS = Agent.__table__


class RollbackAgentNotFound(LookupError):
    """No such agent, or the user may not edit it."""


class RollbackVersionNotFound(LookupError):
    """The agent has no version with that number."""


@dataclass(frozen=True)
class RollbackProblem:
    """One reason the version cannot be restored.

    ``code`` is ``knowledge_tool_disabled``, ``knowledge_bases_not_visible``,
    ``connectors_not_visible``, ``connectors_not_shared`` or
    ``knowledge_bases_not_shared``; ``items`` lists the offending names, and
    for ``connectors_not_shared`` one ``{"name", "reason"}`` entry per
    connector, as the ``/v1`` connector write reports them.
    """

    code: str
    message: str
    items: tuple[Any, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "items": list(self.items)}


class RollbackRefused(Exception):
    """Version N fails a check; nothing was written."""

    def __init__(self, problems: tuple[RollbackProblem, ...]) -> None:
        self.problems = problems
        super().__init__("; ".join(problem.message for problem in problems))


@dataclass(frozen=True)
class KeptModelSlot:
    """A model slot that keeps its current value instead of version N's.

    Version N's model no longer exists (``missing``) or is disabled
    (``inactive``). ``current_model_id`` is ``None`` when the slot is empty
    now, and it stays empty.
    """

    slot: str
    reason: Literal["missing", "inactive"]
    version_model_id: Any
    version_model_name: str | None
    current_model_id: Any
    current_model_name: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "reason": self.reason,
            "version_model_id": self.version_model_id,
            "version_model_name": self.version_model_name,
            "current_model_id": self.current_model_id,
            "current_model_name": self.current_model_name,
        }


@dataclass(frozen=True)
class PrelockChecks:
    """What step 1 found, for version N's values.

    ``knowledge_bases`` are the names that were looked up; a name not among
    them is treated as not visible, so a change of version N between the
    steps cannot pass unchecked.
    """

    knowledge_bases: tuple[str, ...]
    missing_knowledge_bases: tuple[str, ...]
    connector_names: HolderConnectorNames


@dataclass(frozen=True)
class RollbackPlan:
    """The content a rollback to ``version_no`` writes, and what refuses it."""

    version_no: int
    current_version_no: int
    content: dict[str, Any]
    changed_fields: tuple[str, ...]
    kept_model_slots: tuple[KeptModelSlot, ...] = ()
    problems: tuple[RollbackProblem, ...] = field(default=())

    def preview(self) -> dict[str, Any]:
        """The preview the endpoints return (without the content)."""
        return {
            "version_no": self.version_no,
            "current_version_no": self.current_version_no,
            "changed_fields": list(self.changed_fields),
            "kept_models": [kept.as_dict() for kept in self.kept_model_slots],
            "problems": [problem.as_dict() for problem in self.problems],
            "can_roll_back": not self.problems,
        }


@dataclass(frozen=True)
class RollbackResult:
    """``applied``: version ``version_no`` was recorded. ``no_change``:
    version N equals the current content and ``version_no`` is the current
    version."""

    status: Literal["applied", "no_change"]
    version_no: int
    restored_from_version_no: int


# -- planning -------------------------------------------------------------


def _slot_model_id(value: Any) -> int | None:
    """The ``models.id`` a slot value names, or ``None``.

    A slot holds a ``models.id``; any other value names no model.
    """
    if isinstance(value, bool):
        return None
    try:
        model_id = int(value)
    except (TypeError, ValueError):
        return None
    if str(model_id) != str(value).strip():
        return None
    return model_id


def _model_row(db: Session, value: Any) -> tuple[bool, str | None] | None:
    """``(is_active, model_id)`` of the model a slot names, or ``None``."""
    model_id = _slot_model_id(value)
    if model_id is None:
        return None
    row = db.execute(
        select(DBModel.is_active, DBModel.model_id).where(DBModel.id == model_id)
    ).first()
    if row is None:
        return None
    # A NULL flag predates the column default and counts as enabled.
    return row[0] is not False, row[1]


def _plan_models(
    db: Session, version_models: Any, current_models: Any
) -> tuple[Any, tuple[KeptModelSlot, ...]]:
    """Version N's models, each slot whose model is gone or disabled kept.

    Such a slot keeps the current value, or stays empty when the current
    one is empty; the runtime would otherwise fall back to the default model
    without saying so. A slot that already holds version N's value is left as
    it is and not listed.
    """
    if not isinstance(version_models, Mapping):
        return version_models, ()
    current = canonical_value("models", current_models)
    if not isinstance(current, Mapping):
        current = {}
    planned = dict(version_models)
    kept: list[KeptModelSlot] = []
    for slot, model in canonical_value("models", version_models).items():
        current_model = current.get(slot)
        # The slot already holds version N's value: nothing changes and there
        # is nothing to report.
        if same_value("models", {slot: model}, {slot: current_model}):
            continue
        found = _model_row(db, model)
        if found is not None and found[0]:
            continue
        current_row = _model_row(db, current_model) if current_model else None
        kept.append(
            KeptModelSlot(
                slot=str(slot),
                reason="missing" if found is None else "inactive",
                version_model_id=model,
                version_model_name=found[1] if found is not None else None,
                current_model_id=current_model,
                current_model_name=current_row[1] if current_row is not None else None,
            )
        )
        if current_model:
            planned[slot] = current_model
        else:
            planned.pop(slot, None)
    return planned, tuple(kept)


def _assigned_slot_models(planned: Any, current: Any) -> dict[str, int | None]:
    """The model slots the planned ``models`` set to another model, by id.

    The slots ``PATCH /v1/agents/{id}`` can change (``AGENT_MODEL_KEYS``)
    whose planned value names a model and differs from the current one in
    canonical form, which is what the write compares. A slot kept by
    :func:`_plan_models` equals the current value, and a cleared slot names
    no model, so neither is listed.
    """
    planned_slots = canonical_value("models", planned)
    current_slots = canonical_value("models", current)
    if not isinstance(planned_slots, Mapping):
        return {}
    if not isinstance(current_slots, Mapping):
        current_slots = {}
    # ``int | None``: the type ``_check_slot_models`` takes.
    assigned: dict[str, int | None] = {}
    for slot in AGENT_MODEL_KEYS:
        if slot not in planned_slots:
            continue
        model_id = _slot_model_id(planned_slots[slot])
        if model_id is None:
            continue
        if slot in current_slots and canonical_text(
            "models", {slot: planned_slots[slot]}
        ) == canonical_text("models", {slot: current_slots[slot]}):
            continue
        assigned[slot] = model_id
    return assigned


def plan_rollback(
    db: Session,
    *,
    row: Mapping[str, Any],
    version: Mapping[str, Any],
    version_no: int,
    user_id: int,
    checks: PrelockChecks,
) -> RollbackPlan:
    """Decide what restoring ``version`` onto ``row`` writes and what refuses it.

    The checks, as the user, on the content that would result:

    - the knowledge tool is enabled when knowledge bases are selected, and
      the knowledge bases are visible (the web save's two checks);
    - every ``mcp:<name>`` entry the rollback adds (in ``version``, not in
      ``row``, compared by :func:`normalize_mcp_server_name`) names a
      connector the user can see; entries ``row`` already has are not
      checked, as a save does not check them;
    - a team agent: connectors and knowledge bases that change are shared
      with the team (the save's check, ``AgentStore.update_agent_fields``);
      a connector already reported as not visible is not reported again.

    Model slots follow :func:`_plan_models`.
    """
    content = {name: version.get(name) for name in VERSIONED_FIELDS}
    content["models"], kept = _plan_models(db, content["models"], row["models"])
    changed = tuple(
        name
        for name in VERSIONED_FIELDS
        if not same_value(name, content[name], row[name])
    )

    knowledge_bases = list(ensure_list(content["knowledge_bases"]) or [])
    tool_categories = list(ensure_list(content["tool_categories"]) or [])
    problems: list[RollbackProblem] = []
    try:
        require_knowledge_tool(knowledge_bases, tool_categories)
    except KnowledgeToolNotEnabledError:
        # Its message asks to enable the tool before saving.
        problems.append(
            RollbackProblem("knowledge_tool_disabled", _KNOWLEDGE_TOOL_NOT_ENABLED)
        )
    invisible_kbs = [
        name
        for name in knowledge_bases
        if name in checks.missing_knowledge_bases or name not in checks.knowledge_bases
    ]
    if invisible_kbs:
        problems.append(
            RollbackProblem(
                "knowledge_bases_not_visible",
                str(KnowledgeBasesNotVisibleError(invisible_kbs)),
                tuple(invisible_kbs),
            )
        )
    # A deleted connector leaves its ``mcp:<name>`` entry in the agent, and a
    # save does not check the entries an agent already has; only a connector
    # the rollback adds is checked, by the name that identifies the server.
    current_connectors = {
        normalize_mcp_server_name(name)
        for name in _selected_connector_names(
            list(ensure_list(row["tool_categories"]) or [])
        )
    }
    invisible_connectors = [
        name
        for name in _selected_connector_names(tool_categories)
        if normalize_mcp_server_name(name) not in current_connectors
        and normalize_mcp_server_name(name) not in checks.connector_names.visible
    ]
    if invisible_connectors:
        problems.append(
            RollbackProblem(
                "connectors_not_visible",
                "Connector(s) not found or not visible to this user: "
                + ", ".join(invisible_connectors),
                tuple(invisible_connectors),
            )
        )
    if row["team_id"] is not None:
        team_id = int(row["team_id"])
        if "tool_categories" in changed:
            # A connector reported above as not visible is not reported again.
            # One the current content already selects is not in that list, so
            # the team check reports it as it would on a save.
            invisible = {
                normalize_mcp_server_name(name) for name in invisible_connectors
            }
            unshared = [
                entry
                for entry in validate_team_agent_connectors(
                    db,
                    user_id,
                    team_id,
                    clean_tool_categories(content["tool_categories"]),
                )
                if normalize_mcp_server_name(str(entry.get("name", "")))
                not in invisible
            ]
            if unshared:
                problems.append(
                    RollbackProblem(
                        "connectors_not_shared",
                        "Agent uses connectors not shared with or resolvable "
                        "by the team",
                        tuple(_relabel_unshared(unshared, checks.connector_names)),
                    )
                )
        if "knowledge_bases" in changed:
            unshared_kbs = validate_team_agent_knowledge_bases(
                db, user_id, team_id, knowledge_bases
            )
            if unshared_kbs:
                problems.append(
                    RollbackProblem(
                        "knowledge_bases_not_shared",
                        "Agent uses knowledge bases not shared with the team",
                        tuple(unshared_kbs),
                    )
                )
    return RollbackPlan(
        version_no=int(version_no),
        current_version_no=current_version_no(db, int(row["id"])),
        content=content,
        changed_fields=changed,
        kept_model_slots=kept,
        problems=tuple(problems),
    )


# -- the synchronous steps --------------------------------------------------


def _editable_row(db: Session, user_id: int, agent_id: int) -> dict[str, Any] | None:
    """The agent row, unlocked, when ``user_id`` may edit it."""
    team_scope = get_agent_team_scope(db, user_id)
    row = (
        db.execute(
            select(_AGENTS).where(
                _AGENTS.c.id == int(agent_id),
                owned_agent_clause(user_id, team_scope),
                _AGENTS.c.origin != AgentOrigin.WORKFORCE_GENERATED_MANAGER.value,
            )
        )
        .mappings()
        .first()
    )
    return dict(row) if row is not None else None


def _read_target(
    db: Session, user_id: int, agent_id: int, version_no: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    row = _editable_row(db, user_id, agent_id)
    if row is None:
        raise RollbackAgentNotFound(agent_id)
    version = version_content(db, agent_id, version_no)
    if version is None:
        raise RollbackVersionNotFound(version_no)
    return row, version


def _prepare_sync(
    db: Session, user_id: int, agent_id: int, version_no: int
) -> tuple[tuple[str, ...], HolderConnectorNames]:
    """Step 1's reads: version N's knowledge bases and the connector names."""
    _row, version = _read_target(db, user_id, agent_id, version_no)
    knowledge_bases = tuple(ensure_list(version["knowledge_bases"]) or [])
    return knowledge_bases, holder_connector_names(db, user_id)


def preview_rollback_sync(
    db: Session,
    *,
    user_id: int,
    agent_id: int,
    version_no: int,
    checks: PrelockChecks,
) -> RollbackPlan:
    """The plan a rollback would follow now; reads only."""
    row, version = _read_target(db, user_id, agent_id, version_no)
    return plan_rollback(
        db,
        row=row,
        version=version,
        version_no=version_no,
        user_id=user_id,
        checks=checks,
    )


def rollback_agent_sync(
    db: Session,
    *,
    user_id: int,
    agent_id: int,
    version_no: int,
    actor: ConfigActor,
    checks: PrelockChecks,
    check_slot_models: bool = False,
) -> RollbackResult:
    """Step 2 and 3 of a rollback, in ``db``'s transaction; commits.

    Raises :class:`RollbackAgentNotFound`, :class:`RollbackVersionNotFound`,
    :class:`RollbackRefused`, or ``SessionBoundaryError`` when a team check
    ends the transaction, with nothing written; with
    ``check_slot_models`` (``/v1``) also ``ModelSlotsUnusableError``, after
    the plan's problems, for the slots it sets to another model
    (:func:`_assigned_slot_models`), checked for ``user_id`` and the
    agent's owner as ``PATCH /v1/agents/{id}`` checks them. Any exception
    rolls the session back first.
    """
    team_scope = get_agent_team_scope(db, user_id)
    plans: list[RollbackPlan] = []

    def change(row: dict[str, Any]) -> dict[str, Any]:
        version = version_content(db, agent_id, version_no)
        if version is None:
            raise RollbackVersionNotFound(version_no)
        plan = plan_rollback(
            db,
            row=row,
            version=version,
            version_no=version_no,
            user_id=user_id,
            checks=checks,
        )
        plans.append(plan)
        return plan.content

    def validate(row: dict[str, Any], _pending: dict[str, Any]) -> None:
        plan = plans[-1]
        if plan.problems:
            raise RollbackRefused(plan.problems)
        if check_slot_models:
            assigned = _assigned_slot_models(plan.content["models"], row["models"])
            if assigned:
                _check_slot_models(db, user_id, int(row["user_id"]), assigned)

    try:
        applied = apply_agent_change(
            db,
            agent_id,
            change,
            actor=actor,
            authority=OwnedBy(user_id, team_scope),
            validate=validate,
            kind=ROLLBACK_VERSION_KIND,
            restored_from_version_no=int(version_no),
        )
        if applied.status == "not_found":
            raise RollbackAgentNotFound(agent_id)
        db.commit()
    except BaseException:
        db.rollback()
        raise
    invalidate_agent_cache(user_id, int(agent_id), team_id_of(team_scope))
    return RollbackResult(
        status="applied" if applied.status == "applied" else "no_change",
        # Set for both outcomes that reach here.
        version_no=int(applied.version_no or 0),
        restored_from_version_no=int(version_no),
    )


# -- the shared entry points ------------------------------------------------


async def run_in_worker_session(step: Callable[[Session], _T]) -> _T:
    """Run one step in a worker thread with its own Session.

    The ``run`` both surfaces pass to :func:`rollback_agent` and
    :func:`preview_rollback`. ``step`` must return data that does not
    depend on the Session, which is closed when it returns.
    """

    def run() -> _T:
        SessionLocal = get_session_local()
        with SessionLocal() as db:
            return step(db)

    return await run_db_io_cancellation_safe(run)


async def _prelock_checks(
    run: SyncRunner[Any],
    *,
    user_id: int,
    is_admin: bool,
    agent_id: int,
    version_no: int,
) -> PrelockChecks:
    knowledge_bases, connector_names = await run(
        lambda db: _prepare_sync(db, user_id, agent_id, version_no)
    )
    try:
        await require_visible_knowledge_bases(
            list(knowledge_bases), user_id=user_id, is_admin=is_admin
        )
        missing: tuple[str, ...] = ()
    except KnowledgeBasesNotVisibleError as e:
        missing = tuple(e.missing)
    return PrelockChecks(
        knowledge_bases=knowledge_bases,
        missing_knowledge_bases=missing,
        connector_names=connector_names,
    )


async def preview_rollback(
    run: SyncRunner[Any],
    *,
    user_id: int,
    is_admin: bool,
    agent_id: int,
    version_no: int,
) -> RollbackPlan:
    """What a rollback of the agent to ``version_no`` would do now."""
    checks = await _prelock_checks(
        run,
        user_id=user_id,
        is_admin=is_admin,
        agent_id=agent_id,
        version_no=version_no,
    )
    plan: RollbackPlan = await run(
        lambda db: preview_rollback_sync(
            db,
            user_id=user_id,
            agent_id=agent_id,
            version_no=version_no,
            checks=checks,
        )
    )
    return plan


async def rollback_agent(
    run: SyncRunner[Any],
    *,
    user_id: int,
    is_admin: bool,
    agent_id: int,
    version_no: int,
    actor: ConfigActor,
    check_slot_models: bool = False,
) -> RollbackResult:
    """Restore version ``version_no`` of the agent as a new version.

    ``check_slot_models``: see :func:`rollback_agent_sync`; ``/v1`` passes
    ``True``, the web route leaves it ``False``.
    """
    checks = await _prelock_checks(
        run,
        user_id=user_id,
        is_admin=is_admin,
        agent_id=agent_id,
        version_no=version_no,
    )
    result: RollbackResult = await run(
        lambda db: rollback_agent_sync(
            db,
            user_id=user_id,
            agent_id=agent_id,
            version_no=version_no,
            actor=actor,
            checks=checks,
            check_slot_models=check_slot_models,
        )
    )
    return result
