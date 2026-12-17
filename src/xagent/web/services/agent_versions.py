"""Changes to an agent's versioned fields, recorded as version rows.

Ten columns of an ``agents`` row are versioned (``VERSIONED_FIELDS``).
``AgentStore.add_agent`` records version 1 of a new agent in the transaction
that inserts it, through the module-private ``_record_agent_created``.
Changes made through :func:`apply_agent_change` are recorded: it updates the
row and records the new state as an ``agent_versions`` row in the caller's
transaction; a rollback (``xagent.web.services.agent_rollback``) goes through
it too, as a ``rollback`` version. An agent written without either (it
predates versioning, or was inserted directly) gets its first row the first time
:func:`apply_agent_change` is called for it.
:func:`rewrite_agent_references` rewrites a renamed connector or knowledge
base in the agent row and in every version row the same way, without
recording a new version.

The first two also write the ``config_operations`` rows of the change
(``xagent.web.services.config_operations``) in the same transaction.

:func:`check_base_version` refuses a change whose caller's base version is
stale (:class:`VersionConflict`); :func:`apply_agent_change` calls it under
the row lock when given ``base_version_no``; for a change given as a mapping
it calls :func:`check_save_base_version` instead, which also accepts a stale
base when the base version with the change applied to it is the agent's
current content.

:func:`current_version_no`, :func:`list_agent_versions`,
:func:`version_page` and :func:`get_agent_version` read the version rows
for the history endpoints; :func:`version_content` reads one version's
fields for a rollback.

None of these functions commits or rolls back the caller's transaction.
``AgentStore.update_agent_fields`` is the committing wrapper used by the
product's save paths.

Only READ COMMITTED isolation is supported; concurrent saves of one agent
queue on the row lock. Callers must not await between taking the row lock and
ending the transaction.
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy import (
    JSON,
    Integer,
    bindparam,
    column,
    func,
    insert,
)
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import (
    select,
    text,
    update,
    values,
)
from sqlalchemy.engine import RowMapping
from sqlalchemy.exc import NoResultFound
from sqlalchemy.orm import InstanceState, Session
from sqlalchemy.orm.util import identity_key

from ..models.agent import Agent, AgentOrigin
from ..models.agent_version import AgentVersion
from ..models.database import root_transaction_end_count
from .agent_team_scope import owned_agent_clause
from .config_operations import record_agent_operation

logger = logging.getLogger(__name__)

# The versioned fields, in the order version content lists them.
VERSIONED_FIELDS: tuple[str, ...] = (
    "instructions",
    "execution_mode",
    "prompt_context_fields",
    "suggested_prompts",
    "skills",
    "models",
    "knowledge_bases",
    "tool_categories",
    "tool_choice",
    "reasoning_effort",
)

# Canonical form, used to drop requested values that would not change the
# agent, to decide whether a state is a new version, and (as
# ``canonical_text``) in the version detail's ``canonical``:
#
# - instructions: ``None`` equals ``""``; compared without leading and
#   trailing whitespace.
# - execution_mode: compared as stored.
# - models: ``None`` equals ``{}``; unset slots are dropped
#   (``model_slot_is_unset``: ``None``, ``False``, ``""`` or the integer
#   ``0``). Other values such as ``0.0``, ``[]`` or ``{}`` are kept, so
#   clearing one of them with ``None`` is a change.
# - skills: ``None`` equals ``[]``; order does not matter (membership test).
# - knowledge_bases: ``None`` equals ``[]``; order matters (it is the order
#   the prompt lists them in).
# - tool_categories: ``None`` (the full default tool set) differs from ``[]``
#   (no tools); order of a non-empty list does not matter.
# - suggested_prompts: ``None`` equals ``[]``; order and empty entries matter.
# - prompt_context_fields: compared after ``clean_prompt_context_fields``,
#   the parser every reader uses.
# - tool_choice: ``None`` (no agent-level preference) is the empty value, so
#   a version written before the field existed (key absent) equals a NULL
#   column.
# - reasoning_effort: the same as tool_choice.
#
# Canonical values are compared as their JSON text (``canonical_text``,
# compared by ``same_value``), so ``True`` differs
# from ``1`` and ``1.0`` from ``1``: a model slot holding ``True`` does not
# name model 1, and replacing it with ``1`` is a change.
_EMPTY_VALUES: dict[str, Any] = {
    "instructions": "",
    "models": {},
    "skills": [],
    "knowledge_bases": [],
    "suggested_prompts": [],
    "prompt_context_fields": [],
    "tool_choice": None,
    "reasoning_effort": None,
}
EMPTY_EQUIVALENT: frozenset[str] = frozenset(_EMPTY_VALUES)
ORDER_INSENSITIVE: frozenset[str] = frozenset({"skills", "tool_categories"})


def model_slot_is_unset(value: Any) -> bool:
    """Whether a stored model slot value means "no model": ``None``,
    ``False``, ``""`` or the integer ``0``.

    The canonical form of ``models`` and the ``unresolved_models``
    diagnostic both use this rule. Any other value, ``0.0``, ``[]`` and
    ``{}`` included, is a stored value: it is listed as needing a rewrite
    with an integer id, and clearing it with ``None`` is a change. This is
    the rule for stored values, not how a running task resolves a slot.
    """
    return (
        value is None
        or value is False
        or value == ""
        or (type(value) is int and value == 0)
    )


ACTOR_KINDS: frozenset[str] = frozenset(
    {"user", "api_key", "workspace_key", "system", "unspecified"}
)
# Creating an agent records a ``create`` version, a change a ``save``
# version and a rollback a ``rollback`` version; ``initial`` and
# ``untracked`` are written only by the baseline check.
_CREATE_VERSION_KIND = "create"
_CHANGE_VERSION_KIND = "save"
ROLLBACK_VERSION_KIND = "rollback"
_INITIAL_VERSION_KIND = "initial"
_UNTRACKED_VERSION_KIND = "untracked"
# Every kind a version row can have; ``_insert_version`` refuses any other.
VERSION_KINDS: frozenset[str] = frozenset(
    {
        _CREATE_VERSION_KIND,
        _INITIAL_VERSION_KIND,
        _UNTRACKED_VERSION_KIND,
        _CHANGE_VERSION_KIND,
        ROLLBACK_VERSION_KIND,
    }
)
# Version rows rewritten per PostgreSQL statement by ``rewrite_agent_references``.
_VERSION_WRITE_CHUNK = 1000
_BASELINE_SOURCE = "baseline"

REFERENCE_FIELDS: frozenset[str] = frozenset({"tool_categories", "knowledge_bases"})

_AGENTS = Agent.__table__
_VERSIONS = AgentVersion.__table__


@dataclass(frozen=True)
class ConfigActor:
    """Who made a configuration change, as recorded on the version row."""

    kind: str
    user_id: int | None = None
    # Personal key prefix, or the id of a workspace key.
    key_prefix: str | None = None
    # Entry point, e.g. ``web``, ``builder_tool``, ``v1``, ``import``. Stored in
    # the ``actor_source`` column.
    entry_point: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ACTOR_KINDS:
            raise ValueError(f"Unsupported actor kind: {self.kind}")
        if self.key_prefix is not None and len(self.key_prefix) > 32:
            raise ValueError("actor key_prefix is longer than 32 characters")
        if self.entry_point is not None and len(self.entry_point) > 64:
            raise ValueError("actor entry_point is longer than 64 characters")

    @classmethod
    def user(cls, user_id: int, *, entry_point: str) -> ConfigActor:
        return cls(kind="user", user_id=int(user_id), entry_point=entry_point)

    @classmethod
    def api_key(
        cls, user_id: int, key_prefix: str, *, entry_point: str = "v1"
    ) -> ConfigActor:
        return cls(
            kind="api_key",
            user_id=int(user_id),
            key_prefix=key_prefix,
            entry_point=entry_point,
        )

    @classmethod
    def system(cls, entry_point: str) -> ConfigActor:
        return cls(kind="system", entry_point=entry_point)

    @classmethod
    def unspecified(cls) -> ConfigActor:
        return cls(kind="unspecified")


_BASELINE_ACTOR = ConfigActor.system(_BASELINE_SOURCE)


@dataclass(frozen=True)
class OwnedBy:
    """Change the agent only if ``user_id`` may manage it under ``team_scope``.

    The ownership predicate is part of the locking read, so an agent the user
    cannot manage is ``not_found`` and nothing is written.
    """

    user_id: int
    team_scope: Any


@dataclass(frozen=True)
class SystemWrite:
    """Change the agent without an ownership check (system rewrites)."""


@dataclass(frozen=True)
class AppliedChange:
    """Outcome of :func:`apply_agent_change`.

    - ``not_found``: no such agent, or ``OwnedBy`` does not match; nothing was
      written and ``version_no`` is ``None``.
    - ``no_change``: no versioned field changed. Requested unversioned fields
      were written, and a baseline version may have been recorded.
      ``version_no`` is the agent's current version.
    - ``applied``: a versioned field changed and version ``version_no`` was
      recorded.
    """

    status: Literal["not_found", "no_change", "applied"]
    agent_id: int
    version_no: int | None = None


@dataclass(frozen=True)
class RewriteResult:
    """Outcome of :func:`rewrite_agent_references`."""

    status: Literal["not_found", "unchanged", "rewritten"]
    agent_id: int
    rewritten_versions: int = 0


class PendingVersionedChange(RuntimeError):
    """The session holds unflushed changes to the agent's versioned fields.

    They would either be lost or later overwrite the change being applied, so
    the call is refused before anything is read or written.
    """


class SessionBoundaryError(RuntimeError):
    """A callback of :func:`apply_agent_change` ended the caller's transaction.

    The callback is ``change`` or ``validate``.

    That released the row lock the change was decided under.
    ``promote_agent_to_team`` raises it too when one of its team-sharing
    checks ends the transaction.
    """


class VersionOneMismatch(RuntimeError):
    """A new agent's stored versioned fields no longer equal its version 1.

    Raised before the create commits; the caller rolls back, so neither the
    agent nor its version 1 is committed.
    """


class VersionConflict(Exception):
    """The caller's base version is no longer the agent's latest.

    Raised by :func:`check_base_version` and :func:`check_save_base_version`
    before anything is written.
    ``current_version_no`` is the agent's newest version number; it may be
    shown only to callers who passed the ownership check.
    """

    def __init__(
        self, agent_id: int, base_version_no: int, current_version_no: int
    ) -> None:
        self.agent_id = agent_id
        self.base_version_no = base_version_no
        self.current_version_no = current_version_no
        super().__init__(
            f"agent {agent_id}: base version {base_version_no}, "
            f"latest version {current_version_no}"
        )


def check_base_version(db: Session, agent_id: int, base_version_no: int) -> int:
    """The agent's newest version number, if ``base_version_no`` is current.

    Raises :class:`VersionConflict` when ``base_version_no`` is larger than
    the newest version number, or when a version newer than it exists whose
    kind is not ``initial``. An ``initial`` version records content the agent
    already had before its first recorded write, which whoever read the agent
    before that write already saw, so it does not make a base stale.

    One statement reads both facts, so the number a conflict carries is never
    older than the version that made the base stale. Without the agent's row
    lock (``_lock_and_read``) the answer holds only for the moment of the
    read; a write checks again under the lock. A failed read propagates; it
    is never taken as "no versions".
    """
    agent_id = int(agent_id)
    base = int(base_version_no)
    of_agent = _VERSIONS.c.agent_id == agent_id
    newest, superseded = db.execute(
        select(
            select(func.max(_VERSIONS.c.version_no)).where(of_agent).scalar_subquery(),
            select(_VERSIONS.c.id)
            .where(
                of_agent,
                _VERSIONS.c.version_no > base,
                _VERSIONS.c.kind != _INITIAL_VERSION_KIND,
            )
            .exists(),
        )
    ).one()
    latest = int(newest) if newest is not None else 0
    if base > latest or superseded:
        raise VersionConflict(agent_id, base, latest)
    return latest


Change = Mapping[str, Any] | Callable[[dict[str, Any]], Mapping[str, Any]]
Validate = Callable[[dict[str, Any], dict[str, Any]], None]


def _sort_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def canonical_value(field: str, value: Any) -> Any:
    """``value`` of versioned ``field`` in canonical form (see the table above)."""
    if field not in VERSIONED_FIELDS:
        raise ValueError(f"Not a versioned agent field: {field}")
    if field == "prompt_context_fields":
        from .agent_store import clean_prompt_context_fields

        return clean_prompt_context_fields(value)
    if value is None and field in EMPTY_EQUIVALENT:
        value = copy.deepcopy(_EMPTY_VALUES[field])
    if field == "instructions" and isinstance(value, str):
        return value.strip()
    if field == "models" and isinstance(value, dict):
        return {
            slot: model
            for slot, model in value.items()
            if not model_slot_is_unset(model)
        }
    if field in ORDER_INSENSITIVE and isinstance(value, list):
        return sorted(value, key=_sort_key)
    return value


def canonical_text(field: str, value: Any) -> str:
    """The JSON text of ``value`` of versioned ``field`` in canonical form.

    Two values are the same for versioning exactly when these texts are
    equal (:func:`same_value`). The version detail returns them so a client
    compares any two versions the way a write does.
    """
    return _sort_key(canonical_value(field, value))


def same_value(field: str, first: Any, second: Any) -> bool:
    """Whether two values of versioned ``field`` have the same
    :func:`canonical_text`."""
    return canonical_text(field, first) == canonical_text(field, second)


def same_content(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    """Whether two states of the versioned fields are the same version."""
    return all(
        same_value(field, first.get(field), second.get(field))
        for field in VERSIONED_FIELDS
    )


def _base_content(
    db: Session, agent_id: int, base_version_no: int
) -> dict[str, Any] | None:
    """What someone whose newest seen version is ``base_version_no`` saw.

    Base 0 means the agent had no version yet; its content then is the
    ``initial`` version, which its first recorded write stores as version 1.
    ``None`` when there is no such version. A failed read propagates.
    """
    version_no = int(base_version_no)
    if version_no == 0:
        version_no = 1
        first_kind = db.execute(
            select(_VERSIONS.c.kind).where(
                _VERSIONS.c.agent_id == int(agent_id),
                _VERSIONS.c.version_no == version_no,
            )
        ).scalar_one_or_none()
        if first_kind != _INITIAL_VERSION_KIND:
            return None
    return version_content(db, agent_id, version_no)


def check_save_base_version(
    db: Session, agent_id: int, base_version_no: int, requested: Mapping[str, Any]
) -> int:
    """:func:`check_base_version` for a save that writes ``requested``.

    A stale base is accepted when the base version's content with
    ``requested`` applied to it is the agent's current content: such a save
    cannot overwrite anyone's change. It is what a client sends again when the
    answer to a save that did commit was lost. A versioned field the request
    leaves out is thus held to the base version, so the save is refused when
    someone else changed that field since. Without a base version to read,
    only a request with every versioned field can be accepted.
    The number is read before the content, so a save committed between the
    two reads is never mistaken for a conflict with itself.
    """
    try:
        return check_base_version(db, agent_id, base_version_no)
    except VersionConflict as conflict:
        if base_version_no > conflict.current_version_no:
            raise
        expected = {f: requested[f] for f in VERSIONED_FIELDS if f in requested}
        if len(expected) < len(VERSIONED_FIELDS):
            base = _base_content(db, agent_id, base_version_no)
            if base is None:
                raise
            expected = {**base, **expected}
        try:
            current = _read_versioned_fields(db, agent_id)
        except NoResultFound:
            # Deleted since the number was read: refused, as before.
            raise conflict from None
        if same_content(expected, current):
            return conflict.current_version_no
        raise


def _refuse_pending(db: Session, agent_id: int) -> None:
    obj = db.identity_map.get(identity_key(Agent, agent_id))
    if obj is None:
        return
    state: InstanceState[Any] = sa_inspect(obj)
    if not state.persistent:
        return
    pending = [
        field for field in VERSIONED_FIELDS if state.attrs[field].history.has_changes()
    ]
    if pending:
        raise PendingVersionedChange(
            f"agent {agent_id} has unflushed changes to {', '.join(pending)}"
        )


def _lock_and_read(
    db: Session,
    agent_id: int,
    authority: OwnedBy | SystemWrite,
    *,
    key_share: bool = True,
) -> dict[str, Any] | None:
    """Lock the agent row and read every column, or ``None`` if not found.

    SQLite ignores ``FOR UPDATE``; a no-op write takes its database write lock
    instead. It runs before any savepoint, so the transaction has already
    begun when one is opened. Raw SQL so ``updated_at``'s ``onupdate`` does
    not fire. PostgreSQL takes ``FOR NO KEY UPDATE``, which still serializes
    writers of this row but does not block inserts of rows that reference it
    (their foreign-key check takes ``FOR KEY SHARE``). ``key_share=False``
    takes plain ``FOR UPDATE``, which blocks those inserts too.
    """
    query = select(_AGENTS).where(_AGENTS.c.id == agent_id)
    if isinstance(authority, OwnedBy):
        query = query.where(
            owned_agent_clause(authority.user_id, authority.team_scope),
            _AGENTS.c.origin != AgentOrigin.WORKFORCE_GENERATED_MANAGER.value,
        )
    with db.no_autoflush:
        if db.get_bind().dialect.name == "sqlite":
            db.execute(
                text("UPDATE agents SET id = id WHERE id = :agent_id"),
                {"agent_id": agent_id},
            )
        else:
            query = query.with_for_update(key_share=key_share)
        row = db.execute(query).mappings().first()
    return dict(row) if row is not None else None


def _insert_version(
    db: Session,
    *,
    agent_id: int,
    version_no: int,
    kind: str,
    actor: ConfigActor,
    content: dict[str, Any],
    restored_from_version_no: int | None = None,
) -> None:
    if kind not in VERSION_KINDS:
        raise ValueError(f"Unsupported agent version kind: {kind}")
    db.execute(
        insert(_VERSIONS).values(
            agent_id=agent_id,
            version_no=version_no,
            kind=kind,
            actor_kind=actor.kind,
            actor_user_id=actor.user_id,
            actor_key_prefix=actor.key_prefix,
            actor_source=actor.entry_point,
            content=content,
            restored_from_version_no=restored_from_version_no,
        )
    )


def _read_versioned_fields(db: Session, agent_id: int) -> dict[str, Any]:
    """The agent row's ten versioned fields as this transaction sees them.

    Reads the database, not the session's object; does not flush.
    """
    with db.no_autoflush:
        row = (
            db.execute(
                select(*(_AGENTS.c[field] for field in VERSIONED_FIELDS)).where(
                    _AGENTS.c.id == agent_id
                )
            )
            .mappings()
            .one()
        )
    return dict(row)


def _record_agent_created(db: Session, agent: Agent, *, actor: ConfigActor) -> None:
    """Record version 1 (kind ``create``) of a newly inserted agent.

    Called only by ``AgentStore.add_agent``, right after it flushes the new
    row. ``agent`` must already be flushed in ``db`` (it has an id);
    otherwise ``ValueError``. Unflushed changes to its versioned fields raise
    :class:`PendingVersionedChange`. The version's content is the ten
    versioned fields as stored in the row, read back from the database. A
    ``create`` operation row attributed to ``actor`` is written with it.

    Never commits or rolls back: the version belongs to the transaction that
    inserts the agent. Any exception propagates, and the caller must roll
    back rather than commit an agent without its first version.
    """
    state: InstanceState[Any] = sa_inspect(agent)
    if not state.persistent or state.session is not db or agent.id is None:
        raise ValueError("_record_agent_created needs an agent flushed in this session")
    agent_id = int(agent.id)
    _refuse_pending(db, agent_id)
    with db.no_autoflush:
        stored = (
            db.execute(
                select(
                    *(_AGENTS.c[field] for field in VERSIONED_FIELDS),
                    _AGENTS.c.name,
                    _AGENTS.c.user_id,
                    _AGENTS.c.team_id,
                ).where(_AGENTS.c.id == agent_id)
            )
            .mappings()
            .one()
        )
        _insert_version(
            db,
            agent_id=agent_id,
            version_no=1,
            kind=_CREATE_VERSION_KIND,
            actor=actor,
            content={field: stored[field] for field in VERSIONED_FIELDS},
        )
        record_agent_operation(
            db,
            action="create",
            actor=actor,
            agent_id=agent_id,
            target_name=stored["name"],
            owner_user_id=stored["user_id"],
            team_id=stored["team_id"],
            version_no=1,
        )


def _ensure_row_matches_version_one(db: Session, agent_id: int) -> None:
    """Raise :class:`VersionOneMismatch` when a just-created agent's stored
    versioned fields differ from its version 1.

    For ``AgentStore.create_agent``, which runs a caller's callback between
    recording version 1 and committing. Flushes first, then reads the row and
    version 1 from the database, so a change made through the session's
    object (flushed or not) or by SQL in this transaction is seen. Fields are
    compared with :func:`same_value`, the comparison that decides whether a
    state is a new version. Never commits or rolls back: on the exception the
    caller rolls back the create.
    """
    agent_id = int(agent_id)
    db.flush()
    stored = _read_versioned_fields(db, agent_id)
    with db.no_autoflush:
        first = db.execute(
            select(_VERSIONS.c.content).where(
                _VERSIONS.c.agent_id == agent_id, _VERSIONS.c.version_no == 1
            )
        ).scalar_one()
    changed = [
        field
        for field in VERSIONED_FIELDS
        if not same_value(field, first.get(field), stored[field])
    ]
    if changed:
        raise VersionOneMismatch(
            f"agent {agent_id} changed {', '.join(changed)} "
            "after version 1 was recorded"
        )


# Unversioned fields whose change is an operation of its own, recorded
# whether or not the call also produced a version.
_FIELD_OPERATIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("rename", ("name", "description")),
    ("avatar", ("logo_url",)),
    ("visibility", ("visibility",)),
)


def _record_change_operations(
    db: Session,
    *,
    row: Mapping[str, Any],
    pending: Mapping[str, Any],
    actor: ConfigActor,
    version_no: int,
    untracked_version_no: int | None,
    versioned: bool,
    kind: str,
) -> None:
    """Operation rows of one ``apply_agent_change`` call, in its savepoint.

    In order: ``untracked_detected`` (the baseline check recorded an
    ``untracked`` version; attributed like that version), ``rollback``,
    ``save`` or ``system_rewrite`` (a version was recorded; ``rollback`` for
    a ``rollback`` version whoever made it), then one row per entry of
    ``_FIELD_OPERATIONS`` whose fields changed. Every row carries the agent's
    name, owner and team after the call; ``rename`` carries the name before
    it in ``previous_name`` only when the name changed.
    """
    after = {**row, **pending}
    common = {
        "agent_id": int(row["id"]),
        "target_name": after["name"],
        "owner_user_id": after["user_id"],
        "team_id": after["team_id"],
    }
    if untracked_version_no is not None:
        record_agent_operation(
            db,
            action="untracked_detected",
            actor=_BASELINE_ACTOR,
            version_no=untracked_version_no,
            **common,
        )
    if versioned:
        if kind == ROLLBACK_VERSION_KIND:
            action = "rollback"
        else:
            action = "system_rewrite" if actor.kind == "system" else "save"
        record_agent_operation(
            db,
            action=action,
            actor=actor,
            version_no=version_no,
            changed_fields=[field for field in VERSIONED_FIELDS if field in pending],
            **common,
        )
    for action, fields in _FIELD_OPERATIONS:
        changed = [field for field in fields if field in pending]
        if not changed:
            continue
        record_agent_operation(
            db,
            action=action,
            actor=actor,
            version_no=version_no,
            changed_fields=changed,
            previous_name=row["name"] if "name" in changed else None,
            **common,
        )


def apply_agent_change(
    db: Session,
    agent_id: int,
    change: Change,
    *,
    actor: ConfigActor,
    authority: OwnedBy | SystemWrite,
    validate: Validate | None = None,
    restored_from_version_no: int | None = None,
    base_version_no: int | None = None,
) -> AppliedChange:
    """Apply ``change`` to one agent and record a version when it changes one.

    ``change`` maps column names to new values, or is a callable that receives
    a deep copy of the locked row (every column) and returns that mapping.
    Callers that change several agents call this once per agent in ascending
    id order. A change records a ``save`` version, or, when
    ``restored_from_version_no`` is given, a ``rollback`` version restored
    from that version. ``base_version_no`` is the newest version number the
    caller saw; ``None`` skips the check. A negative or non-integer value
    raises ``ValueError`` before anything is read.

    In order:

    1. Refuse with :class:`PendingVersionedChange` when the session holds
       unflushed changes to this agent's versioned fields.
    2. Lock the row and read its columns (``_lock_and_read``); with
       ``OwnedBy`` the ownership predicate is part of that query. Not found:
       ``not_found``.
    3. With ``base_version_no``: under the lock, :func:`check_base_version`
       for a callable ``change`` and :func:`check_save_base_version` for a
       mapping; a stale base raises :class:`VersionConflict` before the
       change is computed. Without it nothing is checked.
    4. Compute the change from a deep copy of what was read. A callable
       ``change`` is held to ``validate``'s rule in step 6: it must not
       commit, roll back, open another session or await, and a transaction
       it ends raises :class:`SessionBoundaryError`. A requested column the
       ``agents`` table does not have raises ``ValueError``, even when other
       values would be dropped in step 5.
    5. Drop versioned values whose canonical form equals the stored one,
       compared as JSON (:func:`same_value`), and other values equal
       (``==``) to the stored one; they are not written.
    6. Decide: ``validate(row, change)`` (both deep copies) may raise; it
       must not commit, roll back, open another session or await, and a
       transaction it ends raises :class:`SessionBoundaryError`. It sees only
       the values left after step 5. Up to here the only statement that
       writes is SQLite's no-op lock write.
    7. In a savepoint (opening it flushes the session's other pending
       changes, as every ``begin_nested`` does): the baseline check records
       the stored state when the agent has no version yet (``initial``) or
       its newest version differs from it (``untracked``); one ``UPDATE``
       writes the remaining change, and none is issued when nothing is left
       (so ``updated_at`` keeps its value); a new version is recorded when a
       versioned field changed; the operation rows of the call are written
       (``_record_change_operations``). The savepoint holds only these
       statements.
       A database error rolls back the savepoint only, then propagates.
    8. Expire ``updated_at`` on the session's agent object when it wrote.

    Never commits or rolls back the caller's transaction: on any exception
    the caller rolls back.
    """
    agent_id = int(agent_id)
    kind = (
        ROLLBACK_VERSION_KIND
        if restored_from_version_no is not None
        else _CHANGE_VERSION_KIND
    )

    if base_version_no is not None and (
        isinstance(base_version_no, bool)
        or not isinstance(base_version_no, int)
        or base_version_no < 0
    ):
        raise ValueError("base_version_no must be a non-negative integer")

    _refuse_pending(db, agent_id)

    row = _lock_and_read(db, agent_id, authority)
    if row is None:
        return AppliedChange("not_found", agent_id)

    if base_version_no is not None:
        with db.no_autoflush:
            if callable(change):
                check_base_version(db, agent_id, base_version_no)
            else:
                check_save_base_version(db, agent_id, base_version_no, change)

    if callable(change):
        # Callers' code runs here under the row lock, as ``validate`` does in
        # step 6, and is held to the same rule.
        ends_before = root_transaction_end_count(db)
        computed = change(copy.deepcopy(row))
        if ends_before is not None and root_transaction_end_count(db) != ends_before:
            raise SessionBoundaryError(
                f"change ended the transaction of agent {agent_id}'s change"
            )
        requested = dict(computed)
    else:
        requested = dict(copy.deepcopy(change))
    # Checked on every requested field, before equal values are dropped.
    unknown = set(requested) - (set(_AGENTS.c.keys()) - {"id"})
    if unknown:
        raise ValueError(
            f"Unsupported agent update fields: {', '.join(sorted(unknown))}"
        )
    pending = {
        field: value
        for field, value in requested.items()
        if (
            not same_value(field, value, row[field])
            if field in VERSIONED_FIELDS
            else value != row[field]
        )
    }

    if validate is not None:
        ends_before = root_transaction_end_count(db)
        validate(copy.deepcopy(row), copy.deepcopy(pending))
        ends_after = root_transaction_end_count(db)
        if ends_before is not None and ends_after != ends_before:
            raise SessionBoundaryError(
                f"validate ended the transaction of agent {agent_id}'s change"
            )

    stored = {field: row[field] for field in VERSIONED_FIELDS}
    changed = [field for field in VERSIONED_FIELDS if field in pending]
    with db.no_autoflush, db.begin_nested():
        latest = db.execute(
            select(_VERSIONS.c.version_no, _VERSIONS.c.content)
            .where(_VERSIONS.c.agent_id == agent_id)
            .order_by(_VERSIONS.c.version_no.desc())
            .limit(1)
        ).first()
        version_no = int(latest.version_no) if latest is not None else 0
        baseline_kind: str | None = None
        if latest is None:
            baseline_kind = _INITIAL_VERSION_KIND
        elif not isinstance(latest.content, Mapping) or not same_content(
            latest.content, stored
        ):
            baseline_kind = _UNTRACKED_VERSION_KIND
        if baseline_kind is not None:
            version_no += 1
            _insert_version(
                db,
                agent_id=agent_id,
                version_no=version_no,
                kind=baseline_kind,
                actor=_BASELINE_ACTOR,
                content=stored,
            )
        untracked_version_no = (
            version_no if baseline_kind == _UNTRACKED_VERSION_KIND else None
        )
        if pending:
            db.execute(
                update(Agent)
                .where(Agent.id == agent_id)
                .values(**pending)
                .execution_options(synchronize_session="fetch")
            )
        if changed:
            version_no += 1
            _insert_version(
                db,
                agent_id=agent_id,
                version_no=version_no,
                kind=kind,
                actor=actor,
                content={**stored, **{field: pending[field] for field in changed}},
                restored_from_version_no=restored_from_version_no,
            )
        _record_change_operations(
            db,
            row=row,
            pending=pending,
            actor=actor,
            version_no=version_no,
            untracked_version_no=untracked_version_no,
            versioned=bool(changed),
            kind=kind,
        )
    obj = db.identity_map.get(identity_key(Agent, agent_id))
    if obj is not None and pending:
        db.expire(obj, ["updated_at"])
    return AppliedChange("applied" if changed else "no_change", agent_id, version_no)


def _write_version_contents(db: Session, rewrites: list[dict[str, Any]]) -> None:
    """Replace the ``content`` of several version rows in few statements.

    ``rewrites`` holds ``{"b_id": ..., "b_content": ...}`` items. The number of
    rows is unbounded, so the write must not cost one database round trip per
    row. psycopg2's ``executemany`` (SQLAlchemy's default ``executemany_mode``)
    still sends each parameter set separately, so PostgreSQL gets one
    ``UPDATE ... FROM (VALUES ...)`` per ``_VERSION_WRITE_CHUNK`` rows, which
    keeps each statement's size and bound parameter count (two per row)
    bounded. SQLite runs in-process, where an ``executemany`` costs no round
    trips.
    """
    if not rewrites:
        return
    if db.get_bind().dialect.name == "sqlite":
        db.execute(
            update(_VERSIONS)
            .where(_VERSIONS.c.id == bindparam("b_id"))
            .values(content=bindparam("b_content", type_=_VERSIONS.c.content.type)),
            rewrites,
        )
        return
    for start in range(0, len(rewrites), _VERSION_WRITE_CHUNK):
        chunk = rewrites[start : start + _VERSION_WRITE_CHUNK]
        rows = values(
            column("b_id", Integer), column("b_content", JSON), name="rewrites"
        ).data([(item["b_id"], item["b_content"]) for item in chunk])
        db.execute(
            update(_VERSIONS)
            .where(_VERSIONS.c.id == rows.c.b_id)
            .values(content=rows.c.b_content)
        )


def rewrite_agent_references(
    db: Session,
    agent_id: int,
    *,
    field: Literal["tool_categories", "knowledge_bases"],
    transform: Callable[[Any], Any],
    source: str,
) -> RewriteResult:
    """Rewrite a renamed reference in one agent row and all of its versions.

    For connector and knowledge base renames: ``transform`` maps the stored
    value of ``field`` to the value with the new name. It must be a pure
    function that only replaces names and returns any value it has nothing to
    replace in unchanged, including ``None``. The agent row and each version
    row go through the same ``transform``, so a version equal to the row
    before the rename is equal to it afterwards.

    Locks the row like :func:`apply_agent_change` but without an ownership
    check. Records no version, runs no baseline check. Never commits or rolls
    back: the rename's transaction does, and any exception must roll back
    the whole rename.
    """
    if field not in REFERENCE_FIELDS:
        raise ValueError(f"Not a reference field: {field}")
    agent_id = int(agent_id)

    def _rewritten(value: Any) -> Any:
        new_value = transform(copy.deepcopy(value))
        if value is None and new_value is not None:
            raise ValueError(
                f"transform for {field} turned an unset value into {new_value!r}"
            )
        return new_value

    row = _lock_and_read(db, agent_id, SystemWrite())
    if row is None:
        return RewriteResult("not_found", agent_id)
    with db.no_autoflush:
        new_value = _rewritten(row[field])
        agent_rewritten = new_value != row[field]
        if agent_rewritten:
            db.execute(
                update(Agent)
                .where(Agent.id == agent_id)
                .values({field: new_value})
                .execution_options(synchronize_session="fetch")
            )
        rewrites: list[dict[str, Any]] = []
        for version_id, content in db.execute(
            select(_VERSIONS.c.id, _VERSIONS.c.content)
            .where(_VERSIONS.c.agent_id == agent_id)
            .order_by(_VERSIONS.c.version_no)
        ).all():
            if not isinstance(content, Mapping) or field not in content:
                continue
            version_value = _rewritten(content[field])
            if version_value == content[field]:
                continue
            rewrites.append(
                {"b_id": version_id, "b_content": {**content, field: version_value}}
            )
        _write_version_contents(db, rewrites)
        rewritten_versions = len(rewrites)
    if not agent_rewritten and not rewritten_versions:
        return RewriteResult("unchanged", agent_id)
    logger.info(
        "agent references rewritten: source=%s agent_id=%d field=%s "
        "agent_row=%s versions=%d",
        source,
        agent_id,
        field,
        agent_rewritten,
        rewritten_versions,
    )
    return RewriteResult("rewritten", agent_id, rewritten_versions)


# -- reading versions -----------------------------------------------------
#
# The callers check that the reader may read the agent's detail.

_VERSION_SUMMARY_COLUMNS = (
    _VERSIONS.c.version_no,
    _VERSIONS.c.kind,
    _VERSIONS.c.created_at,
    _VERSIONS.c.actor_kind,
    _VERSIONS.c.actor_user_id,
    _VERSIONS.c.actor_source,
    _VERSIONS.c.restored_from_version_no,
)


def current_version_no(db: Session, agent_id: int) -> int:
    """The agent's largest ``version_no``, or 0 when it has no versions."""
    value = db.execute(
        select(func.max(_VERSIONS.c.version_no)).where(
            _VERSIONS.c.agent_id == int(agent_id)
        )
    ).scalar()
    return int(value) if value is not None else 0


def _content_of(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def changed_fields(
    previous: Mapping[str, Any] | None, content: Mapping[str, Any]
) -> list[str]:
    """Versioned fields whose canonical form differs from ``previous``.

    Compared with ``same_value``, the comparison that decides whether a write
    records a version, so every recorded change lists the fields it changed.
    Listed in ``VERSIONED_FIELDS`` order. A version with no earlier version
    has nothing to compare against and lists none.
    """
    if previous is None:
        return []
    return [
        field
        for field in VERSIONED_FIELDS
        if not same_value(field, previous.get(field), content.get(field))
    ]


def _summary(row: RowMapping, fields: list[str]) -> dict[str, Any]:
    return {
        "version_no": int(row["version_no"]),
        "kind": row["kind"],
        "created_at": row["created_at"],
        "actor_kind": row["actor_kind"],
        "actor_user_id": row["actor_user_id"],
        "actor_source": row["actor_source"],
        "restored_from_version_no": row["restored_from_version_no"],
        "changed_fields": fields,
    }


def list_agent_versions(
    db: Session, agent_id: int, *, page: int, size: int
) -> list[dict[str, Any]]:
    """Versions of one agent, newest first, without their content.

    Each item carries ``changed_fields`` against the next older version. One
    row beyond the page is read so the page's oldest item has its
    predecessor; the oldest version of the agent lists none.
    """
    rows = (
        db.execute(
            select(*_VERSION_SUMMARY_COLUMNS, _VERSIONS.c.content)
            .where(_VERSIONS.c.agent_id == int(agent_id))
            .order_by(_VERSIONS.c.version_no.desc())
            .limit(size + 1)
            .offset((page - 1) * size)
        )
        .mappings()
        .all()
    )
    items = []
    for index, row in enumerate(rows[:size]):
        older = rows[index + 1] if index + 1 < len(rows) else None
        fields = changed_fields(
            _content_of(older["content"]) if older is not None else None,
            _content_of(row["content"]),
        )
        items.append(_summary(row, fields))
    return items


def version_page(db: Session, agent_id: int, *, page: int, size: int) -> dict[str, Any]:
    """``{"current_version_no", "items"}`` for the history list endpoints.

    The first page's newest item is the current version, so it is not read
    separately; the two then cannot disagree.
    """
    items = list_agent_versions(db, agent_id, page=page, size=size)
    if page == 1:
        current = items[0]["version_no"] if items else 0
    else:
        current = current_version_no(db, agent_id)
    return {"current_version_no": current, "items": items}


def version_content(
    db: Session, agent_id: int, version_no: int
) -> dict[str, Any] | None:
    """The versioned fields of version ``version_no`` of one agent, or ``None``.

    A field the stored content lacks is ``None``.
    """
    content = db.execute(
        select(_VERSIONS.c.content).where(
            _VERSIONS.c.agent_id == int(agent_id),
            _VERSIONS.c.version_no == int(version_no),
        )
    ).first()
    if content is None:
        return None
    stored = _content_of(content[0])
    return {field: copy.deepcopy(stored.get(field)) for field in VERSIONED_FIELDS}


def get_agent_version(
    db: Session, agent_id: int, version_no: int
) -> dict[str, Any] | None:
    """Version ``version_no`` of one agent with its content, or ``None``.

    ``changed_fields`` is computed as in :func:`list_agent_versions`.
    ``canonical`` maps each versioned field to the :func:`canonical_text` of
    its stored value.
    """
    rows = (
        db.execute(
            select(*_VERSION_SUMMARY_COLUMNS, _VERSIONS.c.content)
            .where(
                _VERSIONS.c.agent_id == int(agent_id),
                _VERSIONS.c.version_no <= int(version_no),
            )
            .order_by(_VERSIONS.c.version_no.desc())
            .limit(2)
        )
        .mappings()
        .all()
    )
    if not rows or int(rows[0]["version_no"]) != int(version_no):
        return None
    content = _content_of(rows[0]["content"])
    previous = _content_of(rows[1]["content"]) if len(rows) > 1 else None
    item = _summary(rows[0], changed_fields(previous, content))
    item["content"] = {field: content.get(field) for field in VERSIONED_FIELDS}
    item["canonical"] = {
        field: canonical_text(field, content.get(field)) for field in VERSIONED_FIELDS
    }
    return item
