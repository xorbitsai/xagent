"""PostgreSQL engine hardening: bounded lock waits on event-loop threads.

A synchronous database call made directly on a thread that is running an
asyncio event loop blocks every coroutine on that loop until it returns. When
such a call waits for a lock whose holder is itself a coroutine on the same
loop (a transaction kept open across an ``await``), the holder can never run
to its commit, so the wait never ends and the whole process stops serving.
PostgreSQL's deadlock detector does not see this: to the server the holder is
only "idle in transaction".

:func:`bound_event_loop_lock_waits` gives every statement issued from a thread
that is running an event loop a transaction-local ``lock_timeout``
(:data:`EVENT_LOOP_LOCK_TIMEOUT`). ``lock_timeout`` bounds every lock wait,
not only row locks: advisory locks, table locks, and the wait for another
transaction to finish on a unique-key conflict are bounded too. A wait longer
than the bound fails the one statement with :class:`EventLoopLockWaitTimeout`
(an ``OperationalError`` with SQLSTATE 55P03, ``lock_not_available``) and
frees the thread. Code that must wait longer on a loop thread declares its
own ``lock_timeout`` in its transaction first (``SET LOCAL lock_timeout = 0``
for "until it is free"); see "Recognised statements" below.

What a refused request answers is up to the code that issued the statement:
this module only raises. A route that lets the exception propagate gets the
application's handling of an unexpected error; a route that folds every
exception into its own response does so for this one too.

"A thread that is running an event loop" includes every such thread, not only
the web server's: a worker thread inside ``asyncio.run`` (Celery tasks, CLIs)
is bounded too. There the loop serves one task, so the bound is not needed to
prevent a freeze, but a refusal there is still a clean, rolled-back failure.
Statements issued from any other thread (``def`` routes, ``run_in_threadpool``,
``asyncio.to_thread``, worker threads) keep the server's own setting.

The thread is checked per statement, not per transaction: FastAPI runs ``def``
dependencies such as ``get_current_user`` in its threadpool, so a request's
transaction usually *begins* on a worker thread and then continues on the
loop thread inside an ``async def`` route body.

Mechanism. The ``SET LOCAL`` is sent from the dialect's ``do_execute`` family
of events, which SQLAlchemy runs inside the same ``try`` as the statement
itself: a failing ``SET`` (aborted transaction, dropped connection) is wrapped,
classified for disconnects and passed to ``handle_error`` exactly as the
statement's own failure would be. The per-connection record of what this
module has set lives in ``Connection.info`` and is never read or written on
an invalidated or closed connection: bookkeeping must not change whether the
operation it observes succeeds. A statement the transaction itself uses to
set ``lock_timeout`` or to control a savepoint is recorded after the server
has accepted it; a refused one left the server's value unchanged.

Record states and who moves them:

=================  ============================================================
absent             nothing set by this module in the current transaction
``bounded``        ``SET LOCAL lock_timeout = <bound>`` is in effect
``owned``          the transaction set ``lock_timeout`` itself; left alone
``unknown``        what is in effect is not known; the next statement sets it
=================  ============================================================

- statement on a loop thread: absent/unknown -> SET bound -> ``bounded``
- statement on another thread: bounded/unknown -> SET DEFAULT -> absent
- statement that sets ``lock_timeout``: any but owned -> ``unknown`` while it
  runs, then -> ``owned``
- ``ROLLBACK TO SAVEPOINT`` (SQLAlchemy's or text): -> ``owned`` if the
  transaction already owned the setting at that savepoint, else ``unknown``.
  A savepoint this module did not see leaves ``owned`` as it is.
- a transaction ended as text (``COMMIT`` and the like): any -> ``unknown``;
  the remembered savepoints are forgotten once the server accepts it
- transaction commit / rollback (Connection events): -> absent
- pool checkout: -> absent (covers transactions the pool ended at the DBAPI
  level without a Connection event, e.g. a garbage-collected session)
- connection invalidated: SQLAlchemy clears ``info`` itself on reconnect

``SET LOCAL`` ends with the transaction and never reaches the next borrower.
``SET DEFAULT`` returns to the server, role or connection default, not to a
session-level ``SET``: after a loop-thread statement or a savepoint rollback, a
worker thread does not get a session-level ``lock_timeout`` from an earlier
transaction back until the next one.

Recognised statements. Each statement's text is classified by
:func:`_classify` after SQL comments (``--`` line comments and ``/* */`` block
comments, not nested) are replaced by a space; keywords match in any letter
case, separated by any whitespace:

- savepoint rollback: ``ROLLBACK [WORK|TRANSACTION] TO ...``. It reverts every
  ``lock_timeout`` write made after the savepoint, this module's and the
  transaction's own, so unless the transaction owned the setting before the
  savepoint, the next statement re-establishes what its thread needs.
  SQLAlchemy's own savepoints reach the server as this same text.
- other savepoint control: ``SAVEPOINT``, ``RELEASE``. The open savepoints are
  remembered by name with whether the transaction owned the setting at each.
  No ``SET`` is sent for savepoint control: it takes no lock. Plain and quoted
  names are compared as PostgreSQL does, except ``U&"..."`` escapes, names
  containing comment markers, the case of non-ASCII letters and names longer
  than 63 bytes; for those the record may keep saying ``owned`` or drop it.
- a transaction ended as text: ``COMMIT``, ``END``, ``ABORT``, ``ROLLBACK``
  (without ``TO``), ``PREPARE TRANSACTION``. The record becomes ``unknown``, so
  the next statement on a loop thread sends the ``SET LOCAL`` again. Whether
  that takes effect depends on the driver: psycopg 3 opens a new transaction
  for it, so the bound holds; psycopg2 does not, so until SQLAlchemy ends its
  own transaction the following statements run outside a transaction block,
  where ``SET LOCAL`` has no effect, and are not bounded although the record
  says ``bounded``.
- writing ``lock_timeout``: ``SET [LOCAL|SESSION] lock_timeout``,
  ``RESET lock_timeout``, ``RESET ALL``, and any statement calling
  ``set_config`` whose text (comments removed) or bound parameters mention
  ``lock_timeout``. The transaction then owns the setting.
- anything else.

Not recognised, with the consequence: a ``lock_timeout`` set inside a
function body or a ``DO`` block, or by a ``set_config`` whose name is built at
run time, is not seen as the transaction's own; this module keeps applying
its own value around it. A text holding several statements (``SELECT 1;
COMMIT``) is classified by its first statement only: a ``COMMIT`` or a
``lock_timeout`` write after the first ``;`` is not seen, so the record keeps
claiming what it held before. A quoted setting name (``SET "lock_timeout" =
0``) is not seen as a write either: the transaction is not treated as the
owner, and this module may replace that value when the thread changes.
Comments are removed without parsing string literals, so a literal
containing ``--`` or ``/*`` can hide text from the ``set_config`` and
``NOWAIT`` checks.

A refusal is reported as :class:`EventLoopLockWaitTimeout` only when the
statement (comments removed) does not contain the word ``NOWAIT``. A statement
in which ``nowait`` appears as a whole word only as an identifier or inside a
string literal, and which then times out, stays a plain ``OperationalError``;
an identifier that merely contains it (``nowait_at``) does not count.

Scope. ``create_database_engine`` installs this on the engines it builds,
which never set ``isolation_level="AUTOCOMMIT"`` on the engine itself;
autocommit is recognised only through execution options. Two-phase
transactions (``begin_twophase``) are not supported: their end is not observed,
so a stale record can remain until the connection returns to the pool. Do not
install it on the synchronous engine behind an ``AsyncEngine``: its statements
run on the loop thread and would all be treated as loop-thread statements.
No effect on non-PostgreSQL engines.

Engines built elsewhere are not covered, and a lock wait on them can still
block a loop thread without a bound: the ad-hoc storage engine
(``core/storage/manager.py``) and the knowledge-base model hub engine
(``RAG_tools/utils/model_resolver.py``). Do not install this on them as they
are: their callers treat a failed read as "not found" (a registered file would
be reported as unregistered), so those callers have to tell the two apart
first.
"""

from __future__ import annotations

import asyncio
import enum
import re
from contextlib import closing
from typing import Any

from sqlalchemy import Engine, event
from sqlalchemy.engine import Connection, ExceptionContext
from sqlalchemy.exc import OperationalError

# Longest a statement issued from an event-loop thread waits for a lock. Normal
# writers hold agent rows for milliseconds (0.174 s measured locally for
# deleting an agent with 20,000 tasks and 500 versions); SQLite deployments
# already fail a lock wait after the same 5 s (``busy_timeout``). Each loop
# transaction pays one extra round trip for the SET; it cannot be folded into
# the statement because server-side cursors wrap it in ``DECLARE ... CURSOR``.
EVENT_LOOP_LOCK_TIMEOUT = "5s"

LOCK_NOT_AVAILABLE = "55P03"


class EventLoopLockWaitTimeout(OperationalError):
    """A statement issued from an event-loop thread gave up waiting for a lock.

    Raised in place of the plain ``OperationalError`` only when the timeout
    that fired is the one this module set (not ``NOWAIT``, not a timeout the
    transaction set itself). It is still an ``OperationalError`` carrying
    SQLSTATE 55P03 on ``orig``, so every existing database-error
    classification treats it exactly as before. The statement did not run and
    the transaction is aborted; the caller's rollback leaves nothing behind.
    """


_STATE_KEY = "xagent_event_loop_lock_timeout"
# Open savepoints, oldest first: (name, whether the transaction owned the
# setting when the savepoint was made).
_SAVEPOINTS_KEY = "xagent_event_loop_lock_timeout_savepoints"
_BOUNDED = "bounded"
_OWNED = "owned"
_UNKNOWN = "unknown"


class _Kind(enum.Enum):
    SAVEPOINT_ROLLBACK = "savepoint_rollback"
    SAVEPOINT_OTHER = "savepoint_other"
    ENDS_TRANSACTION = "ends_transaction"
    SETS_LOCK_TIMEOUT = "sets_lock_timeout"
    OTHER = "other"


_COMMENTS = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)
_STATEMENT_KINDS = (
    (
        _Kind.SAVEPOINT_ROLLBACK,
        re.compile(r"rollback(?:\s+(?:work|transaction))?\s+to\b", re.I),
    ),
    (_Kind.SAVEPOINT_OTHER, re.compile(r"(?:savepoint|release)\b", re.I)),
    (
        _Kind.ENDS_TRANSACTION,
        re.compile(r"(?:commit|end|abort|rollback|prepare\s+transaction)\b", re.I),
    ),
    (
        _Kind.SETS_LOCK_TIMEOUT,
        re.compile(
            r"(?:set\s+(?:(?:local|session)\s+)?lock_timeout|reset\s+(?:lock_timeout|all))\b",
            re.I,
        ),
    ),
)
_SAVEPOINT_COMMAND = re.compile(
    r"\s*(?P<verb>savepoint|release|rollback(?:\s+(?:work|transaction))?\s+to)\b"
    r"(?:\s+savepoint\b)?\s*(?P<name>\"(?:[^\"]|\"\")+\"|[^\s;\"]+)",
    re.I,
)
_NOWAIT = re.compile(r"\bnowait\b", re.I)


def _without_comments(statement: str) -> str:
    return _COMMENTS.sub(" ", statement)


def _classify(statement: str, parameters: Any) -> _Kind:
    """What ``statement`` does to the transaction or to ``lock_timeout``."""
    body = _without_comments(statement).lower().lstrip()
    for kind, pattern in _STATEMENT_KINDS:
        if pattern.match(body):
            return kind
    if "set_config" in body and (
        "lock_timeout" in body or "lock_timeout" in repr(parameters).lower()
    ):
        return _Kind.SETS_LOCK_TIMEOUT
    return _Kind.OTHER


def on_event_loop_thread() -> bool:
    """Whether the calling thread is currently running an asyncio event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _live(connection: Connection) -> bool:
    # ``Connection.info`` on an invalidated connection revalidates it: it
    # raises PendingRollbackError inside a transaction and silently checks out
    # a new DBAPI connection outside one. A closed one raises
    # ResourceClosedError. Bookkeeping therefore never touches either.
    return not (connection.invalidated or connection.closed)


def _read_state(connection: Connection) -> str | None:
    if not _live(connection):
        return None
    return connection.info.get(_STATE_KEY)


def _write_state(connection: Connection, value: str | None) -> None:
    if not _live(connection):
        return
    if value is None:
        connection.info.pop(_STATE_KEY, None)
    else:
        connection.info[_STATE_KEY] = value


def _follow_savepoint(connection: Connection, kind: _Kind, statement: str) -> None:
    """Record what an accepted savepoint command did to the setting's owner."""
    if not _live(connection):
        return
    command = _SAVEPOINT_COMMAND.match(_without_comments(statement))
    # As the server compares names: only unquoted ones ignore case.
    name = command["name"] if command else ""
    name = name[1:-1] if name.startswith('"') else name.lower()
    owned = _read_state(connection) == _OWNED
    savepoints = connection.info.setdefault(_SAVEPOINTS_KEY, [])
    if command and command["verb"].lower() == "savepoint":
        savepoints.append((name, owned))
        return
    rolled_back = kind is _Kind.SAVEPOINT_ROLLBACK
    # Of several with one name the server means the newest.
    at = max(
        (i for i, (known, _) in enumerate(savepoints) if known == name), default=-1
    )
    if rolled_back:
        # ``unknown``, not the state recorded then: that is right whatever value
        # the server went back to, at the price of one SET.
        if at >= 0:
            owned = savepoints[at][1]
        _write_state(connection, _OWNED if owned else _UNKNOWN)
    if at >= 0:
        # Later savepoints are gone; ROLLBACK TO keeps the named one.
        del savepoints[at + rolled_back :]


def _set_local(connection: Connection, value: str) -> None:
    # A separate DBAPI cursor: the statement's own cursor may be a named
    # server-side cursor (``yield_per`` / ``stream_results``).
    dbapi_connection = connection.connection.dbapi_connection
    assert dbapi_connection is not None
    with closing(dbapi_connection.cursor()) as cursor:
        cursor.execute(f"SET LOCAL lock_timeout = {value}")


def _before_execute(statement: str, parameters: Any, context: Any) -> None:
    connection = context.root_connection
    if not connection.in_transaction():
        # Dialect initialization on first connect runs outside a transaction,
        # where SET LOCAL has no effect.
        return
    kind = _classify(statement, parameters)
    if kind is _Kind.ENDS_TRANSACTION:
        _write_state(connection, _UNKNOWN)
        return
    state = _read_state(connection)
    if state == _OWNED:
        return
    if kind is _Kind.SETS_LOCK_TIMEOUT:
        # ``owned`` once the server accepts it (_after_execute). Until then the
        # value in effect may be either one, so a timeout is not claimed.
        _write_state(connection, _UNKNOWN)
        return
    if kind is not _Kind.OTHER:
        # Savepoint control takes no lock, and a SET sent before a ROLLBACK TO
        # would be reverted by it. Recorded by _after_execute.
        return
    if connection.get_execution_options().get("isolation_level") == "AUTOCOMMIT":
        return
    if on_event_loop_thread():
        if state != _BOUNDED:
            _set_local(connection, f"'{EVENT_LOOP_LOCK_TIMEOUT}'")
            _write_state(connection, _BOUNDED)
    elif state is not None:
        _set_local(connection, "DEFAULT")
        _write_state(connection, None)


def _do_execute(_cursor: Any, statement: str, parameters: Any, context: Any) -> bool:
    _before_execute(statement, parameters, context)
    return False  # the statement itself still runs


def _do_execute_no_params(_cursor: Any, statement: str, context: Any) -> bool:
    _before_execute(statement, None, context)
    return False


def _after_execute(
    connection: Connection,
    _cursor: Any,
    statement: str,
    parameters: Any,
    _context: Any,
    _executemany: bool,
) -> None:
    # Reached only when the server accepted the statement.
    kind = _classify(statement, parameters)
    if kind is _Kind.SETS_LOCK_TIMEOUT:
        _write_state(connection, _OWNED)
    elif kind in (_Kind.SAVEPOINT_ROLLBACK, _Kind.SAVEPOINT_OTHER):
        _follow_savepoint(connection, kind, statement)
    elif kind is _Kind.ENDS_TRANSACTION and _live(connection):
        connection.info.pop(_SAVEPOINTS_KEY, None)


def _handle_error(context: ExceptionContext) -> OperationalError | None:
    # Runs before SQLAlchemy invalidates a disconnected connection, and a
    # raise from here would replace the statement's error: read only, guarded.
    original = context.original_exception
    code = getattr(original, "pgcode", None) or getattr(original, "sqlstate", None)
    connection = context.connection
    if code != LOCK_NOT_AVAILABLE or connection is None:
        return None
    if _read_state(connection) != _BOUNDED:
        return None
    if _NOWAIT.search(_without_comments(context.statement or "")):
        return None  # refused at once by NOWAIT, not a bounded wait
    return EventLoopLockWaitTimeout(
        context.statement, None, original, hide_parameters=True
    )


def _forget_transaction(info: Any) -> None:
    info.pop(_STATE_KEY, None)
    info.pop(_SAVEPOINTS_KEY, None)


def _transaction_ended(connection: Connection) -> None:
    if _live(connection):
        _forget_transaction(connection.info)


def _checked_out(_dbapi_connection: Any, record: Any, _proxy: Any) -> None:
    # A checkout never inherits an open transaction. A record left by a
    # transaction the pool ended at the DBAPI level (a garbage-collected
    # session is reset without any Connection rollback event) must not
    # survive into this borrower.
    _forget_transaction(record.info)


def bound_event_loop_lock_waits(engine: Engine) -> None:
    """Install the event-loop-thread ``lock_timeout`` on a PostgreSQL engine.

    Non-PostgreSQL engines are ignored.
    """
    if engine.dialect.name != "postgresql":
        return
    event.listen(engine, "do_execute", _do_execute)
    event.listen(engine, "do_execute_no_params", _do_execute_no_params)
    event.listen(engine, "do_executemany", _do_execute)
    event.listen(engine, "after_cursor_execute", _after_execute)
    event.listen(engine, "handle_error", _handle_error)
    event.listen(engine, "commit", _transaction_ended)
    event.listen(engine, "rollback", _transaction_ended)
    event.listen(engine, "checkout", _checked_out)
