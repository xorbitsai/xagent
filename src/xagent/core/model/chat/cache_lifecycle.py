"""Best-effort, execution-scoped cache hints for capable model providers."""

import asyncio
import logging
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
from time import monotonic, monotonic_ns
from typing import Any, Awaitable, Callable, NamedTuple, TypedDict
from uuid import uuid4

logger = logging.getLogger(__name__)
# Bound the callback while allowing Xinference's 2.5 s HTTP timeout to fire first.
_HINT_TIMEOUT = 3.0
_HINT_COOLDOWN = 30.0
_HEARTBEAT_INTERVAL = 60.0  # Refresh well before Xinference's 300-second expiry.
_FINISH_RETRY_DELAY = 0.1
_ACTIVE_GRACE = 0.1
# Only a matching native chat may defer the fallback by one control timeout.
_CHAT_GRACE = _HINT_TIMEOUT
_ProviderKey = tuple[str, str] | tuple[str, str, bytes]


class CacheUpdate(NamedTuple):
    accepted: bool | None
    window_sent: bool

    @property
    def outcome(self) -> str:
        if self.accepted is None:
            return "unconfirmed"
        return "accepted" if self.accepted else "rejected"


# Older callbacks return False when they omit an automatic window.
_Notify = Callable[[dict[str, Any]], Awaitable[CacheUpdate | bool | None]]
_background_hints: set[asyncio.Task[None]] = set()
_warned_providers: OrderedDict[_ProviderKey, None] = OrderedDict()
_tool_waits: ContextVar[dict[str, int] | None] = ContextVar(
    "xinference_tool_waits", default=None
)
# Xavier accepts the session TTL minus its one-second grace period.
_MAX_WAIT_MS = 299_000


@contextmanager
def xinference_tool_waits(waits_ms: Mapping[str, int]) -> Iterator[None]:
    """Bind reliable, preloaded durations by advertised tool name for this run."""
    token = _tool_waits.set(
        {
            name: wait
            for name, wait in waits_ms.items()
            if type(wait) is int and 0 <= wait <= _MAX_WAIT_MS
        }
    )
    try:
        yield
    finally:
        _tool_waits.reset(token)


class ToolWaitHint(TypedDict, total=False):
    expected_wait_ms: int
    wait_window_ms: tuple[int, int]


# One immutable-by-convention snapshot per process. No provider, Redis or DB
# work (including on misses) on the tool call path.
WaitWindows = dict[str, tuple[int, int, int]]
_snapshot: tuple[float, WaitWindows] = (0, {})


def tool_key(name: str) -> str:
    return sha256(name.encode("utf-8", "surrogatepass")).hexdigest()


def install_tool_waits(windows: WaitWindows, ttl: float) -> None:
    global _snapshot
    _snapshot = (monotonic() + ttl, dict(windows))


def tool_wait_hint(name: str) -> ToolWaitHint:
    waits = _tool_waits.get()
    if waits is not None:
        return {"expected_wait_ms": waits[name]} if name in waits else {}
    expires, windows = _snapshot
    if monotonic() < expires and isinstance(name, str):
        window = windows.get(tool_key(name))
        if window is not None:
            start, expected, end = window
            return {"expected_wait_ms": expected, "wait_window_ms": (start, end)}
    return {}


def _valid_window(start: int, expected: int, end: int) -> bool:
    return (
        type(start) is int
        and type(expected) is int
        and type(end) is int
        and start < end
        and 0 <= start <= expected <= end <= 300_000
        and expected <= _MAX_WAIT_MS
    )


@dataclass
class AgentCacheSession:
    id: str = field(default_factory=lambda: uuid4().hex)
    revision: int = 0
    phase: str = "active"
    _wait_deadline_ms: int | None = field(default=None, init=False, repr=False)
    _wait_window: tuple[int, int] | None = field(default=None, init=False, repr=False)
    _providers: dict[_ProviderKey, _Notify] = field(default_factory=dict, repr=False)
    _finished_providers: tuple[tuple[_ProviderKey, _Notify], ...] = field(
        default=(), init=False, repr=False
    )
    _publisher: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _wake: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    _window_revisions: dict[_ProviderKey, int] = field(
        default_factory=dict, init=False, repr=False
    )
    _retractions: dict[_ProviderKey, int] = field(
        default_factory=dict, init=False, repr=False
    )
    _retry_after: dict[_ProviderKey, float] = field(
        default_factory=dict, init=False, repr=False
    )

    observe: Callable[[str, str, int | None, float | None], None] = field(
        default=lambda *_: None, repr=False, kw_only=True
    )
    _pending_chats: dict[_ProviderKey, asyncio.Event] = field(
        default_factory=dict, init=False, repr=False
    )
    _chat_revisions: dict[_ProviderKey, int] = field(
        default_factory=dict, init=False, repr=False
    )

    def chat_returned(
        self, key: _ProviderKey, tag: dict[str, Any], *, success: bool = True
    ) -> None:
        """A successful native chat already carries an implicit active update."""
        if (
            self.phase == "active"
            and key in self._providers
            and tag.get("id") == self.id
            and tag.get("revision") == self.revision + self._retractions.get(key, 0)
        ):
            if success:
                self._chat_revisions[key] = tag["revision"]
            pending = self._pending_chats.pop(key, None)
            if pending is not None:
                pending.set()

    def register(
        self, key: _ProviderKey, notify: _Notify, *, native_chat: bool = False
    ) -> dict[str, Any] | None:
        if self.phase == "finished":
            return None
        self._providers[key] = notify
        revision = self.revision + self._retractions.get(key, 0)
        if (
            native_chat
            and self.phase == "active"
            and key in self._chat_revisions
            and self._chat_revisions[key] != revision
        ):
            self._pending_chats.setdefault(key, asyncio.Event())
        return {"id": self.id, "revision": revision}

    def create_task(self, call: Awaitable[Any]) -> asyncio.Future[Any]:
        token = agent_cache_session.set(self)
        try:
            return asyncio.ensure_future(call)
        finally:
            agent_cache_session.reset(token)

    @property
    def has_wait_estimate(self) -> bool:
        return self._wait_deadline_ms is not None

    def wait_observation(self) -> dict[str, str | int]:
        """Score only the live window, including a refined parallel wait."""
        if self._wait_window is None or self._wait_deadline_ms is None:
            return {}
        start, end = self._wait_window
        now = monotonic_ns() // 1_000_000
        return {
            "wait_window": "early"
            if now < start
            else "late"
            if now > end
            else "within",
            "wait_error_ms": now - self._wait_deadline_ms,
        }

    async def refine_tool_wait(self, name: str, elapsed_ms: int) -> None:
        """Add a remaining automatic window to an untimed parallel wait."""
        if self.phase != "waiting" or self.has_wait_estimate or not self._providers:
            return
        hint = tool_wait_hint(name)
        window = hint.get("wait_window_ms")
        if window is None:
            return
        start, end = window
        expected = hint["expected_wait_ms"]
        if not _valid_window(start, expected, end) or elapsed_ms >= end:
            return

        # Adding a window advances the shared revision. Keep even the extra
        # notification out of sessions with unapproved or non-native peers.
        from .xinference_compat import cache_lifecycle_host_allowed

        if all(
            key in self._chat_revisions
            and cache_lifecycle_host_allowed(key[0].rstrip("/") + "/v1")
            for key in self._providers
        ):
            await self.transition(
                "waiting",
                expected_wait_ms=max(0, expected - elapsed_ms),
                wait_window_ms=(max(0, start - elapsed_ms), end - elapsed_ms),
            )
            # Score against the original instant even when it has passed.
            # _publish still clamps the remaining time to zero on the wire.
            if self._wait_deadline_ms is not None and elapsed_ms > expected:
                self._wait_deadline_ms -= elapsed_ms - expected

    async def transition(
        self,
        phase: str,
        *,
        expected_wait_ms: int | None = None,
        wait_window_ms: tuple[int, int] | None = None,
    ) -> None:
        """Update local state immediately; never await HTTP on the work path."""
        # A second tool makes a previously published single-tool wait unreliable.
        # Retract it with a new revision, even though the phase stays waiting.
        retract_wait = self._wait_deadline_ms is not None and expected_wait_ms is None
        # The last tool can supply a duration for an untimed batch wait.
        add_wait = (
            phase == "waiting"
            and self._wait_deadline_ms is None
            and expected_wait_ms is not None
        )
        if self.phase == "finished" or (
            self.phase == phase and not (retract_wait or add_wait)
        ):
            return
        # Phase changes and manual overrides are shared. Only the recipients
        # of an automatic window advance their revision on its retraction.
        if self.phase != phase or self._wait_window is None:
            self.revision += 1
        now = monotonic_ns() // 1_000_000
        self._wait_deadline_ms = (
            now + expected_wait_ms
            if phase == "waiting"
            and type(expected_wait_ms) is int
            and 0 <= expected_wait_ms <= _MAX_WAIT_MS
            else None
        )
        self._wait_window = None
        if self._wait_deadline_ms is not None and wait_window_ms is not None:
            start, end = wait_window_ms
            if _valid_window(start, self._wait_deadline_ms - now, end):
                self._wait_window = (now + start, now + end)
            else:
                # A malformed automatic hint must never become a manual estimate.
                self._wait_deadline_ms = None
        # A new revision supersedes any pending active notification.
        for pending in self._pending_chats.values():
            pending.set()
        self._pending_chats.clear()
        self.phase = phase
        if phase == "finished":
            self._finished_providers = tuple(self._providers.items())
            self._providers.clear()
        self._wake.set()
        if self._publisher is None and (self._providers or self._finished_providers):
            self._publisher = asyncio.create_task(self._publish())
            # Keep detached notifications alive until their bounded cleanup.
            _background_hints.add(self._publisher)
            self._publisher.add_done_callback(_background_hints.discard)

    async def _notify(
        self,
        key: _ProviderKey,
        callback: _Notify,
        payload: dict[str, Any],
        *,
        retract_window: bool = False,
        force: bool = False,
    ) -> bool:
        """Return whether a transient failure is eligible for a terminal retry."""
        if retract_window:
            if self._window_revisions.get(key) != payload["revision"]:
                return False
            # The wake is consumed even in cooldown. Carry the retraction
            # forward so the next heartbeat can clear the old window.
            self._retractions[key] = self._retractions.get(key, 0) + 1
        now = asyncio.get_running_loop().time()
        if not force and self._retry_after.get(key, 0) > now:
            return False
        update = dict(
            payload, revision=payload["revision"] + self._retractions.get(key, 0)
        )
        if update["phase"] == "active" and key in self._chat_revisions:
            # Briefly allow a follow-up to start. Only that provider's native
            # chat can extend the wait, until first payload, failure or timeout.
            if self._chat_revisions[key] != update["revision"]:
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), _ACTIVE_GRACE)
                pending = self._pending_chats.get(key)
                if pending is not None and not self._wake.is_set():
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(pending.wait(), _CHAT_GRACE)
            if self._chat_revisions[key] == update["revision"]:
                self.observe("active", "via_chat", None, None)
                return False
            if self._wake.is_set():
                return False

        def observe(status: str, code: int | None = None) -> None:
            elapsed = (monotonic_ns() - started) / 1_000_000
            self.observe(update["phase"], status, code, elapsed)

        started = monotonic_ns()
        try:
            delivered = await asyncio.wait_for(callback(update), _HINT_TIMEOUT)
            if isinstance(delivered, CacheUpdate):
                observe(delivered.outcome)
                # A legacy peer may have applied the window. Preserve its
                # retraction unless the peer explicitly refused this update.
                delivered = delivered.window_sent and delivered.accepted is not False
            # Keep the original recipient across heartbeats after the window expires.
            if "wait_window_ms" in update and delivered is not False:
                self._window_revisions[key] = payload["revision"]
        except Exception as exc:  # noqa: BLE001 - hints must not fail execution
            self._retry_after[key] = now + _HINT_COOLDOWN
            status = (
                getattr(exc, "status_code", None)
                or getattr(getattr(exc, "response", None), "status_code", None)
                or getattr(exc, "status", None)
            )
            observe(
                "timeout" if isinstance(exc, asyncio.TimeoutError) else "error",
                status if type(status) is int else None,
            )
            if key not in _warned_providers:
                _warned_providers[key] = None
                if len(_warned_providers) > 256:
                    _warned_providers.popitem(last=False)
                # Do not log URLs, payloads, credentials or exception messages.
                logger.warning(
                    "Agent cache hints unavailable (HTTP status=%s, error=%s); "
                    "execution continues",
                    status if status is not None else "unavailable",
                    type(exc).__name__,
                )
            return not isinstance(status, int) or status in (408, 429) or status >= 500
        self._retry_after.pop(key, None)
        return False

    async def _publish(self) -> None:
        """Coalesce transitions into one sender and refresh long tool waits."""
        published = None
        try:
            while True:
                # A wake with the same shared revision retracts a published
                # window. A heartbeat or a coalesced first wait goes to all.
                retract_window = self._wake.is_set() and published == self.revision
                published = self.revision
                self._wake.clear()
                payload = {
                    "id": self.id,
                    "revision": self.revision,
                    "phase": self.phase,
                }
                # Account for time queued behind a prior notification or heartbeat.
                if self._wait_deadline_ms is not None:
                    now = monotonic_ns() // 1_000_000
                    remaining = self._wait_deadline_ms - now
                    if self._wait_window is not None and now < self._wait_window[1]:
                        start, end = self._wait_window
                        payload["expected_wait_ms"] = max(0, remaining)
                        payload["wait_window_ms"] = [max(0, start - now), end - now]
                    elif self._wait_window is None and remaining >= 0:
                        payload["expected_wait_ms"] = remaining
                finished = self.phase == "finished"
                callbacks = (
                    self._finished_providers
                    if finished
                    else tuple(self._providers.items())
                )
                retries = await asyncio.gather(
                    *(
                        self._notify(
                            key,
                            callback,
                            payload,
                            retract_window=retract_window,
                            force=finished,
                        )
                        for key, callback in callbacks
                    )
                )
                if finished:
                    retry_callbacks = [
                        item for item, retry in zip(callbacks, retries) if retry
                    ]
                    if retry_callbacks:
                        await asyncio.sleep(_FINISH_RETRY_DELAY)
                        await asyncio.gather(
                            *(
                                self._notify(key, callback, payload, force=True)
                                for key, callback in retry_callbacks
                            )
                        )
                    return
                if self._wake.is_set():
                    continue
                if self.phase != "waiting":
                    return
                try:
                    await asyncio.wait_for(self._wake.wait(), _HEARTBEAT_INTERVAL)
                except asyncio.TimeoutError:
                    pass
        finally:
            self._publisher = None
            if self.phase == "finished":
                self._finished_providers = ()
                self._retry_after.clear()
                self._window_revisions.clear()
                self._retractions.clear()
                self._chat_revisions.clear()


agent_cache_session: ContextVar[AgentCacheSession | None] = ContextVar(
    "agent_cache_session", default=None
)
