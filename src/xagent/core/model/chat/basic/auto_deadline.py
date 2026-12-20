"""Wall-clock deadline for a configured Auto call that can fail over (#4246).

Nothing else bounds how long one model call runs. The provider timeout is per
read, so a model that answers slowly never trips it. The retry loop's own
deadline (``XAGENT_LLM_RETRY_DEADLINE_SECONDS``) only decides whether another
attempt may start. A fallback then brings a full retry loop of its own. So a
slow routed candidate could hold a call for about six minutes before the
fallback saw it.

Here one clock runs per call, from the moment the call is made (routing before
it is not counted), across retries and failovers. A model that the call can
still move away from is cancelled after ``XAGENT_AUTO_PRIMARY_DEADLINE_SECONDS``.
The router reads that as a provider timeout: the call moves on and the
candidate cools down. Moving to the next model counts against the clock too,
and no model is started once it has run out. The model that serves the call
last is cancelled when ``XAGENT_AUTO_CALL_DEADLINE_SECONDS`` runs out, and the
call fails with a timeout. A stream is bounded while it is still discardable (no chunk yielded, or the
consumer can still discard what it yielded); once output is committed it can
no longer move, and it is not cut.

Telling the run about a failure or a move is not the call's own work, so the
clock stands still for it (``paused``) and the call can end that much later. It
is not capped: a trace write that has started runs to its end even when it is
cancelled, so a cap would not shorten the wait. It would only take the time
from the next model.

Cancelling stops the provider request where the adapter can stop it. An
adapter that reads in a worker thread (native Bedrock ``chat``) abandons that
read instead, and the read runs out on the adapter's own timeout. Cleanup an
adapter finishes before it gives up a cancellation (an OpenAI-compatible
client's construction, a stream's close) still runs to its end, so a call can
overrun its limit by that much.

``..stream_deadline`` bounds one stream wait the same way. This one is a
context manager around a whole attempt, and raises its own ``TimeoutError``
subclass so the router can tell its cut from a provider's.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Iterator

from .....config import (
    get_auto_call_deadline_seconds,
    get_auto_primary_deadline_seconds,
)
from ..exceptions import LLMTimeoutError


class AutoCallDeadlineExceeded(LLMTimeoutError, TimeoutError):
    """A configured Auto model ran out of its share of the call's deadline.

    Read as a provider timeout in both places that decide what a timeout
    means. The router codes it ``timeout`` before reading its chain, which
    can hold the error a retry was backing off from when the cut came (a 429,
    say), so it moves the call and starts the candidate cooldown. As an
    ``LLMTimeoutError``, ``retry_on`` accepts it, so a call that ran out
    entirely ends its task resumably, as a provider's own timeout does.
    """


class AutoCallDeadline:
    """The clock for one Auto call: when it ends, and what one model may use."""

    def __init__(self, *, total_seconds: float, primary_seconds: float) -> None:
        self._total_seconds = total_seconds
        self._primary_seconds = primary_seconds
        self._end = asyncio.get_running_loop().time() + total_seconds

    @classmethod
    def start(cls) -> AutoCallDeadline | None:
        """Start one call's clock, or return ``None`` when the limit is off."""
        total = get_auto_call_deadline_seconds()
        if total is None:
            return None
        return cls(
            total_seconds=total,
            primary_seconds=get_auto_primary_deadline_seconds(),
        )

    @contextlib.asynccontextmanager
    async def bound(
        self,
        model: str,
        *,
        failover_available: bool,
        when: float | None = None,
    ) -> AsyncIterator[None]:
        """Cancel the body when ``model``'s share of the call runs out.

        A model the call can still move away from gets the primary limit, cut
        to what is left of the call. The last model gets what is left. Only
        this bound's own expiry becomes :class:`AutoCallDeadlineExceeded`: a
        cancellation from outside, or a ``TimeoutError`` the model raised
        itself, propagates unchanged. When the call is already out of time,
        the body does not run at all: started, it could begin a provider
        request before the cancellation reached it.

        ``when`` pins an attempt's fixed slice (from :meth:`attempt_deadline`)
        so repeated waits share it instead of re-slicing on every wait.
        """
        loop = asyncio.get_running_loop()
        now = loop.time()
        if when is None:
            when = self._end
            if failover_available:
                when = min(when, now + self._primary_seconds)
        if when <= now:
            raise self._exceeded(model, 0.0)
        timeout = asyncio.timeout_at(when)
        try:
            async with timeout:
                yield
        except TimeoutError as exc:
            if not timeout.expired():
                raise
            raise self._exceeded(model, when - now) from exc

    def attempt_deadline(self, *, failover_available: bool) -> float:
        """The fixed absolute deadline for one model attempt starting now."""
        when = self._end
        if failover_available:
            when = min(when, asyncio.get_running_loop().time() + self._primary_seconds)
        return when

    @contextlib.contextmanager
    def paused(self) -> Iterator[None]:
        """Keep the body's time off the clock: the call may end that much later."""
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            yield
        finally:
            self._end += loop.time() - started

    def expired(self) -> bool:
        """Whether the call is out of time, so no further model may start."""
        return asyncio.get_running_loop().time() >= self._end

    def ran_out_after(self, model: str, failure_code: str) -> AutoCallDeadlineExceeded:
        """The error for a call that ran out before it could move on from ``model``."""
        return AutoCallDeadlineExceeded(
            f"Auto call ran out of time before it could move on from {model} "
            f"({failure_code}); the call's limit is {self._total_seconds:g}s"
        )

    def _exceeded(self, model: str, seconds: float) -> AutoCallDeadlineExceeded:
        return AutoCallDeadlineExceeded(
            f"Auto model {model} gave no answer within {seconds:g}s "
            f"(the call's limit is {self._total_seconds:g}s)"
        )
