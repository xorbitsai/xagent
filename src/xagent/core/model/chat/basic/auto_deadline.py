"""Wall-clock deadline for every configured Auto call (#4246).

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
candidate cools down. A model that starts late in the call gets only what is
left of it. When that was less than half its own limit
(``_CUT_SHORT_SHARE``), the call still moves on, but the candidate does not
cool down: it was not given a fair chance to answer (#4279). The margin is
wide on purpose. With the default limits (a call twice the primary limit), the
second model starts a moment after the first is cut and is left just short of
a full share; a slow model there must still cool down, or every call during a
slow-provider incident would wait it out again. The same reference holds for
a model that cannot move but still has fallbacks queued behind it: given less
than half the primary limit, it is not cooled down either.
Moving to the next model counts against the clock too, and no model is started
once it has run out. The model that serves the call last is cancelled when
``XAGENT_AUTO_CALL_DEADLINE_SECONDS`` runs out, and the call fails with a
timeout. A stream is bounded only until its first chunk:
once output has started, the call cannot move, and it is not cut.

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

# The fraction of the primary limit a model must have been given for a cut by
# the call's total to count against it (see the module docstring).
_CUT_SHORT_SHARE = 0.5


class AutoCallDeadlineExceeded(LLMTimeoutError, TimeoutError):
    """A configured Auto model ran out of its share of the call's deadline.

    Read as a provider timeout in both places that decide what a timeout
    means. The router codes it ``timeout`` before reading its chain, which
    can hold the error a retry was backing off from when the cut came (a 429,
    say), so it moves the call and starts the candidate cooldown. As an
    ``LLMTimeoutError``, ``retry_on`` accepts it, so a call that ran out
    entirely ends its task resumably, as a provider's own timeout does.

    ``cut_short`` is set when the call's total did the cutting and the model
    was given well under its own share: it started late in the call, so
    running out says little about it, and the router does not cool it down.
    """

    cut_short: bool = False


class AutoCallDeadline:
    """The clock for one Auto call: when it ends, and what one model may use."""

    def __init__(self, *, total_seconds: float, primary_seconds: float) -> None:
        self._total_seconds = total_seconds
        self._primary_seconds = primary_seconds
        self._end = asyncio.get_running_loop().time() + total_seconds
        # The first model of the call gets all the call has, even when the
        # call's limit is under the primary limit, so it is never cut short.
        self._model_started = False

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
        self, model: str, *, failover_available: bool
    ) -> AsyncIterator[None]:
        """Cancel the body when ``model``'s share of the call runs out.

        A model the call can still move away from gets the primary limit, cut
        to what is left of the call. The last model gets what is left. Only
        this bound's own expiry becomes :class:`AutoCallDeadlineExceeded`: a
        cancellation from outside, or a ``TimeoutError`` the model raised
        itself, propagates unchanged. When the call is already out of time,
        the body does not run at all: started, it could begin a provider
        request before the cancellation reached it.

        The error is ``cut_short`` when the model, other than the call's
        first, was given less than ``_CUT_SHORT_SHARE`` of the primary limit,
        whether or not it can move.
        """
        loop = asyncio.get_running_loop()
        now = loop.time()
        when = self._end
        if failover_available:
            when = min(when, now + self._primary_seconds)
        cut_short = (
            self._model_started
            and self._end - now < self._primary_seconds * _CUT_SHORT_SHARE
        )
        self._model_started = True
        if when <= now:
            raise self._exceeded(model, 0.0, cut_short=cut_short)
        timeout = asyncio.timeout_at(when)
        try:
            async with timeout:
                yield
        except TimeoutError as exc:
            if not timeout.expired():
                raise
            raise self._exceeded(model, when - now, cut_short=cut_short) from exc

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

    def _exceeded(
        self, model: str, seconds: float, *, cut_short: bool
    ) -> AutoCallDeadlineExceeded:
        error = AutoCallDeadlineExceeded(
            f"Auto model {model} gave no answer within {seconds:g}s "
            f"(the call's limit is {self._total_seconds:g}s)"
        )
        error.cut_short = cut_short
        return error
