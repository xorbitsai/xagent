"""Model-scoped Requests facade; private exceptions never affect web fetches."""

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from requests import PreparedRequest

from ..utils import public_requests as _requests
from ..utils.public_requests import HTTPError as HTTPError
from ..utils.public_requests import Response as Response
from ..utils.public_requests import exceptions as exceptions
from .network_policy import ModelNetworkPolicy

# Scoped to the synchronous worker doing a time-limited lookup. Providers
# share sessions across tasks, so a request deadline cannot live on a session.
model_request_budget: ContextVar[Callable[[], float] | None] = ContextVar(
    "model_request_budget", default=None
)


class _GeneratedTimeout(float):
    """A timeout this facade derived from the recall budget.

    Requests reuses the ``send`` kwargs for every redirect hop. Marking the
    generated value keeps the next hop from mistaking the previous hop's
    remaining budget for a caller-supplied timeout, so only generated values
    are recomputed from the budget that is actually left.
    """


class BudgetedTimeout(tuple[float, float]):
    """An embedding ``(connect, read)`` timeout pair clamped to any recall budget.

    Requests reuses the ``send`` kwargs for every redirect hop. Marking
    embedding-derived pairs lets ``Session.send`` clamp both components to the
    remaining ``model_request_budget`` on every hop while leaving unrelated
    caller-supplied timeouts untouched.
    """

    def __new__(cls, connect: float, read: float) -> "BudgetedTimeout":
        return super().__new__(cls, (connect, read))


class Session(_requests.Session):
    def __init__(self) -> None:
        super().__init__(_policy=ModelNetworkPolicy())

    def send(self, request: PreparedRequest, **kwargs: Any) -> Response:
        budget = model_request_budget.get()
        if budget is not None:
            remaining = budget()
            if remaining <= 0:
                raise TimeoutError("Model request budget exhausted")
            timeout = kwargs.get("timeout")
            if timeout is None or isinstance(timeout, _GeneratedTimeout):
                # Embedding clients otherwise leave the socket timeout unset,
                # and a redirect hop must not reuse the first hop's larger
                # value once most of the budget has elapsed. An explicit
                # caller timeout always wins.
                kwargs["timeout"] = _GeneratedTimeout(remaining)
            elif isinstance(timeout, BudgetedTimeout):
                # Embedding clients pass a marked (connect, read) pair; clamp
                # both components to the remaining budget on every redirect hop.
                kwargs["timeout"] = BudgetedTimeout(
                    min(timeout[0], remaining),
                    min(timeout[1], remaining),
                )
        return super().send(request, **kwargs)


def post(url: str, data: Any = None, json: Any = None, **kwargs: Any) -> Response:
    return _requests.request(
        "POST", url, data=data, json=json, _policy=ModelNetworkPolicy(), **kwargs
    )
