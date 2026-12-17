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


class Session(_requests.Session):
    def __init__(self) -> None:
        super().__init__(_policy=ModelNetworkPolicy())

    def send(self, request: PreparedRequest, **kwargs: Any) -> Response:
        budget = model_request_budget.get()
        if budget is not None:
            remaining = budget()
            if remaining <= 0:
                raise TimeoutError("Model request budget exhausted")
            # Embedding clients otherwise leave the socket timeout unset.
            if kwargs.get("timeout") is None:
                kwargs["timeout"] = remaining
        return super().send(request, **kwargs)


def post(url: str, data: Any = None, json: Any = None, **kwargs: Any) -> Response:
    return _requests.request(
        "POST", url, data=data, json=json, _policy=ModelNetworkPolicy(), **kwargs
    )
