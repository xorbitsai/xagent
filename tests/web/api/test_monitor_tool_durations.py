"""``GET /api/monitor/tool-durations``: access, parameters and response."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError

from xagent.web.api import monitor as monitor_module
from xagent.web.auth_dependencies import get_current_user
from xagent.web.models.tool_call_duration import ToolCallDuration

from .conftest import _direct_db_session

pytestmark = pytest.mark.usefixtures("_test_db")

PATH = "/api/monitor/tool-durations"


@pytest.fixture
def viewer() -> SimpleNamespace:
    return SimpleNamespace(id=1, is_admin=True)


@pytest.fixture
def client(viewer: SimpleNamespace) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(monitor_module.monitor_router)
    app.dependency_overrides[get_current_user] = lambda: viewer
    with TestClient(app) as test_client:
        yield test_client


def _seed() -> None:
    now = datetime.now(timezone.utc)
    db = _direct_db_session()
    try:
        for name, duration, success, days in (
            ("find_events", 850, True, 1),
            ("find_events", 2300, False, 1),
            ("search", 40, True, 1),
            ("old", 5, True, 10),
        ):
            db.add(
                ToolCallDuration(
                    tool_name=name,
                    duration_ms=duration,
                    success=success,
                    finished_at=now - timedelta(days=days),
                )
            )
        db.commit()
    finally:
        db.close()


FIND_EVENTS = {
    "tool_name": "find_events",
    "sample_count": 2,
    "p50_ms": 850,
    "p90_ms": 2300,
    "p95_ms": 2300,
    "p99_ms": 2300,
    "success_rate": 0.5,
}


def test_an_administrator_reads_statistics_per_tool(client: TestClient) -> None:
    _seed()

    response = client.get(PATH)

    assert response.status_code == 200
    body = response.json()
    assert body["window_days"] == 7
    assert body["tools"][0] == FIND_EVENTS
    assert [tool["tool_name"] for tool in body["tools"]] == ["find_events", "search"]


@pytest.mark.parametrize(
    ("params", "names"),
    [
        ({"window_days": 30}, ["find_events", "old", "search"]),
        ({"min_samples": 2}, ["find_events"]),
        ({"min_samples": 2**63 - 1}, []),
        ({"tool_name": "search"}, ["search"]),
        ({"tool_name": ""}, ["find_events", "search"]),
    ],
)
def test_parameters_select_tools(
    client: TestClient, params: dict[str, Any], names: list[str]
) -> None:
    _seed()

    response = client.get(PATH, params=params)

    assert [tool["tool_name"] for tool in response.json()["tools"]] == names


@pytest.mark.parametrize(
    "params",
    [
        {"window_days": 0},
        {"window_days": 31},
        {"min_samples": 0},
        {"min_samples": 2**63},
        {"tool_name": "x" * 256},
    ],
)
def test_parameters_out_of_range_are_refused(
    client: TestClient, params: dict[str, Any]
) -> None:
    assert client.get(PATH, params=params).status_code == 422


def test_a_tool_name_with_a_nul_character_is_refused_before_the_query(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # PostgreSQL text cannot hold NUL: the driver would refuse the filter.
    queried: list[int] = []
    monkeypatch.setattr(
        monitor_module, "load_tool_duration_stats", lambda *_, **__: queried.append(1)
    )

    response = client.get(PATH, params={"tool_name": "a\x00b"})

    assert response.status_code == 422
    assert queried == []


def test_other_users_are_refused_before_the_query(
    client: TestClient, viewer: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    viewer.is_admin = False
    queried: list[int] = []
    monkeypatch.setattr(
        monitor_module, "load_tool_duration_stats", lambda *_, **__: queried.append(1)
    )

    response = client.get(PATH)

    assert response.status_code == 403
    assert queried == []


def test_a_failed_query_is_never_an_empty_list(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: Any, **__: Any) -> None:
        raise SQLAlchemyTimeoutError("QueuePool limit reached")

    monkeypatch.setattr(monitor_module, "load_tool_duration_stats", fail)

    assert client.get(PATH).status_code == 503
