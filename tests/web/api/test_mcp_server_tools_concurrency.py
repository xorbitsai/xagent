"""Tests for the concurrency cap on GET /api/mcp/servers/{id}/tools (issue #3265).

The cap is enforced by the production ``_mcp_server_tools_gate`` inside
``get_mcp_server_tools``.  These tests drive that handler with a controlled
listing, exhaust the real per-event-loop gate and check overload behaviour,
permit recovery, and that the authentication read is released before the
slot wait instead of holding a pooled DB connection for up to five seconds.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from xagent.core.tools.adapters.vibe.mcp_adapter import MCPLoadResult
from xagent.web.api import mcp as mcp_api
from xagent.web.models.database import Base
from xagent.web.models.user import User
from xagent.web.services.mcp_connector_session import (
    ConnectorToolsOutcome,
    ConnectorToolsResult,
)

SERVER_ID = 3265


_RESULT = ConnectorToolsResult(
    ConnectorToolsOutcome.OK,
    server_id=SERVER_ID,
    server_name="controlled",
    load_result=MCPLoadResult(
        tools=(SimpleNamespace(name="ping", description="Ping"),),
        loaded_servers=("controlled",),
        failures=(),
    ),
)


async def _listing(*args, **kwargs) -> ConnectorToolsResult:
    """A successful controlled listing with one tool."""
    return _RESULT


def _fresh_gate(monkeypatch) -> asyncio.Semaphore:
    """Give this event loop a fresh production gate with a short wait."""
    mcp_api._mcp_server_tools_gates.clear()
    monkeypatch.setattr(mcp_api, "_MCP_SERVER_TOOLS_ACQUIRE_TIMEOUT", 0.05)
    return mcp_api._mcp_server_tools_gate()


@pytest.fixture()
def db_session(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'tools-gate.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
    user = User(username="alice", password_hash="x", is_admin=False)
    db.add(user)
    db.commit()
    db.refresh(user)
    yield db, user
    db.close()
    engine.dispose()


@pytest.mark.asyncio
async def test_route_answers_503_when_the_production_gate_is_exhausted(monkeypatch):
    gate = _fresh_gate(monkeypatch)
    for _ in range(mcp_api._MCP_SERVER_TOOLS_MAX_INFLIGHT):
        await gate.acquire()

    async def unexpected_listing(*args, **kwargs):
        pytest.fail("an overloaded request must not start a listing")

    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        unexpected_listing,
    )

    with pytest.raises(HTTPException) as exc_info:
        await mcp_api.get_mcp_server_tools(SERVER_ID, SimpleNamespace(id=1), None)

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail["code"] == "too_many_concurrent_loads"
    # The queued caller never held a permit, so it must not release one.
    assert gate._value == 0


@pytest.mark.asyncio
async def test_route_releases_a_recovered_permit_after_listing(monkeypatch):
    gate = _fresh_gate(monkeypatch)
    # Leave exactly one free slot: a queued caller takes it and must give it back.
    for _ in range(mcp_api._MCP_SERVER_TOOLS_MAX_INFLIGHT - 1):
        await gate.acquire()
    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        _listing,
    )

    response = await mcp_api.get_mcp_server_tools(
        SERVER_ID, SimpleNamespace(id=1), None
    )

    assert response["server_name"] == "controlled"
    assert response["tool_count"] == 1
    # One slot was left free; the route took it and handed it back.
    assert gate._value == 1


@pytest.mark.asyncio
async def test_route_releases_its_permit_when_listing_raises(monkeypatch):
    gate = _fresh_gate(monkeypatch)
    held = mcp_api._MCP_SERVER_TOOLS_MAX_INFLIGHT - 1
    for _ in range(held):
        await gate.acquire()

    async def failing_listing(*args, **kwargs) -> None:
        raise RuntimeError("listing failed")

    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        failing_listing,
    )

    with pytest.raises(HTTPException) as exc_info:
        await mcp_api.get_mcp_server_tools(SERVER_ID, SimpleNamespace(id=1), None)
    # The route converts an unexpected listing error into a 500; the
    # finally block must have released the slot before that wrapping.
    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Failed to get MCP server tools"
    # The route took the one free slot and released it before the 500.
    assert gate._value == mcp_api._MCP_SERVER_TOOLS_MAX_INFLIGHT - held


@pytest.mark.asyncio
async def test_route_admits_four_listings_and_overloads_the_fifth(monkeypatch):
    gate = _fresh_gate(monkeypatch)
    entered = 0
    all_entered = asyncio.Event()
    proceed = asyncio.Event()

    async def slow_listing(*args, **kwargs):
        nonlocal entered
        entered += 1
        if entered == mcp_api._MCP_SERVER_TOOLS_MAX_INFLIGHT:
            all_entered.set()
        await proceed.wait()
        return _RESULT

    monkeypatch.setattr(
        "xagent.web.services.mcp_connector_session.list_connector_tools",
        slow_listing,
    )

    admitted = [
        asyncio.create_task(
            mcp_api.get_mcp_server_tools(SERVER_ID, SimpleNamespace(id=1), None)
        )
        for _ in range(mcp_api._MCP_SERVER_TOOLS_MAX_INFLIGHT)
    ]
    await asyncio.wait_for(all_entered.wait(), 5)
    assert gate._value == 0

    with pytest.raises(HTTPException) as exc_info:
        await mcp_api.get_mcp_server_tools(SERVER_ID, SimpleNamespace(id=1), None)
    assert exc_info.value.status_code == 503

    proceed.set()
    responses = await asyncio.wait_for(asyncio.gather(*admitted), 5)
    assert [response["tool_count"] for response in responses] == [1] * len(admitted)
    # Every admitted listing handed its permit back.
    assert gate._value == mcp_api._MCP_SERVER_TOOLS_MAX_INFLIGHT


@pytest.mark.asyncio
async def test_route_releases_the_auth_read_before_waiting_for_a_slot(
    db_session, monkeypatch
):
    db, user = db_session
    gate = _fresh_gate(monkeypatch)
    for _ in range(mcp_api._MCP_SERVER_TOOLS_MAX_INFLIGHT):
        await gate.acquire()

    # ``get_current_user`` has read through this session before the handler.
    assert db.query(User).filter(User.id == user.id).first() is not None
    assert db.in_transaction()

    release_calls: list[tuple[bool, bool]] = []
    original_release = mcp_api.release_db_connection_if_clean
    gate_fetch_transactions: list[bool] = []
    original_gate = mcp_api._mcp_server_tools_gate

    def spy_release(session):
        before = session.in_transaction()
        released = original_release(session)
        release_calls.append((before, session.in_transaction()))
        return released

    def spy_gate():
        # The handler fetches the gate right before awaiting a slot.
        gate_fetch_transactions.append(db.in_transaction())
        return original_gate()

    monkeypatch.setattr(mcp_api, "release_db_connection_if_clean", spy_release)
    monkeypatch.setattr(mcp_api, "_mcp_server_tools_gate", spy_gate)

    with pytest.raises(HTTPException) as exc_info:
        await mcp_api.get_mcp_server_tools(SERVER_ID, user, db)

    assert exc_info.value.status_code == 503
    assert release_calls == [(True, False)]
    assert gate_fetch_transactions == [False]
    # The session stays usable and transparently re-acquires a connection.
    assert db.query(User).filter(User.id == user.id).first() is not None
