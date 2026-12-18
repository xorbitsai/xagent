"""Test community reporting through the web process and Celery."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from uuid import UUID

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import xagent.config as config
from xagent.web.jobs.celery_app import (
    COMMUNITY_TELEMETRY_TASK,
    celery_app,
    create_celery_app,
)
from xagent.web.jobs.community_telemetry import report as report_from_celery
from xagent.web.models.system_setting import SETUP_COMPLETED_SETTING_KEY, SystemSetting
from xagent.web.models.user import User
from xagent.web.services import community_telemetry as telemetry


@pytest.fixture
def deployment(monkeypatch, tmp_path):
    monkeypatch.delenv(config.DEPLOYMENT_EDITION, raising=False)
    monkeypatch.delenv(config.COMMUNITY_TELEMETRY_ENABLED, raising=False)
    monkeypatch.setenv(config.CELERY_ENABLED, "true")
    monkeypatch.setenv(config.COMMUNITY_TELEMETRY_ENDPOINT, "http://collector/events")
    monkeypatch.setattr(config, "find_spec", lambda _: None)
    monkeypatch.setattr(telemetry, "version", lambda _: "1.2.3+local")

    class Clock(datetime):
        current = datetime(2026, 11, 30, 23, 58, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    monkeypatch.setattr(telemetry, "datetime", Clock)
    engine = create_engine(f"sqlite:///{tmp_path / 'deployment.db'}")
    SystemSetting.__table__.create(engine)
    User.__table__.create(engine)
    sessions = sessionmaker(bind=engine)
    monkeypatch.setattr(telemetry, "get_optional_session_local", lambda: sessions)
    yield engine, sessions, Clock
    engine.dispose()


def _finish_setup(sessions, *, installed_at):
    with sessions.begin() as db:
        db.add(
            SystemSetting(
                key=SETUP_COMPLETED_SETTING_KEY, value="true", created_at=installed_at
            )
        )


def _capture_reports(monkeypatch, respond):
    requests = []

    def handler(request):
        assert request.method == "POST"
        assert str(request.url) == "http://collector/events"
        requests.append(json.loads(request.content))
        return respond()

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(telemetry.httpx, "stream", client.stream)
    return requests


@pytest.mark.parametrize(
    ("edition", "opt_in", "saas_installed", "celery_enabled"),
    [
        ("enterprise", "true", False, "true"),
        ("", "true", False, "true"),
        ("community", "true", True, "true"),
        ("community", "false", False, "true"),
        ("community", "true", False, "false"),
    ],
)
def test_disabled_telemetry_skips_beat_and_already_queued_jobs(
    deployment, monkeypatch, edition, opt_in, saas_installed, celery_enabled
):
    monkeypatch.setenv(config.DEPLOYMENT_EDITION, edition)
    monkeypatch.setenv(config.COMMUNITY_TELEMETRY_ENABLED, opt_in)
    monkeypatch.setenv(config.CELERY_ENABLED, celery_enabled)
    monkeypatch.setattr(
        config, "find_spec", lambda _: object() if saas_installed else None
    )
    assert "report-community-telemetry" not in create_celery_app().conf.beat_schedule

    def unexpected_database_access():
        pytest.fail("Disabled report opened the database")

    monkeypatch.setattr(
        telemetry, "get_optional_session_local", unexpected_database_access
    )
    report_from_celery()


def test_install_and_daily_heartbeat_use_one_deployment_id(deployment, monkeypatch):
    engine, sessions, clock = deployment
    schedule = create_celery_app().conf.beat_schedule["report-community-telemetry"]
    assert schedule["task"] == COMMUNITY_TELEMETRY_TASK
    assert schedule["schedule"] == 30 * 60
    assert schedule["options"]["expires"] == schedule["schedule"]
    assert schedule["options"]["queue"] == "default"
    assert COMMUNITY_TELEMETRY_TASK in celery_app.tasks

    def respond():
        # An overlapping job sees the committed claim while HTTP is in flight.
        report_from_celery()
        return httpx.Response(204)

    requests = _capture_reports(monkeypatch, respond)
    report_from_celery()
    assert requests == []
    with sessions() as db:
        assert db.query(SystemSetting).count() == 0

    installed_at = clock.current - timedelta(days=1)
    _finish_setup(sessions, installed_at=installed_at)
    report_from_celery()

    restarted_sessions = sessionmaker(bind=engine)
    monkeypatch.setattr(
        telemetry, "get_optional_session_local", lambda: restarted_sessions
    )
    report_from_celery()
    assert [event["event"] for event in requests] == ["install", "heartbeat"]
    assert datetime.fromisoformat(requests[0]["installed_at"]) == installed_at

    instance_id = requests[0]["instance_id"]
    assert UUID(instance_id).version == 4
    clock.current += timedelta(days=1)
    report_from_celery()
    report_from_celery()
    assert [event["event"] for event in requests] == [
        "install",
        "heartbeat",
        "heartbeat",
    ]
    for event in requests:
        assert event["schema_version"] == 1
        assert event["instance_id"] == instance_id
        assert event["version"] == "1.2.3"
        keys = {"schema_version", "event", "instance_id", "version", "sent_at"}
        if event["event"] == "install":
            keys.add("installed_at")
        assert set(event) == keys


def test_heartbeat_retry_preserves_payload_across_restart_and_utc_midnight(
    deployment, monkeypatch
):
    engine, sessions, clock = deployment
    _finish_setup(sessions, installed_at=clock.current)
    outcomes = iter([204, httpx.ReadTimeout("lost response"), 204, 204])

    def respond():
        result = next(outcomes)
        if isinstance(result, Exception):
            raise result
        return httpx.Response(result)

    requests = _capture_reports(monkeypatch, respond)
    report_from_celery()
    assert [event["event"] for event in requests] == ["install", "heartbeat"]
    report_from_celery()
    assert len(requests) == 2

    restarted_sessions = sessionmaker(bind=engine)
    monkeypatch.setattr(
        telemetry, "get_optional_session_local", lambda: restarted_sessions
    )
    monkeypatch.setattr(telemetry, "version", lambda _: "1.2.4")
    clock.current += timedelta(seconds=config.COMMUNITY_TELEMETRY_INTERVAL_SECONDS)
    report_from_celery()
    assert len(requests) == 4
    assert requests[2] == requests[1]
    assert requests[3]["event"] == "heartbeat"
    assert requests[3]["instance_id"] == requests[1]["instance_id"]
    assert requests[3]["version"] == "1.2.4"
    assert datetime.fromisoformat(requests[3]["sent_at"]) == clock.current


def test_legacy_install_reports_without_an_account_timestamp(deployment, monkeypatch):
    _, sessions, _ = deployment
    with sessions.begin() as db:
        db.add(User(username="existing-admin", password_hash="unused"))
    requests = _capture_reports(monkeypatch, lambda: httpx.Response(204))
    report_from_celery()

    assert [event["event"] for event in requests] == ["install", "heartbeat"]
    assert all("installed_at" not in event for event in requests)


def test_nightly_version_is_accepted_by_receiver_schema(monkeypatch):
    monkeypatch.setattr(telemetry, "version", lambda _: "0.0.dev20261203")
    assert telemetry._release_version() == "0.0.0.dev20261203"


@pytest.mark.parametrize(
    ("edition", "opt_in", "saas_installed", "celery_enabled"),
    [
        ("enterprise", "true", False, "false"),
        ("community", "true", True, "false"),
        ("community", "false", False, "false"),
        ("community", "true", False, "true"),
    ],
)
def test_local_reporter_stays_off(
    deployment, monkeypatch, edition, opt_in, saas_installed, celery_enabled
):
    monkeypatch.setenv(config.DEPLOYMENT_EDITION, edition)
    monkeypatch.setenv(config.COMMUNITY_TELEMETRY_ENABLED, opt_in)
    monkeypatch.setenv(config.CELERY_ENABLED, celery_enabled)
    monkeypatch.setattr(
        config, "find_spec", lambda _: object() if saas_installed else None
    )
    assert telemetry.start_community_telemetry_task(FastAPI()) is None


@pytest.mark.asyncio
async def test_local_reporter_runs_without_celery_and_shares_state_with_worker(
    deployment, monkeypatch
):
    _, sessions, clock = deployment
    monkeypatch.setenv(config.CELERY_ENABLED, "false")
    monkeypatch.setattr(telemetry, "COMMUNITY_TELEMETRY_INTERVAL_SECONDS", 0)
    requests = _capture_reports(monkeypatch, lambda: httpx.Response(204))
    app = FastAPI()
    next_tick = asyncio.Semaphore(0)
    tick_finished = asyncio.Event()
    run_tracked = telemetry.run_tracked

    async def control_tick(report):
        await next_tick.acquire()
        await run_tracked(report)
        tick_finished.set()

    async def run_tick():
        tick_finished.clear()
        next_tick.release()
        await asyncio.wait_for(tick_finished.wait(), timeout=3)

    monkeypatch.setattr(telemetry, "run_tracked", control_tick)
    task = telemetry.start_community_telemetry_task(app)
    try:
        assert task is not None
        assert telemetry.start_community_telemetry_task(app) is task
        await run_tick()
        assert requests == []
        _finish_setup(sessions, installed_at=clock.current)
        await run_tick()
        assert [event["event"] for event in requests] == ["install", "heartbeat"]
    finally:
        await telemetry.stop_community_telemetry_task(app)
    assert task.cancelled()

    monkeypatch.setenv(config.CELERY_ENABLED, "true")
    report_from_celery()
    assert [event["event"] for event in requests] == ["install", "heartbeat"]
    clock.current += timedelta(days=1)
    report_from_celery()
    assert [event["event"] for event in requests] == [
        "install",
        "heartbeat",
        "heartbeat",
    ]
    assert requests[-1]["instance_id"] == requests[0]["instance_id"]
