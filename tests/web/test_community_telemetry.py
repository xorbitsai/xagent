"""Test the Celery sender's opt-in, persistence, and retry behavior."""

import json
from datetime import datetime, timedelta, timezone
from uuid import UUID

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import xagent.config as config
from xagent.web.jobs import community_telemetry as telemetry
from xagent.web.jobs.celery_app import COMMUNITY_TELEMETRY_TASK, create_celery_app
from xagent.web.models.system_setting import SETUP_COMPLETED_SETTING_KEY, SystemSetting
from xagent.web.models.user import User


@pytest.fixture
def deployment(monkeypatch, tmp_path):
    monkeypatch.setenv(config.DEPLOYMENT_EDITION, "community")
    monkeypatch.setenv(config.COMMUNITY_TELEMETRY_ENABLED, "true")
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
    telemetry.report()


def test_install_and_daily_heartbeat_use_one_deployment_id(deployment, monkeypatch):
    engine, sessions, clock = deployment
    schedule = create_celery_app().conf.beat_schedule["report-community-telemetry"]
    assert schedule["task"] == COMMUNITY_TELEMETRY_TASK
    assert schedule["options"]["queue"] == "default"
    assert COMMUNITY_TELEMETRY_TASK in telemetry.celery_app.tasks

    def respond():
        # An overlapping job sees the committed claim while HTTP is in flight.
        telemetry.report()
        return httpx.Response(204)

    requests = _capture_reports(monkeypatch, respond)
    telemetry.report()
    assert requests == []
    with sessions() as db:
        assert db.query(SystemSetting).count() == 0

    installed_at = clock.current - timedelta(days=1)
    _finish_setup(sessions, installed_at=installed_at)
    telemetry.report()

    restarted_sessions = sessionmaker(bind=engine)
    monkeypatch.setattr(
        telemetry, "get_optional_session_local", lambda: restarted_sessions
    )
    telemetry.report()
    assert [event["event"] for event in requests] == ["install", "heartbeat"]
    assert datetime.fromisoformat(requests[0]["installed_at"]) == installed_at

    instance_id = requests[0]["instance_id"]
    assert UUID(instance_id).version == 4
    clock.current += timedelta(days=1)
    telemetry.report()
    telemetry.report()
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
    telemetry.report()
    assert [event["event"] for event in requests] == ["install", "heartbeat"]
    telemetry.report()
    assert len(requests) == 2

    restarted_sessions = sessionmaker(bind=engine)
    monkeypatch.setattr(
        telemetry, "get_optional_session_local", lambda: restarted_sessions
    )
    monkeypatch.setattr(telemetry, "version", lambda _: "1.2.4")
    clock.current += timedelta(minutes=5)
    telemetry.report()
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
    telemetry.report()

    assert [event["event"] for event in requests] == ["install", "heartbeat"]
    assert all("installed_at" not in event for event in requests)


def test_nightly_version_is_accepted_by_receiver_schema(monkeypatch):
    monkeypatch.setattr(telemetry, "version", lambda _: "0.0.dev20261203")
    assert telemetry._release_version() == "0.0.0.dev20261203"
