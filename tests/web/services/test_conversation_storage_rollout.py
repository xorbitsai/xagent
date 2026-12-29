from __future__ import annotations

import logging
from functools import partial

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from xagent.web.models.system_setting import SystemSetting
from xagent.web.services import conversation_storage_rollout as csr
from xagent.web.services import ops_signals
from xagent.web.services.ops_signals import EXECUTION_EVENTS_UNOBSERVED

ENTRIES = "XAGENT_EXECUTION_EVENT_STORAGE_ENTRIES"
USER_IDS = "XAGENT_EXECUTION_EVENT_STORAGE_USER_IDS"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(ENTRIES, raising=False)
    monkeypatch.delenv(USER_IDS, raising=False)
    ops_signals.clear_degradation(EXECUTION_EVENTS_UNOBSERVED)
    yield
    ops_signals.clear_degradation(EXECUTION_EVENTS_UNOBSERVED)


@pytest.fixture
def db():
    engine = sa.create_engine("sqlite://")
    SystemSetting.__table__.create(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def test_empty_config_is_all_v1(db):
    policy = csr.load_conversation_storage_policy()
    assert policy.entries == frozenset()
    assert policy.owner_user_ids is None
    for entry in csr.STORAGE_ENTRIES:
        assert (
            csr.new_task_conversation_storage_version(db, entry=entry, owner_user_id=1)
            == 1
        )


def test_valid_policy_parses(monkeypatch):
    monkeypatch.setenv(ENTRIES, " SDK , trigger ")
    monkeypatch.setenv(USER_IDS, "3, 5")
    policy = csr.load_conversation_storage_policy()
    assert policy.entries == frozenset({"sdk", "trigger"})
    assert policy.owner_user_ids == frozenset({3, 5})


def test_unknown_entry_rejected(monkeypatch):
    monkeypatch.setenv(ENTRIES, "sdk,bogus")
    with pytest.raises(csr.ConversationStorageConfigError, match="bogus"):
        csr.load_conversation_storage_policy()


def test_duplicate_entry_cites_original_spelling(monkeypatch):
    monkeypatch.setenv(ENTRIES, "sdk,a2a,SDK")
    with pytest.raises(csr.ConversationStorageConfigError, match="Duplicate.*'sdk'"):
        csr.load_conversation_storage_policy()


@pytest.mark.parametrize(
    "value", ["abc", "0", "-1", "1,x", "1.5", "1_000", "+5", "\u0663"]
)
def test_invalid_user_ids_rejected(monkeypatch, value):
    monkeypatch.setenv(ENTRIES, "sdk")
    monkeypatch.setenv(USER_IDS, value)
    with pytest.raises(csr.ConversationStorageConfigError):
        csr.load_conversation_storage_policy()


def test_config_error_is_value_error():
    assert issubclass(csr.ConversationStorageConfigError, ValueError)


def test_selection_matrix(monkeypatch, db):
    select = partial(csr.new_task_conversation_storage_version, db)
    monkeypatch.setenv(ENTRIES, "sdk,workforce")
    assert select(entry="sdk", owner_user_id=1) == 2
    assert select(entry="a2a", owner_user_id=1) == 1

    # Allowlist.
    monkeypatch.setenv(USER_IDS, "7")
    assert select(entry="sdk", owner_user_id=7) == 2
    assert select(entry="sdk", owner_user_id=8) == 1
    monkeypatch.delenv(USER_IDS)

    # via is a conjunction with entry.
    assert select(entry="workforce", owner_user_id=1, via="sdk") == 2
    assert select(entry="workforce", owner_user_id=1, via="widget") == 1
    assert select(entry="workforce", owner_user_id=1, via=None) == 2
    monkeypatch.setenv(ENTRIES, "sdk")
    assert select(entry="workforce", owner_user_id=1, via="sdk") == 1


def test_selection_reads_env_every_call(monkeypatch, db):
    select = partial(csr.new_task_conversation_storage_version, db)
    assert select(entry="sdk", owner_user_id=1) == 1
    monkeypatch.setenv(ENTRIES, "sdk")
    assert select(entry="sdk", owner_user_id=1) == 2


def test_unknown_entry_or_via_is_value_error(monkeypatch, db):
    monkeypatch.setenv(ENTRIES, "sdk")
    with pytest.raises(ValueError):
        csr.new_task_conversation_storage_version(db, entry="nope", owner_user_id=1)
    with pytest.raises(ValueError):
        csr.new_task_conversation_storage_version(
            db, entry="sdk", owner_user_id=1, via="nope"
        )


def test_startup_logs_one_info_line(monkeypatch, caplog):
    monkeypatch.setenv(ENTRIES, "trigger,sdk")
    monkeypatch.setenv(USER_IDS, "1,2,3")
    with caplog.at_level(logging.INFO, logger=csr.logger.name):
        policy = csr.validate_conversation_storage_rollout_at_startup()
    assert policy.entries == frozenset({"sdk", "trigger"})
    lines = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert lines == [
        "Conversation storage rollout environment defaults: "
        "entries=['sdk', 'trigger'] owner_user_ids=3"
    ]


def test_startup_logs_all_when_no_allowlist(caplog):
    with caplog.at_level(logging.INFO, logger=csr.logger.name):
        csr.validate_conversation_storage_rollout_at_startup()
    assert "entries=[] owner_user_ids=all" in caplog.text


def test_startup_rejects_invalid_config(monkeypatch):
    monkeypatch.setenv(ENTRIES, "bogus")
    with pytest.raises(csr.ConversationStorageConfigError):
        csr.validate_conversation_storage_rollout_at_startup()


def test_unobserved_warns_and_registers(monkeypatch, caplog):
    sentinel = "https://secret-endpoint.invalid/otlp-sentinel"
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", sentinel)
    monkeypatch.setenv("XAGENT_OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", sentinel)
    monkeypatch.setenv(ENTRIES, "web_chat,sdk")
    # The user allowlist does not matter for the signal.
    monkeypatch.setenv(USER_IDS, "1")
    with caplog.at_level(logging.WARNING, logger=csr.logger.name):
        csr.report_unobserved_execution_events(telemetry_started=False)
    assert "sentinel" not in caplog.text
    assert "['sdk', 'web_chat']" in caplog.text
    assert ops_signals.active_degradations()[EXECUTION_EVENTS_UNOBSERVED] == (
        "entries=['sdk', 'web_chat']"
    )


def test_unobserved_silent_when_telemetry_started(monkeypatch, caplog):
    monkeypatch.setenv(ENTRIES, "sdk")
    with caplog.at_level(logging.WARNING, logger=csr.logger.name):
        csr.report_unobserved_execution_events(telemetry_started=True)
    assert caplog.text == ""
    assert EXECUTION_EVENTS_UNOBSERVED not in ops_signals.active_degradations()


def test_unobserved_silent_when_no_entries(caplog):
    with caplog.at_level(logging.WARNING, logger=csr.logger.name):
        csr.report_unobserved_execution_events(telemetry_started=False)
    assert caplog.text == ""
    assert EXECUTION_EVENTS_UNOBSERVED not in ops_signals.active_degradations()


@pytest.mark.parametrize("entries", ["", "web_chat"])
@pytest.mark.parametrize("started", [False, True])
def test_extension_rollout_telemetry(monkeypatch, caplog, entries, started):
    from types import SimpleNamespace

    from xagent.web.services import task_runtime

    provider = SimpleNamespace(prefer_execution_events=True)
    monkeypatch.setattr(
        task_runtime, "_registered_extension_items", lambda: (("test", provider),)
    )
    monkeypatch.setenv(ENTRIES, entries)
    with caplog.at_level(logging.WARNING, logger=csr.logger.name):
        csr.report_unobserved_execution_events(telemetry_started=started)
    if started:
        assert caplog.text == ""
        assert EXECUTION_EVENTS_UNOBSERVED not in ops_signals.active_degradations()
    else:
        entry = entries or "web_chat (extension only)"
        assert caplog.text.count("web_chat") == 1
        assert ops_signals.active_degradations()[EXECUTION_EVENTS_UNOBSERVED] == (
            f"entries={[entry]}"
        )


@pytest.mark.parametrize("percentage", [0, 1, 10, 50, 100])
def test_one_draw_per_new_task(db, monkeypatch, percentage):
    policy = csr.StorageRollout(enabled=True, percentages={"sdk": percentage})
    db.add(SystemSetting(key=csr.ROLLOUT_KEY, value=policy.model_dump_json()))
    db.commit()
    draws = iter(range(100))
    monkeypatch.setattr(csr, "randrange", lambda stop: next(draws))
    versions = [
        csr.new_task_conversation_storage_version(db, entry="sdk", owner_user_id=1)
        for _ in range(100)
    ]
    assert versions == [2] * percentage + [1] * (100 - percentage)


def test_database_policy_caps_composite_entries_and_enforces_owners(db, monkeypatch):
    monkeypatch.setenv(USER_IDS, "7")
    policy = csr.StorageRollout(enabled=True, percentages={"workforce": 50, "sdk": 10})
    db.add(SystemSetting(key=csr.ROLLOUT_KEY, value=policy.model_dump_json()))
    db.commit()
    select = partial(csr.new_task_conversation_storage_version, db, entry="workforce")
    draws = iter([9, 10])
    monkeypatch.setattr(csr, "randrange", lambda stop: next(draws))
    assert select(owner_user_id=8, via="sdk") == 1
    assert select(owner_user_id=7, via="widget") == 1
    assert select(owner_user_id=7, via="sdk") == 2
    assert select(owner_user_id=7, via="sdk") == 1


def test_live_activation_reports_decisions_and_missing_telemetry(db, monkeypatch):
    decisions = []
    monkeypatch.setattr(csr, "_warn_on_v2_use", False)
    monkeypatch.setattr(
        csr,
        "increment_counter",
        lambda name, *, attributes: decisions.append((name, attributes)),
    )
    csr.report_unobserved_execution_events(telemetry_started=False)
    select = partial(
        csr.new_task_conversation_storage_version, db, entry="sdk", owner_user_id=1
    )
    assert select() == 1
    assert EXECUTION_EVENTS_UNOBSERVED not in ops_signals.active_degradations()
    policy = csr.StorageRollout(enabled=True, percentages={"sdk": 100})
    db.add(SystemSetting(key=csr.ROLLOUT_KEY, value=policy.model_dump_json()))
    db.commit()
    assert select() == 2
    assert EXECUTION_EVENTS_UNOBSERVED in ops_signals.active_degradations()
    metric = "xagent.execution_event.rollout.decisions"
    assert decisions == [
        (metric, {"site": "sdk", "storage": "v1"}),
        (metric, {"site": "sdk", "storage": "v2"}),
    ]
