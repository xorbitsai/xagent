"""``PATCH /v1/agents/{agent_id}`` for ``widget_enabled`` and
``allowed_domains``.

Neither field is versioned. ``allowed_domains`` is replaced as a whole; only an
entry the request adds is checked and stored normalized, measured against the
stored list as GET returns it. Turning the widget on gives an agent without an
embed key one.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from xagent.web.api import widget
from xagent.web.api.v1 import agents as v1_agents
from xagent.web.models.agent import Agent
from xagent.web.services.widget_domains import domain_allowed, origin_to_domain

from ..conftest import _direct_db_session, client
from .test_agent_prompt_settings import _set_column, _version_count
from .test_agent_update import UPDATE_LOG, Holder, _patch, _row, _seed, _update_records
from .test_management import _bearer

pytestmark = pytest.mark.usefixtures("_test_db")

_BAD_ENTRY = "must be * or a host name with an optional port"


def _logged_fields(caplog: pytest.LogCaptureFixture) -> str:
    return " ".join(r.getMessage() for r in _update_records(caplog))


def _stored_domains(agent_id: int) -> Any:
    return _row(agent_id)["allowed_domains"]


def _widget_key(agent_id: int) -> str | None:
    db = _direct_db_session()
    try:
        agent = db.get(Agent, agent_id)
        assert agent is not None
        return agent.widget_key
    finally:
        db.close()


@pytest.mark.parametrize(
    ("field", "stored", "new"),
    [
        pytest.param("widget_enabled", True, False, id="widget_enabled"),
        pytest.param("allowed_domains", ["a.com"], ["b.com"], id="allowed_domains"),
    ],
)
def test_patch_widget_settings_roundtrip(caplog, field, stored, new):
    holder = Holder()
    agent_id = _seed(holder.user_id, **{field: stored})
    # The first versioned write also records the baseline version, so make it
    # first and count only the write under test.
    assert _patch(holder, agent_id, {"description": "warm-up"}).status_code == 200
    before = _version_count(agent_id)

    with caplog.at_level(logging.INFO):
        resp = _patch(holder, agent_id, {field: new})

    assert resp.status_code == 200, resp.text
    assert resp.json()[field] == new
    assert _patch(holder, agent_id, {}).json()[field] == new
    # Neither field is versioned.
    assert _version_count(agent_id) == before
    logged = _logged_fields(caplog)
    assert UPDATE_LOG in logged
    assert f"fields={field}" in logged


@pytest.mark.parametrize(
    ("columns", "body"),
    [
        pytest.param(
            {"widget_enabled": True, "widget_key": "k0"},
            {"widget_enabled": True},
            id="widget_enabled",
        ),
        pytest.param(
            {"allowed_domains": ["https://a.com"]},
            {"allowed_domains": ["https://a.com"]},
            id="allowed_domains",
        ),
    ],
)
def test_patch_widget_settings_noop(caplog, columns, body):
    holder = Holder()
    agent_id = _seed(holder.user_id, **columns)
    row_before = _row(agent_id)

    with caplog.at_level(logging.INFO):
        resp = _patch(holder, agent_id, body)

    assert resp.status_code == 200, resp.text
    assert _row(agent_id) == row_before
    assert _update_records(caplog) == []


_OVER_STORED = [f"h{i}.com" for i in range(101)]
# (id, stored column value, what GET returns for it)
_GET_NORMALIZED = [
    pytest.param(
        ['["https://a.com", "b.com"]'],
        ["https://a.com", "b.com"],
        id="one-entry-holding-a-bad-one",
    ),
    pytest.param(_OVER_STORED, _OVER_STORED, id="101-entries"),
    pytest.param(["https://a.com"], ["https://a.com"], id="not-a-host-name"),
]


@pytest.mark.parametrize(("stored", "as_get_returns"), _GET_NORMALIZED)
def test_allowed_domains_sent_back_as_get_returns_them(stored, as_get_returns):
    holder = Holder()
    agent_id = _seed(holder.user_id)
    _set_column(agent_id, allowed_domains=stored)
    got = client.get(f"/v1/agents/{agent_id}", headers=_bearer(holder.key))
    assert got.json()["allowed_domains"] == as_get_returns

    resp = _patch(holder, agent_id, {"allowed_domains": as_get_returns})

    assert resp.status_code == 200, resp.text
    assert resp.json()["allowed_domains"] == as_get_returns
    # Written once in the shape GET shows; sending it back again writes nothing.
    assert _stored_domains(agent_id) == as_get_returns
    row_before = _row(agent_id)
    again = _patch(holder, agent_id, {"allowed_domains": as_get_returns})
    assert again.status_code == 200
    assert _row(agent_id) == row_before


_COUNT = "can have at most 100 entries"
_HUNDRED = [f"n{i}.com" for i in range(100)]
# (id, stored list, request, status, stored list afterwards or None = unchanged,
#  message fragment for 400)
_LIMIT_CASES = [
    (
        "add-valid-next-to-old-bad",
        ["https://a.com"],
        ["https://a.com", "b.com"],
        200,
        ["https://a.com", "b.com"],
        None,
    ),
    (
        "add-bad-next-to-old-bad",
        ["https://a.com"],
        ["https://a.com", "https://b.com"],
        400,
        None,
        _BAD_ENTRY,
    ),
    (
        "old-bad-sent-twice",
        ["https://a.com"],
        ["https://a.com", "https://a.com"],
        400,
        None,
        "allowed_domains[1]",
    ),
    (
        "3-to-101",
        ["a.com", "b.com", "c.com"],
        [f"n{i}.com" for i in range(101)],
        400,
        None,
        _COUNT,
    ),
    (
        "101-change-one",
        _OVER_STORED,
        [*_OVER_STORED[:-1], "changed.com"],
        200,
        [*_OVER_STORED[:-1], "changed.com"],
        None,
    ),
    ("101-to-102", _OVER_STORED, [*_OVER_STORED, "n.com"], 400, None, _COUNT),
    # Each new entry is checked before the length of the list.
    (
        "bad-entry-in-101",
        [],
        ["https://x.com", *(f"n{i}.com" for i in range(100))],
        400,
        None,
        "allowed_domains[0] ",
    ),
    ("exactly-100", ["a.com"], _HUNDRED, 200, _HUNDRED, None),
]


@pytest.mark.parametrize(
    ("stored", "request_list", "status", "after", "fragment"),
    [row[1:] for row in _LIMIT_CASES],
    ids=[row[0] for row in _LIMIT_CASES],
)
def test_allowed_domains_limits(stored, request_list, status, after, fragment):
    holder = Holder()
    agent_id = _seed(holder.user_id, name="mine")
    _set_column(agent_id, allowed_domains=stored)
    before = _row(agent_id)

    resp = _patch(
        holder, agent_id, {"name": "renamed", "allowed_domains": request_list}
    )

    assert resp.status_code == status, resp.text
    if status == 400:
        assert resp.json()["error"]["code"] == "invalid_input"
        assert fragment in resp.json()["error"]["message"]
        # Nothing is written, the rename sent in the same request included.
        assert _row(agent_id) == before
    else:
        assert resp.json()["allowed_domains"] == after
        assert _stored_domains(agent_id) == after
        assert _row(agent_id)["name"] == "renamed"


@pytest.mark.parametrize(
    "bad",
    [
        "https://a.com",
        "a.com/path",
        "a..com",
        "-a.com",
        "a.com:123456",
        "   ",
        "",
        "a" * 254,
        "[1.2]",
        "null",
        "a.com:0",
        "a.com:65536",
        "a.com:99999",
        "a.com:080",
        "[:]",
        "[1.2:3]",
        "[::1]:0",
        "[::ffff:1.2.3.4]",
        "[::ffff:102:304]",
        "[::1.2.3.4]",
        "[fe80::1%eth0]",
        "1.2.3",
        "127.1",
        "01.2.3.4",
        "999.1.1.1",
        "a.1",
        "0x7f.0.0.1",
        "0x7f",
        " " * 249 + "a.com",
        "\u3000" * 249 + "a.com",
    ],
    ids=[
        "scheme",
        "path",
        "empty-label",
        "leading-hyphen",
        "port-6-digits",
        "whitespace",
        "empty",
        "254-chars",
        "brackets-without-colon",
        "null",
        "port-0",
        "port-65536",
        "port-99999",
        "port-leading-zero",
        "ipv6-colon-only",
        "ipv6-dotted-invalid",
        "ipv6-port-0",
        "ipv4-mapped-dotted",
        "ipv4-mapped-hex",
        "ipv4-tail-dotted",
        "ipv6-zone",
        "numeric-host-3-parts",
        "numeric-host-2-parts",
        "numeric-host-leading-zero",
        "numeric-host-octet-over-255",
        "numeric-last-label",
        "numeric-host-hex",
        "numeric-host-hex-last-label",
        "254-chars-with-padding",
        "254-chars-with-ideographic-padding",
    ],
)
def test_allowed_domains_rejects_bad_new_entry(bad):
    holder = Holder()
    agent_id = _seed(holder.user_id, name="mine", allowed_domains=["old.com"])
    before = _row(agent_id)

    resp = _patch(
        holder,
        agent_id,
        {"name": "renamed", "allowed_domains": ["old.com", "ok.com", bad]},
    )

    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["code"] == "invalid_input"
    assert resp.json()["error"]["message"].startswith("allowed_domains[2] ")
    assert _BAD_ENTRY in resp.json()["error"]["message"]
    assert _row(agent_id) == before


@pytest.mark.parametrize(
    ("sent", "stored", "origin"),
    [
        pytest.param(" Example.COM ", "example.com", "example.com", id="case-space"),
        pytest.param(
            " " * 124 + "a.com" + " " * 124, "a.com", "a.com", id="253-chars-padded"
        ),
        pytest.param("*", "*", "anything.org", id="star"),
        pytest.param("localhost:3000", "localhost:3000", "localhost:3000", id="port"),
        pytest.param("[::1]:8080", "[::1]:8080", "[::1]:8080", id="ipv6"),
    ],
)
def test_allowed_domains_normalizes(sent, stored, origin):
    holder = Holder()
    agent_id = _seed(holder.user_id)

    resp = _patch(holder, agent_id, {"allowed_domains": [sent]})

    assert resp.status_code == 200, resp.text
    assert _stored_domains(agent_id) == [stored]
    # Matching treats the entry the same before and after normalizing.
    assert domain_allowed(origin, [sent]) is True
    assert domain_allowed(origin, [stored]) is True


@pytest.mark.parametrize(
    ("sent", "stored", "browser_origin"),
    [
        pytest.param(
            "[2001:DB8:0::1]", "[2001:db8::1]", "https://[2001:db8::1]", id="ipv6-short"
        ),
        pytest.param(
            "[2001:0db8:0000:0000:0000:0000:0000:0001]:8443",
            "[2001:db8::1]:8443",
            "https://[2001:db8::1]:8443",
            id="ipv6-full-port",
        ),
        pytest.param("a.com:443", "a.com:443", "http://a.com:443", id="http-on-443"),
        pytest.param("a.com:80", "a.com:80", "https://a.com:80", id="https-on-80"),
        pytest.param("localhost", "localhost", "http://localhost", id="localhost"),
        pytest.param("1.2.3.4", "1.2.3.4", "http://1.2.3.4", id="ipv4"),
        pytest.param(
            "127.0.0.1:8080", "127.0.0.1:8080", "http://127.0.0.1:8080", id="ipv4-port"
        ),
        pytest.param("a.0xg", "a.0xg", "http://a.0xg", id="hex-like-last-label"),
    ],
)
def test_allowed_domains_stores_the_form_a_browser_sends(sent, stored, browser_origin):
    holder = Holder()
    agent_id = _seed(holder.user_id)

    resp = _patch(holder, agent_id, {"allowed_domains": [sent]})

    assert resp.status_code == 200, resp.text
    assert _stored_domains(agent_id) == [stored]
    # The Origin header as a browser writes it matches the stored entry.
    assert domain_allowed(origin_to_domain(browser_origin), [stored]) is True


def test_clearing_allowed_domains_stores_an_empty_list():
    holder = Holder()
    agent_id = _seed(holder.user_id, allowed_domains=["a.com"])

    resp = _patch(holder, agent_id, {"allowed_domains": []})

    assert resp.status_code == 200, resp.text
    assert _stored_domains(agent_id) == []
    # An empty list, not null, is what lets a ticket bound to a signed
    # visitor through; null would deny it.
    db = _direct_db_session()
    try:
        agent = db.get(Agent, agent_id)
        assert agent is not None
        widget._require_agent_embed_origin(agent, "a.com", assigned_guest=True)
    finally:
        db.close()


def test_bad_domain_message_states_the_length_limit(monkeypatch):
    monkeypatch.setattr(v1_agents, "V1_AGENT_ALLOWED_DOMAIN_MAX_CHARS", 7)
    holder = Holder()
    agent_id = _seed(holder.user_id)

    resp = _patch(holder, agent_id, {"allowed_domains": ["https://a.com"]})

    assert resp.status_code == 400, resp.text
    assert (
        "at most 7 characters as sent, whitespace included"
        in resp.json()["error"]["message"]
    )


def test_allowed_domains_equal_after_normalizing_writes_nothing(caplog):
    holder = Holder()
    agent_id = _seed(holder.user_id, allowed_domains=["a.com"])
    row_before = _row(agent_id)

    with caplog.at_level(logging.INFO):
        resp = _patch(holder, agent_id, {"allowed_domains": ["A.com"]})

    assert resp.status_code == 200, resp.text
    assert resp.json()["allowed_domains"] == ["a.com"]
    assert _row(agent_id) == row_before
    assert _update_records(caplog) == []


@pytest.mark.parametrize(
    ("enabled", "key", "sent", "key_after"),
    [
        pytest.param(False, None, True, "NEW", id="off-to-on-no-key"),
        pytest.param(False, "k0", True, "k0", id="off-to-on-has-key"),
        pytest.param(True, "k0", False, "k0", id="on-to-off"),
        pytest.param(True, None, True, "NEW", id="on-no-key-sent-true"),
        pytest.param(True, None, False, None, id="on-no-key-sent-false"),
    ],
)
def test_patch_widget_enabled_key_heal(enabled, key, sent, key_after):
    holder = Holder()
    agent_id = _seed(holder.user_id, widget_enabled=enabled, widget_key=key)

    resp = _patch(holder, agent_id, {"widget_enabled": sent})

    assert resp.status_code == 200, resp.text
    assert resp.json()["widget_enabled"] is sent
    after = _widget_key(agent_id)
    if key_after == "NEW":
        assert after
        assert after != key
    else:
        assert after == key_after


def test_patch_checks_allowed_domains_before_the_name():
    holder = Holder()
    _seed(holder.user_id, name="taken")
    agent_id = _seed(holder.user_id, name="mine")
    before = _row(agent_id)

    resp = _patch(
        holder, agent_id, {"name": "taken", "allowed_domains": ["https://b.com"]}
    )

    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["message"].startswith("allowed_domains[0] ")
    assert _row(agent_id) == before


def test_empty_allowed_domains_and_signed_visitor():
    agent = SimpleNamespace(id=1, allowed_domains=[])

    # An empty list does not stop a signed visitor ticket, which is what the
    # field description says; any other visitor is refused.
    widget._require_agent_embed_origin(agent, "a.com", assigned_guest=True)
    with pytest.raises(HTTPException) as refused:
        widget._require_agent_embed_origin(agent, "a.com", assigned_guest=False)
    assert refused.value.status_code == 403


def test_refused_domains_write_no_widget_key():
    holder = Holder()
    agent_id = _seed(holder.user_id, widget_enabled=False, widget_key=None)
    before = _row(agent_id)

    resp = _patch(
        holder, agent_id, {"widget_enabled": True, "allowed_domains": ["https://a.com"]}
    )

    assert resp.status_code == 400, resp.text
    assert _row(agent_id) == before
    assert _widget_key(agent_id) is None
