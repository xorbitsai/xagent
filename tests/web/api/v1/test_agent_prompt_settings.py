"""``PATCH /v1/agents/{agent_id}`` for ``suggested_prompts`` and
``prompt_context_fields``.

Both fields are replaced as a whole and written through the versioned write
with the key as actor. A value equal to the stored one is neither checked nor
written. The ``suggested_prompts`` limits apply only to what a request adds,
measured against the stored list as GET returns it.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest

from xagent.web.models.agent import Agent
from xagent.web.models.agent_version import AgentVersion

from ..conftest import _direct_db_session, client
from .test_agent_update import UPDATE_LOG, Holder, _patch, _row, _seed, _update_records
from .test_management import _bearer

pytestmark = pytest.mark.usefixtures("_test_db")

_FIELD_A = [{"name": "order_id", "max_length": 50, "description": "The order"}]
_FIELD_B = [{"name": "region", "max_length": 20, "description": None}]

# (field, stored value, a different value)
_FIELD_CASES = [
    pytest.param("suggested_prompts", ["a", "b"], ["c"], id="suggested_prompts"),
    pytest.param("prompt_context_fields", _FIELD_A, _FIELD_B, id="prompt_context"),
]


def _version_count(agent_id: int) -> int:
    db = _direct_db_session()
    try:
        return db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id).count()
    finally:
        db.close()


def _last_version_actor(agent_id: int) -> str:
    db = _direct_db_session()
    try:
        row = (
            db.query(AgentVersion)
            .filter(AgentVersion.agent_id == agent_id)
            .order_by(AgentVersion.id.desc())
            .first()
        )
        assert row is not None
        return str(row.actor_kind)
    finally:
        db.close()


def _set_column(agent_id: int, **columns: Any) -> None:
    db = _direct_db_session()
    try:
        agent = db.get(Agent, agent_id)
        for name, value in columns.items():
            setattr(agent, name, value)
        db.commit()
    finally:
        db.close()


@pytest.mark.parametrize(("field", "stored", "new"), _FIELD_CASES)
def test_patch_agent_settings_roundtrip(field, stored, new):
    holder = Holder()
    agent_id = _seed(holder.user_id, **{field: stored})
    # The first versioned write also records the baseline version, so make it
    # first and count only the write under test.
    assert _patch(holder, agent_id, {"description": "warm-up"}).status_code == 200
    before = _version_count(agent_id)

    resp = _patch(holder, agent_id, {field: new})

    assert resp.status_code == 200, resp.text
    assert resp.json()[field] == new
    got = _patch(holder, agent_id, {})
    assert got.json()[field] == new
    assert _version_count(agent_id) == before + 1
    assert _last_version_actor(agent_id) == "api_key"


@pytest.mark.parametrize(("field", "stored", "new"), _FIELD_CASES)
def test_patch_agent_settings_noop(caplog, field, stored, new):
    holder = Holder()
    agent_id = _seed(holder.user_id, **{field: stored})
    row_before = _row(agent_id)
    versions = _version_count(agent_id)

    with caplog.at_level(logging.INFO):
        resp = _patch(holder, agent_id, {field: stored})

    assert resp.status_code == 200, resp.text
    assert _row(agent_id) == row_before
    assert _version_count(agent_id) == versions
    assert _update_records(caplog) == []
    assert UPDATE_LOG not in "\n".join(r.getMessage() for r in caplog.records)


_LONG_STORED = [f"p{i}" for i in range(25)]
_OVER_STORED = [f"p{i}" for i in range(21)]
_COUNT = "can have at most 20 entries"
_ITEM = "must be 1 to 500 characters long and not only whitespace"
# (id, stored list, request, status, stored list afterwards or None = unchanged,
#  message fragment for 400)
_LIMIT_CASES = [
    ("21-sent-back", _OVER_STORED, _OVER_STORED, 200, None, None),
    ("empty-entry-sent-back", ["a", "", "b"], ["a", "", "b"], 200, None, None),
    (
        "25-change-one",
        _LONG_STORED,
        [*_LONG_STORED[:-1], "changed"],
        200,
        [*_LONG_STORED[:-1], "changed"],
        None,
    ),
    ("3-to-21", ["a", "b", "c"], [f"n{i}" for i in range(21)], 400, None, _COUNT),
    (
        "3-to-20",
        ["a", "b", "c"],
        [f"n{i}" for i in range(20)],
        200,
        [f"n{i}" for i in range(20)],
        None,
    ),
    ("25-to-26", _LONG_STORED, [*_LONG_STORED, "n"], 400, None, _COUNT),
    ("none-sent-as-empty", None, [], 200, None, None),
    ("new-empty", ["a"], ["a", ""], 400, None, _ITEM),
    ("new-whitespace", ["a"], ["a", "   "], 400, None, _ITEM),
    ("new-501-chars", ["a"], ["a", "x" * 501], 400, None, _ITEM),
    ("new-padded-501", ["a"], ["a", " " + "x" * 500], 400, None, _ITEM),
    ("new-10000-chars", ["a"], ["a", "x" * 10_000], 400, None, _ITEM),
    ("new-500-chars", ["a"], ["a", "x" * 500], 200, ["a", "x" * 500], None),
    ("new-padded", ["a"], ["a", " x "], 200, ["a", " x "], None),
    ("whitespace-sent-back", ["a", "  "], ["a", "  "], 200, None, None),
    ("copied-bad-entry", [""], ["", ""], 400, None, _ITEM),
    ("copied-bad-entry-dropped", ["", "a"], ["a"], 200, ["a"], None),
    ("stored-none", None, ["a"], 200, ["a"], None),
    ("stored-not-a-list", "oops", ["a"], 200, ["a"], None),
]


@pytest.mark.parametrize(
    ("stored", "request_list", "status", "after", "fragment"),
    [row[1:] for row in _LIMIT_CASES],
    ids=[row[0] for row in _LIMIT_CASES],
)
def test_patch_list_limit_applies_to_changed_value_only(
    stored, request_list, status, after, fragment
):
    holder = Holder()
    agent_id = _seed(holder.user_id, name="mine")
    _set_column(agent_id, suggested_prompts=stored)
    before = _row(agent_id)
    versions = _version_count(agent_id)

    resp = _patch(
        holder, agent_id, {"name": "renamed", "suggested_prompts": request_list}
    )

    assert resp.status_code == status, resp.text
    if status == 400:
        assert resp.json()["error"]["code"] == "invalid_input"
        assert "suggested_prompts" in resp.json()["error"]["message"]
        assert fragment in resp.json()["error"]["message"]
        # Nothing is written, the rename sent in the same request included.
        assert _row(agent_id) == before
        assert _version_count(agent_id) == versions
    elif after is None:
        # Only the rename is written; the list is as stored.
        assert _row(agent_id)["suggested_prompts"] == before["suggested_prompts"]
        assert _row(agent_id)["name"] == "renamed"
    else:
        assert resp.json()["suggested_prompts"] == after
        assert _row(agent_id)["name"] == "renamed"


def test_patch_prompt_context_fields_stores_every_key():
    holder = Holder()
    agent_id = _seed(holder.user_id)

    resp = _patch(
        holder,
        agent_id,
        {"prompt_context_fields": [{"name": "order_id", "max_length": 5}]},
    )

    assert resp.status_code == 200, resp.text
    # Stored as POST /v1/agents and the web app store it: an unset key is
    # written with its default rather than left out.
    db = _direct_db_session()
    try:
        stored = db.get(Agent, agent_id).prompt_context_fields
    finally:
        db.close()
    assert stored == [{"name": "order_id", "max_length": 5, "description": None}]


def test_patch_checks_suggested_prompts_before_the_name():
    holder = Holder()
    _seed(holder.user_id, name="taken")
    agent_id = _seed(holder.user_id, name="mine", suggested_prompts=["a"])
    before = _row(agent_id)

    resp = _patch(holder, agent_id, {"name": "taken", "suggested_prompts": ["a", ""]})

    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["message"] == (
        "A new entry of suggested_prompts must be 1 to 500 characters long and "
        "not only whitespace."
    )
    assert _row(agent_id) == before


# Stored values GET /v1/agents/{agent_id} reads differently from the raw column.
_GET_NORMALIZED = [
    pytest.param(
        [repr([f"q{i}" for i in range(25)])],
        [f"q{i}" for i in range(25)],
        id="one-entry-holding-25",
    ),
    pytest.param([repr(["", "a"])], ["", "a"], id="one-entry-holding-an-empty"),
    pytest.param(
        json.dumps([f"q{i}" for i in range(21)]),
        [f"q{i}" for i in range(21)],
        id="json-string-of-21",
    ),
    pytest.param([1] * 25, ["1"] * 25, id="25-non-strings"),
]


@pytest.mark.parametrize(("stored", "as_get_returns"), _GET_NORMALIZED)
def test_suggested_prompts_as_get_returns_them_can_be_sent_back(stored, as_get_returns):
    holder = Holder()
    agent_id = _seed(holder.user_id)
    _set_column(agent_id, suggested_prompts=stored)
    got = client.get(f"/v1/agents/{agent_id}", headers=_bearer(holder.key))
    assert got.json()["suggested_prompts"] == as_get_returns

    resp = _patch(holder, agent_id, {"suggested_prompts": as_get_returns})

    assert resp.status_code == 200, resp.text
    assert resp.json()["suggested_prompts"] == as_get_returns
    # Written once in the shape GET shows; sending it back again writes nothing.
    assert _row(agent_id)["suggested_prompts"] == as_get_returns
    versions = _version_count(agent_id)
    again = _patch(holder, agent_id, {"suggested_prompts": as_get_returns})
    assert again.status_code == 200
    assert _version_count(agent_id) == versions


def test_prompt_context_description_equal_after_normalizing_writes_nothing(caplog):
    holder = Holder()
    stored = [{"name": "tier", "max_length": 20, "description": "Customer tier"}]
    agent_id = _seed(holder.user_id, prompt_context_fields=stored)
    row_before = _row(agent_id)
    versions = _version_count(agent_id)

    with caplog.at_level(logging.INFO):
        resp = _patch(
            holder,
            agent_id,
            {
                "prompt_context_fields": [
                    {
                        "name": "tier",
                        "max_length": 20,
                        "description": "  Customer tier  ",
                    }
                ]
            },
        )

    assert resp.status_code == 200, resp.text
    assert resp.json()["prompt_context_fields"] == stored
    assert _row(agent_id) == row_before
    assert _version_count(agent_id) == versions
    assert _update_records(caplog) == []
