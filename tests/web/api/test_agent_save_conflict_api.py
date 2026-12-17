"""Saving an agent over the API with ``base_version_no``: ``PUT /api/agents/{id}``.

The rule is the rollback's (``check_base_version``): a version newer than the
base, other than an ``initial`` one, refuses the save with 409. A save that,
applied to the base version, gives the agent's current content is accepted
anyway (see ``test_agent_save_resend_api.py``).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from sqlalchemy import text

from xagent.web.services import agent_team_scope
from xagent.web.services.hot_path_cache import (
    InMemoryTTLCache,
    cache_get,
    cache_set,
    set_cache_backend_for_testing,
)
from xagent.web.services.workforce_access import WorkforcePolicy, set_workforce_policy

from .conftest import _admin_headers, _direct_db_session, _register_second_user, client

pytestmark = pytest.mark.usefixtures("_test_db")

CONFLICT_BODY = {
    "code": "version_conflict",
    "message": "The agent's latest version is not base_version_no.",
}


@pytest.fixture(autouse=True)
def _reset_policy_and_scope() -> Iterator[None]:
    set_workforce_policy(WorkforcePolicy())
    agent_team_scope.set_agent_team_scope_hook(None)
    yield
    set_workforce_policy(WorkforcePolicy())
    agent_team_scope.set_agent_team_scope_hook(None)


def _create(headers: dict[str, str]) -> int:
    response = client.post(
        "/api/agents", headers=headers, json={"name": "Agent", "instructions": "v1"}
    )
    assert response.status_code == 200, response.text
    return int(response.json()["id"])


def _put(headers: dict[str, str], agent_id: int, **fields: Any) -> Any:
    return client.put(f"/api/agents/{agent_id}", headers=headers, json=fields)


def _versions(headers: dict[str, str], agent_id: int) -> list[tuple[int, str]]:
    response = client.get(f"/api/agents/{agent_id}/versions", headers=headers)
    assert response.status_code == 200, response.text
    items = [(int(v["version_no"]), v["kind"]) for v in response.json()["items"]]
    return sorted(items)


def _detail(headers: dict[str, str], agent_id: int) -> dict[str, Any]:
    response = client.get(f"/api/agents/{agent_id}", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def _owner_with_agent(versions: int = 3) -> tuple[dict[str, str], int]:
    """An agent whose newest version is ``versions``."""
    _admin_headers()
    bob = _register_second_user("bob", "bobpass1")
    agent_id = _create(bob)
    for n in range(2, versions + 1):
        assert _put(bob, agent_id, instructions=f"v{n}").status_code == 200
    return bob, agent_id


def test_stale_save_is_409_with_the_newest_version_and_writes_nothing() -> None:
    bob, agent_id = _owner_with_agent(3)
    before = _versions(bob, agent_id)

    stale = _put(bob, agent_id, instructions="mine", base_version_no=2)

    assert stale.status_code == 409, stale.text
    assert stale.json()["detail"] == {**CONFLICT_BODY, "current_version_no": 3}
    assert _versions(bob, agent_id) == before
    assert _detail(bob, agent_id)["instructions"] == "v3"


def test_a_current_base_saves_and_the_response_carries_the_written_version() -> None:
    bob, agent_id = _owner_with_agent(3)

    saved = _put(bob, agent_id, instructions="mine", base_version_no=3)

    assert saved.status_code == 200, saved.text
    assert saved.json()["current_version_no"] == 4
    assert _versions(bob, agent_id)[-1] == (4, "save")


def test_the_editors_own_consecutive_saves_never_conflict() -> None:
    bob, agent_id = _owner_with_agent(2)
    base = _detail(bob, agent_id)["current_version_no"]

    for n in range(3):
        saved = _put(bob, agent_id, instructions=f"mine {n}", base_version_no=base)
        assert saved.status_code == 200, saved.text
        base = saved.json()["current_version_no"]

    assert base == 5


def test_a_save_after_the_editors_own_rollback_uses_the_rollback_version() -> None:
    bob, agent_id = _owner_with_agent(3)
    rolled = client.post(
        f"/api/agents/{agent_id}/rollback",
        headers=bob,
        json={"version_no": 1, "base_version_no": 3},
    )
    assert rolled.status_code == 200, rolled.text

    reloaded = _detail(bob, agent_id)["current_version_no"]
    assert reloaded == rolled.json()["version_no"]
    assert (
        _put(bob, agent_id, instructions="x", base_version_no=reloaded).status_code
        == 200
    )


def test_a_save_after_someone_rolled_back_elsewhere_is_409() -> None:
    bob, agent_id = _owner_with_agent(3)
    loaded_base = _detail(bob, agent_id)["current_version_no"]
    rolled = client.post(
        f"/api/agents/{agent_id}/rollback", headers=bob, json={"version_no": 1}
    )
    assert rolled.status_code == 200, rolled.text

    stale = _put(bob, agent_id, instructions="mine", base_version_no=loaded_base)

    assert stale.status_code == 409, stale.text


@pytest.mark.parametrize("action", ["publish", "unpublish"])
def test_publishing_does_not_make_the_open_editor_stale(action: str) -> None:
    bob, agent_id = _owner_with_agent(2)
    if action == "unpublish":
        assert (
            client.post(f"/api/agents/{agent_id}/publish", headers=bob).status_code
            == 200
        )
    base = _detail(bob, agent_id)["current_version_no"]

    changed = client.post(f"/api/agents/{agent_id}/{action}", headers=bob)
    assert changed.status_code == 200, changed.text

    assert (
        _put(bob, agent_id, instructions="mine", base_version_no=base).status_code
        == 200
    )


def test_an_initial_baseline_written_meanwhile_is_not_a_conflict() -> None:
    bob, agent_id = _owner_with_agent(1)
    db = _direct_db_session()
    try:
        db.execute(
            text("DELETE FROM agent_versions WHERE agent_id = :id"), {"id": agent_id}
        )
        db.execute(
            text("UPDATE agents SET widget_key = NULL WHERE id = :id"), {"id": agent_id}
        )
        db.commit()
    finally:
        db.close()
    assert _versions(bob, agent_id) == []
    # The page loaded the agent with no versions: base 0. Reading the widget
    # key meanwhile records the baseline.
    assert _detail(bob, agent_id)["current_version_no"] == 0
    assert (
        client.get(f"/api/agents/{agent_id}/widget-key", headers=bob).status_code == 200
    )
    assert _versions(bob, agent_id) == [(1, "initial")]

    saved = _put(bob, agent_id, instructions="mine", base_version_no=0)

    assert saved.status_code == 200, saved.text
    assert [kind for _, kind in _versions(bob, agent_id)] == ["initial", "save"]


def test_without_a_base_the_save_is_unchanged() -> None:
    bob, agent_id = _owner_with_agent(3)

    saved = _put(bob, agent_id, instructions="mine")

    assert saved.status_code == 200, saved.text
    assert saved.json()["current_version_no"] == 4


def test_the_base_is_checked_after_ownership_and_before_the_other_checks() -> None:
    bob, agent_id = _owner_with_agent(3)
    dave = _register_second_user("dave", "davepass1")
    missing_kb = {"knowledge_bases": ["no_such_collection"]}

    outsider = _put(dave, agent_id, instructions="x", base_version_no=1)
    stale_with_bad_kb = _put(bob, agent_id, base_version_no=1, **missing_kb)
    current_with_bad_kb = _put(bob, agent_id, base_version_no=3, **missing_kb)

    assert outsider.status_code == 404
    assert "current_version_no" not in outsider.text
    assert stale_with_bad_kb.status_code == 409
    assert current_with_bad_kb.status_code == 400


@pytest.mark.parametrize("base", [-1, "3", 3.5, True, 2**31])
def test_save_base_version_no_is_validated(base: Any) -> None:
    bob, agent_id = _owner_with_agent(2)
    before = _versions(bob, agent_id)

    response = _put(bob, agent_id, instructions="x", base_version_no=base)

    assert response.status_code == 422, response.text
    assert _versions(bob, agent_id) == before


def test_a_save_that_writes_nothing_answers_the_checked_number() -> None:
    bob, agent_id = _owner_with_agent(3)

    response = _put(bob, agent_id, base_version_no=3)

    assert response.status_code == 200, response.text
    assert response.json()["current_version_no"] == 3
    assert len(_versions(bob, agent_id)) == 3


@pytest.mark.parametrize("cached_number", [3, 4])
def test_a_cached_detail_is_never_what_the_editor_loads(cached_number: int) -> None:
    """An instance of an earlier release, still running during an upgrade, can
    cache content older than the number stored with it, or store an entry after
    the conflict cleared it. The editor loads the database's content either
    way, so its next save restores nothing."""
    bob, agent_id = _owner_with_agent(3)
    old_detail = _detail(bob, agent_id)
    assert _put(bob, agent_id, instructions="other").status_code == 200
    entry = {**old_detail, "current_version_no": cached_number}
    key = f"agent:detail:{old_detail['user_id']}:{agent_id}"
    set_cache_backend_for_testing(InMemoryTTLCache())
    try:
        cache_set(key, entry)
        stale = _put(bob, agent_id, instructions="mine", base_version_no=3)
        assert stale.status_code == 409, stale.text
        assert cache_get(key) is None

        cache_set(key, entry)
        loaded = _detail(bob, agent_id)
        assert cache_get(key) == entry  # reading stores nothing either
        saved = _put(
            bob,
            agent_id,
            instructions=loaded["instructions"],
            suggested_prompts=["mine"],
            base_version_no=loaded["current_version_no"],
        )

        assert saved.status_code == 200, saved.text
        assert saved.json()["instructions"] == "other"
    finally:
        set_cache_backend_for_testing(None)


@pytest.mark.parametrize("team_id", [None, 42])
def test_a_refused_save_drops_only_the_callers_own_cached_detail(
    monkeypatch: pytest.MonkeyPatch, team_id: int | None
) -> None:
    bob, agent_id = _owner_with_agent(3)
    user_id = int(_detail(bob, agent_id)["user_id"])
    if team_id is None:
        own = [f"agent:detail:{user_id}:{agent_id}"]
        kept = [f"agent:list:{user_id}", f"agent:detail:{user_id}:{agent_id + 1}"]
    else:
        agent_team_scope.set_agent_team_scope_hook(
            lambda _db, _user_id: agent_team_scope.AgentTeamScope(
                team_id=team_id, is_team_admin=False
            )
        )
        prefix = f"agent:detail:team:{team_id}"
        own = [f"{prefix}:{user_id}:{role}:{agent_id}" for role in ("a", "m")]
        kept = [
            f"agent:list:team:{team_id}:{user_id}:m",
            f"agent:list:team:{team_id}:{user_id + 1}:m",
            f"{prefix}:{user_id}:m:{agent_id + 1}",
            f"{prefix}:{user_id + 1}:m:{agent_id}",
        ]
    cache = InMemoryTTLCache()
    scanned: list[str] = []
    monkeypatch.setattr(cache, "delete_prefix", scanned.append)
    set_cache_backend_for_testing(cache)
    try:
        for key in own + kept:
            cache_set(key, {"hit": True})

        stale = _put(bob, agent_id, instructions="mine", base_version_no=2)

        assert stale.status_code == 409, stale.text
        assert [key for key in own + kept if cache_get(key) is not None] == kept
        assert scanned == []
    finally:
        set_cache_backend_for_testing(None)


def test_detail_never_pairs_old_content_with_a_newer_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.web.services.agent_store import AgentStore

    bob, agent_id = _owner_with_agent(3)
    owner_id = int(_detail(bob, agent_id)["user_id"])
    original = AgentStore.get_owned_agent
    injected = {"done": False}

    def write_then_read(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not injected["done"]:
            injected["done"] = True
            self.update_agent_fields(owner_id, agent_id, {"instructions": "injected"})
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AgentStore, "get_owned_agent", write_then_read)

    detail = _detail(bob, agent_id)

    # The number was read first, so the newer row comes with the older number:
    # the next save is refused once, never an old row with a newer number.
    assert detail["instructions"] == "injected"
    assert detail["current_version_no"] == 3


@pytest.mark.parametrize("moment", ["commit", "invalidate"])
def test_save_response_carries_the_written_version_not_a_later_read(
    monkeypatch: pytest.MonkeyPatch, moment: str
) -> None:
    """Someone else commits right after the save's commit, before anything else
    reads the database, or after the saved row has been read back."""
    from sqlalchemy.orm import Session

    from xagent.web.services import agent_store
    from xagent.web.services.agent_store import AgentStore

    bob, agent_id = _owner_with_agent(3)
    owner_id = int(_detail(bob, agent_id)["user_id"])
    invalidate = agent_store.invalidate_agent_cache
    commit = Session.commit
    apply_change = agent_store.apply_agent_change
    state = {"applied": False, "done": False}

    def apply(*args: Any, **kwargs: Any) -> Any:
        result = apply_change(*args, **kwargs)
        state["applied"] = True
        return result

    def other_writer_once() -> None:
        if state["done"] or not state["applied"]:
            return
        state["done"] = True
        db = _direct_db_session()
        try:
            AgentStore(db).update_agent_fields(
                owner_id, agent_id, {"instructions": "other"}
            )
        finally:
            db.close()

    def commit_then_other_writer(self: Any) -> None:
        commit(self)
        other_writer_once()

    def other_writer_then_invalidate(*args: Any, **kwargs: Any) -> None:
        other_writer_once()
        invalidate(*args, **kwargs)

    monkeypatch.setattr(agent_store, "apply_agent_change", apply)
    if moment == "commit":
        monkeypatch.setattr(Session, "commit", commit_then_other_writer)
    else:
        monkeypatch.setattr(
            agent_store, "invalidate_agent_cache", other_writer_then_invalidate
        )

    saved = _put(bob, agent_id, instructions="mine", base_version_no=3)

    assert saved.status_code == 200, saved.text
    assert saved.json()["current_version_no"] == 4
    assert _versions(bob, agent_id)[-1][0] == 5


def test_the_write_decides_again_when_the_early_check_was_passed_by_a_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.web.services.agent_store import AgentStore

    bob, agent_id = _owner_with_agent(3)
    before = _versions(bob, agent_id)
    # Someone saved after the early check passed and before the row lock.
    monkeypatch.setattr(AgentStore, "check_save_base", lambda *_a, **_k: 3)

    stale = _put(bob, agent_id, instructions="mine", base_version_no=2)

    assert stale.status_code == 409, stale.text
    assert stale.json()["detail"]["current_version_no"] == 3
    assert _versions(bob, agent_id) == before


def test_a_stale_save_never_writes_the_avatar_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64

    from xagent.web.api import agents as agents_api

    bob, agent_id = _owner_with_agent(3)
    written: list[Any] = []
    monkeypatch.setattr(
        agents_api, "_write_logo", lambda *a, **k: written.append(a) or "x.png"
    )
    pixel = "data:image/png;base64," + base64.b64encode(b"pixel").decode()

    stale = _put(bob, agent_id, logo_base64=pixel, base_version_no=1)

    assert stale.status_code == 409, stale.text
    assert written == []
