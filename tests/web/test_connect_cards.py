"""Chat connect-card display data on the built-in key-based catalog apps."""

from __future__ import annotations

from typing import Any

import pytest

from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app_rows
from xagent.web.connect_cards import CONNECT_CARDS
from xagent.web.mcp_apps import CatalogRow, _app_to_dict, classify_app_auth

_MAX_STEPS = 8
_MAX_STEP_CHARS = 400
_MAX_TEXT_CHARS = 200
_MAX_FIELDS = 12

# read_only_tools declared by the registry before connect cards existed: only
# Cosmos. A card must never add or remove one, because the allowlist applies
# to every connection of the app, including those made in Tools and apps.
_EXPECTED_READ_ONLY_TOOLS = {
    "cosmos": [
        "cosmos_list_databases",
        "cosmos_list_containers",
        "cosmos_query_container",
        "cosmos_read_item",
    ]
}


def _rows() -> list[dict[str, Any]]:
    return get_builtin_public_mcp_app_rows()


def _key_based(row: dict[str, Any]) -> bool:
    return classify_app_auth(row["transport"], row["launch_config"]) == "api_key"


def test_every_visible_key_based_app_has_a_card() -> None:
    missing = [
        row["app_id"]
        for row in _rows()
        if _key_based(row)
        and row["is_visible_in_connector"]
        and "connect_card" not in row["launch_config"]
    ]
    assert missing == []


def test_hidden_apps_other_than_cosmos_have_no_card() -> None:
    carded_hidden = {
        row["app_id"]
        for row in _rows()
        if "connect_card" in row["launch_config"] and not row["is_visible_in_connector"]
    }
    assert carded_hidden == {"cosmos"}


def test_only_key_based_apps_carry_a_card() -> None:
    for row in _rows():
        if "connect_card" in row["launch_config"]:
            assert _key_based(row), row["app_id"]


def test_registry_cards_come_from_connect_cards_module() -> None:
    carded = {
        row["app_id"]: row["launch_config"]["connect_card"]
        for row in _rows()
        if "connect_card" in row["launch_config"]
    }
    assert carded == CONNECT_CARDS


@pytest.mark.parametrize("app_id", sorted(CONNECT_CARDS))
def test_card_fields_match_required_env(app_id: str) -> None:
    row = next(r for r in _rows() if r["app_id"] == app_id)
    required = row["launch_config"]["required_env"]
    card = CONNECT_CARDS[app_id]
    assert set(card["fields"]) <= set(required)
    # Every credential the user must type has a label, not just its env name.
    assert set(card["fields"]) == set(required)
    for key, field in card["fields"].items():
        assert field["label"].strip(), key
        assert set(field) <= {"label", "placeholder", "secret"}, key
        assert len(field["label"]) <= _MAX_TEXT_CHARS


@pytest.mark.parametrize("app_id", sorted(CONNECT_CARDS))
def test_card_respects_renderer_limits(app_id: str) -> None:
    card = CONNECT_CARDS[app_id]
    assert 1 <= len(card["how"]) <= _MAX_STEPS
    assert all(0 < len(step) <= _MAX_STEP_CHARS for step in card["how"])
    assert 0 < len(card["what"]) <= _MAX_TEXT_CHARS
    assert 0 < len(card["key_label"]) <= _MAX_TEXT_CHARS
    assert len(card["fields"]) <= _MAX_FIELDS
    assert set(card["logo"]) == {"mark", "bg", "fg"}
    assert card.get("route", "mcp") in {"mcp", "api"}


def test_no_app_gained_or_lost_read_only_tools() -> None:
    declared = {
        row["app_id"]: row["launch_config"]["read_only_tools"]
        for row in _rows()
        if "read_only_tools" in row["launch_config"]
    }
    assert declared == _EXPECTED_READ_ONLY_TOOLS


def test_card_is_visible_on_the_catalog_app_view() -> None:
    row = next(r for r in _rows() if r["app_id"] == "stripe")
    app = _app_to_dict(
        CatalogRow(
            app_id=row["app_id"],
            name=row["name"],
            description=row["description"],
            icon=row["icon"],
            transport=row["transport"],
            provider_name=row["provider_name"],
            category=row["category"],
            oauth_scopes=row["oauth_scopes"],
            # A row persisted before cards existed has no connect_card; the
            # code-owned registry supplies it without a migration.
            launch_config={
                "command": "python",
                "args": ["-m", "xagent.web.tools.mcp.stripe"],
                "required_env": ["STRIPE_API_KEY"],
            },
            is_visible_in_connector=True,
        )
    )
    assert app["launch_config"]["connect_card"] == CONNECT_CARDS["stripe"]
    assert "read_only_tools" not in app["launch_config"]
