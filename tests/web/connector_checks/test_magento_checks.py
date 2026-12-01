"""Magento's smoke V2 Tier 1 checks, run end to end.

The declaration in ``registry.py`` runs through the real engine, and every
check calls the real tool function in ``web/tools/mcp/magento.py``. Only the
HTTP call (``magento._make_request``) and DNS are replaced, by an in-memory
store laid out like the smoke store's seed: a closed category holding a tee
and a mug, one customer, that customer's read order ``000000001`` and the
newer write-area order ``000000002``.
"""

from __future__ import annotations

import json
import re
import socket
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote

import pytest

from xagent.config import TOOL_MAX_OUTPUT_LENGTH
from xagent.web.connector_checks.engine import run_checks
from xagent.web.connector_checks.registry import (
    CONNECTOR_CHECKS,
    WRITE_WITHOUT_CLEANUP,
)
from xagent.web.connector_checks.results import RunResult
from xagent.web.tools.mcp import magento

from .fakes import FakeAdapter, listed, rows, targets, tool_for

BASE_URL = "https://magento-smoke.example.com"
STORE_PREFIX = f"{BASE_URL}/rest/default/V1"
ROOT_CATEGORY = 2
CATEGORY = 3
TEE = "smoke-fixture-tee"
MUG = "smoke-fixture-mug"
CUSTOMER = 1
EMAIL = "smoke-fixture-customer@example.com"
READ_ORDER = 1
WRITE_ORDER = 2
FIXTURES = {
    "magento.seed.category_id": CATEGORY,
    "magento.seed.tee_sku": TEE,
    "magento.seed.mug_sku": MUG,
    "magento.seed.customer_id": CUSTOMER,
    "magento.seed.order_id": READ_ORDER,
    "magento.write_order_id": WRITE_ORDER,
}


class _Response:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)
        self.content = self.text.encode()

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise magento.requests.HTTPError(
                f"{self.status_code} Client Error", response=self
            )


def _product(sku: str, name: str, price: float, created_at: str) -> dict[str, Any]:
    return {
        "id": len(sku),
        "sku": sku,
        "name": name,
        "attribute_set_id": 4,
        # Magento answers a whole price as an integer (25, not 25.0).
        "price": price,
        "status": 1,
        "visibility": 4,
        "type_id": "simple",
        "created_at": created_at,
        "updated_at": created_at,
    }


def _order(
    entity_id: int, increment_id: str, total: float, created_at: str
) -> dict[str, Any]:
    return {
        "entity_id": entity_id,
        "increment_id": increment_id,
        "state": "new",
        "status": "pending",
        "customer_email": EMAIL,
        "customer_id": CUSTOMER,
        "grand_total": total,
        "order_currency_code": "USD",
        "created_at": created_at,
        "updated_at": created_at,
    }


class Store:
    """An in-memory Magento store answering the requests magento.py sends."""

    def __init__(self) -> None:
        self.revoked = False
        # Listed in the order a search without a sort returns them, which
        # Magento does not fix: the mug comes first.
        self.products: dict[str, dict[str, Any]] = {
            MUG: _product(MUG, "Smoke Fixture Mug", 12.5, "2026-11-30 01:00:01"),
            TEE: _product(TEE, "Smoke Fixture Tee", 25, "2026-11-30 01:00:00"),
            # A product made by hand on the store, outside the seed.
            "xagent-smoke-manual-1": _product(
                "xagent-smoke-manual-1", "Manual", 1, "2026-11-30 02:00:00"
            ),
        }
        self.category_products = {CATEGORY: [TEE, MUG]}
        self.categories: dict[int, dict[str, Any]] = {
            CATEGORY: {
                "id": CATEGORY,
                "parent_id": ROOT_CATEGORY,
                "name": "Smoke Fixtures",
                "is_active": True,
                "position": 1,
                "level": 2,
                "include_in_menu": False,
            }
        }
        self.customers: dict[int, dict[str, Any]] = {
            CUSTOMER: {
                "id": CUSTOMER,
                "group_id": 1,
                "email": EMAIL,
                "firstname": "Smoke",
                "lastname": "Customer",
                "created_at": "2026-11-30 01:00:02",
            }
        }
        self.orders: dict[int, dict[str, Any]] = {
            READ_ORDER: _order(READ_ORDER, "000000001", 65, "2026-11-30 03:00:00"),
            WRITE_ORDER: _order(WRITE_ORDER, "000000002", 17.5, "2026-11-30 04:00:00"),
        }
        self.calls: list[tuple[str, str]] = []

    def request(self, *, method: str, url: str, **kwargs: Any) -> _Response:
        assert url.startswith(STORE_PREFIX), url
        path = url.removeprefix(STORE_PREFIX)
        self.calls.append((method, path))
        if self.revoked:
            return _Response(
                401,
                {"message": "The consumer isn't authorized to access %resources."},
            )
        assert method == "GET", (method, path)
        params = kwargs.get("params") or {}
        found = self._answer(path, params)
        if found is None:
            return _Response(
                404, {"message": "The entity that was requested doesn't exist."}
            )
        return _Response(200, found)

    def _answer(self, path: str, params: dict[str, Any]) -> Any:
        if path == "/products":
            return self._search(list(self.products.values()), params)
        if path == "/orders":
            ordered = sorted(
                self.orders.values(), key=lambda o: o["created_at"], reverse=True
            )
            assert params["searchCriteria[sortOrders][0][field]"] == "created_at"
            return self._search(ordered, params)
        if path == "/customers/search":
            return self._search(list(self.customers.values()), params)
        if path == "/categories":
            root = params["rootCategoryId"]
            assert params["depth"] == 1
            return self._tree(root)
        kind, _, key = path.strip("/").partition("/")
        if kind == "products":
            return self.products.get(unquote(key))
        if kind == "orders":
            return self.orders.get(int(key))
        if kind == "customers":
            return self.customers.get(int(key))
        if kind == "categories":
            category = self.categories.get(int(key))
            # A plain load fills in neither product_count nor children_data.
            return None if category is None else {**category, "children": ""}
        raise AssertionError(path)

    def _tree(self, root: int) -> dict[str, Any] | None:
        category = self.categories.get(root)
        if category is None:
            return None
        return {
            **category,
            "product_count": len(self.category_products.get(root, [])),
            "children_data": [],
        }

    @staticmethod
    def _search(items: list[dict[str, Any]], params: dict[str, Any]) -> Any:
        filters: dict[int, dict[str, str]] = {}
        for name, value in params.items():
            match = re.fullmatch(
                r"searchCriteria\[filter_groups\]\[(\d+)\]\[filters\]\[0\]\[(\w+)\]",
                name,
            )
            if match:
                filters.setdefault(int(match[1]), {})[match[2]] = value
        for item_filter in filters.values():
            field, value = item_filter["field"], item_filter["value"]
            if item_filter["condition_type"] == "like":
                needle = re.sub(r"\\(.)", r"\1", value.strip("%"))
                items = [item for item in items if needle in str(item[field])]
            else:
                assert item_filter["condition_type"] == "eq"
                items = [item for item in items if str(item[field]) == value]
        size = params["searchCriteria[pageSize]"]
        page = params["searchCriteria[currentPage]"]
        return {
            "items": items[(page - 1) * size : page * size],
            "search_criteria": {},
            "total_count": len(items),
        }


def _getaddrinfo(host: str, port: int, *args: Any, **kwargs: Any) -> list[Any]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", port))]


# Every tool the server registers, so the session lists what production does.
_TOOLS = (
    "magento_list_products",
    "magento_get_product",
    "magento_create_product",
    "magento_update_product",
    "magento_list_orders",
    "magento_get_order",
    "magento_add_order_comment",
    "magento_list_customers",
    "magento_get_customer",
    "magento_get_category_tree",
    "magento_get_category",
)


@pytest.fixture()
def store(monkeypatch: pytest.MonkeyPatch) -> Store:
    store = Store()
    monkeypatch.setenv("MAGENTO_BASE_URL", BASE_URL)
    monkeypatch.setenv("MAGENTO_ACCESS_TOKEN", "test-token")
    monkeypatch.setenv("MAGENTO_STORE_CODE", "default")
    # The list tools cap their output; an ambient low budget (512 is a
    # supported value) would truncate the seeded lists, so pin the default.
    monkeypatch.setenv(TOOL_MAX_OUTPUT_LENGTH, str(50 * 1024))
    monkeypatch.setattr(magento.socket, "getaddrinfo", _getaddrinfo)
    monkeypatch.setattr(magento, "_make_request", store.request)
    return store


def _adapter(fixtures: dict[str, Any] = FIXTURES) -> FakeAdapter:
    tools = [tool_for(magento, name) for name in _TOOLS]
    return FakeAdapter(
        targets("magento"), {"magento": listed(*tools)}, fixtures=fixtures
    )


async def _run(adapter: FakeAdapter) -> RunResult:
    return await run_checks(adapter, check_timeout=5.0, total_timeout=60.0)


def _check_rows(result: RunResult) -> dict[str, tuple[Any, ...]]:
    # The session row carries no check id.
    return {row[1] or "session": row[2:] for row in rows(result) if row[0] == "magento"}


_CHECKS = (
    "magento.l3_probe",
    "magento.get_seed_product",
    "magento.find_seed_products",
    "magento.get_seed_order",
    "magento.find_seed_order",
    "magento.get_seed_customer",
    "magento.find_seed_customer",
    "magento.get_seed_category",
    "magento.read_seed_category_tree",
)
_PASSED = {
    "session": ("pass", None, None),
    **{check: ("pass", None, None) for check in _CHECKS},
}


# The declaration


def test_magento_checks_every_read_tool_and_exempts_every_write() -> None:
    checks = CONNECTOR_CHECKS["magento"]

    assert [check.id for check in checks.reads] == list(_CHECKS)
    assert checks.writes == ()
    assert checks.sweep is None
    assert checks.checked_tools() == {
        "magento_list_products",
        "magento_get_product",
        "magento_list_orders",
        "magento_get_order",
        "magento_list_customers",
        "magento_get_customer",
        "magento_get_category_tree",
        "magento_get_category",
    }
    assert sorted(exemption.tool for exemption in checks.exemptions) == [
        "magento_add_order_comment",
        "magento_create_product",
        "magento_update_product",
    ]
    assert checks.checked_tools() | {e.tool for e in checks.exemptions} == set(_TOOLS)


def test_no_write_can_be_cleaned_up_and_the_edit_waits_on_its_issue() -> None:
    reasons = {e.tool: e.reason for e in CONNECTOR_CHECKS["magento"].exemptions}

    assert reasons["magento_create_product"] == WRITE_WITHOUT_CLEANUP
    assert reasons["magento_add_order_comment"] == WRITE_WITHOUT_CLEANUP
    assert reasons["magento_update_product"].endswith("decided in #3262")


# A run against the seeded store


async def test_every_check_passes_on_the_seeded_store_and_writes_nothing(
    store: Store,
) -> None:
    result = await _run(_adapter())

    assert _check_rows(result) == _PASSED
    assert result.complete
    assert {method for method, _ in store.calls} == {"GET"}


async def test_newer_orders_and_other_products_break_no_check(store: Store) -> None:
    store.orders[3] = _order(3, "000000003", 5, "2026-12-01 00:00:00")
    store.products["xagent-smoke-20261201-product"] = _product(
        "xagent-smoke-20261201-product", "Leftover", 3, "2026-12-01 00:00:00"
    )

    result = await _run(_adapter())

    assert _check_rows(result) == _PASSED


async def test_without_the_seeds_fixtures_only_the_probe_runs(store: Store) -> None:
    result = await _run(_adapter({}))

    checks = _check_rows(result)
    assert checks.pop("magento.l3_probe") == ("pass", None, None)
    assert checks.pop("session") == ("pass", None, None)
    assert {outcome[:2] for outcome in checks.values()} == {("skip", "fixture_missing")}


async def test_a_revoked_token_fails_every_check(store: Store) -> None:
    store.revoked = True

    result = await _run(_adapter())

    checks = _check_rows(result)
    assert checks.pop("session") == ("pass", None, None)
    assert set(checks) == set(_CHECKS)
    assert {outcome for outcome, _, _ in checks.values()} == {"fail"}


@pytest.mark.parametrize(
    ("key", "value", "check"),
    [
        ("magento.seed.tee_sku", MUG, "magento.get_seed_product"),
        ("magento.seed.tee_sku", MUG, "magento.find_seed_products"),
        ("magento.seed.mug_sku", TEE, "magento.find_seed_products"),
        ("magento.seed.order_id", WRITE_ORDER, "magento.get_seed_order"),
        ("magento.seed.order_id", WRITE_ORDER, "magento.find_seed_order"),
        ("magento.seed.customer_id", 2, "magento.get_seed_customer"),
        ("magento.seed.customer_id", 2, "magento.find_seed_customer"),
        ("magento.seed.category_id", 4, "magento.get_seed_category"),
        ("magento.seed.category_id", 4, "magento.read_seed_category_tree"),
    ],
)
async def test_a_fixture_that_drifted_fails_its_read(
    store: Store, key: str, value: Any, check: str
) -> None:
    result = await _run(_adapter({**FIXTURES, key: value}))

    outcome, _, _ = _check_rows(result)[check]
    assert outcome == "fail"


@pytest.mark.parametrize(
    ("drift", "check"),
    [
        (lambda s: s.products[TEE].update(price=26), "magento.get_seed_product"),
        (lambda s: s.products[TEE].update(price=26), "magento.find_seed_products"),
        (lambda s: s.products[MUG].update(price=10), "magento.find_seed_products"),
        (lambda s: s.products[TEE].update(status=2), "magento.get_seed_product"),
        (
            lambda s: s.products.update(
                {"smoke-fixture-cap": _product("smoke-fixture-cap", "Cap", 9, "x")}
            ),
            "magento.find_seed_products",
        ),
        (lambda s: s.products.pop(MUG), "magento.find_seed_products"),
        (
            lambda s: s.orders[READ_ORDER].update(status="canceled"),
            "magento.get_seed_order",
        ),
        (
            lambda s: s.orders[READ_ORDER].update(grand_total=50),
            "magento.get_seed_order",
        ),
        (
            lambda s: s.orders[READ_ORDER].update(increment_id="000000009"),
            "magento.find_seed_order",
        ),
        (
            lambda s: s.customers[CUSTOMER].update(lastname="Renamed"),
            "magento.get_seed_customer",
        ),
        (
            lambda s: s.customers[CUSTOMER].update(email="other@example.com"),
            "magento.find_seed_customer",
        ),
        (
            lambda s: s.categories[CATEGORY].update(name="Renamed"),
            "magento.get_seed_category",
        ),
        (
            lambda s: s.categories[CATEGORY].update(is_active=False),
            "magento.get_seed_category",
        ),
        (
            lambda s: s.categories[CATEGORY].update(name="Renamed"),
            "magento.read_seed_category_tree",
        ),
    ],
)
async def test_seeded_content_that_changed_fails_its_read(
    store: Store, drift: Callable[[Store], None], check: str
) -> None:
    drift(store)

    result = await _run(_adapter())

    outcome, failure_class, _ = _check_rows(result)[check]
    assert (outcome, failure_class) == ("fail", "assertion_failed")
