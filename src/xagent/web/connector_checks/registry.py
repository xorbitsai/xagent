"""Each connector's V2 declaration: declared here, or derived from its L3 probe.

A connector that has adopted V2 has an entry in ``CONNECTOR_CHECKS``. Every
other catalog connector keeps ``web/connector_probes.py`` as its single
source: its probe becomes one read check, ``<app_id>.l3_probe``, judged by
``L3Envelope`` exactly as the probe route judges it, and an unprobeable
connector gets an ``UnprobeableCheck`` with its L3 reason. A connector that
adopts V2 and still wants its L3 call declares it again through
``l3_read_check``.
"""

from __future__ import annotations

from collections.abc import Mapping

from ..connector_probes import get_connector_probe, get_unprobeable_reason
from .declarations import (
    Assertion,
    ConnectorChecks,
    Contains,
    CreatedRef,
    DeclarationError,
    EachHasKeys,
    Equals,
    FirstWhere,
    HasKeys,
    IsType,
    ItemRef,
    L3Envelope,
    Length,
    ReadCheck,
    RunScopedName,
    StatusSuccess,
    Sweep,
    TenantPin,
    ToolExemption,
    ToolStep,
    UnprobeableCheck,
    WriteCheck,
)
from .fixtures import FixtureRef

# Why a tool of an in-repo connector has no check yet (#3565). A reason for
# work still to come names the issue of the connector's family that decides
# it; a write whose object no tool can delete is a reason of its own.
_GITHUB_TIER_1 = "#3568"
_GOOGLE_TIER_1 = "#3567"
_JIRA_TIER_1 = "#3570"
_MICROSOFT_365_TIER_1 = "#3569"
_SLACK_TIER_1 = "#3571"
# Whether Slack gets write checks at all: no tool of its server deletes a
# message or a file, a reaction is named by an existing emoji, no tool reads
# the tenant id, and the bot grant only reads.
_SLACK_WRITE_CHECKS = "#3743"
# The connectors' test accounts in the smoke monitor, Magento's smoke store
# among them; it decides what a connector with no family issue of its own
# still lacks.
_SMOKE_TEST_ACCOUNTS = "#3262"
# Tier 2 runs structural reads only: no seeded objects and no write checks.
_TIER_2 = "#3573"
WRITE_WITHOUT_CLEANUP = (
    "write that creates an object no tool of this server deletes, so a write "
    "check has nothing to clean up with"
)
# The deck the seed creates holds Google's default slide, so what a thumbnail
# check lacks is a fixture for that slide's id, not a slide: the tenant
# registry records none, and the tool addresses a slide by its id.
_SLIDE_THUMBNAIL_WITHOUT_SLIDE_ID = (
    "read that takes a slide id, and the tenant registry records none: the "
    "seed deck holds Google's default slide, but no fixture names it, so "
    "whether a check is added is decided in #3567"
)
# GitHub's 80% cut takes eight tools of its 89 calls in the 7-day production-au
# volume reported on xorbitsai/xagent-saas#2532, and a Tier 1 connector declares
# at most five read checks. The five go to the most called tools, and the rest
# stay unchecked (#3568).
_GITHUB_READS_BEYOND_THE_FIVE = (
    "read left unchecked: GitHub's 80% cut needs more tools than the five read "
    "checks a Tier 1 connector declares, so the five most called carry the "
    f"checks, as decided in {_GITHUB_TIER_1}"
)
# The registry pins a Microsoft 365 connection by microsoft-365.tenant_id,
# the Entra tenant id, and no tool of the OneDrive, Excel or PowerPoint
# servers returns one, so their write checks would have no tenant pin to run
# before they write. Teams' writes are blocked by cleanup instead: its
# server has no tool that deletes a message.
_MICROSOFT_365_WRITE_WITHOUT_TENANT_PIN = (
    "write; its write check waits on a tenant pin: the registry pins "
    "microsoft-365.tenant_id, the Entra tenant id, and no tool of this server "
    "returns a tenant id, so whether it gets a write check is decided in "
    f"{_MICROSOFT_365_TIER_1}"
)


def _exemptions(
    *,
    issue: str,
    reads: tuple[str, ...] = (),
    writes: tuple[str, ...] = (),
    in_place_edits: tuple[str, ...] = (),
    writes_without_cleanup: tuple[str, ...] = (),
) -> tuple[ToolExemption, ...]:
    return (
        *(
            ToolExemption(
                tool, f"read; whether it gets a read check is decided in {issue}"
            )
            for tool in reads
        ),
        *(
            ToolExemption(
                tool,
                "write; whether it gets a write check under the rules of #3653 "
                f"is decided in {issue}",
            )
            for tool in writes
        ),
        *(
            ToolExemption(
                tool,
                "write that edits content in place: a write check creates, "
                "verifies and deletes its own object and has no step for an "
                f"edit, so whether a check is added is decided in {issue}",
            )
            for tool in in_place_edits
        ),
        *(
            ToolExemption(tool, WRITE_WITHOUT_CLEANUP)
            for tool in writes_without_cleanup
        ),
    )


def _microsoft_365_exemptions(
    name: str,
    *,
    reads: tuple[str, ...] = (),
    writes: tuple[str, ...] = (),
    in_place_edits: tuple[str, ...] = (),
    writes_without_cleanup: tuple[str, ...] = (),
) -> tuple[ToolExemption, ...]:
    """A Microsoft 365 connector's exemptions (#3569): it runs read checks
    only, which carry over 80% of ``name``'s calls."""
    possessive = f"{name}'" if name.endswith("s") else f"{name}'s"
    return (
        *(
            ToolExemption(
                tool,
                "read left unchecked: the checked tools carry over 80% of "
                f"{possessive} calls, as decided in {_MICROSOFT_365_TIER_1}",
            )
            for tool in reads
        ),
        *(
            ToolExemption(tool, _MICROSOFT_365_WRITE_WITHOUT_TENANT_PIN)
            for tool in writes
        ),
        *_exemptions(
            issue=_MICROSOFT_365_TIER_1,
            in_place_edits=in_place_edits,
            writes_without_cleanup=writes_without_cleanup,
        ),
    )


def l3_read_check(app_id: str) -> ReadCheck | UnprobeableCheck | None:
    """``app_id``'s L3 probe as a V2 read check, or None without one.

    An unprobeable reason wins over a probe, as in the probe route.
    """
    check_id = f"{app_id}.l3_probe"
    reason = get_unprobeable_reason(app_id)
    if reason is not None:
        return UnprobeableCheck(check_id, reason)
    probe = get_connector_probe(app_id)
    if probe is None:
        return None
    return ReadCheck(
        check_id,
        probe.tool,
        probe.arguments,
        assertions=(L3Envelope(probe.expect_keys),),
    )


def _declared_l3(app_id: str) -> ReadCheck:
    # A probe removed from connector_probes.py must fail at import, not put
    # None or an UnprobeableCheck into the declaration.
    check = l3_read_check(app_id)
    if not isinstance(check, ReadCheck):
        raise DeclarationError(f"{app_id} declares no L3 read check")
    return check


# Mixpanel's Free plan refuses the Query API ("your plan does not allow API
# calls") and answers only the user-profile (Engage) call, so Mixpanel's check
# is Engage, not the L3 probe (`mixpanel_list_event_names`, a Query API call).
_MIXPANEL_QUERY_API_NEEDS_A_PAID_PLAN = (
    "read that the test project's Free plan refuses with 'your plan does not "
    "allow API calls'; whether it gets a check once the project has a plan "
    f"with the Query API is decided in {_TIER_2}"
)


def _xero_list_check(list_field: str, *, paged: bool, capped: bool = True) -> ReadCheck:
    """A structural read check on one of Xero's list tools that take no id.

    The tool is ``list_<list_field>``. Every Xero list answers
    ``{status, <list_field>: [...], returned}`` through ``_unpaged_response``
    (with ``total_count``) or ``_paged_response`` (with ``page``, ``page_size``
    and ``has_more``). The items are ``_compact`` views that drop an empty
    field, so only the list and its paging facts are asserted, never an item's
    keys.

    A paged list is asked for one item and capped at one, unless ``capped`` is
    false: ``GET /Quotes`` has no ``pageSize`` parameter (Xero's OpenAPI
    description lists only ``page``), so a QA organisation with two quotes
    answers both.
    """
    tool = f"list_{list_field}"
    if paged:
        facts: tuple[Assertion, ...] = (
            HasKeys((), (list_field, "page", "page_size", "returned", "has_more")),
            IsType(("has_more",), "boolean"),
            # The type first: the judge stops at the first failure, and Length
            # of a value that is not a list would report `length`.
            IsType((list_field,), "array"),
            *((Length((list_field,), max=1),) if capped else ()),
        )
    else:
        facts = (
            HasKeys((), (list_field, "total_count", "returned")),
            IsType(("total_count",), "number"),
            IsType((list_field,), "array"),
        )
    return ReadCheck(
        f"xero.{tool}",
        tool,
        {"page_size": 1} if paged else {},
        assertions=(StatusSuccess(), *facts, IsType(("returned",), "number")),
    )


def _chargebee_list_check(resource: str, item_keys: tuple[str, ...]) -> ReadCheck:
    """A structural read check on one of Chargebee's list tools.

    The tool is ``chargebee_list_<resource>s``. Each answers ``{status,
    <resource>s: [...], next_offset, has_more, truncated}`` with every entry
    unwrapped from Chargebee's ``{"<resource>": {...}}``. Chargebee leaves
    unset attributes out of a record, so only the attributes its API reference
    marks as always present are asserted. Asked for one item.
    """
    field = f"{resource}s"
    return ReadCheck(
        f"chargebee.list_{field}",
        f"chargebee_list_{field}",
        {"limit": 1},
        assertions=(
            StatusSuccess(),
            HasKeys((), (field, "next_offset", "has_more", "truncated")),
            IsType(("has_more",), "boolean"),
            IsType((field,), "array"),
            EachHasKeys((field,), item_keys),
            Length((field,), max=1),
        ),
    )


def _linear_list_check(
    tool_suffix: str, list_field: str, item_keys: tuple[str, ...]
) -> ReadCheck:
    """A structural read check on one of Linear's list or search tools.

    Each answers ``{status, <list_field>: [...], truncated}``; the keys of an
    item are the ones the tool's GraphQL selection always returns, null or not.
    """
    return ReadCheck(
        f"linear.{tool_suffix}",
        f"linear_{tool_suffix}",
        {"limit": 1},
        assertions=(
            StatusSuccess(),
            HasKeys((), (list_field, "truncated")),
            EachHasKeys((list_field,), item_keys),
            Length((list_field,), max=1),
            IsType(("truncated",), "boolean"),
        ),
    )


def _jira_checks() -> ConnectorChecks:
    """Jira's Tier 1 checks (#3570).

    The reads cover the tools that carry most of Jira's calls, against the
    test tenant's seeded read project; the write check creates an issue in its
    write project, reads it back and deletes it. Each call that reads or
    writes issues names the test site by ``cloud_id`` instead of relying on
    the tool's single-site auto-detection; the tenant pin still refuses the
    write when the grant reaches any other site. ``jira_list_fields`` is the
    one read with nothing seeded behind it: it asserts only the shape of the
    site's field table, which every tenant has.
    """
    tenant = FixtureRef("jira.tenant_id")
    seeded_issue = FixtureRef("jira.seed.issue_key")
    write_project = FixtureRef("jira.write_project_key")
    name = RunScopedName("issue")
    created = CreatedRef(("issue", "key"))
    pin = TenantPin(
        ToolStep("jira_list_accessible_sites", assertions=(Length(("sites",), 1, 1),)),
        path=("sites", 0, "id"),
        expected=tenant,
    )
    read_back = ToolStep(
        "jira_get_issue",
        {"cloud_id": tenant, "issue_key": created},
        assertions=(StatusSuccess(), Equals(("issue", "summary"), name)),
    )
    return ConnectorChecks(
        "jira",
        reads=(
            _declared_l3("jira"),
            ReadCheck(
                "jira.search_issues",
                "jira_search_issues",
                {
                    "cloud_id": tenant,
                    "jql": FixtureRef("jira.seed.search_jql"),
                    "raw_fields": False,
                },
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("issues", "returned_count", "truncated")),
                    EachHasKeys(
                        ("issues",),
                        ("key", "summary", "status", "issue_type", "project_key"),
                    ),
                    Equals(("issues", 0, "key"), seeded_issue),
                ),
            ),
            ReadCheck(
                "jira.list_comments",
                "jira_list_comments",
                {"cloud_id": tenant, "issue_key": seeded_issue},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("comments", "total", "truncated")),
                    EachHasKeys(("comments",), ("id", "author", "body", "created")),
                    Equals(("comments", 0, "id"), FixtureRef("jira.seed.comment_id")),
                    IsType(("comments", 0, "body"), "string"),
                ),
            ),
            ReadCheck(
                "jira.list_status_changes",
                "jira_list_status_changes",
                {"cloud_id": tenant, "issue_key": seeded_issue},
                assertions=(
                    StatusSuccess(),
                    HasKeys(
                        (),
                        ("status_changes", "total_history_count", "previous_start_at"),
                    ),
                    EachHasKeys(("status_changes",), ("at", "from", "to")),
                ),
            ),
            ReadCheck(
                "jira.list_issue_changes",
                "jira_list_issue_changes",
                {"cloud_id": tenant, "issue_key": seeded_issue},
                assertions=(
                    StatusSuccess(),
                    HasKeys(
                        (), ("changes", "total_history_count", "previous_start_at")
                    ),
                    EachHasKeys(("changes",), ("at", "author", "field", "from", "to")),
                ),
            ),
            ReadCheck(
                "jira.list_recent_changes",
                "jira_list_recent_changes",
                {
                    "cloud_id": tenant,
                    "issue_keys": [seeded_issue],
                    "since": "2000-01-01T00:00:00+00:00",
                },
                assertions=(
                    StatusSuccess(),
                    HasKeys(
                        (), ("issues", "issues_with_changes", "issues_not_fully_read")
                    ),
                    EachHasKeys(("issues",), ("issue_key", "change_count", "changes")),
                ),
            ),
            ReadCheck(
                "jira.get_issue",
                "jira_get_issue",
                {"cloud_id": tenant, "issue_key": seeded_issue},
                assertions=(
                    StatusSuccess(),
                    Equals(("issue", "key"), seeded_issue),
                    HasKeys(
                        ("issue",),
                        (
                            "summary",
                            "description",
                            "status",
                            "issue_type",
                            "custom_fields",
                        ),
                    ),
                    IsType(("issue", "summary"), "string"),
                    IsType(("issue", "description"), "string"),
                    IsType(("issue", "custom_fields"), "array"),
                ),
            ),
            ReadCheck(
                "jira.list_fields",
                "jira_list_fields",
                {"cloud_id": tenant},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("fields", "total_count", "truncated")),
                    EachHasKeys(("fields",), ("id", "name", "custom")),
                ),
            ),
            ReadCheck(
                "jira.current_user",
                "jira_get_current_user",
                assertions=(
                    StatusSuccess(),
                    HasKeys(("user",), ("account_id", "email", "name")),
                    IsType(("user", "account_id"), "string"),
                ),
            ),
        ),
        writes=(
            WriteCheck(
                "jira.issue_round_trip",
                create=ToolStep(
                    "jira_create_issue",
                    {
                        "cloud_id": tenant,
                        "project_key": write_project,
                        "summary": name,
                        "description": (
                            "Created by a connector check run and deleted again "
                            "by the same run."
                        ),
                    },
                    assertions=(StatusSuccess(), IsType(("issue", "key"), "string")),
                ),
                verify=read_back,
                cleanup=ToolStep(
                    "jira_delete_issue",
                    {"cloud_id": tenant, "issue_key": created},
                    assertions=(StatusSuccess(), Equals(("deleted",), True)),
                ),
                cleanup_guard=read_back,
                tenant_pin=pin,
                # Toby withholds both from a member who did not install it.
                expected_verdicts={
                    "jira_create_issue": "deny",
                    "jira_delete_issue": "deny",
                },
            ),
        ),
        exemptions=(
            *(
                ToolExemption(
                    tool,
                    "read left unchecked: the checked tools carry over 80% of "
                    f"Jira's calls, as decided in {_JIRA_TIER_1}",
                )
                for tool in (
                    "jira_list_projects",
                    "jira_get_project_options",
                    "jira_search_users",
                    "jira_list_transitions",
                )
            ),
            *(
                ToolExemption(
                    tool,
                    "write that edits an existing issue: a write check creates, "
                    "verifies and deletes its own object and has no step for an "
                    f"edit, as decided in {_JIRA_TIER_1}",
                )
                for tool in ("jira_update_issue", "jira_transition_issue")
            ),
            *(
                ToolExemption(
                    tool,
                    "write that adds to an existing issue, which no tool of this "
                    "server removes on its own: a write check can neither create "
                    f"the issue first nor delete what it adds, as decided in "
                    f"{_JIRA_TIER_1}",
                )
                for tool in ("jira_add_comment", "jira_add_attachment")
            ),
        ),
        sweep=Sweep(
            tenant_pin=pin,
            find=ToolStep(
                "jira_search_issues",
                {
                    "cloud_id": tenant,
                    "jql": FixtureRef("jira.write_sweep_jql"),
                    "raw_fields": False,
                },
                assertions=(StatusSuccess(), IsType(("issues",), "array")),
            ),
            items=("issues",),
            name=("summary",),
            delete=ToolStep(
                "jira_delete_issue",
                {"cloud_id": tenant, "issue_key": ItemRef(("key",))},
                assertions=(StatusSuccess(),),
            ),
        ),
    )


def _slack_checks() -> ConnectorChecks:
    """Slack's Tier 1 checks (#3571).

    Reads only, against the QA workspace's seed: a public channel with a set
    topic, and one thread in it, a parent with one reply. The thread is
    posted last, after the bots joined and the topic was set, each of which
    leaves a message in the channel. The checks cover the tools that carry
    most of Slack's calls; no write tool was called in the window the tools
    were picked from.

    A new installation of an app that is not on the Slack Marketplace may call
    ``conversations.history`` and ``conversations.replies`` once a minute and
    gets at most 15 messages back, so a run calls each of them once with a
    small limit. History is read up to the reply, which is exclusive, so a
    message posted to the channel after the seed shifts nothing the check
    asserts. A later reply in the thread comes after the one the thread read
    asserts; the parent's reply count grows with it, so the history read
    asserts only that the count is there.

    A second run on the same Slack app within about a minute gets a 429 whose
    ``Retry-After`` exceeds the 30 s the tool waits, so the throttled reads
    fail as ``assertion_failed`` (``status_success``), as they do when the
    seed's channel or thread is gone. The QA workspace is on Slack's free
    plan, which hides messages older than 90 days, so the thread must be
    re-seeded before then, with its new ``ts`` values in the registry.
    """
    channel = FixtureRef("slack.seed.channel_id")
    thread = FixtureRef("slack.seed.thread_ts")
    reply = FixtureRef("slack.seed.reply_ts")
    channel_name = "xagent-smoke-seed"
    return ConnectorChecks(
        "slack",
        reads=(
            _declared_l3("slack"),
            ReadCheck(
                "slack.find_seed_channel",
                "slack_list_channels",
                {"name_contains": channel_name, "limit": 10},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("channels", "truncated")),
                    Length(("channels",), 1, 1),
                    EachHasKeys(("channels",), ("id", "name", "is_archived")),
                    Equals(("channels", 0, "id"), channel),
                    Equals(("channels", 0, "name"), channel_name),
                ),
            ),
            ReadCheck(
                "slack.read_seed_history",
                "slack_get_channel_history",
                {"channel": channel, "latest": reply, "limit": 1},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("messages", "has_more", "next_cursor")),
                    Length(("messages",), 1, 1),
                    EachHasKeys(
                        ("messages",),
                        ("ts", "user", "text", "thread_ts", "reply_count"),
                    ),
                    Equals(("messages", 0, "ts"), thread),
                    Equals(("messages", 0, "thread_ts"), thread),
                    Equals(("messages", 0, "text"), "xagent smoke seed thread"),
                    IsType(("messages", 0, "reply_count"), "number"),
                ),
            ),
            ReadCheck(
                "slack.read_seed_thread",
                "slack_get_thread_replies",
                {"channel": channel, "thread_ts": thread, "limit": 15},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("messages", "has_more", "next_cursor")),
                    Length(("messages",), 2),
                    EachHasKeys(("messages",), ("ts", "user", "text")),
                    Equals(("messages", 0, "ts"), thread),
                    Equals(("messages", 1, "ts"), reply),
                    Equals(("messages", 1, "text"), "xagent smoke seed reply"),
                ),
            ),
            ReadCheck(
                "slack.read_seed_channel",
                "slack_get_channel_info",
                {"channel": channel},
                assertions=(
                    StatusSuccess(),
                    HasKeys(
                        (),
                        ("id", "name", "topic", "purpose", "is_archived", "is_private"),
                    ),
                    Equals(("id",), channel),
                    Equals(("name",), channel_name),
                    Equals(("topic",), "xagent smoke seed topic"),
                    Equals(("is_archived",), False),
                    Equals(("is_private",), False),
                ),
            ),
        ),
        exemptions=(
            ToolExemption(
                "slack_search_messages",
                "read left unchecked: it calls conversations.history and "
                "conversations.replies again, which a new install of an app not "
                "on the Slack Marketplace may each call once a minute, after "
                "slack.read_seed_history and slack.read_seed_thread have; the checked "
                f"tools carry over 80% of Slack's calls, as decided in {_SLACK_TIER_1}",
            ),
            ToolExemption(
                "slack_list_direct_messages",
                "read left unchecked: a Toby run's bot grant admits public channels "
                "only (xorbitsai/xagent-saas#2553), so the listing it sees is empty "
                "and holds nothing seeded; the checked tools carry over 80% of "
                f"Slack's calls, as decided in {_SLACK_TIER_1}",
            ),
            ToolExemption(
                "slack_lookup_user",
                "read left unchecked: the seed has no human member fixture and a "
                "channel grant cannot search the workspace directory; Slack's "
                f"Tier 1 coverage was decided in {_SLACK_TIER_1}",
            ),
            ToolExemption("slack_post_message", WRITE_WITHOUT_CLEANUP),
            ToolExemption("slack_upload_file", WRITE_WITHOUT_CLEANUP),
            ToolExemption(
                "slack_join_channel",
                "write that adds the bot to a channel, which no tool of this "
                "server leaves again, so a write check could not undo it; whether "
                f"Slack gets write checks is decided in {_SLACK_WRITE_CHECKS}",
            ),
            *(
                ToolExemption(
                    tool,
                    "write on a reaction, which is named by an existing emoji, so a "
                    "write check cannot give it the run-scoped name its create must "
                    "use; "
                    f"whether Slack gets write checks is decided in {_SLACK_WRITE_CHECKS}",
                )
                for tool in ("slack_add_reaction", "slack_remove_reaction")
            ),
        ),
    )


_MAGENTO_PRODUCT_KEYS = (
    "sku",
    "name",
    "price",
    "status",
    "visibility",
    "type_id",
    "attribute_set_id",
    "created_at",
    "updated_at",
)
_MAGENTO_ORDER_KEYS = (
    "entity_id",
    "increment_id",
    "state",
    "status",
    "customer_email",
    "grand_total",
    "currency",
    "created_at",
    "updated_at",
)
_MAGENTO_CUSTOMER_KEYS = (
    "id",
    "email",
    "firstname",
    "lastname",
    "group_id",
    "created_at",
)
_MAGENTO_CATEGORY_KEYS = (
    "id",
    "parent_id",
    "name",
    "is_active",
    "position",
    "level",
    "product_count",
    "children_data",
)
# What a list tool of the Magento server returns besides its items, which sit
# one level down under the same name ({"products": {"products": [...]}}).
_MAGENTO_LIST_KEYS = ("has_more", "next_page", "truncated")


def _magento_checks() -> ConnectorChecks:
    """Magento's Tier 1 checks: reads only, on the smoke store's seed.

    The seed is a closed category ``Smoke Fixtures`` holding the products
    ``smoke-fixture-tee`` (25) and ``smoke-fixture-mug`` (12.5), the customer
    ``smoke-fixture-customer@example.com``, and that customer's order
    ``000000001`` (one tee and two mugs, pending, grand total 65). The tenant
    registry records the ids and SKUs; the names, prices and the order's
    increment id are the seed layout's, and the checks assert them as written.

    Two list reads filter on the seed instead of reading a store-wide page:
    other products exist on the store (a manual ``xagent-smoke-...`` one, and
    whatever a write leaves for the store's cleanup), and the order list sorts
    newest first, so an unfiltered page would start with the newer write-area
    order ``000000002``. Magento's product search has no fixed order without
    a sort, so the product list finds each seeded product by its SKU.

    No write check: the server deletes nothing, and Magento's REST API cannot
    delete an order comment at all, so a write check would have no cleanup.
    """
    category = FixtureRef("magento.seed.category_id")
    tee = FixtureRef("magento.seed.tee_sku")
    mug = FixtureRef("magento.seed.mug_sku")
    customer = FixtureRef("magento.seed.customer_id")
    order = FixtureRef("magento.seed.order_id")
    increment_id = "000000001"
    email = "smoke-fixture-customer@example.com"
    products = ("products", "products")
    # A path takes a literal, not a fixture key, so the listed products are
    # found by the seed's SKUs and each is then held to its fixture; the
    # fixture keys also keep the check from running on a store with no seed.
    listed_tee = FirstWhere("sku", "smoke-fixture-tee")
    listed_mug = FirstWhere("sku", "smoke-fixture-mug")
    orders = ("orders", "orders")
    customers = ("customers", "customers")
    return ConnectorChecks(
        "magento",
        reads=(
            _declared_l3("magento"),
            ReadCheck(
                "magento.get_seed_product",
                "magento_get_product",
                {"sku": tee},
                assertions=(
                    StatusSuccess(),
                    HasKeys(("product",), _MAGENTO_PRODUCT_KEYS),
                    Equals(("product", "sku"), tee),
                    Equals(("product", "name"), "Smoke Fixture Tee"),
                    Equals(("product", "price"), 25),
                    Equals(("product", "status"), 1),
                ),
            ),
            ReadCheck(
                "magento.find_seed_products",
                "magento_list_products",
                {"sku_like": "smoke-fixture", "limit": 10},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("products", *_MAGENTO_LIST_KEYS)),
                    Length(products, 2, 2),
                    EachHasKeys(products, _MAGENTO_PRODUCT_KEYS),
                    Equals((*products, listed_tee, "sku"), tee),
                    Equals((*products, listed_tee, "price"), 25),
                    Equals((*products, listed_mug, "sku"), mug),
                    Equals((*products, listed_mug, "price"), 12.5),
                    Equals(("has_more",), False),
                ),
            ),
            ReadCheck(
                "magento.get_seed_order",
                "magento_get_order",
                {"order_id": order},
                assertions=(
                    StatusSuccess(),
                    HasKeys(("order",), _MAGENTO_ORDER_KEYS),
                    Equals(("order", "entity_id"), order),
                    Equals(("order", "increment_id"), increment_id),
                    Equals(("order", "status"), "pending"),
                    Equals(("order", "grand_total"), 65),
                    Equals(("order", "customer_email"), email),
                ),
            ),
            ReadCheck(
                "magento.find_seed_order",
                "magento_list_orders",
                {"increment_id": increment_id, "limit": 10},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("orders", *_MAGENTO_LIST_KEYS)),
                    Length(orders, 1, 1),
                    EachHasKeys(orders, _MAGENTO_ORDER_KEYS),
                    Equals((*orders, 0, "entity_id"), order),
                    Equals((*orders, 0, "increment_id"), increment_id),
                ),
            ),
            ReadCheck(
                "magento.get_seed_customer",
                "magento_get_customer",
                {"customer_id": customer},
                assertions=(
                    StatusSuccess(),
                    HasKeys(("customer",), _MAGENTO_CUSTOMER_KEYS),
                    Equals(("customer", "id"), customer),
                    Equals(("customer", "email"), email),
                    Equals(("customer", "firstname"), "Smoke"),
                    Equals(("customer", "lastname"), "Customer"),
                ),
            ),
            ReadCheck(
                "magento.find_seed_customer",
                "magento_list_customers",
                {"email_like": "smoke-fixture-customer", "limit": 10},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("customers", *_MAGENTO_LIST_KEYS)),
                    Length(customers, 1, 1),
                    EachHasKeys(customers, _MAGENTO_CUSTOMER_KEYS),
                    Equals((*customers, 0, "id"), customer),
                    Equals((*customers, 0, "email"), email),
                ),
            ),
            ReadCheck(
                "magento.get_seed_category",
                "magento_get_category",
                {"category_id": category},
                assertions=(
                    StatusSuccess(),
                    HasKeys(("category",), _MAGENTO_CATEGORY_KEYS),
                    Equals(("category", "id"), category),
                    Equals(("category", "name"), "Smoke Fixtures"),
                    Equals(("category", "is_active"), True),
                ),
            ),
            # Rooted at the seed category, one level down: the tree endpoint
            # is the one that fills in product_count and children_data.
            ReadCheck(
                "magento.read_seed_category_tree",
                "magento_get_category_tree",
                {"root_category_id": category, "depth": 1},
                assertions=(
                    StatusSuccess(),
                    HasKeys(("category",), _MAGENTO_CATEGORY_KEYS),
                    Equals(("category", "id"), category),
                    Equals(("category", "name"), "Smoke Fixtures"),
                    IsType(("category", "product_count"), "number"),
                    IsType(("category", "children_data"), "array"),
                ),
            ),
        ),
        # Neither write can be cleaned up: the server has no tool that
        # deletes a product, and Magento's REST API has no call that deletes
        # an order comment at all (the smoke store's own daily cleanup is not
        # a tool a write check can call).
        exemptions=_exemptions(
            issue=_SMOKE_TEST_ACCOUNTS,
            in_place_edits=("magento_update_product",),
            writes_without_cleanup=(
                "magento_create_product",
                "magento_add_order_comment",
            ),
        ),
    )


def _onedrive_checks() -> ConnectorChecks:
    """OneDrive's Tier 1 read checks (#3569), on the closed seed folder of
    the test account's drive and the text note in it."""
    note_id = FixtureRef("onedrive.seed_file_id")
    return ConnectorChecks(
        "onedrive",
        reads=(
            ReadCheck(
                "onedrive.list_seed_folder",
                "onedrive_list_items",
                {"folder_path": FixtureRef("onedrive.seed_folder_path")},
                assertions=(
                    StatusSuccess(),
                    # The note and the Word, Excel and PowerPoint seed files.
                    Length(("items",), 4, 4),
                ),
            ),
            ReadCheck(
                "onedrive.search_seed_file",
                "onedrive_search_files",
                # q7k2 is in the note's name and in no other seeded file's
                # name or content, so the search finds the note alone. It
                # spans the whole drive: no other object may carry q7k2.
                {"query": "q7k2"},
                assertions=(
                    StatusSuccess(),
                    Length(("items",), 1, 1),
                    Equals(("items", 0, "id"), note_id),
                ),
            ),
            ReadCheck(
                "onedrive.current_user",
                "onedrive_get_profile",
                assertions=(
                    StatusSuccess(),
                    HasKeys(("user",), ("id", "displayName", "userPrincipalName")),
                    IsType(("user", "id"), "string"),
                ),
            ),
            ReadCheck(
                "onedrive.get_seed_file",
                "onedrive_get_item",
                {"item_id": note_id},
                assertions=(
                    StatusSuccess(),
                    Equals(("item", "name"), "xagent-smoke-seed-note-q7k2.txt"),
                ),
            ),
            ReadCheck(
                "onedrive.read_seed_file",
                "onedrive_get_file_content",
                {"file_path": FixtureRef("onedrive.seed_file_path")},
                assertions=(
                    StatusSuccess(),
                    Equals(
                        ("text_content",),
                        "seeded by the xagent connector smoke check\n",
                    ),
                ),
            ),
        ),
        exemptions=_microsoft_365_exemptions(
            "OneDrive",
            reads=("onedrive_download_file",),
            writes=(
                "onedrive_upload_text_file",
                "onedrive_upload_file",
                "onedrive_create_folder",
                "onedrive_rename_item",
                "onedrive_move_item",
                "onedrive_delete_item",
            ),
        ),
    )


# The first message a channel lists that is not a system message: Graph v1.0
# lists one, such as a membership change's, as unknownFutureValue (#3836).
_FIRST_MESSAGE = FirstWhere("messageType", "message")


def _teams_checks() -> ConnectorChecks:
    """Teams' Tier 1 read checks (#3569), on the read team's one channel,
    which lists the seeded message first once system messages are skipped
    (#3836). The account belongs to other
    teams too, so the team list is checked for its shape only, and the seed
    cannot hold a chat, so the chat list is checked for its shape on an
    empty list too. The probe-derived L3 row, which reads get_current_user,
    is kept beside the five reads and takes no slot (#3568, #3569)."""
    team = FixtureRef("teams.seed_team_id")
    channel = FixtureRef("teams.seed_channel_id")
    return ConnectorChecks(
        "teams",
        reads=(
            _declared_l3("teams"),
            ReadCheck(
                "teams.auth_status",
                "auth_status",
                assertions=(
                    StatusSuccess(),
                    IsType(("user", "id"), "string"),
                ),
            ),
            ReadCheck(
                "teams.list_teams",
                "list_teams",
                assertions=(
                    StatusSuccess(),
                    Length(("teams",), 1),
                    EachHasKeys(("teams",), ("id", "displayName")),
                ),
            ),
            ReadCheck(
                "teams.list_chats",
                "list_chats",
                # Any chat must have an id; an empty list, the seed's, passes.
                assertions=(StatusSuccess(), EachHasKeys(("chats",), ("id",))),
            ),
            ReadCheck(
                "teams.list_seed_channels",
                "list_channels",
                {"team_id": team},
                assertions=(
                    StatusSuccess(),
                    Length(("channels",), 1, 1),
                    Equals(("channels", 0, "id"), channel),
                ),
            ),
            ReadCheck(
                "teams.read_seed_message",
                "get_channel_messages",
                {"team_id": team, "channel_id": channel},
                assertions=(
                    StatusSuccess(),
                    # Graph's message id is a string of digits, so the
                    # registry records the fixture as a string. System
                    # messages, such as the ones a membership change posts,
                    # are listed too and are skipped (#3836).
                    Equals(
                        ("messages", _FIRST_MESSAGE, "id"),
                        FixtureRef("teams.seed_message_id"),
                    ),
                    Contains(
                        ("messages", _FIRST_MESSAGE, "body", "content"),
                        "xagent smoke seed message",
                    ),
                ),
            ),
        ),
        exemptions=_microsoft_365_exemptions(
            "Teams",
            reads=("get_chat_messages", "list_team_members"),
            writes_without_cleanup=("send_channel_message", "send_chat_message"),
        ),
    )


def _google_drive_write_checks() -> tuple[WriteCheck, Sweep]:
    """Google Drive's write check and sweep (#3567), sharing one tenant pin.

    Drive has no tool that returns the Workspace customer id, so #3567 pins
    the write check and the sweep to their own write-area container instead:
    the one folder the seed names ``xagent-smoke-write`` in the account's My
    Drive root and keeps unshared, which a connection to any other account
    therefore cannot read. The same read shows that the connection is the test
    account and that the container the create targets is that account's;
    whether the file lands there rests on the create's parent, which no step
    reads. The query is the seed's own uniqueness rule, so a folder with that
    name outside the root, such as one in a shared drive, does not make the pin
    fail. The check creates a text file in that folder, reads it back to
    confirm its run-scoped name and its content, and deletes it; the cleanup
    guard makes the same read but asserts the name alone, so content that did
    not land as sent does not keep the file from being deleted. The sweep lists
    the folder with the registry's query fixture, since Drive's search takes
    the whole query, and deletes leftovers by id.
    """
    pin = TenantPin(
        ToolStep(
            "google_drive_search",
            {
                "query": (
                    "name = 'xagent-smoke-write' and "
                    "mimeType = 'application/vnd.google-apps.folder' and "
                    "'root' in parents and "
                    "trashed = false"
                ),
                "max_results": 10,
            },
            assertions=(Length(("files",), 1, 1),),
        ),
        path=("files", 0, "id"),
        expected=FixtureRef("google-drive.write_folder_id"),
    )
    name = RunScopedName("drive-file")
    created = CreatedRef(("file", "id"))
    probe = "xagent smoke write probe"
    # The guard asserts the name alone, so a file whose content did not land
    # as sent is still deleted.
    guard = ToolStep(
        "google_drive_get_file_content",
        {"file_id": created},
        assertions=(StatusSuccess(), Equals(("file", "name"), name)),
    )
    write = WriteCheck(
        "google-drive.file_round_trip",
        create=ToolStep(
            "google_drive_create_file",
            {
                "name": name,
                "content": probe,
                "mime_type": "text/plain",
                "parent_id": FixtureRef("google-drive.write_folder_id"),
            },
            assertions=(StatusSuccess(), HasKeys(("file",), ("id",))),
        ),
        verify=ToolStep(
            "google_drive_get_file_content",
            {"file_id": created},
            assertions=(
                StatusSuccess(),
                Equals(("file", "name"), name),
                Equals(("content",), probe),
            ),
        ),
        cleanup=ToolStep(
            "google_drive_delete_file",
            {"file_id": created},
            assertions=(StatusSuccess(),),
        ),
        cleanup_guard=guard,
        tenant_pin=pin,
        # Toby withholds a write tool from a member who did not install the
        # connector, and classifies only Jira's writes today, so neither Drive
        # tool is withheld. Classifying Drive's writes turns this red.
        expected_verdicts={
            "google_drive_create_file": "allow",
            "google_drive_delete_file": "allow",
        },
    )
    sweep = Sweep(
        tenant_pin=pin,
        find=ToolStep(
            "google_drive_search",
            {
                "query": FixtureRef("google-drive.write_sweep_query"),
                "max_results": 100,
                # Oldest first: the search's own default is newest first, and
                # 100 newer leftovers would keep an older one out of the page
                # the sweep judges. Only the page matters; whether an item is
                # deletable still rests on its run-scoped name.
                "order_by": "modifiedTime",
            },
            assertions=(StatusSuccess(), HasKeys((), ("files",))),
        ),
        items=("files",),
        name=("name",),
        delete=ToolStep(
            "google_drive_delete_file",
            {"file_id": ItemRef(("id",))},
            assertions=(StatusSuccess(),),
        ),
    )
    return write, sweep


_GOOGLE_DRIVE_WRITE, _GOOGLE_DRIVE_SWEEP = _google_drive_write_checks()


# Connectors that have adopted V2, by catalog app id. Each tool of an in-repo
# connector has a check or an exemption (#3565, tests/web/connector_checks/
# test_tool_coverage.py); a remote one declares the checks it has.
CONNECTOR_CHECKS: Mapping[str, ConnectorChecks] = {
    "atlassian": ConnectorChecks(
        "atlassian",
        reads=(
            ReadCheck(
                "atlassian.current_user",
                "atlassianUserInfo",
                payload="json_text",
                assertions=(HasKeys(("data",), ("accountId",)),),
                require_read_only_hint=True,
            ),
        ),
    ),
    "excel": ConnectorChecks(
        "excel",
        reads=(
            ReadCheck(
                "excel.read_fixture",
                "excel_list_worksheets",
                {"file_path": FixtureRef("excel.file_path")},
                assertions=(
                    StatusSuccess(),
                    Length(("worksheets",), 1, 1),
                    Equals(("worksheets", 0, "name"), "seed"),
                ),
            ),
            ReadCheck(
                "excel.read_seed_range",
                "excel_get_range",
                {
                    "file_path": FixtureRef("excel.file_path"),
                    "worksheet": "seed",
                    "address": "A1:B3",
                },
                assertions=(
                    StatusSuccess(),
                    Equals(("range", "values", 0, 0), "item"),
                    Equals(("range", "values", 0, 1), "quantity"),
                    Equals(("range", "values", 1, 0), "alpha"),
                    Equals(("range", "values", 1, 1), 1),
                    Equals(("range", "values", 2, 0), "beta"),
                    Equals(("range", "values", 2, 1), 2),
                ),
            ),
            ReadCheck(
                "excel.read_used_range",
                "excel_get_used_range",
                # Formatting outside A1:B3 must not widen the address.
                {
                    "file_path": FixtureRef("excel.file_path"),
                    "worksheet": "seed",
                    "values_only": True,
                },
                assertions=(
                    StatusSuccess(),
                    Equals(("range", "address"), "seed!A1:B3"),
                ),
            ),
        ),
        exemptions=_microsoft_365_exemptions(
            "Excel",
            reads=(
                "excel_count_values",
                "excel_find_rows",
                "excel_list_tables",
                "excel_list_table_rows",
            ),
            writes=("excel_add_worksheet", "excel_delete_worksheet"),
            in_place_edits=(
                "excel_update_range",
                "excel_clear_range",
                "excel_delete_columns",
                "excel_delete_rows",
                "excel_add_table_rows",
                "excel_delete_table_row",
            ),
            writes_without_cleanup=("excel_add_table",),
        ),
    ),
    # Tier 1 (#3568): the five most called reads, against the test
    # organization's private read repository, which the seed fills with two
    # files and the commit that writes each, one issue, one branch and one pull
    # request opened from it. The two checks that read the issue and the pull
    # request compare the number the tool returns with the one the tenant
    # fixtures record. The probe-derived `github.l3_probe` stays alongside
    # them, as it does for jira and google-analytics: it reads no fixture, so
    # a revoked grant that the fixture-bound checks cannot call still fails a
    # row.
    "github": ConnectorChecks(
        "github",
        reads=(
            _declared_l3("github"),
            ReadCheck(
                "github.current_user",
                "github_get_current_user",
                assertions=(
                    StatusSuccess(),
                    HasKeys(("user",), ("login", "id", "html_url")),
                    Equals(("user", "login"), FixtureRef("github.login")),
                ),
            ),
            ReadCheck(
                "github.read_repository",
                "github_get_repository",
                {"repo": FixtureRef("github.read_repo")},
                assertions=(
                    StatusSuccess(),
                    HasKeys(
                        ("repository",),
                        ("full_name", "private", "default_branch", "html_url"),
                    ),
                    Equals(("repository", "full_name"), FixtureRef("github.read_repo")),
                    Equals(("repository", "private"), True),
                ),
            ),
            ReadCheck(
                "github.read_issue",
                "github_get_issue",
                {
                    "repo": FixtureRef("github.read_repo"),
                    "issue_number": FixtureRef("github.issue_number"),
                },
                assertions=(
                    StatusSuccess(),
                    HasKeys(
                        ("issue",),
                        ("number", "title", "state", "labels", "user", "html_url"),
                    ),
                    Equals(("issue", "number"), FixtureRef("github.issue_number")),
                    Equals(("issue", "title"), "xagent smoke seed issue"),
                    Equals(("issue", "state"), "open"),
                    Equals(("issue", "is_pull_request"), False),
                ),
            ),
            ReadCheck(
                "github.read_commits",
                "github_list_commits",
                {
                    "repo": FixtureRef("github.read_repo"),
                    "path": FixtureRef("github.seed_file_path"),
                    "limit": 1,
                },
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("commits", "truncated")),
                    Length(("commits",), 1, 1),
                    EachHasKeys(("commits",), ("sha", "message", "author", "date")),
                    Equals(("commits", 0, "message"), "xagent smoke seed"),
                ),
            ),
            ReadCheck(
                "github.read_pull_request",
                "github_get_pull_request",
                {
                    "repo": FixtureRef("github.read_repo"),
                    "pull_number": FixtureRef("github.pull_number"),
                },
                assertions=(
                    StatusSuccess(),
                    HasKeys(
                        ("pull_request",),
                        ("number", "title", "state", "head", "base", "draft"),
                    ),
                    Equals(
                        ("pull_request", "number"),
                        FixtureRef("github.pull_number"),
                    ),
                    Equals(("pull_request", "title"), "xagent smoke seed pull request"),
                    Equals(("pull_request", "state"), "open"),
                    Equals(("pull_request", "draft"), False),
                    Equals(("pull_request", "head"), FixtureRef("github.pr_branch")),
                ),
            ),
        ),
        exemptions=(
            *(
                ToolExemption(tool, _GITHUB_READS_BEYOND_THE_FIVE)
                for tool in (
                    "github_get_file_contents",
                    "github_get_latest_release",
                    "github_get_ref_status",
                    "github_list_issues",
                    "github_list_pull_requests",
                    "github_list_workflow_runs",
                    "github_search_code",
                    "github_search_repositories",
                )
            ),
            *_exemptions(
                issue=_GITHUB_TIER_1,
                reads=("github_count_commits", "github_list_branches"),
                in_place_edits=("github_update_release",),
                writes_without_cleanup=(
                    "github_comment_on_issue",
                    "github_create_branch",
                    "github_create_issue",
                    "github_create_or_update_file",
                    "github_create_pull_request",
                    "github_create_release",
                    "github_update_submodule",
                ),
            ),
        ),
    ),
    "gmail": ConnectorChecks(
        "gmail",
        reads=(
            ReadCheck(
                "gmail.search_seed_message",
                "gmail_search_messages",
                {
                    "label_ids": [FixtureRef("gmail.seed_label_id")],
                    "max_results": 10,
                },
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("messages",)),
                    Length(("messages",), 1, 1),
                    EachHasKeys(
                        ("messages",),
                        ("id", "threadId", "snippet", "subject", "from"),
                    ),
                    Equals(("messages", 0, "subject"), "xagent smoke seed message"),
                ),
            ),
        ),
        exemptions=(
            *_exemptions(
                issue=_GOOGLE_TIER_1,
                reads=("gmail_read_labels", "gmail_read_threads"),
                writes=("gmail_manage_labels",),
                writes_without_cleanup=("gmail_send_messages",),
            ),
        ),
    ),
    # Tier 2 (#3573): the connector's only read that takes no object id or
    # query is the tool its L3 probe calls, so that tool keeps the L3 row and
    # carries the check.
    "google-ads": ConnectorChecks(
        "google-ads",
        reads=(
            _declared_l3("google-ads"),
            ReadCheck(
                "google-ads.list_accessible_customers",
                "google_ads_list_accessible_customers",
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("customer_ids",)),
                    IsType(("customer_ids",), "array"),
                ),
            ),
        ),
        exemptions=_exemptions(issue=_TIER_2, reads=("google_ads_search",)),
    ),
    "google-analytics": ConnectorChecks(
        "google-analytics",
        reads=(
            _declared_l3("google-analytics"),
            ReadCheck(
                "google-analytics.run_report",
                "google_analytics_run_report",
                {
                    "property_id": FixtureRef("google-analytics.property_id"),
                    "metrics": ["sessions"],
                    "date_ranges": [
                        {"start_date": "7daysAgo", "end_date": "yesterday"}
                    ],
                },
                assertions=(
                    StatusSuccess(),
                    HasKeys(
                        (),
                        (
                            "query",
                            "metric_headers",
                            "totals",
                            "rows",
                            "row_count",
                            "returned_count",
                            "has_more",
                            "truncated",
                        ),
                    ),
                    HasKeys(
                        ("query",),
                        ("property_id", "metrics", "date_ranges", "limit", "offset"),
                    ),
                    IsType(("rows",), "array"),
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_GOOGLE_TIER_1,
            reads=("google_analytics_get_metadata",),
        ),
    ),
    "google-calendar": ConnectorChecks(
        "google-calendar",
        reads=(_declared_l3("google-calendar"),),
        exemptions=_exemptions(
            issue=_GOOGLE_TIER_1,
            reads=(
                "google_calendar_get_event",
                "google_calendar_meeting_time",
                "google_calendar_find_free_slots",
            ),
            writes=(
                "google_calendar_create_events",
                "google_calendar_delete_events",
                "google_calendar_update_events",
                "google_calendar_respond_to_event",
            ),
        ),
    ),
    "google-docs": ConnectorChecks(
        "google-docs",
        reads=(
            ReadCheck(
                "google-docs.read_fixture",
                "google_docs_get_document",
                {"document_id": FixtureRef("google-docs.document_id")},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("document_id", "title", "content")),
                    Equals(("document_id",), FixtureRef("google-docs.document_id")),
                    Equals(("title",), "xagent-smoke-seed-doc"),
                    Contains(("content",), "xagent smoke seed document"),
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_GOOGLE_TIER_1,
            reads=("google_docs_list_comments",),
            in_place_edits=(
                "google_docs_append_text",
                "google_docs_batch_update",
                "google_docs_replace_text",
            ),
            writes_without_cleanup=("google_docs_create_document",),
        ),
    ),
    "google-drive": ConnectorChecks(
        "google-drive",
        reads=(
            ReadCheck(
                "google-drive.search_seed_folder",
                "google_drive_search",
                {
                    "query": (
                        "name = 'xagent-smoke-seed' and "
                        "mimeType = 'application/vnd.google-apps.folder' and "
                        "'root' in parents and "
                        "trashed = false"
                    ),
                    "max_results": 10,
                },
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("files", "truncated")),
                    Length(("files",), 1, 1),
                    EachHasKeys(("files",), ("id", "name", "mimeType", "modifiedTime")),
                    Equals(
                        ("files", 0, "id"), FixtureRef("google-drive.seed_folder_id")
                    ),
                ),
            ),
            ReadCheck(
                "google-drive.read_seed_file",
                "google_drive_get_file_content",
                {"file_id": FixtureRef("google-docs.document_id")},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("file", "content", "encoding", "truncated")),
                    HasKeys(("file",), ("id", "name", "mimeType")),
                    Equals(("file", "id"), FixtureRef("google-docs.document_id")),
                    Equals(("file", "name"), "xagent-smoke-seed-doc"),
                    Equals(("encoding",), "utf-8"),
                    Contains(("content",), "xagent smoke seed document"),
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_GOOGLE_TIER_1,
            reads=("google_drive_download_file", "google_drive_list_permissions"),
            writes=(
                "google_drive_create_folder",
                "google_drive_move_file",
                "google_drive_remove_permission",
                "google_drive_rename_file",
                "google_drive_share_file",
                "google_drive_update_file_content",
                "google_drive_update_permission",
                "google_drive_upload_file",
            ),
        ),
        writes=(_GOOGLE_DRIVE_WRITE,),
        sweep=_GOOGLE_DRIVE_SWEEP,
    ),
    "google-sheets": ConnectorChecks(
        "google-sheets",
        reads=(
            ReadCheck(
                "google-sheets.read_fixture",
                "google_sheets_get_spreadsheet",
                {"spreadsheet_id": FixtureRef("google-sheets.spreadsheet_id")},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("spreadsheet_id", "title", "url", "sheets")),
                    Equals(
                        ("spreadsheet_id",),
                        FixtureRef("google-sheets.spreadsheet_id"),
                    ),
                    Equals(("title",), "xagent-smoke-seed-sheet"),
                    Length(("sheets",), 1, 1),
                    EachHasKeys(
                        ("sheets",), ("sheet_id", "title", "row_count", "column_count")
                    ),
                ),
            ),
            ReadCheck(
                "google-sheets.read_seed_range",
                "google_sheets_read_range",
                {
                    "spreadsheet_id": FixtureRef("google-sheets.spreadsheet_id"),
                    "range_name": "A1:B3",
                },
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("range", "rows", "truncated")),
                    Length(("rows",), 3, 3),
                    Equals(("rows", 0, "row"), 1),
                    Equals(("rows", 0, "values", 0), "item"),
                    Equals(("rows", 0, "values", 1), "quantity"),
                    Equals(("rows", 1, "values", 0), "alpha"),
                    Equals(("rows", 1, "values", 1), "1"),
                    Equals(("rows", 2, "row"), 3),
                    Equals(("rows", 2, "values", 0), "beta"),
                    Equals(("rows", 2, "values", 1), "2"),
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_GOOGLE_TIER_1,
            writes=(
                "google_sheets_update_range",
                "google_sheets_append_rows",
                "google_sheets_clear_range",
                "google_sheets_add_sheet",
                "google_sheets_delete_sheet",
            ),
            writes_without_cleanup=("google_sheets_create_spreadsheet",),
        ),
    ),
    "google-slides": ConnectorChecks(
        "google-slides",
        reads=(
            ReadCheck(
                "google-slides.read_fixture",
                "google_slides_get_presentation",
                {"presentation_id": FixtureRef("google-slides.presentation_id")},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("presentation_id", "title", "slide_count", "slides")),
                    Equals(
                        ("presentation_id",),
                        FixtureRef("google-slides.presentation_id"),
                    ),
                    Equals(("title",), "xagent-smoke-seed-slides"),
                    Equals(("slide_count",), 1),
                ),
            ),
        ),
        exemptions=(
            *_exemptions(
                issue=_GOOGLE_TIER_1,
                writes=(
                    "google_slides_add_slide",
                    "google_slides_update_slide",
                    "google_slides_delete_slide",
                    "google_slides_batch_update",
                ),
                writes_without_cleanup=(
                    "google_slides_create_presentation",
                    "google_slides_import_pptx",
                ),
            ),
            ToolExemption(
                "google_slides_get_slide_thumbnail",
                _SLIDE_THUMBNAIL_WITHOUT_SLIDE_ID,
            ),
        ),
    ),
    # The test account has no seeded objects yet (#3572): a check asserts shape,
    # and content only that every portal has (CONTACT and its email property).
    "hubspot": ConnectorChecks(
        "hubspot",
        reads=(
            ReadCheck(
                "hubspot.search_contacts",
                "search_crm_objects",
                {"objectType": "CONTACT", "limit": 1, "properties": ["email"]},
                payload="json_text",
                assertions=(
                    HasKeys((), ("results", "total", "offset")),
                    EachHasKeys(("results",), ("id", "properties")),
                    Length(("results",), max=1),
                ),
                require_read_only_hint=True,
            ),
            ReadCheck(
                "hubspot.query_crm_data",
                "query_crm_data",
                {"sql": "SELECT hs_object_id FROM contacts LIMIT 1"},
                payload="json_text",
                assertions=(
                    HasKeys((), ("results",)),
                    IsType(("results",), "array"),
                ),
                require_read_only_hint=True,
            ),
            ReadCheck(
                "hubspot.object_types",
                "discover_hubspot_schema",
                {
                    "query": {
                        "_queryType": "GET_OBJECT_TYPES",
                        "typeNameFilter": ["CONTACT"],
                        "limit": 1,
                    }
                },
                payload="json_text",
                assertions=(
                    HasKeys((), ("objectTypeResults",)),
                    HasKeys(("objectTypeResults",), ("results", "hasMore")),
                    EachHasKeys(
                        ("objectTypeResults", "results"),
                        ("typeName", "objectTypeId", "readAccess", "writeAccess"),
                    ),
                    IsType(("objectTypeResults", "hasMore"), "boolean"),
                    Length(("objectTypeResults", "results"), min=1),
                    Equals(("objectTypeResults", "results", 0, "typeName"), "CONTACT"),
                ),
                require_read_only_hint=True,
            ),
            ReadCheck(
                "hubspot.search_properties",
                "search_properties",
                {"objectType": "CONTACT", "keywords": ["email"]},
                payload="json_text",
                assertions=(
                    HasKeys((), ("results",)),
                    EachHasKeys(("results",), ("name", "label")),
                    Length(("results",), min=1),
                ),
                require_read_only_hint=True,
            ),
            ReadCheck(
                "hubspot.search_segments",
                "query_segments",
                {"operation": {"type": "SearchSegmentsQuery", "limit": 1}},
                payload="json_text",
                assertions=(HasKeys(("result",), ("segments",)),),
                require_read_only_hint=True,
            ),
        ),
    ),
    "jira": _jira_checks(),
    # Create-only (#3655): its one tool files a ticket no tool of the server
    # can delete, and its L3 slot stays unprobeable for the same reason.
    "jira-ticket": ConnectorChecks(
        "jira-ticket",
        reads=(UnprobeableCheck("jira-ticket.l3_probe", "write_only"),),
        exemptions=(ToolExemption("jira_ticket_create", WRITE_WITHOUT_CLEANUP),),
    ),
    "magento": _magento_checks(),
    "miro": ConnectorChecks(
        "miro",
        reads=(
            ReadCheck(
                "miro.current_user",
                "user_who_am_i",
                payload="structured_content",
                assertions=(HasKeys((), ("user_id",)),),
                require_read_only_hint=True,
            ),
        ),
    ),
    "notion": ConnectorChecks(
        "notion",
        reads=(
            ReadCheck(
                "notion.current_user",
                "notion-get-self",
                payload="json_text",
                assertions=(
                    HasKeys((), ("workspace", "user")),
                    HasKeys(("user",), ("id",)),
                ),
                require_read_only_hint=True,
            ),
        ),
    ),
    "onedrive": _onedrive_checks(),
    # Tier 2 (#3573). Which $select fields Graph returns for every message,
    # event or contact has not been checked against a live mailbox, so a list
    # item asserts its id alone.
    "outlook": ConnectorChecks(
        "outlook",
        reads=(
            _declared_l3("outlook"),
            ReadCheck(
                "outlook.get_profile",
                "outlook_get_profile",
                assertions=(
                    StatusSuccess(),
                    HasKeys(("user",), ("id", "userPrincipalName")),
                    IsType(("user", "id"), "string"),
                ),
            ),
            ReadCheck(
                "outlook.list_messages",
                "outlook_list_messages",
                {"top": 1},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("messages", "next_link")),
                    EachHasKeys(("messages",), ("id",)),
                    Length(("messages",), max=1),
                ),
            ),
            ReadCheck(
                "outlook.list_events",
                "outlook_list_events",
                {"top": 1},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("events", "next_link")),
                    EachHasKeys(("events",), ("id",)),
                    Length(("events",), max=1),
                ),
            ),
            ReadCheck(
                "outlook.list_contacts",
                "outlook_list_contacts",
                {"top": 1},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("contacts", "next_link")),
                    EachHasKeys(("contacts",), ("id",)),
                    Length(("contacts",), max=1),
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=("outlook_get_message",),
            writes=("outlook_create_event", "outlook_delete_event"),
            in_place_edits=("outlook_update_event",),
            writes_without_cleanup=("outlook_send_message",),
        ),
    ),
    # Tier 2 (#3573). A list takes no page size, so no check bounds its
    # length, and a page too large for the output limit is projected down to
    # each item's id and label (and a plan's web_url), so an item asserts
    # only the keys that survive that projection.
    "planner": ConnectorChecks(
        "planner",
        reads=(
            _declared_l3("planner"),
            ReadCheck(
                "planner.list_my_plans",
                "planner_list_my_plans",
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("plans", "next_link", "truncated")),
                    EachHasKeys(("plans",), ("id", "web_url")),
                    IsType(("truncated",), "boolean"),
                ),
            ),
            ReadCheck(
                "planner.list_my_tasks",
                "planner_list_my_tasks",
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("tasks", "next_link", "truncated")),
                    EachHasKeys(("tasks",), ("id",)),
                    IsType(("truncated",), "boolean"),
                ),
            ),
            ReadCheck(
                "planner.list_my_groups",
                "planner_list_my_groups",
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("groups", "next_link", "truncated")),
                    EachHasKeys(("groups",), ("id",)),
                    IsType(("truncated",), "boolean"),
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=(
                "planner_list_plans",
                "planner_get_plan",
                "planner_list_buckets",
                "planner_list_tasks",
                "planner_get_task",
                "planner_get_task_details",
            ),
            writes=(
                "planner_create_plan",
                "planner_delete_plan",
                "planner_create_bucket",
                "planner_delete_bucket",
                "planner_create_task",
                "planner_delete_task",
                "planner_add_checklist_item",
                "planner_delete_checklist_item",
            ),
            in_place_edits=(
                "planner_update_task",
                "planner_update_task_description",
                "planner_assign_task",
                "planner_unassign_task",
                "planner_set_checklist_item_checked",
            ),
        ),
    ),
    "powerpoint": ConnectorChecks(
        "powerpoint",
        reads=(
            ReadCheck(
                "powerpoint.read_fixture",
                "powerpoint_list_slides",
                {"file_path": FixtureRef("powerpoint.file_path")},
                assertions=(StatusSuccess(), Equals(("total_count",), 1)),
            ),
            ReadCheck(
                "powerpoint.read_slide_text",
                "powerpoint_get_slide_text",
                {"file_path": FixtureRef("powerpoint.file_path"), "slide_index": 0},
                assertions=(
                    StatusSuccess(),
                    # The slide's one text box.
                    Equals(("total_count",), 1),
                    Equals(("shapes", 0, "text"), "xagent smoke seed presentation"),
                ),
            ),
            ReadCheck(
                "powerpoint.read_presentation_text",
                "powerpoint_get_presentation_text",
                {"file_path": FixtureRef("powerpoint.file_path")},
                assertions=(
                    StatusSuccess(),
                    Equals(("total_count",), 1),
                    Length(("slides", 0, "shapes"), 1, 1),
                    Equals(
                        ("slides", 0, "shapes", 0), "xagent smoke seed presentation"
                    ),
                    Equals(("slides", 0, "notes"), None),
                ),
            ),
        ),
        exemptions=_microsoft_365_exemptions(
            "PowerPoint",
            reads=("powerpoint_list_slide_layouts",),
            writes=("powerpoint_add_slide", "powerpoint_delete_slide"),
            in_place_edits=("powerpoint_set_shape_text",),
            writes_without_cleanup=("powerpoint_create_presentation",),
        ),
    ),
    # Tier 2 (#3573). get_site and every list take a site id; Graph's "root"
    # alias names the tenant's root site, so no fixture is needed. list_drives takes no
    # page size, so its list has no length bound.
    "sharepoint": ConnectorChecks(
        "sharepoint",
        reads=(
            _declared_l3("sharepoint"),
            ReadCheck(
                "sharepoint.get_root_site",
                "sharepoint_get_root_site",
                assertions=(
                    StatusSuccess(),
                    HasKeys(("site",), ("id", "webUrl")),
                    IsType(("site", "id"), "string"),
                ),
            ),
            ReadCheck(
                "sharepoint.get_site",
                "sharepoint_get_site",
                {"site_id": "root"},
                assertions=(
                    StatusSuccess(),
                    HasKeys(("site",), ("id", "webUrl")),
                    IsType(("site", "id"), "string"),
                ),
            ),
            ReadCheck(
                "sharepoint.list_drives",
                "sharepoint_list_drives",
                {"site_id": "root"},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("drives", "truncated")),
                    EachHasKeys(("drives",), ("id", "name")),
                    IsType(("truncated",), "boolean"),
                ),
            ),
            ReadCheck(
                "sharepoint.list_items",
                "sharepoint_list_items",
                {"site_id": "root", "top": 1},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("items", "truncated")),
                    EachHasKeys(("items",), ("id", "name")),
                    IsType(("truncated",), "boolean"),
                    Length(("items",), max=1),
                ),
            ),
            ReadCheck(
                "sharepoint.list_lists",
                "sharepoint_list_lists",
                {"site_id": "root", "top": 1},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("lists", "truncated")),
                    EachHasKeys(("lists",), ("id", "name")),
                    IsType(("truncated",), "boolean"),
                    Length(("lists",), max=1),
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=(
                "sharepoint_search_sites",
                "sharepoint_search_files",
                "sharepoint_get_file_content",
                "sharepoint_download_file",
                "sharepoint_list_list_items",
            ),
            writes=(
                "sharepoint_create_list_item",
                "sharepoint_delete_list_item",
                "sharepoint_move_item",
                "sharepoint_upload_text_file",
                "sharepoint_upload_file",
            ),
            in_place_edits=("sharepoint_update_list_item",),
        ),
    ),
    "slack": _slack_checks(),
    "teams": _teams_checks(),
    "word": ConnectorChecks(
        "word",
        reads=(
            ReadCheck(
                "word.read_fixture",
                "word_get_document_text",
                {"file_path": FixtureRef("word.file_path")},
                assertions=(
                    StatusSuccess(),
                    Contains(("text",), "xagent smoke seed document"),
                    Contains(("text",), "second seeded paragraph"),
                ),
            ),
            ReadCheck(
                "word.list_paragraphs",
                "word_list_paragraphs",
                {"file_path": FixtureRef("word.file_path")},
                assertions=(
                    StatusSuccess(),
                    Equals(("total_paragraphs",), 2),
                    Equals(("paragraphs", 0, "text"), "xagent smoke seed document"),
                    Equals(("paragraphs", 1, "text"), "second seeded paragraph"),
                ),
            ),
        ),
        exemptions=_microsoft_365_exemptions(
            "Word",
            in_place_edits=(
                "word_set_paragraph_text",
                "word_append_paragraph",
                "word_add_heading",
                "word_insert_page_break",
                "word_replace_text",
            ),
            writes_without_cleanup=("word_create_document",),
        ),
    ),
    "zendesk": ConnectorChecks(
        "zendesk",
        reads=(
            _declared_l3("zendesk"),
            ReadCheck(
                "zendesk.list_tickets",
                "zendesk_list_tickets",
                {"limit": 1},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("tickets", "has_more", "after_cursor", "truncated")),
                    EachHasKeys(
                        ("tickets",),
                        (
                            "id",
                            "subject",
                            "status",
                            "priority",
                            "requester_id",
                            "assignee_id",
                            "group_id",
                            "tags",
                            "created_at",
                            "updated_at",
                        ),
                    ),
                    Length(("tickets",), max=1),
                ),
            ),
            ReadCheck(
                "zendesk.list_organizations",
                "zendesk_list_organizations",
                {"limit": 1},
                assertions=(
                    StatusSuccess(),
                    HasKeys(
                        (), ("organizations", "has_more", "after_cursor", "truncated")
                    ),
                    EachHasKeys(
                        ("organizations",),
                        ("id", "name", "domain_names", "created_at"),
                    ),
                    Length(("organizations",), max=1),
                ),
            ),
            ReadCheck(
                "zendesk.list_macros",
                "zendesk_list_macros",
                {"limit": 1},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("macros", "has_more", "after_cursor", "truncated")),
                    EachHasKeys(
                        ("macros",), ("id", "title", "description", "updated_at")
                    ),
                    Length(("macros",), max=1),
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=(
                "zendesk_search",
                "zendesk_get_ticket",
                "zendesk_list_ticket_comments",
                "zendesk_get_user",
                "zendesk_search_users",
                "zendesk_get_organization",
                "zendesk_search_articles",
                "zendesk_get_article",
                "zendesk_search_macros",
                "zendesk_get_macro",
                "zendesk_preview_macro",
                "zendesk_list_side_conversations",
                "zendesk_get_side_conversation",
            ),
            writes=(
                "zendesk_create_ticket",
                "zendesk_update_ticket",
                "zendesk_delete_ticket",
                "zendesk_reply_to_ticket",
                "zendesk_add_internal_note",
                "zendesk_create_side_conversation",
                "zendesk_reply_to_side_conversation",
                "zendesk_update_side_conversation",
                "zendesk_apply_macro",
            ),
        ),
    ),
    "zoom": ConnectorChecks(
        "zoom",
        reads=(
            _declared_l3("zoom"),
            ReadCheck(
                "zoom.list_meetings",
                "zoom_list_meetings",
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("meetings", "next_page_token")),
                    IsType(("meetings",), "array"),
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=(
                "zoom_get_meeting",
                "zoom_list_recordings",
                "zoom_get_meeting_transcript",
            ),
            writes_without_cleanup=("zoom_create_meeting",),
        ),
    ),
    "linear": ConnectorChecks(
        "linear",
        reads=(
            _declared_l3("linear"),
            _linear_list_check("list_teams", "teams", ("id", "key", "name")),
            _linear_list_check(
                "list_projects",
                "projects",
                ("id", "name", "status", "progress", "url", "teams"),
            ),
            _linear_list_check(
                "search_users", "users", ("id", "name", "email", "active")
            ),
            _linear_list_check(
                "search_issues",
                "issues",
                (
                    "id",
                    "identifier",
                    "title",
                    "priority",
                    "url",
                    "createdAt",
                    "updatedAt",
                    "state",
                    "assignee",
                    "team",
                    "project",
                    "labels",
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=(
                "linear_get_issue",
                "linear_list_comments",
                "linear_list_labels",
                "linear_list_workflow_states",
            ),
            in_place_edits=("linear_update_issue",),
            writes_without_cleanup=("linear_create_issue", "linear_add_comment"),
        ),
    ),
    "mixpanel": ConnectorChecks(
        "mixpanel",
        reads=(
            ReadCheck(
                "mixpanel.query_engage",
                "mixpanel_query_engage",
                {},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("engage", "truncated")),
                    HasKeys(("engage",), ("page", "page_size", "results", "total")),
                    IsType(("engage", "results"), "array"),
                    IsType(("engage", "total"), "number"),
                    IsType(("truncated",), "boolean"),
                ),
            ),
        ),
        exemptions=(
            *(
                ToolExemption(tool, _MIXPANEL_QUERY_API_NEEDS_A_PAID_PLAN)
                for tool in (
                    "mixpanel_list_event_names",
                    "mixpanel_get_top_events",
                    "mixpanel_list_funnels",
                )
            ),
            *_exemptions(
                issue=_TIER_2,
                reads=(
                    "mixpanel_get_event_properties",
                    "mixpanel_query_user_activity",
                    "mixpanel_query_segmentation",
                    "mixpanel_query_retention",
                    "mixpanel_query_funnel",
                    "mixpanel_list_annotations",
                    "mixpanel_export_events",
                ),
                writes_without_cleanup=("mixpanel_create_annotation",),
            ),
        ),
    ),
    "intercom": ConnectorChecks(
        "intercom",
        reads=(
            _declared_l3("intercom"),
            ReadCheck(
                "intercom.list_conversations",
                "intercom_list_conversations",
                # Not the L3 probe's call: its default `state` is "open", which
                # a QA workspace usually has no conversation in, and the item
                # keys would never be asserted.
                {"state": "all", "limit": 1},
                assertions=(
                    StatusSuccess(),
                    HasKeys(
                        (), ("conversations", "total_count", "has_more", "next_cursor")
                    ),
                    EachHasKeys(
                        ("conversations",),
                        (
                            "id",
                            "state",
                            "title",
                            "subject",
                            "preview",
                            "created_at",
                            "updated_at",
                        ),
                    ),
                    Length(("conversations",), max=1),
                    IsType(("has_more",), "boolean"),
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=(
                "intercom_get_contact",
                "intercom_get_conversation",
                "intercom_search_contacts",
            ),
            in_place_edits=("intercom_close_conversation",),
            writes_without_cleanup=(
                "intercom_add_internal_note",
                "intercom_reply_to_conversation",
            ),
        ),
    ),
    "chargebee": ConnectorChecks(
        "chargebee",
        reads=(
            # The L3 probe lists one customer, which covers that list tool.
            _declared_l3("chargebee"),
            _chargebee_list_check("subscription", ("id", "customer_id", "status")),
            _chargebee_list_check("invoice", ("id", "customer_id", "status")),
            _chargebee_list_check("transaction", ("id", "type", "currency_code")),
        ),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=(
                "chargebee_get_customer",
                "chargebee_get_subscription",
                "chargebee_get_invoice",
                "chargebee_get_transaction",
            ),
        ),
    ),
    "zoho-desk": ConnectorChecks(
        "zoho-desk",
        # The L3 probe lists one department, which covers that tool. The rest
        # waits for a live organization (xorbitsai/xagent-saas#3706).
        reads=(_declared_l3("zoho-desk"),),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=(
                "zoho_desk_list_tickets",
                "zoho_desk_search_tickets",
                "zoho_desk_get_ticket",
                "zoho_desk_list_ticket_threads",
                "zoho_desk_get_ticket_thread",
                "zoho_desk_list_ticket_comments",
                "zoho_desk_get_ticket_comment",
                "zoho_desk_get_contact",
                "zoho_desk_search_contacts",
            ),
            writes=(
                "zoho_desk_create_ticket",
                "zoho_desk_send_reply",
                "zoho_desk_add_comment",
            ),
            in_place_edits=("zoho_desk_update_ticket",),
        ),
    ),
    "quickbooks": ConnectorChecks(
        "quickbooks",
        # The L3 probe reads the connected company, which covers that tool.
        # The rest waits for a live company (ITDEV-1136).
        reads=(_declared_l3("quickbooks"),),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=(
                "quickbooks_query",
                "quickbooks_get_entity",
                "quickbooks_get_report",
            ),
            writes=(
                "quickbooks_create_entity",
                "quickbooks_delete_entity",
                "quickbooks_send_entity",
            ),
            in_place_edits=(
                "quickbooks_update_entity",
                "quickbooks_void_entity",
            ),
        ),
    ),
    "cosmos": ConnectorChecks(
        "cosmos",
        reads=(
            # The L3 probe reads the configured database and lists its
            # containers, which covers that tool.
            _declared_l3("cosmos"),
            ReadCheck(
                "cosmos.list_databases",
                "cosmos_list_databases",
                {},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("databases", "configured_database", "truncated")),
                    IsType(("databases",), "array"),
                    IsType(("truncated",), "boolean"),
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=("cosmos_query_container", "cosmos_read_item"),
        ),
    ),
    "deputy": ConnectorChecks(
        "deputy",
        reads=(
            _declared_l3("deputy"),
            # The resource is a Deputy object type, not an object id.
            ReadCheck(
                "deputy.list_companies",
                "deputy_list_resource",
                {"resource": "Company"},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("records", "truncated")),
                    IsType(("records",), "array"),
                    IsType(("truncated",), "boolean"),
                ),
            ),
            ReadCheck(
                "deputy.employee_info",
                "deputy_resource_info",
                {"resource": "Employee"},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("info",)),
                    IsType(("info",), "object"),
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=("deputy_get_resource", "deputy_query_resource"),
            in_place_edits=("deputy_update_resource",),
            writes_without_cleanup=("deputy_add_employee", "deputy_create_resource"),
        ),
    ),
    "employment-hero": ConnectorChecks(
        "employment-hero",
        reads=(
            _declared_l3("employment-hero"),
            # The list's own `data` envelope, as Employment Hero documents it:
            # {"items": [...], ...}. The server has not run against a live
            # account, so a live answer that differs fails here first.
            ReadCheck(
                "employment-hero.list_organisations",
                "employment_hero_list_organisations",
                {"item_per_page": 1},
                assertions=(
                    StatusSuccess(),
                    HasKeys((), ("organisations",)),
                    IsType(("organisations",), "object"),
                    HasKeys(("organisations",), ("items",)),
                    IsType(("organisations", "items"), "array"),
                    Length(("organisations", "items"), max=1),
                ),
            ),
        ),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=(
                "employment_hero_get_current_user",
                "employment_hero_get_employee",
                "employment_hero_get_leave_balances",
                "employment_hero_list_employees",
                "employment_hero_list_leave_categories",
                "employment_hero_list_leave_requests",
                "employment_hero_list_team_employees",
                "employment_hero_list_teams",
                "employment_hero_list_timesheet_entries",
            ),
            in_place_edits=("employment_hero_approve_leave_request",),
            writes_without_cleanup=("employment_hero_create_leave_request",),
        ),
    ),
    "xero": ConnectorChecks(
        "xero",
        reads=(
            _declared_l3("xero"),
            _xero_list_check("accounts", paged=False),
            _xero_list_check("contact_groups", paged=False),
            _xero_list_check("items", paged=False),
            _xero_list_check("tax_rates", paged=False),
            _xero_list_check("tracking_categories", paged=False),
            _xero_list_check("contacts", paged=True),
            _xero_list_check("invoices", paged=True),
            _xero_list_check("credit_notes", paged=True),
            _xero_list_check("bank_transactions", paged=True),
            _xero_list_check("payments", paged=True),
            _xero_list_check("quotes", paged=True, capped=False),
            _xero_list_check("manual_journals", paged=True),
        ),
        exemptions=_exemptions(
            issue=_TIER_2,
            reads=(
                "list_aged_payables_by_contact",
                "list_aged_receivables_by_contact",
                "list_invoice_history",
                "list_overdue_invoices",
                "list_paid_invoices",
                "list_profit_and_loss",
                "list_receivables_ageing",
                "list_report_balance_sheet",
                "list_trial_balance",
            ),
            in_place_edits=(
                "update_bank_transaction",
                "update_contact",
                "update_credit_note",
                "update_invoice",
                "update_item",
                "update_manual_journal",
                "update_quote",
                "update_tracking_category",
                "update_tracking_options",
            ),
            writes_without_cleanup=(
                "create_bank_transaction",
                "create_contact",
                "create_credit_note",
                "create_invoice",
                "create_item",
                "create_manual_journal",
                "create_payment",
                "create_quote",
                "create_tracking_category",
                "create_tracking_options",
            ),
        ),
    ),
}


# Builtin connectors that have not adopted V2 yet (#3565). The coverage test
# skips them; every other builtin connector is in CONNECTOR_CHECKS, and each
# tool of an in-repo (``python -m``) one has a check or an exemption. The list
# only shrinks: a connector leaves it in the PR that adds its declaration, and
# a new connector ships with its declaration instead of joining it.
LEGACY_CONNECTORS: frozenset[str] = frozenset(
    {
        "aws",
        "chartmogul",
        "chrome-devtools",
        "facebook",
        "fireflies",
        "freshdesk",
        "google-maps",
        "google-search-console",
        "granola",
        "instagram",
        "linkedin",
        "meta-ads",
        "myob",
        "posthog",
        "rocketlane",
        "salesforce",
        "shopify",
        "stripe",
        "whatsapp",
    }
)


def connector_checks_for(app_id: str) -> ConnectorChecks | None:
    """The declaration the engine runs for ``app_id``, or None for an app
    with neither V2 checks nor an L3 declaration (a custom catalog app)."""
    declared = CONNECTOR_CHECKS.get(app_id)
    if declared is not None:
        return declared
    check = l3_read_check(app_id)
    if check is None:
        return None
    return ConnectorChecks(app_id, reads=(check,))
