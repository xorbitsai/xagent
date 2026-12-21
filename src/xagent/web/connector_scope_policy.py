"""Versioned personal OAuth decisions. No raw scopes or tool names from clients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class InvalidSelection(ValueError):
    """A stale, malformed or unsupported personal selection."""


@dataclass(frozen=True)
class Capability:
    scope: str
    tools: tuple[str, ...]


@dataclass(frozen=True)
class ConnectorScopePolicy:
    provider: str
    version: str
    required: tuple[str, ...]
    base: Capability
    options: dict[str, dict[bool | str, Capability | None]]

    def describe(self) -> dict[str, Any]:
        options = []
        for name, values in self.options.items():
            if False in values:
                options.append(
                    {"id": name, "type": "boolean", "default": name == "mail_read"}
                )
            else:
                options.append(
                    {
                        "id": name,
                        "type": "enum",
                        "values": list(values),
                        "default": "none",
                    }
                )
        return {
            "policy_version": self.version,
            "required": list(self.required),
            "options": options,
        }


def toggle(scope: str, *tools: str) -> dict[bool | str, Capability | None]:
    return {False: None, True: Capability(scope, tools)}


_POLICIES = {
    "linear": ConnectorScopePolicy(
        "linear",
        "linear.v1",
        ("read",),
        Capability(
            "read",
            (
                "get_current_user",
                "list_teams",
                "list_workflow_states",
                "list_labels",
                "search_users",
                "search_issues",
                "get_issue",
                "list_comments",
                "list_projects",
            ),
        ),
        {
            "issues_manage": toggle("issues:create", "create_issue", "update_issue"),
            "comments_create": toggle("comments:create", "add_comment"),
        },
    ),
    "outlook": ConnectorScopePolicy(
        "microsoft",
        "outlook.v1",
        ("identity", "keep_connected"),
        Capability("User.Read", ("get_profile",)),
        {
            "mail_read": toggle("Mail.Read", "list_messages", "get_message"),
            "mail_send": toggle("Mail.Send", "send_message"),
            "calendar": {
                "none": None,
                "read": Capability("Calendars.Read", ("list_events",)),
                "write": Capability(
                    "Calendars.ReadWrite",
                    ("list_events", "create_event", "update_event", "delete_event"),
                ),
            },
            "contacts_read": toggle("Contacts.Read", "list_contacts"),
        },
    ),
}


def policy_for(app_id: str, provider: str) -> dict[str, Any] | None:
    policy = _POLICIES.get(app_id)
    return policy.describe() if policy and policy.provider == provider else None


def normalize(provider: str, raw: object) -> frozenset[str]:
    if isinstance(raw, str):
        raw = raw.split()
    if not isinstance(raw, list) or not all(
        isinstance(v, str) and v.strip() for v in raw
    ):
        return frozenset()
    if provider == "microsoft":
        # Graph may qualify delegated names. offline_access is evidenced by
        # issuance of the refresh token, not membership of the resource grant.
        return frozenset(
            v.removeprefix("https://graph.microsoft.com/")
            for v in raw
            if v != "offline_access"
        )
    return frozenset(raw)


@dataclass(frozen=True)
class ScopeDecision:
    provider: str
    selection: dict[str, Any]
    requested: frozenset[str]
    tools: frozenset[str]

    def accepts(self, raw: object) -> bool:
        return normalize(self.provider, raw) == self.requested - {"offline_access"}

    def snapshot(self) -> dict[str, Any]:
        return {
            "selection": self.selection,
            "requested": sorted(self.requested),
            "tools": sorted(self.tools),
        }


def resolve(app_id: str, provider: str, selection: object) -> ScopeDecision:
    policy = _POLICIES.get(app_id)
    if (
        not policy
        or provider != policy.provider
        or not isinstance(selection, dict)
        or set(selection) != {"policy_version", "choices"}
        or selection["policy_version"] != policy.version
    ):
        raise InvalidSelection
    choices = selection["choices"]
    if not isinstance(choices, dict) or choices.keys() != policy.options.keys():
        raise InvalidSelection
    chosen = [policy.base]
    for name, allowed in policy.options.items():
        value = choices[name]
        if type(value) not in (str, bool) or value not in allowed:
            raise InvalidSelection
        item = allowed[value]
        if item:
            chosen.append(item)
    requested = {cap.scope for cap in chosen}
    if "keep_connected" in policy.required:
        if len(chosen) == 1:
            raise InvalidSelection
        requested.add("offline_access")
    return ScopeDecision(
        provider,
        {"policy_version": policy.version, "choices": dict(choices)},
        frozenset(requested),
        frozenset(f"{app_id}_{tool}" for cap in chosen for tool in cap.tools),
    )


def restore(app_id: str, provider: str, snapshot: object) -> ScopeDecision:
    if not isinstance(snapshot, dict):
        raise InvalidSelection
    decision = resolve(app_id, provider, snapshot.get("selection"))
    # A later definition must never silently widen an existing choice.
    if decision.snapshot() != snapshot:
        raise InvalidSelection
    return decision
