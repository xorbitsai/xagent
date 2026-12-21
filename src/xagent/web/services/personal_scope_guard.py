"""Bind a loaded MCP tool to the actor credential that selected its scopes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..connector_scope_policy import InvalidSelection, ScopeDecision, restore
from ..models.user_oauth import UserOAuth


def saved_decision(row: Any) -> ScopeDecision | None:
    snapshot = getattr(row, "scope_decision", None)
    if snapshot is None:
        return None
    if not row.resource_owner_key:
        raise InvalidSelection
    decision = restore(row.provider, row.oauth_provider, snapshot)
    if not decision.accepts(row.scope):
        raise InvalidSelection
    return decision


def dispatch_guard(
    factory: Callable[[], Any], row: UserOAuth, decision: ScopeDecision | None
) -> Callable[[str], bool]:
    # Never retain the ORM session in a cached tool or send it to a sandbox.
    account_id, user_id, owner, app_id, token = (
        row.id,
        row.user_id,
        row.resource_owner_key,
        row.provider,
        row.access_token,
    )

    def allows(tool: str) -> bool:
        if decision is not None and tool not in decision.tools:
            return False
        with factory() as db:
            current = (
                db.query(UserOAuth)
                .filter_by(
                    id=account_id,
                    user_id=user_id,
                    resource_owner_key=owner,
                    provider=app_id,
                )
                .one_or_none()
            )
            return bool(
                current
                and current.access_token
                and current.access_token == token
                and saved_decision(current) == decision
            )

    return allows
