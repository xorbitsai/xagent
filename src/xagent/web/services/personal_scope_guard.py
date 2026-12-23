"""Bind a loaded MCP tool to the actor credential that selected its scopes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from ..connector_scope_policy import InvalidSelection, ScopeDecision, restore
from ..models.user_oauth import UserOAuth


def saved_decision(row: Any) -> ScopeDecision | None:
    snapshot = getattr(row, "scope_decision", None)
    if snapshot is None:
        return None
    if not row.resource_owner_key:
        raise InvalidSelection
    if isinstance(snapshot, dict) and "grant_id" in snapshot:
        # Pre-existing decisions have no grant id. Do not relax the
        # validator for signed selections or ignore other unknown fields.
        snapshot = snapshot.copy()
        grant_id = snapshot.pop("grant_id")
        if not isinstance(grant_id, str) or not grant_id:
            raise InvalidSelection
    decision = restore(row.provider, row.oauth_provider, snapshot)
    if not decision.accepts(row.scope):
        raise InvalidSelection
    return decision


class DispatchGuard(Protocol):
    def __call__(
        self,
        tool: str,
        env: dict[str, str] | None = None,
        *,
        token_keys: tuple[str, ...] = (),
    ) -> bool: ...


def dispatch_guard(
    factory: Callable[[], Any], row: UserOAuth, decision: ScopeDecision | None
) -> DispatchGuard:
    # Never retain the ORM session in a cached tool or send it to a sandbox.
    identity = dict(
        id=row.id,
        user_id=row.user_id,
        resource_owner_key=row.resource_owner_key,
        provider=row.provider,
        oauth_provider=row.oauth_provider,
        provider_user_id=row.provider_user_id,
        token_type=row.token_type,
    )
    created_at = row.created_at
    snapshot = row.scope_decision

    def allows(
        tool: str,
        env: dict[str, str] | None = None,
        *,
        token_keys: tuple[str, ...] = (),
    ) -> bool:
        if decision is not None and tool not in decision.tools:
            return False
        with factory() as db:
            current = db.query(UserOAuth).filter_by(**identity).one_or_none()
            if not (
                current
                and current.access_token
                and current.created_at == created_at
                and current.scope_decision == snapshot
                and saved_decision(current) == decision
            ):
                return False
            # Never mutate a task's cached environment. A sibling can rotate
            # the token without replacing the underlying authorization.
            if env is not None:
                for key in token_keys:
                    env[key] = str(current.access_token)
            return True

    return allows
