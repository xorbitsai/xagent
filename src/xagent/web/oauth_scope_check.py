"""Reject builtin OAuth grants that miss a scope the connector requires.

A user can untick a permission on the consent screen (or an admin can
restrict the app) and the provider still issues a token, so the connector
would show "connected" and every affected tool would fail later with an opaque
403. The callback compares the granted scopes in the token response with the
required set the authorize request used.

The check is enabled per provider, and only where the provider's official
documentation says the token response's ``scope`` lists the scopes granted to
the token. A provider that does not return ``scope``, or whose documentation
does not say it reflects the grant, stays disabled: a false positive here would
block every connection for that provider.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

# GitHub OAuth Apps: the token response ``scope`` is a comma-separated list of
# "scopes attached to the token that were granted by the user", and the token
# stores a normalized list that drops scopes implicitly included by another
# requested scope (so `repo` + `repo:status` comes back as `repo`)
# (https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/scopes-for-oauth-apps).
# The page states only `user` -> `user:email`/`user:follow` outright; the other
# edges follow the page's scope descriptions: `repo` covers commit and
# deployment statuses and invitations; "The `repo` and `public_repo` scopes
# grant full access to repositories, including repository hooks"; `repo` "also
# grants access to manage organization-owned resources including projects,
# invitations, team memberships and webhooks" and user-owned projects. `repo`
# does not cover `write:org`/`read:org` (organization membership). The
# `admin:`/`write:`/`read:` families follow their descriptions. The map is
# deliberately wide: a missing edge would reject a full grant, an extra one only
# skips a rejection.
_GITHUB_CHILD_SCOPES: dict[str, frozenset[str]] = {
    "repo": frozenset(
        {
            "repo:status",
            "repo_deployment",
            "public_repo",
            "repo:invite",
            "security_events",
            "admin:repo_hook",
            "admin:org_hook",
            "project",
        }
    ),
    "public_repo": frozenset({"admin:repo_hook"}),
    "admin:org": frozenset({"write:org"}),
    "write:org": frozenset({"read:org"}),
    "admin:repo_hook": frozenset({"write:repo_hook"}),
    "write:repo_hook": frozenset({"read:repo_hook"}),
    "admin:public_key": frozenset({"write:public_key"}),
    "write:public_key": frozenset({"read:public_key"}),
    "admin:gpg_key": frozenset({"write:gpg_key"}),
    "write:gpg_key": frozenset({"read:gpg_key"}),
    "user": frozenset({"read:user", "user:email", "user:follow"}),
    "write:packages": frozenset({"read:packages"}),
    "project": frozenset({"read:project"}),
}


def _parse_scopes(raw: Any, separators: str) -> set[str]:
    if isinstance(raw, str):
        for separator in separators:
            raw = raw.replace(separator, " ")
        items: Iterable[Any] = raw.split()
    elif isinstance(raw, (list, tuple, set)):
        items = raw
    else:
        return set()
    return {str(item).strip().lower() for item in items if str(item).strip()}


def _github_granted(raw: Any) -> set[str]:
    granted = _parse_scopes(raw, ",")
    pending = list(granted)
    while pending:
        for child in _GITHUB_CHILD_SCOPES.get(pending.pop(), frozenset()):
            if child not in granted:
                granted.add(child)
                pending.append(child)
    return granted


# provider -> normalizer returning the set of scopes the grant covers.
_GRANTED_SCOPE_PARSERS = {"github": _github_granted}


def missing_required_scopes(
    provider: str, required: Iterable[str], token_scope: Any
) -> list[str]:
    """Return required scopes the grant lacks; [] when the check does not apply.

    Does not apply when the provider is not enabled or the token response has
    no ``scope`` field (``None``): a scope that could not be read never blocks.
    """
    parser = _GRANTED_SCOPE_PARSERS.get(provider.lower())
    if parser is None or token_scope is None:
        return []
    granted = parser(token_scope)
    missing = {
        scope.strip() for scope in required if scope.strip().lower() not in granted
    }
    return sorted(missing)
