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
# "scopes attached to the token that were granted by the user"
# (https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/scopes-for-oauth-apps).
# Scopes are hierarchical there: ``user`` includes ``user:email`` and
# ``user:follow``; it is also read/write access to profile info, so it covers
# ``read:user``. ``repo`` is only required as itself.
_GITHUB_IMPLIED_SCOPES: dict[str, frozenset[str]] = {
    "user": frozenset({"read:user", "user:email", "user:follow"}),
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
    for scope in list(granted):
        granted |= _GITHUB_IMPLIED_SCOPES.get(scope, frozenset())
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
