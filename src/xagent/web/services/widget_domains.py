"""Widget embedding-origin normalization, allowlist enforcement, and the
entry rule the v1 API applies to the allowlist entries it adds."""

import ipaddress
import logging
import re
from typing import Literal
from urllib.parse import urlparse

from fastapi import HTTPException

__all__ = [
    "domain_allowed",
    "normalize_widget_allowed_domain",
    "origin_to_domain",
    "parse_widget_allowed_domain",
    "require_domain_allowed",
]

logger = logging.getLogger(__name__)

_MalformedPolicyReason = Literal[
    "not_list",
    "non_string_entry",
    "blank_entry",
]


def origin_to_domain(origin: str) -> str:
    """Normalize an origin or referer value to a lowercased host[:port]."""
    if not origin:
        return ""
    parsed = urlparse(origin)
    return (parsed.netloc or parsed.path).lower()


def normalize_widget_allowed_domain(value: str) -> str:
    """Return the canonical form used to detect blanks and match domains."""
    return value.strip().lower()


# A host name of dot-separated labels (letters, digits and hyphens, not
# starting or ending with a hyphen) with an optional port.
_HOST_NAME_ENTRY = re.compile(
    r"[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*"
    r"(:(?P<port>[0-9]{1,5}))?"
)
# An IPv6 address in brackets, written in hexadecimal digits and colons only,
# with an optional port. A dot (an embedded IPv4 address) or a ``%`` (a zone)
# never matches: a browser does not send either in an Origin.
_BRACKETED_ENTRY = re.compile(r"\[(?P<address>[0-9a-f:]+)\](:(?P<port>[0-9]{1,5}))?")
# A last label a browser reads the whole host as an IPv4 address for: digits
# only, or ``0x`` and hexadecimal digits.
_NUMERIC_LAST_LABEL = re.compile(r"[0-9]+|0x[0-9a-f]*")
_MAX_PORT = 65535


def _port_allowed(port: str | None) -> bool:
    """Return whether *port* is absent or a port a browser Origin can carry:
    1 to 65535, written without a leading zero."""
    return port is None or (not port.startswith("0") and int(port) <= _MAX_PORT)


def _numeric_host_allowed(host: str) -> bool:
    """Return whether *host* is not read by a browser as an IPv4 address, or is
    written as one in the canonical dotted form a browser sends back."""
    if _NUMERIC_LAST_LABEL.fullmatch(host.rsplit(".", 1)[-1]) is None:
        return True
    try:
        return str(ipaddress.IPv4Address(host)) == host
    except ValueError:
        return False


def parse_widget_allowed_domain(value: str, *, max_chars: int) -> str | None:
    """Return the form to store for an allowlist entry the v1 API adds, or
    ``None`` when the entry is refused.

    The entry is refused when it is longer than *max_chars* as sent, so
    whitespace that normalizing removes still counts toward the limit. It is
    then normalized (:func:`normalize_widget_allowed_domain`) and accepted
    when it is ``*``, or a host name with an optional port other than
    ``null`` (the Origin of a sandboxed or local-file page, which would let
    any website through), or a bracketed IPv6 address with an optional
    port. A host name whose last label is all digits, or ``0x`` and
    hexadecimal digits, is read by a browser as an IPv4 address, so it must
    be written as a dotted IPv4 address in canonical form (``127.0.0.1``,
    not ``127.1`` or ``01.2.3.4``).
    A port must be 1 to 65535 without a leading zero, as a browser writes it;
    ``80`` and ``443`` are accepted, since a page served on the other
    scheme's default port sends them. A bracketed address must be valid,
    written in hexadecimal without a zone, and not IPv4-mapped; it is stored
    in its shortest form (``[2001:DB8:0::1]`` as ``[2001:db8::1]``), which is
    how a browser writes it in an Origin, so :func:`domain_allowed` can match
    it. Any other accepted entry is stored as normalized.

    The web routes do not use this rule; they only refuse blank entries.
    """
    if len(value) > max_chars:
        return None
    entry = normalize_widget_allowed_domain(value)
    if entry == "*":
        return entry
    if entry == "null":
        return None
    host_name = _HOST_NAME_ENTRY.fullmatch(entry)
    if host_name is not None:
        host = entry.partition(":")[0]
        if _port_allowed(host_name["port"]) and _numeric_host_allowed(host):
            return entry
        return None
    bracketed = _BRACKETED_ENTRY.fullmatch(entry)
    if bracketed is None or not _port_allowed(bracketed["port"]):
        return None
    try:
        address = ipaddress.IPv6Address(bracketed["address"])
    except ValueError:
        return None
    if address.ipv4_mapped is not None:
        # Python writes the last 32 bits in dotted form; a browser writes
        # them in hexadecimal, so the stored form would never match.
        return None
    port = bracketed["port"]
    return f"[{address.compressed}]" + ("" if port is None else f":{port}")


def _normalize_allowed_domains(
    allowed_domains: object,
) -> tuple[list[str] | None, _MalformedPolicyReason | None]:
    """Validate and normalize the complete persisted allowlist.

    JSON columns do not enforce their declared application-level shape. Treat
    any non-list container, non-string element, or blank entry as an invalid
    policy rather than coercing or skipping it and potentially broadening
    access.
    """
    if not isinstance(allowed_domains, list):
        return None, "not_list"

    normalized_domains: list[str] = []
    for domain in allowed_domains:
        if type(domain) is not str:
            return None, "non_string_entry"
        normalized_domain = normalize_widget_allowed_domain(domain)
        if not normalized_domain:
            return None, "blank_entry"
        normalized_domains.append(normalized_domain)
    return normalized_domains, None


def _evaluate_domain_policy(
    origin_domain: str, allowed_domains: object
) -> tuple[bool, _MalformedPolicyReason | None]:
    normalized_domains, malformed_reason = _normalize_allowed_domains(allowed_domains)
    if malformed_reason is not None:
        return False, malformed_reason
    assert normalized_domains is not None

    for normalized_domain in normalized_domains:
        if (
            normalized_domain == "*"
            or normalized_domain == origin_domain
            or (origin_domain and origin_domain.endswith("." + normalized_domain))
        ):
            return True, None
    return False, None


def domain_allowed(origin_domain: str, allowed_domains: object) -> bool:
    """Return whether a normalized ``origin_domain`` matches allowlist entries.

    ``origin_domain`` must already be normalized with :func:`origin_to_domain`.
    Allowlist entries retain their legacy surrounding-whitespace and
    case-insensitive handling inside this matcher. A malformed persisted
    allowlist denies access in full.
    """
    allowed, _malformed_reason = _evaluate_domain_policy(origin_domain, allowed_domains)
    return allowed


def require_domain_allowed(
    origin_domain: str,
    allowed_domains: object,
    *,
    owner_type: str,
    owner_id: int,
) -> None:
    """Enforce a normalized origin against stored widget allowlist entries.

    ``origin_domain`` must be the result of :func:`origin_to_domain`.
    """
    allowed, malformed_reason = _evaluate_domain_policy(origin_domain, allowed_domains)
    if malformed_reason is not None:
        logger.warning(
            "Rejected malformed widget allowed-domains policy: "
            "owner_type=%s owner_id=%s reason=%s",
            owner_type,
            owner_id,
            malformed_reason,
        )
    if not allowed:
        raise HTTPException(
            status_code=403, detail=f"Domain not allowed: {origin_domain}"
        )
