"""Shared connector runtime context contracts.

This module is intentionally free of web/ORM imports so both tool adapters and
web runtime services can use the same connector identity and error shape.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Mapping

ConnectorType = Literal["mcp", "custom_api"]

CONNECTOR_TYPE_MCP = "mcp"
CONNECTOR_TYPE_CUSTOM_API = "custom_api"
ALLOWED_CONNECTOR_TYPES = frozenset({CONNECTOR_TYPE_MCP, CONNECTOR_TYPE_CUSTOM_API})

RUNTIME_INPUT_CONTEXT = "context"
RUNTIME_INPUT_SECRETS = "secrets"
RUNTIME_INPUT_AUTH_SELECTOR = "auth_selector"

TARGET_MCP_META = "mcp_meta"
TARGET_TRANSPORT_HEADERS = "transport_headers"
TARGET_TOOL_ARGUMENTS = "tool_arguments"
TARGET_HEADERS = "headers"
TARGET_BODY_FIELD = "body_field"

# Host-only connection metadata key: the resolved catalog app id for a builtin
# OAuth connection. ``create_session`` ignores it and ``sandbox_connection``
# strips it before a guest sees the connection.
BUILTIN_OAUTH_APP_ID_KEY = "builtin_oauth_app_id"

# Bound the optional host identity fields to the durable ledger widths.
MAX_ADAPTER_OPERATION_ID_LENGTH = 255
MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH = 512

# The only ``XAGENT_`` env names the host writes into a stdio child *after*
# reading the connector row: the caller id, the effective output budget and
# the task-file allowlist for the built-in Jira Ticket connector. They describe
# the dispatching runtime, not the connector's destination, and a host
# recomputing the proof from its stored row cannot see them, so they stay out
# of the reusable stdio identity. Do not widen this to the whole prefix: custom
# connector env is free-form, and a row-owned ``XAGENT_CUSTOM_BASE_URL`` must
# be bound like any other destination.
_STDIO_DISPATCHER_ENV_KEYS = frozenset(
    {
        "XAGENT_JIRA_FILE_ALLOWED_DIRS",
        "XAGENT_MCP_CALLER_ID",
        "XAGENT_TOOL_MAX_OUTPUT_LENGTH",
    }
)

# Env-name tokens that make a connector setting credential-shaped rather than
# a destination. ``_is_sensitive_runtime_key`` stays narrower on purpose: it is
# also applied to arbitrary tool arguments, where a Jira ``project_key`` is not
# a secret. Connector env names are configuration, so a bare ``*_KEY`` (the
# catalog's ``COSMOS_KEY``), ``*_AUTH``, ``*_PASSWD`` or ``*_PWD`` is treated as
# a credential here when the name names no destination.
_STDIO_CREDENTIAL_ENV_KEY_TOKENS = frozenset(
    {"auth", "apikey", "key", "keys", "passwd", "pwd"}
)

# Env-name tokens that select a stdio destination (origin, store view, tenant,
# project, ...). A name carrying one of these *and* a bare credential token is
# ambiguous: a custom connector's ``PROJECT_KEY`` is a routing setting, while a
# catalog credential that mentions a destination word is listed in
# :data:`_STDIO_DESTINATION_ENV_KEYS` or caught by the explicit credential
# markers in :func:`_is_credential_env_key`. Without a trusted role, ambiguous
# names bind (see that function).
_STDIO_DESTINATION_ENV_KEY_TOKENS = frozenset(
    {
        "account",
        "address",
        "base",
        "bucket",
        "catalog",
        "cluster",
        "database",
        "domain",
        "endpoint",
        "host",
        "hostname",
        "instance",
        "namespace",
        "org",
        "organization",
        "origin",
        "path",
        "port",
        "project",
        "region",
        "schema",
        "server",
        "site",
        "store",
        "subdomain",
        "tenant",
        "uri",
        "url",
        "workspace",
    }
)

# Catalog env names that select a destination even though the name also
# contains a credential token. ``JIRA_TICKET_PROJECT_KEY`` is the project the
# Jira Ticket connector files into (``jira_ticket.py`` sends it in the create
# body), not a secret, so it belongs in the identity: excluding it would keep
# the proof equal across a project change. Add a name here only after checking
# how its connector uses the value; a custom connector's ambiguous name follows
# the credential default below.
_STDIO_DESTINATION_ENV_KEYS = frozenset({"jira_ticket_project_key"})

RUNTIME_SOURCE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
REDACTED_RUNTIME_SECRET = "[REDACTED_RUNTIME_SECRET]"
MISSING_RUNTIME_VALUE = object()
_SENSITIVE_RUNTIME_KEY_PARTS = frozenset(
    {
        "access_key",
        "apikey",
        "authorization",
        "auth_selector",
        "bearer",
        "api_key",
        "credential",
        "credentials",
        "private_key",
        "password",
        "secret_key",
    }
)

ERROR_CONNECTOR_NOT_FOUND = "connector_not_found"
ERROR_INVALID_RUNTIME_CONTEXT = "invalid_runtime_context"
ERROR_MISSING_RUNTIME_CONTEXT = "missing_runtime_context"
ERROR_RUNTIME_CONTEXT_IMMUTABLE = "runtime_context_immutable"
ERROR_RUNTIME_SECRET_NOT_ALLOWED = "runtime_secret_not_allowed"
ERROR_RUNTIME_SECRET_UNAVAILABLE = "runtime_secret_unavailable"
ERROR_SCHEDULED_SECRET_UNAVAILABLE = "scheduled_secret_unavailable"
ERROR_CONNECTOR_RUNTIME_UNAVAILABLE = "connector_runtime_unavailable"
ERROR_MCP_OAUTH_AUTHORIZATION_FAILED = "mcp_oauth_authorization_failed"
ERROR_DELEGATED_AUTHORIZATION_FAILED = "delegated_authorization_failed"

RUNTIME_SECRET_REASON_NOT_PROVIDED = "not_provided"
RUNTIME_SECRET_REASON_STORE_LOST = "store_lost"


def _is_credential_env_key(key: str) -> bool:
    """Whether a connector env *name* is credential-shaped.

    Deliberately broader than :func:`_is_sensitive_runtime_key`, which the
    runtime redactor also applies to arbitrary tool arguments: a Jira
    ``project_key`` argument is a destination, not a secret. Connector env
    names are configuration, so an explicit credential marker -- ``*_TOKEN``,
    ``*_SECRET``, ``*_PASSWORD``, ``API_KEY``, ``ACCESS_KEY`` -- plus the
    patterns the redactor covers, is a credential even though the shared
    classifier keeps it.

    A catalog destination whose name also contains a credential token is the
    exception: ``JIRA_TICKET_PROJECT_KEY`` selects the project the Jira Ticket
    connector files into, so :data:`_STDIO_DESTINATION_ENV_KEYS` keeps it in
    the proof while ``JIRA_TICKET_API_TOKEN`` stays out.

    A *custom* connector's env is free-form, so a bare credential token is not
    proof of a secret by itself. A name that carries both a destination word
    and a bare token -- ``PROJECT_KEY``, ``TENANT_KEY`` -- has no trusted
    catalog role and is treated as a destination. Ambiguous names err toward
    inclusion. Binding a real credential only makes its rotation look like a
    new destination, which falls back to one-time approval; excluding a
    destination instead preserves equality across a destination change and
    lets a host reuse an approval for a different destination. Known credential
    names stay excluded so a token refresh keeps its allow rule.
    """

    normalized = str(key).strip().lower().replace("-", "_")
    if normalized in _STDIO_DESTINATION_ENV_KEYS:
        return False
    if _is_sensitive_runtime_key(normalized):
        return True
    tokens = [token for token in normalized.split("_") if token]
    if not any(token in _STDIO_CREDENTIAL_ENV_KEY_TOKENS for token in tokens):
        return False
    if any(token in _STDIO_DESTINATION_ENV_KEY_TOKENS for token in tokens):
        # ``PROJECT_KEY`` and similar custom routing names: bind, do not
        # exclude, because a destination edit must invalidate the proof.
        return False
    return True


def _stdio_non_secret_env_pairs(env: object) -> list[list[str]] | None:
    """Connector-owned non-secret env pairs that select a stdio destination.

    A stdio connector's destination is not always on its command line. The
    Magento connector, for example, keeps ``MAGENTO_BASE_URL`` and
    ``MAGENTO_STORE_CODE`` in its environment while ``MAGENTO_ACCESS_TOKEN``
    carries the credential. Editing that origin or store must change the
    connection identity, while rotating the token must keep it so an allow rule
    survives the refresh.

    Entries whose key is credential-shaped (see :func:`_is_credential_env_key`)
    are excluded. So are only the ``XAGENT_`` names the dispatcher itself
    writes after the row is read (:data:`_STDIO_DISPATCHER_ENV_KEYS`): the
    caller id, the effective output budget and the Jira Ticket file allowlist.
    Those describe the dispatching runtime, not the connector's destination,
    and a host reproducing this proof from its stored row cannot see them.
    Every other ``XAGENT_`` entry is connector-owned: a custom row's
    ``XAGENT_CUSTOM_BASE_URL`` or ``XAGENT_STORE_TENANT`` is a destination and
    stays in the proof. The filter covers every catalog credential name,
    including the bare ``COSMOS_KEY``, and the ordinary ``*_KEY``, ``*_TOKEN``,
    ``*_SECRET``, ``*_PASSWORD``, ``*_AUTH`` suffixes. Names that select a
    destination stay included: ``*_URL``, ``*_HOST``, ``*_ENDPOINT``,
    ``*_PROJECT``, ``*_WORKSPACE``, ``*_REGION``, ``*_ORG``, ``*_TENANT``,
    ``*_ACCOUNT``, ``*_DATABASE`` and ``*_SCHEMA``. Catalog destinations whose
    names also contain a credential token are listed in
    :data:`_STDIO_DESTINATION_ENV_KEYS` and stay included:
    ``JIRA_TICKET_PROJECT_KEY`` is the Jira Ticket connector's fixed write
    project, so editing it changes the identity. A custom connector can use a
    bare token such as ``PROJECT_KEY`` for the same purpose; a name mixing a
    destination word with a bare credential token is ambiguous and, without a
    trusted catalog role, is bound. Ambiguous names err toward inclusion:
    binding a non-secret value only costs a one-time approval after an edit,
    while excluding a destination would keep the proof equal across a
    destination change.

    Every other pair is included verbatim, ordered by key. Missing ``env``
    means the row configures no environment and yields an empty list. Evidence
    a launcher cannot receive -- a non-mapping ``env``, a non-string key, or a
    non-string value -- returns ``None`` so the caller withholds a reusable
    proof instead of hashing an approximation.
    """

    if env is None:
        return []
    if not isinstance(env, Mapping):
        return None
    pairs: list[list[str]] = []
    for key, value in env.items():
        if not isinstance(key, str) or not key:
            return None
        if not isinstance(value, str):
            return None
        if key in _STDIO_DISPATCHER_ENV_KEYS:
            continue
        if _is_credential_env_key(key):
            continue
        pairs.append([key, value])
    pairs.sort(key=lambda pair: pair[0])
    return pairs


def _stdio_connection_identity(
    command: str, args: object, cwd: object, env: object
) -> str | None:
    """Canonical, non-secret identity of a stdio connection.

    ``command``, the ordered ``args`` and ``cwd`` decide which server process
    the launcher starts; the connector-owned non-secret ``env`` entries decide
    which destination (origin, store view, tenant, workspace) that process talks
    to. The fields are encoded as one JSON array so their boundaries are
    explicit: ``["a b"]`` and ``["a", "b"]`` cannot collide, and a list and a
    tuple of the same strings produce the same digest.

    ``None`` (or an absent key) means the default: no arguments, inherited
    working directory, no environment configuration. A raw string ``args`` is a
    sequence of characters, not an argv, and a non-string entry, a non-path
    ``cwd``, or malformed ``env`` cannot be proven to be what the launcher
    receives, so all of those return ``None`` and the caller falls back to
    one-time approval.
    """

    if args is None:
        normalized_args: list[str] = []
    elif isinstance(args, (list, tuple)):
        normalized_args = []
        for argument in args:
            if not isinstance(argument, str):
                return None
            normalized_args.append(argument)
    else:
        return None
    if cwd is None:
        normalized_cwd: str | None = None
    elif isinstance(cwd, str):
        normalized_cwd = cwd
    elif isinstance(cwd, os.PathLike):
        try:
            normalized_cwd = os.fspath(cwd)
        except TypeError:
            return None
        if not isinstance(normalized_cwd, str):
            return None
    else:
        return None
    non_secret_env = _stdio_non_secret_env_pairs(env)
    if non_secret_env is None:
        return None
    return json.dumps(
        [command, normalized_args, normalized_cwd, non_secret_env],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def mcp_adapter_connection_fingerprint(
    connection: object,
) -> str | None:
    """Lossless identity of the MCP connection an adapter will actually use.

    The fingerprint is derived only from the adapter's retained connection
    mapping -- never from a fresh database read or model arguments -- and is
    computed from the active transport and what that transport runs:

    * ``stdio`` hashes the launch and destination identity: ``command``, the
      ordered ``args``, ``cwd`` and the connector-owned non-secret ``env``
      pairs. ``args`` are editable on the connector row and select the package
      or entry point the launcher starts, so two rows that differ only in
      ``args`` are different servers, not the same identity. ``env`` can select
      the *destination* the started server talks to -- an origin, store view,
      tenant, workspace, region or Jira write project -- even when ``command``,
      ``args`` and ``cwd`` are unchanged, as the Magento connector's
      ``MAGENTO_BASE_URL`` and ``MAGENTO_STORE_CODE`` do, so those values are
      part of the identity too. A connector row edited from a remote transport
      to stdio can keep a stale ``url``; the launch and destination identity,
      not the leftover URL, is what runs.
    * A remote transport (``sse``, ``streamable_http``, ``websocket``) hashes
      the ``url``.

    Header values, credential-shaped ``env`` entries, auth configuration,
    refresh callbacks, tool arguments and stdio fields that do not select the
    server process or its destination (``encoding``,
    ``encoding_error_handler``, ``session_kwargs``, ``sandbox_required``) are
    excluded entirely. An ``env`` key counts as a credential when
    :func:`_is_credential_env_key` recognizes one: an explicit marker such as
    ``*_TOKEN``, ``*_SECRET``, ``*_PASSWORD``, ``API_KEY`` or ``ACCESS_KEY``,
    the patterns the runtime redactor already covers, or a bare credential
    token (``*_KEY``, ``*_AUTH``, ``*_PASSWD``) in a name with no destination
    word. That classifier is deliberately broader than the redactor's own
    because it sees only connector env names, never arbitrary tool arguments.
    Catalog destination names in :data:`_STDIO_DESTINATION_ENV_KEYS` override
    it even when they contain a credential token:
    ``JIRA_TICKET_PROJECT_KEY`` selects the Jira Ticket connector's fixed write
    project, so a project edit changes the identity while rotating
    ``JIRA_TICKET_API_TOKEN`` does not. A *custom* connector's env is
    free-form, so a name carrying both a destination word and a bare credential
    token -- ``PROJECT_KEY``, ``TENANT_KEY`` -- cannot be a known credential:
    without a trusted catalog role it is bound as a destination. Ambiguous
    names err toward inclusion: a bound credential only loses its allow rule
    on rotation, while an excluded destination would preserve the proof across
    a destination change. Rotating a credential that stays excluded keeps the
    same identity and a host can keep an allow rule across that refresh. Only
    the ``XAGENT_`` names the dispatcher writes into the child after reading
    the row -- the caller id, the output budget and the Jira Ticket file
    allowlist -- are excluded (:data:`_STDIO_DISPATCHER_ENV_KEYS`). Any other
    ``XAGENT_``-prefixed entry is connector-owned: a custom row's
    ``XAGENT_CUSTOM_BASE_URL`` or ``XAGENT_STORE_TENANT`` is bound like any
    other destination, so editing it changes the identity and falls back to
    one-time approval.

    The endpoint and launch strings themselves are hashed **verbatim**, so a
    credential embedded in the endpoint (``user:password@host`` or a ``?token=``
    query parameter on a remote URL) participates in the digest: rotating it
    changes the identity and falls back to one-time approval. This is
    intentionally different from an excluded header/env credential. No raw
    value is ever emitted; a caller sees only the digest, or ``builtin:<app_id>``.

    * A builtin OAuth connection carries ``BUILTIN_OAUTH_APP_ID_KEY`` set by the
      host config builder from the resolved catalog app; its fingerprint is
      ``builtin:<catalog app_id>``, matching the standing allow-rule contract.
    * Every other connection hashes the active transport plus its endpoint (a
      remote ``url``) or canonical stdio identity. Missing or malformed
      transport/endpoint/launch evidence -- including stdio ``args`` that are
      not a list/tuple of strings, an ``env`` that is not a mapping of strings,
      and any stdio value strict UTF-8 cannot encode (a filesystem surrogate
      from ``os.fsdecode``) -- returns ``None`` so callers fail closed to
      one-time approval instead of raising on the evidence.

    A consumer that computes this identity from a stored connector row instead
    of the connection the adapter actually dispatches on must use the same
    *effective* connection: the runtime resolves and merges the configured
    shared and per-user env values before the adapter sees them, so hashing the
    bare server row misses a per-user destination such as a Magento store and
    falls back to one-time approval on every call. Prefer calling this helper
    on that effective connection; an independent encoder must select the
    endpoint by the same active transport and hash the same stdio fields
    (``command``, ordered ``args``, ``cwd`` and the same connector-owned
    non-secret ``env`` pairs). The staged ``xagent-saas`` approval ledger
    (``xorbitsai/xagent-saas#4218``) hashes the stored ``url`` first and needs
    that follow-up: after a remote-to-stdio edit the row can retain the old
    URL, and an ``args`` or destination-``env`` edit is invisible to a
    command-only digest, so either case would not match a freshly built adapter
    until the host shares this algorithm.

    Versioning
    ----------
    This is version 1 (v1) of the adapter connection fingerprint. It is
    introduced by this change: no earlier release computed a stdio fingerprint
    at all, so there are no production-frozen earlier values to migrate and no
    released layout this one replaces. The v1 input is exactly
    ``<transport>\\n<endpoint-or-identity>``: a remote transport hashes its
    ``url``, a builtin OAuth connection reports ``builtin:<app_id>``, and stdio
    hashes the canonical JSON array of ``command``, ordered ``args``, ``cwd``
    and ordered non-secret env pairs documented above.

    A consumer that persists these values must record that they are v1 and
    must treat a value produced by any other layout as unknown, failing closed
    to one-time approval instead of comparing it as equal. The staged SaaS
    ledger (``xorbitsai/xagent-saas#4218``) must implement this v1 algorithm
    exactly -- active transport selection, the same stdio fields, the same
    credential, catalog-destination and dispatcher-env exclusions -- before it
    enables standing rules, and must carry the same proof in the durable rule
    subject it remembers and looks up (its ``gate_tool_key`` /
    ``stable_connector_key``), not only in the comparison value. This is a
    rollout and version gate, not a property of digest mismatch: a remote
    ``url`` row and a builtin ``builtin:<app_id>`` row already produce the
    same value under the old ``url or command`` formula, so they can compare
    equal before the host adopts v1; only a stdio row is guaranteed to differ.
    Until the host implements and versions this proof, every call stays on the
    one-time approval path because of that gate, not because the values happen
    to differ. A later v2 layout must ship its own cutover note and can reuse
    this fail-closed rule.
    """

    if not isinstance(connection, Mapping):
        return None
    if BUILTIN_OAUTH_APP_ID_KEY in connection:
        app_id = connection.get(BUILTIN_OAUTH_APP_ID_KEY)
        if not isinstance(app_id, str) or not app_id.strip():
            return None
        fingerprint = f"builtin:{app_id}"
        if len(fingerprint) > MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH:
            return None
        return fingerprint
    transport = connection.get("transport")
    if not isinstance(transport, str) or not transport.strip():
        return None
    if transport.strip() == "stdio":
        command = connection.get("command")
        if not isinstance(command, str) or not command.strip():
            return None
        connection_identity = _stdio_connection_identity(
            command,
            connection.get("args"),
            connection.get("cwd"),
            connection.get("env"),
        )
        if connection_identity is None:
            return None
        digest_input = f"{transport}\n{connection_identity}"
    else:
        url = connection.get("url")
        if not isinstance(url, str) or not url.strip():
            return None
        digest_input = f"{transport}\n{url}"
    try:
        digest_bytes = digest_input.encode("utf-8")
    except UnicodeEncodeError:
        # A filesystem-surrogate byte (``os.fsdecode`` of a non-UTF-8 name) can
        # be passed to a POSIX child as an argument, but strict UTF-8 cannot
        # encode it, so no host can reproduce a byte-exact proof for it.
        # Withhold the proof (the one-time approval path) instead of raising.
        return None
    return hashlib.sha256(digest_bytes).hexdigest()


_ADAPTER_IDENTITY_ATTRIBUTE_MISSING = object()


def read_adapter_identity_attribute(target: object, attribute: str) -> Any:
    """Read an optional adapter identity attribute without masking a fault.

    ``adapter_operation_id`` and ``adapter_connection_fingerprint`` are
    optional capabilities. A generic tool does not declare them, so an absent
    attribute is missing evidence and must become ``None``. ``getattr(target,
    attribute, None)`` cannot express that safely: it also returns the default
    when a *declared* property getter raises ``AttributeError`` from its body,
    which silently turns a broken accessor into missing evidence.

    A name declared on the class (or present in the instance dictionary) is a
    real capability, so its getter runs with no default and an
    ``AttributeError`` from inside it propagates to the caller's fail-closed
    handler. An undeclared name may still be forwarded by a wrapper's
    ``__getattr__``; that read is attempted, and if it raises ``AttributeError``
    the probe follows a ``_target`` forwarding chain once so a broken accessor
    on the wrapped tool is surfaced rather than treated as absent. Only when
    the chain ends without a declaration does the capability count as absent.
    """

    missing = _ADAPTER_IDENTITY_ATTRIBUTE_MISSING
    seen: set[int] = set()
    current: object = target
    while id(current) not in seen:
        seen.add(id(current))
        try:
            declared = inspect.getattr_static(current, attribute, missing)
        except (AttributeError, TypeError):
            declared = missing
        if declared is not missing:
            return getattr(current, attribute)
        try:
            return getattr(current, attribute)
        except AttributeError:
            forwarded = getattr(current, "_target", missing)
            if forwarded is missing or forwarded is current:
                return None
            current = forwarded
    return None


@dataclass(frozen=True, order=True)
class ConnectorRef:
    """Stable runtime identity for a connector selected by a task."""

    connector_type: ConnectorType
    connector_id: int

    _WIRE_KEYS: ClassVar[frozenset[str]] = frozenset({"connector_type", "connector_id"})

    def __post_init__(self) -> None:
        if self.connector_type not in ALLOWED_CONNECTOR_TYPES:
            raise ValueError(f"unsupported connector_type: {self.connector_type!r}")
        if not isinstance(self.connector_id, int) or self.connector_id <= 0:
            raise ValueError("connector_id must be a positive integer")

    @classmethod
    def from_wire(cls, value: Any) -> "ConnectorRef":
        if not isinstance(value, dict):
            raise ValueError("connector ref must be an object")
        extra = set(value) - cls._WIRE_KEYS
        if extra:
            raise ValueError(f"connector ref has unknown field(s): {sorted(extra)!r}")
        connector_type = value.get("connector_type")
        connector_id = value.get("connector_id")
        if connector_type not in ALLOWED_CONNECTOR_TYPES:
            raise ValueError("connector_type must be 'mcp' or 'custom_api'")
        if not isinstance(connector_id, int):
            raise ValueError("connector_id must be an integer")
        return cls(connector_type=connector_type, connector_id=connector_id)

    def to_wire(self) -> dict[str, Any]:
        return {
            "connector_type": self.connector_type,
            "connector_id": self.connector_id,
        }

    @property
    def storage_key(self) -> str:
        return f"{self.connector_type}:{self.connector_id}"


class ConnectorRuntimeError(RuntimeError):
    """Public-safe runtime context error.

    ``message`` and ``details`` must be safe to return to API callers and logs
    after normal structured redaction. Raw secret/auth selector values should
    never be attached to this exception.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        connector_ref: ConnectorRef | None = None,
        details: dict[str, Any] | None = None,
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.safe_message = message
        self.connector_ref = connector_ref
        self.details = dict(details or {})
        self.status_code = status_code
        if connector_ref is not None:
            self.details.setdefault("connector_ref", connector_ref.to_wire())

    def __str__(self) -> str:
        return f"{self.code}: {self.safe_message}"

    def to_public_error(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.safe_message,
            "details": dict(self.details),
        }


def validate_runtime_source_key(key: str) -> str:
    if not isinstance(key, str) or not RUNTIME_SOURCE_KEY_RE.fullmatch(key):
        raise ValueError("runtime input key must match [A-Za-z0-9_-]+")
    return key


def redact_runtime_value(value: Any) -> Any:
    """Redact runtime secrets/auth selectors without preserving raw structure."""

    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): REDACTED_RUNTIME_SECRET for key in value}
    if isinstance(value, list):
        return [REDACTED_RUNTIME_SECRET for _ in value]
    return REDACTED_RUNTIME_SECRET


def redact_runtime_sensitive_payload(value: Any) -> Any:
    """Recursively redact runtime credential fields from public payloads."""

    if isinstance(value, dict):
        redacted: dict[Any, Any] = {}
        for key, item in value.items():
            if _is_sensitive_runtime_key(key):
                redacted[key] = redact_runtime_value(item)
            else:
                redacted[key] = redact_runtime_sensitive_payload(item)
        return redacted
    if isinstance(value, list):
        return [redact_runtime_sensitive_payload(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_runtime_sensitive_payload(item) for item in value)
    return value


def is_runtime_header_scalar(value: Any) -> bool:
    return not isinstance(value, (dict, list, tuple, set))


def _is_sensitive_runtime_key(key: Any) -> bool:
    normalized = str(key).strip().lower().replace("-", "_")
    if any(part in normalized for part in _SENSITIVE_RUNTIME_KEY_PARTS):
        return True
    return (
        normalized in {"token", "secret", "secrets"}
        or normalized.endswith("_token")
        or normalized.endswith("_secret")
    )


def runtime_bindings_from_config(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    bindings = config.get("runtime_bindings")
    if not isinstance(bindings, list):
        return []
    return [binding for binding in bindings if isinstance(binding, dict)]


def connector_runtime_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    runtime = config.get("connector_runtime")
    return runtime if isinstance(runtime, dict) else {}


def binding_source(binding: Mapping[str, Any]) -> dict[str, Any]:
    source = binding.get("source")
    if isinstance(source, dict):
        return source
    if isinstance(source, str) and "." in source:
        input_type, key = source.split(".", 1)
        return {"input_type": input_type, "key": key}
    return {}


def binding_target(binding: Mapping[str, Any]) -> dict[str, Any]:
    target = binding.get("target")
    return target if isinstance(target, dict) else {}


def binding_source_value(
    binding: Mapping[str, Any],
    runtime: Mapping[str, Any],
    *,
    allowed_input_types: set[str],
) -> Any:
    source = binding_source(binding)
    input_type = source.get("input_type") or source.get("type") or source.get("section")
    key = source.get("key")
    if input_type not in allowed_input_types or not isinstance(key, str):
        return MISSING_RUNTIME_VALUE
    section = runtime.get(input_type)
    if not isinstance(section, dict) or key not in section:
        return MISSING_RUNTIME_VALUE
    return section[key]


def validate_runtime_config_declaration(
    *,
    connector_type: ConnectorType,
    runtime_input_schema: Any,
    runtime_bindings: Any,
    allow_delegated_authorization: bool,
    static_headers: Mapping[str, Any] | None = None,
) -> None:
    """Validate connector runtime declarations at config-save time."""

    if connector_type not in ALLOWED_CONNECTOR_TYPES:
        raise ValueError(f"unsupported connector_type: {connector_type!r}")

    schema = _runtime_schema_or_empty(runtime_input_schema)
    bindings = _runtime_bindings_or_empty(runtime_bindings)
    declarations = _validate_runtime_schema(connector_type, schema)
    static_header_keys = {
        str(key).lower() for key in (static_headers or {}) if isinstance(key, str)
    }

    for binding in bindings:
        source = binding_source(binding)
        target = binding_target(binding)
        input_type = source.get("input_type") or source.get("type")
        source_key = source.get("key")
        target_type = target.get("target_type") or target.get("type")

        if not isinstance(input_type, str) or not isinstance(source_key, str):
            raise ValueError("runtime binding source must include input_type and key")
        validate_runtime_source_key(source_key)
        declaration = declarations.get(input_type, {}).get(source_key)
        if declaration is None:
            raise ValueError(
                f"runtime binding source {input_type}.{source_key} is not declared"
            )
        if not isinstance(target_type, str):
            raise ValueError("runtime binding target must include target_type")

        target_key = _validate_runtime_target(connector_type, target_type, target)
        _validate_runtime_source_target(
            connector_type=connector_type,
            input_type=input_type,
            source_key=source_key,
            source_declaration=declaration,
            target_type=target_type,
            target_key=target_key,
            allow_delegated_authorization=allow_delegated_authorization,
            static_header_keys=static_header_keys,
        )


def _runtime_schema_or_empty(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("runtime_input_schema must be an object")
    return value


def _runtime_bindings_or_empty(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("runtime_bindings must be an array")
    if not all(isinstance(binding, dict) for binding in value):
        raise ValueError("runtime_bindings entries must be objects")
    return list(value)


def _validate_runtime_schema(
    connector_type: ConnectorType, schema: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    allowed_sections = {RUNTIME_INPUT_CONTEXT, RUNTIME_INPUT_SECRETS}
    if connector_type == CONNECTOR_TYPE_MCP:
        allowed_sections.add(RUNTIME_INPUT_AUTH_SELECTOR)

    declarations: dict[str, dict[str, Any]] = {}
    for section_name, section in schema.items():
        if section_name not in {
            RUNTIME_INPUT_CONTEXT,
            RUNTIME_INPUT_SECRETS,
            RUNTIME_INPUT_AUTH_SELECTOR,
        }:
            raise ValueError(f"unsupported runtime input section: {section_name}")
        if section_name not in allowed_sections:
            raise ValueError(f"{section_name} is not supported for {connector_type}")
        if not isinstance(section, dict):
            raise ValueError(f"runtime_input_schema.{section_name} must be an object")
        declarations[section_name] = {}
        for key, declaration in section.items():
            validate_runtime_source_key(key)
            if declaration is not None and not isinstance(declaration, dict):
                raise ValueError(
                    f"runtime_input_schema.{section_name}.{key} must be an object"
                )
            declarations[section_name][key] = declaration or {}
    return declarations


def _validate_runtime_target(
    connector_type: ConnectorType, target_type: str, target: Mapping[str, Any]
) -> str:
    allowed_targets = (
        {TARGET_MCP_META, TARGET_TRANSPORT_HEADERS, TARGET_TOOL_ARGUMENTS}
        if connector_type == CONNECTOR_TYPE_MCP
        else {TARGET_HEADERS, TARGET_BODY_FIELD}
    )
    if target_type not in allowed_targets:
        raise ValueError(f"{target_type} is not supported for {connector_type}")

    if target_type in {
        TARGET_MCP_META,
        TARGET_TRANSPORT_HEADERS,
        TARGET_TOOL_ARGUMENTS,
        TARGET_HEADERS,
    }:
        key = target.get("key")
        if not isinstance(key, str) or not key:
            raise ValueError(f"{target_type} target requires key")
        return key

    path = target.get("path")
    if not isinstance(path, str) or not path:
        raise ValueError(f"{target_type} target requires path")
    _validate_simple_body_path(path)
    return path


def _validate_simple_body_path(path: str) -> None:
    if any(part == "" for part in path.split(".")):
        raise ValueError("body_field path must be a simple dot path")
    for part in path.split("."):
        validate_runtime_source_key(part)


def _validate_runtime_source_target(
    *,
    connector_type: ConnectorType,
    input_type: str,
    source_key: str,
    source_declaration: Mapping[str, Any],
    target_type: str,
    target_key: str,
    allow_delegated_authorization: bool,
    static_header_keys: set[str],
) -> None:
    if input_type == RUNTIME_INPUT_AUTH_SELECTOR:
        raise ValueError("auth_selector cannot be bound to connector targets")

    if input_type == RUNTIME_INPUT_SECRETS:
        allowed_secret_targets = {
            CONNECTOR_TYPE_MCP: {TARGET_TRANSPORT_HEADERS},
            CONNECTOR_TYPE_CUSTOM_API: {TARGET_HEADERS},
        }[connector_type]
        if target_type not in allowed_secret_targets:
            raise ValueError("secrets can only bind to connector headers")
    elif input_type == RUNTIME_INPUT_CONTEXT:
        allowed_context_targets = {
            CONNECTOR_TYPE_MCP: {TARGET_MCP_META, TARGET_TOOL_ARGUMENTS},
            CONNECTOR_TYPE_CUSTOM_API: {TARGET_HEADERS, TARGET_BODY_FIELD},
        }[connector_type]
        if target_type not in allowed_context_targets:
            raise ValueError(f"context cannot bind to {target_type}")
    else:
        raise ValueError(f"unsupported runtime binding source section: {input_type}")

    if target_type in {TARGET_HEADERS, TARGET_TRANSPORT_HEADERS}:
        if str(source_declaration.get("type") or "string") == "object":
            raise ValueError("object runtime values cannot bind to headers")
        if target_key.lower() == "authorization" and not allow_delegated_authorization:
            raise ValueError(
                "Authorization runtime binding requires delegated authorization"
            )
        if target_key.lower() in static_header_keys:
            raise ValueError(
                f"runtime binding conflicts with static header {target_key!r}"
            )
