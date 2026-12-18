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
from typing import Any, ClassVar, Iterable, Literal, Mapping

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

# Host-only connection metadata key: the launcher identity of a catalog OAuth
# app whose definition is *not* code-owned. An administrator may edit such an
# app's ``command``/``args``/``cwd`` and its configured routing ``env`` without
# changing its id (see ``web/api/admin_mcp.py``), so ``builtin:<app_id>`` alone
# would let a host reuse an approval for a different effective launcher. The
# value is the digest produced by :func:`builtin_oauth_launcher_identity`;
# ``None`` means the builder could not establish it, and the fingerprint is
# withheld.
BUILTIN_OAUTH_LAUNCHER_KEY = "builtin_oauth_launcher_identity"

# Host-only connection metadata key: the env names whose *effective* value the
# dispatcher (or the web config builder acting for the host) wrote for this
# connection, as opposed to a value the connector row (or its per-user/shared
# env layer, or the OAuth app's ``static_env``/``env_mapping`` configuration)
# supplied. Only these names stay out of the reusable stdio identity.
# Provenance is recorded by whoever writes the value -- the web config builder,
# the runtime connection builder and the output budget mirror -- so a row-owned
# value that merely shares a dispatcher-looking name is bound like any other
# destination. A connection without this metadata binds every env entry it
# carries; a malformed value withholds the proof.
DISPATCHER_ENV_KEYS_KEY = "dispatcher_env_keys"

# Host-only connection metadata key: the env names whose effective value the
# config builder generated from the user's OAuth credential, grant or secret
# field -- the ``env_mapping`` ``access_token`` entries, a Composio grant, the
# Slack actor grant policy -- as opposed to the catalog app's configured
# routing environment (``env_mapping`` destination values and ``static_env``).
# The mutable OAuth launcher proof excludes exactly these names, so rotating a
# token keeps the proof even when the generated name has no credential-shaped
# spelling. The metadata key's *presence* is the provenance marker: it is
# written (possibly as an empty list) on every OAuth stdio transport config
# this builder emits, because an env entry without it cannot be proven to be
# generated rather than configured routing, and the launcher proof is withheld.
OAUTH_CREDENTIAL_ENV_KEYS_KEY = "oauth_credential_env_keys"

# Bound the optional host identity fields to the durable ledger widths.
MAX_ADAPTER_OPERATION_ID_LENGTH = 255
MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH = 512

# Env-name tokens that make a connector setting credential-shaped rather than
# a destination. ``_is_sensitive_runtime_key`` stays narrower on purpose: it is
# also applied to arbitrary tool arguments, where a Jira ``project_key`` is not
# a secret. Connector env names are configuration, so an explicit credential
# marker -- ``*_AUTH``, ``*_PASSWD``, ``*_PWD`` plus the shared redactor's own
# patterns -- is a credential here even when the same name also names a
# destination.
_STDIO_CREDENTIAL_ENV_KEY_TOKENS = frozenset({"auth", "apikey", "passwd", "pwd"})

# The same markers when they appear as a trailing token: ``SERVICE_AUTH`` and
# ``SERVICE-PASSWD`` normalize to a name ending in ``_auth`` / ``_passwd``.
_STDIO_CREDENTIAL_ENV_KEY_SUFFIXES = frozenset({"apikey", "auth", "passwd", "pwd"})

# Words that qualify a trailing ``*_KEY`` as an explicit credential:
# ``*_API_KEY``, ``*_ACCESS_KEY``, ``*_AUTH_KEY``, ``*_CLIENT_KEY``,
# ``*_ENCRYPTION_KEY``, ``*_PRIVATE_KEY``, ``*_SECRET_KEY`` and
# ``*_SIGNING_KEY``. These stay excluded even when the name also contains a
# destination word, because the name describes the credential.
_STDIO_CREDENTIAL_KEY_QUALIFIERS = frozenset(
    {
        "access",
        "api",
        "auth",
        "client",
        "credential",
        "credentials",
        "encryption",
        "passwd",
        "private",
        "pwd",
        "secret",
        "signing",
        "token",
    }
)

# Catalog credential env names whose bare ``*_KEY`` shape carries no credential
# marker. ``COSMOS_KEY`` is the Cosmos connector's account key from the portal
# (``xagent/web/tools/mcp/cosmos.py`` uses it to sign requests), so it must stay
# excluded and a rotation must keep its allow rule. Add a name here only after
# checking that its connector uses it as a credential; an unrecognized bare
# ``*_KEY`` withholds the proof instead of guessing.
_STDIO_CREDENTIAL_ENV_KEYS = frozenset({"cosmos_key"})

# Env-name tokens that select a stdio destination (origin, store view, tenant,
# project, board, repository, ...). A trailing ``*_KEY`` carrying one of these
# is a destination and stays bound: ``PROJECT_KEY``, ``TENANT_KEY``,
# ``SPACE_KEY``, ``REPO_KEY`` and ``DATABASE_KEY``. A trailing ``*_KEY``
# carrying neither a destination word nor an explicit credential qualifier has
# no trusted role, so :func:`_classify_stdio_env_key` withholds the proof
# instead of guessing either way.
_STDIO_DESTINATION_ENV_KEY_TOKENS = frozenset(
    {
        "account",
        "address",
        "base",
        "board",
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
        "repo",
        "repository",
        "schema",
        "server",
        "site",
        "space",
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
# how its connector uses the value.
_STDIO_DESTINATION_ENV_KEYS = frozenset({"jira_ticket_project_key"})

StdioEnvKeyRole = Literal["bind", "exclude_credential", "ambiguous_withhold"]


def _classify_stdio_env_key(key: str) -> StdioEnvKeyRole:
    """Classify a connector env *name* for the reusable stdio identity.

    The three outcomes keep both directions fail closed:

    ``bind``
        A non-secret destination setting. Its value selects where the connector
        sends data (origin, store view, tenant, project, workspace, ...), so an
        edit must change the proof.
    ``exclude_credential``
        An explicit credential. Its value never enters the digest, so rotating
        it keeps the standing approval and its allow rule. This covers the
        runtime redactor's markers (``*_TOKEN``, ``*_SECRET``, ``API_KEY``,
        ``ACCESS_KEY``, ``PRIVATE_KEY``, ``SECRET_KEY``, ``*_CREDENTIAL``), the
        explicit key qualifiers (``*_AUTH_KEY``, ``*_CLIENT_KEY``,
        ``*_ENCRYPTION_KEY``, ``*_SIGNING_KEY``), the bare credential suffixes
        (``*_AUTH``, ``*_PASSWD``, ``*_PWD``) and the catalog's bare
        ``COSMOS_KEY``.
    ``ambiguous_withhold``
        A bare ``*_KEY`` with no trusted role: ``DESTINATION_KEY``,
        ``TARGET_KEY``, ``FOO_KEY``, ``SERVICE_KEY``. It may be a custom
        destination or an unknown vendor credential. Binding it could hash an
        unknown secret into the proof; excluding it would preserve equality
        across a destination edit and let a host reuse an approval for a
        different destination. Neither is safe, so the caller withholds the
        reusable proof and the call falls back to one-time approval.

    A *catalog* destination whose name also contains a credential token is the
    exception: ``JIRA_TICKET_PROJECT_KEY`` selects the project the Jira Ticket
    connector files into, so :data:`_STDIO_DESTINATION_ENV_KEYS` binds it while
    ``JIRA_TICKET_API_TOKEN`` stays excluded. A custom connector's routing
    setting that ends in a destination word -- ``PROJECT_KEY``, ``TENANT_KEY``
    -- is bound for the same reason. A custom name that mixes a destination
    word with an explicit credential marker (``PROJECT_API_KEY``) stays
    excluded: it names a credential, not a destination.
    """

    normalized = str(key).strip().lower().replace("-", "_")
    if normalized in _STDIO_DESTINATION_ENV_KEYS:
        return "bind"
    tokens = [token for token in normalized.split("_") if token]
    if normalized in _STDIO_CREDENTIAL_ENV_KEYS:
        return "exclude_credential"
    if _is_sensitive_runtime_key(normalized):
        return "exclude_credential"
    if normalized in _STDIO_CREDENTIAL_ENV_KEY_TOKENS or any(
        normalized.endswith(f"_{suffix}")
        for suffix in _STDIO_CREDENTIAL_ENV_KEY_SUFFIXES
    ):
        return "exclude_credential"
    if tokens and tokens[-1] in {"key", "keys"}:
        if any(token in _STDIO_CREDENTIAL_KEY_QUALIFIERS for token in tokens[:-1]):
            return "exclude_credential"
        if any(token in _STDIO_DESTINATION_ENV_KEY_TOKENS for token in tokens[:-1]):
            return "bind"
        return "ambiguous_withhold"
    return "bind"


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


def _recorded_env_key_set(value: object) -> frozenset[str] | None:
    """Read recorded env-name provenance.

    Used for :data:`DISPATCHER_ENV_KEYS_KEY` and
    :data:`OAUTH_CREDENTIAL_ENV_KEYS_KEY`. Absent (``None``) means no
    provenance was recorded, so no env entry is known to belong to that
    writer. A malformed value is not evidence either: ``None`` is returned so
    the caller withholds the proof instead of binding or dropping an unknown
    entry.

    Callers that need to distinguish *absent* provenance from *recorded but
    empty* provenance check the metadata key's presence on the connection;
    this helper deliberately reports both as an empty set.
    """

    if value is None:
        return frozenset()
    if isinstance(value, (str, bytes)) or not isinstance(
        value, (list, tuple, set, frozenset)
    ):
        return None
    keys: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item:
            return None
        keys.add(item)
    return frozenset(keys)


def record_dispatcher_env_keys(connection: dict[str, Any], keys: Iterable[str]) -> None:
    """Record that the dispatcher wrote ``keys`` into ``connection['env']``.

    Callers pass exactly the names whose effective value they are writing, so
    a value the connector row supplied under the same name stays connector-owned
    and bound by the proof. Recording is additive because a connection passes
    through more than one writer (the config builder, then the output-budget
    mirror).
    """

    names = {key for key in keys if isinstance(key, str) and key}
    if not names:
        return
    recorded = _recorded_env_key_set(connection.get(DISPATCHER_ENV_KEYS_KEY))
    merged = set(recorded or ())
    merged.update(names)
    connection[DISPATCHER_ENV_KEYS_KEY] = sorted(merged)


def record_oauth_credential_env_keys(
    connection: dict[str, Any], keys: Iterable[str]
) -> None:
    """Record that ``keys`` hold generated OAuth credential or grant values.

    The mutable OAuth launcher proof excludes these names by provenance, not
    by spelling, so rotating a token keeps it even when an admin-defined
    ``env_mapping`` gave the generated value a non-credential name. The key is
    written even when ``keys`` is empty, because its presence is the marker
    that lets the builder tell generated values from configured routing ones.
    Recording is additive: the builder records the token-derived names first
    and a later per-actor grant value (the Slack channel policy) afterwards.
    """

    names = {key for key in keys if isinstance(key, str) and key}
    recorded = _recorded_env_key_set(connection.get(OAUTH_CREDENTIAL_ENV_KEYS_KEY))
    merged = set(recorded or ())
    merged.update(names)
    connection[OAUTH_CREDENTIAL_ENV_KEYS_KEY] = sorted(merged)


def _stdio_non_secret_env_pairs(
    env: object,
    dispatcher_env_keys: object = None,
    oauth_credential_env_keys: object = None,
) -> list[list[str]] | None:
    """Non-secret env pairs that select a stdio destination.

    A stdio connector's destination is not always on its command line. The
    Magento connector, for example, keeps ``MAGENTO_BASE_URL`` and
    ``MAGENTO_STORE_CODE`` in its environment while ``MAGENTO_ACCESS_TOKEN``
    carries the credential. Editing that origin or store must change the
    connection identity, while rotating the token must keep it so an allow rule
    survives the refresh.

    Every entry is classified by :func:`_classify_stdio_env_key`. A
    credential-shaped name is excluded; a destination name is included. A bare
    ``*_KEY`` with no trusted role -- ``DESTINATION_KEY``, ``TARGET_KEY``,
    ``FOO_KEY``, ``SERVICE_KEY`` -- is ambiguous, so this function returns
    ``None``: the caller withholds the reusable proof and the call stays on
    one-time approval. Hashing such a value could put an unknown vendor
    credential in the digest, while excluding it would keep the proof equal
    across a destination edit.

    Only the env names in ``dispatcher_env_keys``
    (:data:`DISPATCHER_ENV_KEYS_KEY`) are skipped because the dispatcher wrote
    their effective value for this connection -- not because of how they are
    spelled. A row-owned value of a name the dispatcher also uses
    (``XAGENT_TOOL_MAX_OUTPUT_LENGTH`` kept below the parent budget, a custom
    row's ``XAGENT_JIRA_FILE_ALLOWED_DIRS``, ``XAGENT_MCP_CALLER_ID`` on a
    connection no caller id was written to) is connector configuration and
    stays in the proof; editing it must change the identity. Without recorded
    provenance every entry is bound.

    The env names in ``oauth_credential_env_keys``
    (:data:`OAUTH_CREDENTIAL_ENV_KEYS_KEY`) are skipped for the same
    provenance reason: the config builder generated their value from the
    user's OAuth credential or grant, so they belong to the credential and not
    to the destination. That provenance is what keeps a token rotation equal
    when an admin-defined ``env_mapping`` named the generated value without a
    credential marker. A malformed provenance set returns ``None``.

    Explicit credentials stay out of the proof: the catalog's bare
    ``COSMOS_KEY``, ``*_API_KEY``, ``*_ACCESS_KEY``, ``*_AUTH_KEY``,
    ``*_CLIENT_KEY``, ``*_ENCRYPTION_KEY``, ``*_PRIVATE_KEY``,
    ``*_SECRET_KEY``, ``*_SIGNING_KEY``, ``*_TOKEN``, ``*_SECRET``,
    ``*_PASSWORD``, ``*_PASSWD``, ``*_AUTH`` and ``*_CREDENTIAL``. Names that
    select a destination stay included: ``*_URL``, ``*_HOST``, ``*_ENDPOINT``,
    ``*_PROJECT_KEY``, ``*_WORKSPACE_KEY``, ``*_REGION``, ``*_ORG_KEY``,
    ``*_TENANT_KEY``, ``*_ACCOUNT_KEY``, ``*_SPACE_KEY``, ``*_BOARD_KEY``,
    ``*_REPO_KEY``, ``*_DATABASE_KEY`` and ``*_SCHEMA``. Catalog destinations
    whose names also contain a credential token are listed in
    :data:`_STDIO_DESTINATION_ENV_KEYS` and stay included:
    ``JIRA_TICKET_PROJECT_KEY`` is the Jira Ticket connector's fixed write
    project, so editing it changes the identity. A custom connector's
    ``PROJECT_KEY`` or ``TENANT_KEY`` is the same kind of destination and is
    bound.

    Every other pair is included verbatim, ordered by key. Missing ``env``
    means the row configures no environment and yields an empty list. Evidence
    a launcher cannot receive -- a non-mapping ``env``, a non-string key, a
    non-string value, malformed provenance, or an env name the classifier
    cannot place -- returns ``None`` so the caller withholds a reusable proof
    instead of hashing an approximation.
    """

    if env is None:
        return []
    if not isinstance(env, Mapping):
        return None
    injected = _recorded_env_key_set(dispatcher_env_keys)
    if injected is None:
        return None
    generated = _recorded_env_key_set(oauth_credential_env_keys)
    if generated is None:
        return None
    pairs: list[list[str]] = []
    for key, value in env.items():
        if not isinstance(key, str) or not key:
            return None
        if not isinstance(value, str):
            return None
        if key in generated or key in injected:
            continue
        role = _classify_stdio_env_key(key)
        if role == "exclude_credential":
            continue
        if role == "ambiguous_withhold":
            return None
        pairs.append([key, value])
    pairs.sort(key=lambda pair: pair[0])
    return pairs


def _stdio_connection_identity(
    command: str,
    args: object,
    cwd: object,
    env: object,
    dispatcher_env_keys: object = None,
    oauth_credential_env_keys: object = None,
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
    ``cwd``, malformed ``env`` or provenance, or an env entry whose bare
    ``*_KEY`` name has no trusted role cannot be proven to be what the launcher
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
    non_secret_env = _stdio_non_secret_env_pairs(
        env, dispatcher_env_keys, oauth_credential_env_keys
    )
    if non_secret_env is None:
        return None
    return json.dumps(
        [command, normalized_args, normalized_cwd, non_secret_env],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def builtin_oauth_launcher_identity(connection: object) -> str | None:
    """Digest of the launcher and routing a catalog OAuth app resolves to.

    The standing allow-rule shortcut for a builtin OAuth connection is
    ``builtin:<app_id>``, which is only sound while the app id determines the
    connection. A code-owned catalog definition guarantees that; an
    admin-defined one does not, because ``POST /admin/mcp/apps`` and
    ``PATCH /admin/mcp/apps/{id}`` can edit its ``command``, ``args``, ``cwd``
    and the configured routing environment (``env_mapping`` destination values
    and ``static_env``) while its id stays the same (see
    ``web/api/admin_mcp.py``). For those, the config builder stamps this digest
    next to the app id so any such edit is a different fingerprint and the old
    approval is refused.

    The digest covers the launcher an OAuth connection runs -- ``command``, the
    ordered ``args`` and ``cwd`` -- together with the effective non-secret
    routing ``env`` values that select its destination. It does **not** cover
    the generated credential, proxy or task-directory environment, because
    those are not connector configuration: a token rotation must keep an
    approval, and a deployment's proxy or a task's file allowlist must not make
    the identity depend on which replica or task computed it. Two provenances
    do that exclusion: :data:`OAUTH_CREDENTIAL_ENV_KEYS_KEY` names the env
    values the builder generated from the user's credential/grant, and
    :data:`DISPATCHER_ENV_KEYS_KEY` names the values the host wrote for this
    connection. Any remaining env name is classified like the stdio identity:
    an explicit credential is excluded, a destination is bound, and an
    unclassified bare ``*_KEY`` withholds the proof.

    ``None`` means the launcher cannot be established: missing/blank
    ``command``, malformed ``args``/``cwd``/``env``/provenance, an unclassified
    bare ``*_KEY`` in the configured env, a value strict UTF-8 cannot encode,
    or an ``env`` populated without both provenance markers present and
    non-``None`` (nothing then distinguishes a generated credential or
    host-written value from configured routing, so the caller must withhold the
    reusable proof instead of guessing).
    """

    if not isinstance(connection, Mapping):
        return None
    command = connection.get("command")
    if not isinstance(command, str) or not command.strip():
        return None
    env = connection.get("env")
    if isinstance(env, Mapping) and env:
        # An OAuth transport config with env values must carry the builder's
        # provenance for both kinds of non-routing value. A key that is absent
        # and one set to ``None`` are the same absence -- neither names a
        # writer -- so a value could be a generated credential, a host-written
        # runtime value or configured routing; no reusable proof is safe.
        if connection.get(OAUTH_CREDENTIAL_ENV_KEYS_KEY) is None:
            return None
        if connection.get(DISPATCHER_ENV_KEYS_KEY) is None:
            return None
    launch = _stdio_connection_identity(
        command,
        connection.get("args"),
        connection.get("cwd"),
        env,
        connection.get(DISPATCHER_ENV_KEYS_KEY),
        connection.get(OAUTH_CREDENTIAL_ENV_KEYS_KEY),
    )
    if launch is None:
        return None
    try:
        digest_bytes = launch.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return hashlib.sha256(digest_bytes).hexdigest()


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
    excluded entirely. An ``env`` name is classified by
    :func:`_classify_stdio_env_key`. An explicit credential (``*_TOKEN``,
    ``*_SECRET``, ``*_PASSWORD``, ``API_KEY``, ``ACCESS_KEY``, ...) is
    excluded, a destination (``PROJECT_KEY``, ``TENANT_KEY``, ...) is bound,
    and a bare ``*_KEY`` with no trusted role (``DESTINATION_KEY``,
    ``TARGET_KEY``, ``FOO_KEY``, ``SERVICE_KEY``) withholds the whole proof by
    returning ``None``. That last case is the fail-closed rule: binding an
    unknown bare key could hash a vendor credential, while excluding it would
    keep the proof equal across a destination edit, so neither a reusable
    digest nor a silent exclusion is safe. The classifier is deliberately
    broader than the runtime redactor's own because it sees only connector env
    names, never arbitrary tool arguments. Catalog destination names in
    :data:`_STDIO_DESTINATION_ENV_KEYS` override it even when they contain a
    credential token: ``JIRA_TICKET_PROJECT_KEY`` selects the Jira Ticket
    connector's fixed write project, so a project edit changes the identity
    while rotating ``JIRA_TICKET_API_TOKEN`` does not. Rotating a credential
    that stays excluded keeps the same identity and a host can keep an allow
    rule across that refresh.

    Dispatcher-written env values are excluded by **provenance**, not by
    spelling. ``DISPATCHER_ENV_KEYS_KEY`` lists the names whose effective value
    the host wrote for this connection (the caller id, the Jira Ticket file
    allowlist on the verified Jira Ticket connector, the output budget when the
    mirror replaced a row's value, the OAuth launcher's proxy/TLS/task-directory
    variables); exactly those names stay out of the proof, because they describe
    the dispatching runtime rather than the connector's destination and a host
    recomputing the proof from its stored row cannot see them. A
    connector-owned value that merely shares one of those names -- a custom
    row's ``XAGENT_JIRA_FILE_ALLOWED_DIRS``, or
    ``XAGENT_TOOL_MAX_OUTPUT_LENGTH`` set below the parent budget and therefore
    preserved -- is bound like any other destination, so editing it changes the
    identity. A connection with no recorded provenance binds every env entry it
    carries; malformed provenance withholds the proof. Any other
    ``XAGENT_``-prefixed entry is connector-owned in the same way: a custom
    row's ``XAGENT_CUSTOM_BASE_URL`` or ``XAGENT_STORE_TENANT`` is bound.

    Generated OAuth credentials are excluded the same way.
    ``OAUTH_CREDENTIAL_ENV_KEYS_KEY`` lists the env names whose effective value
    the config builder generated from the user's OAuth token, grant or secret
    field (the ``env_mapping`` ``access_token`` entries, a Composio grant, the
    Slack actor grant policy); exactly those stay out of the proof even when
    their names carry no credential marker, so an admin-defined ``env_mapping``
    that names a token ``SESSION`` keeps the proof across a rotation while a
    configured destination value -- an ``env_mapping`` ``instance_url`` entry
    or a ``static_env`` routing value -- changes it. A name recorded by both
    provenances is excluded; malformed provenance withholds the proof.

    The endpoint and launch strings themselves are hashed **verbatim**, so a
    credential embedded in the endpoint (``user:password@host`` or a ``?token=``
    query parameter on a remote URL) participates in the digest: rotating it
    changes the identity and falls back to one-time approval. This is
    intentionally different from an excluded header/env credential. No raw
    value is ever emitted; a caller sees only the digest, or ``builtin:<app_id>``.

    * A builtin OAuth connection carries ``BUILTIN_OAUTH_APP_ID_KEY`` set by the
      host config builder from the resolved catalog app. When that app is a
      **code-owned** catalog definition, its launcher cannot change under the
      same id, so the fingerprint is the standing ``builtin:<catalog app_id>``
      constant. When it is admin-defined (``POST /admin/mcp/apps``), the
      builder also stamps ``BUILTIN_OAUTH_LAUNCHER_KEY`` with
      :func:`builtin_oauth_launcher_identity`; the fingerprint is then
      ``builtin:<app_id>@<launcher digest>``, so editing the app's
      ``command``/``args``/``cwd`` or a non-secret routing ``env`` value
      without changing its id produces a different value and the earlier
      approval is refused rather than reused. The builder excludes the env
      values it generated from the user's OAuth credential/grant
      (``OAUTH_CREDENTIAL_ENV_KEYS_KEY``) and the ones the host wrote for the
      connection (``DISPATCHER_ENV_KEYS_KEY``) by recorded provenance, so a
      token rotation or a task-directory change keeps the proof. An ``env``
      without that provenance is unprovable. A stamped app id whose launcher
      value is ``None`` or malformed withholds the proof.
    * Every other connection hashes the active transport plus its endpoint (a
      remote ``url``) or canonical stdio identity. Missing or malformed
      transport/endpoint/launch evidence -- including stdio ``args`` that are
      not a list/tuple of strings, an ``env`` that is not a mapping of strings,
      malformed dispatcher-env or OAuth-credential provenance, an ``env`` name
      that is an unclassified bare ``*_KEY``, and any stdio value strict UTF-8
      cannot encode (a filesystem surrogate) -- returns ``None`` so callers
      fail closed to one-time approval instead of raising on the evidence.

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
    ``url``, a builtin OAuth connection reports the ``builtin:`` value above
    (the mutable form's digest hashes the same canonical JSON array from
    ``builtin_oauth_launcher_identity``: ``command``, ordered ``args``,
    ``cwd`` and the ordered effective non-secret routing env pairs), and
    stdio hashes the canonical JSON array of ``command``, ordered ``args``,
    ``cwd`` and ordered non-secret env pairs documented above. The two
    ``builtin:`` forms are distinct opaque values compared by equality; a host
    must not parse them, and it must treat any other layout as unknown.

    A consumer that persists these values must record that they are v1 and
    must treat a value produced by any other layout as unknown, failing closed
    to one-time approval instead of comparing it as equal. The staged SaaS
    ledger (``xorbitsai/xagent-saas#4218``) must implement this v1 algorithm
    exactly -- active transport selection, the same stdio fields, the same
    credential and catalog-destination roles, the same dispatcher-env and
    OAuth-credential provenance exclusions, the same ``builtin:`` forms with
    the mutable launcher-and-routing binding (including withholding the proof
    when that provenance is absent), and the same ``None`` withholding for an
    unclassified bare ``*_KEY`` -- before it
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
        if BUILTIN_OAUTH_LAUNCHER_KEY in connection:
            launcher = connection.get(BUILTIN_OAUTH_LAUNCHER_KEY)
            if not isinstance(launcher, str) or not re.fullmatch(
                r"[0-9a-f]{64}", launcher
            ):
                # The builder could not establish the mutable launcher, or the
                # stamp is malformed. Neither proves which process runs.
                return None
            fingerprint = f"{fingerprint}@{launcher}"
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
            connection.get(DISPATCHER_ENV_KEYS_KEY),
            connection.get(OAUTH_CREDENTIAL_ENV_KEYS_KEY),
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
