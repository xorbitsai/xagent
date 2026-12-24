"""MCP Tool Adapter for Agent System.

This module provides adapters to convert MCP tools into Agent system Tool format,
enabling MCP tools to be used in DAG plan-execute patterns and other agent workflows.
"""

import asyncio
import hashlib
import inspect
import json
import logging
import math
import os
import re
import threading
from collections import OrderedDict
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Iterator,
)
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Type,
    TypeVar,
    Union,
    cast,
)
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID

import httpx
import jsonschema.exceptions as jsonschema_exceptions  # type: ignore[import-untyped]
from jsonschema import Draft202012Validator
from mcp.types import CallToolResult
from mcp.types import Tool as MCPTool
from pydantic import BaseModel, Field, ValidationError, create_model

from ..... import config as _root_config
from .....sandbox.base import Sandbox
from ....file_ref import (
    build_workspace_file_ref,
    parse_file_id_ref,
    sanitize_file_ref_for_context,
)
from ....utils.egress_proxy import get_trusted_proxy_url
from ....utils.public_http_transport import (
    PublicHttpTransport,
    UnsafePublicHttpTarget,
)
from ....utils.security import PrivateNetworkHostError, redact_sensitive_text
from ...core.mcp.composio_requests import COMPOSIO_REQUESTS_META_KEY
from ...core.mcp.sessions import (
    Connection,
    SSEConnection,
    StreamableHttpConnection,
    create_session,
)
from ...core.mcp.tools import load_mcp_tools, raw_annotations_for
from .base import AbstractBaseTool, ToolVisibility
from .config import is_http_status_code
from .connector_runtime import (
    BUILTIN_OAUTH_APP_ID_KEY,
    CONNECTOR_RUNTIME_REFRESH_KEY,
    CONNECTOR_TYPE_MCP,
    ERROR_DELEGATED_AUTHORIZATION_FAILED,
    MISSING_RUNTIME_VALUE,
    OAUTH_TOKEN_RESOLVER_REFRESH_KEY,
    REMOTE_MCP_TRANSPORTS,
    RUNTIME_INPUT_CONTEXT,
    SLACK_ACTOR_RUNTIME_REFRESH_KEY,
    TARGET_MCP_META,
    TARGET_TOOL_ARGUMENTS,
    ConnectorRef,
    binding_source_value,
    binding_target,
    connector_runtime_from_config,
    mcp_adapter_connection_fingerprint,
    normalize_adapter_operation_id,
    redact_runtime_sensitive_payload,
    runtime_bindings_from_config,
)
from .mcp_approval_gate import current_tool_call_execution_context, gate_mcp_tools
from .mcp_discovery_cache import cached_discovery, discovery_key, remember_discovery
from .mcp_error_envelope import is_error_envelope, speaks_error_envelope
from .mcp_result_integrity import MCPResultIntegrityGuard
from .mcp_tool_allowlist import (
    filter_tools_by_read_only_allowlist,
    read_only_tool_names,
)
from .sandboxed_tool.chrome_session import (
    ChromeDaemonLaunchSpec,
    ChromeExecutionScope,
    ChromeExecutionSessionPool,
    ChromeSessionContractError,
    chrome_metadata_connection,
)
from .sandboxed_tool.sandboxed_mcp_tool_helper import (
    SandboxedMCPLoadResult,
    ensure_sandbox_mcp_dependencies,
    list_tools_in_sandbox,
    load_sandboxed_mcp_tools,
    requires_sandbox_mcp_connection,
    should_sandbox_mcp_connection,
)
from .signed_upload import (
    SignedUploadBinding,
    SignedUploadIssuer,
    SignedUploadLink,
    SignedUploadResponseError,
    SignedUploadTicket,
    SignedUploadURLRejected,
    check_signed_upload_url,
    connection_signed_uploads,
    parse_signed_upload_response,
)
from .tool_naming_limits import MAX_AGENT_TOOL_NAME_LENGTH

_RUNTIME_CONNECTION_REFRESH_KEY = CONNECTOR_RUNTIME_REFRESH_KEY
_OAUTH_TOKEN_RESOLVER_REFRESH_KEY = OAUTH_TOKEN_RESOLVER_REFRESH_KEY
_SLACK_ACTOR_RUNTIME_REFRESH_KEY = SLACK_ACTOR_RUNTIME_REFRESH_KEY

_DESCRIPTION_BOUND_ARGS_MAX_CHARS = 4096

_HUBSPOT_NAMED_GROUP_GUIDANCE = (
    " When the user names a group, segment, stage, or category value in plain "
    "language, find where it is stored before filtering: call search_properties "
    "once for each object type it could belong to (for example CONTACT and "
    "LEAD) to find the property, preferring a current one over one labelled old or "
    "deprecated, then call get_properties on that property and filter on "
    "the exact option value it lists, which can differ from the label. If no "
    "property matches, check whether it is a list with query_segments. If "
    "neither finds it, tell the user what you checked and ask one plain "
    "question, such as whether it is a list or a property value."
)

_HUBSPOT_TOOL_GUIDANCE = {
    "search_crm_objects": (
        " For a request to find a specific contact by name or email and read a "
        "property value, use this record-search tool. For an email lookup, use "
        "an exact email property filter rather than relying on free-text search, "
        "and request the desired contact properties. If the property's internal "
        "name is unknown, resolve it with search_properties first, then return "
        "to this tool; property metadata does not contain contact values. An "
        "empty result alone does not prove an access problem: check "
        "get_user_details or discover_hubspot_schema before diagnosing one. If "
        "read access is confirmed but the exact search is empty, say that no "
        "matching contact is visible to the connected user; do not invent a "
        "missing scope or claim that the contact does not exist. To count "
        "records or break them down by day, region, or another property, use "
        "query_crm_data with COUNT(*) and GROUP BY instead of counting search "
        "results: each search call returns one page of results. If you must list "
        "records, keep paging with the returned offset until you have read "
        "every result."
    )
    + _HUBSPOT_NAMED_GROUP_GUIDANCE,
    "query_crm_data": _HUBSPOT_NAMED_GROUP_GUIDANCE
    + (
        " Count records with COUNT(*); COUNT(hs_object_id) can return a sum of "
        "record IDs instead of a count. Bound date ranges on both sides with "
        "date-only literals, such as hs_createdate >= '2026-12-01' AND "
        "hs_createdate < '2026-12-08' on LEAD; a time in the literal or a missing "
        "lower bound can make HubSpot group the result by year. If the result "
        "says the frequency was overwritten to yearly, rewrite the bounds as "
        "date-only literals with both a lower and an upper bound and run the "
        "query again; never report yearly totals for a daily or weekly request. "
        "LEAD records have hs_createdate, not createdate."
    ),
    "search_properties": (
        " This tool returns property definitions, not CRM record values. Never "
        "use property names, metadata, or counts to answer a specific contact's "
        "property value or to conclude that contact records are inaccessible. "
        "After resolving the internal property name, call get_properties when "
        "you need its exact option values; call search_crm_objects to read "
        "record values, or query_crm_data to count or group records."
    ),
    "get_properties": (
        " This tool returns property definitions, not CRM record values. Never "
        "use property names, metadata, or counts to answer a specific contact's "
        "property value or to conclude that contact records are inaccessible. "
        "After resolving the internal property name, call search_crm_objects to "
        "read record values, or query_crm_data to count or group records."
    ),
    "get_organization_details": (
        " Use this tool when the user asks which HubSpot account or portal "
        "this connection targets, or whether it is connected to the wrong "
        "account. Answer only from the account identity information it "
        "actually returns, such as the account name or hub/portal ID; do not "
        "infer the account from other tools' results. If it returns no such "
        "information or the call fails, say you could not verify the account "
        "instead of concluding one."
    ),
    "get_user_details": (
        " Use this tool to verify contact read access when a contact record tool "
        "is unavailable or rejects a lookup. Report only the access status this "
        "tool actually returns. If it reports no contact read access, tell the "
        "user to reconnect or reauthorize HubSpot with Contacts read permission, "
        "or ask a HubSpot admin to expand the user's record visibility. Do not "
        "label an empty search result as a scope or permission error without "
        "this evidence. When contact read access is present, an empty exact "
        "search means only that no matching record is visible to this user."
    ),
    "discover_hubspot_schema": (
        " When diagnosing a failed contact lookup, inspect the contacts object "
        "type and report its returned read-access status exactly. Distinguish a "
        "confirmed permission or record-visibility restriction from a successful "
        "search that simply found no matching contact."
    ),
}


def _provider_tool_description_guidance(
    source_server: str | None, tool_name: str
) -> str:
    """Return narrow host guidance for provider-owned remote MCP tools.

    Remote servers own their tool schemas and descriptions. The host only adds
    guidance where production usage exposed an ambiguity between otherwise
    valid tools; keeping this keyed by both provider and raw tool name prevents
    one provider's workflow from leaking into similarly named custom servers.
    """
    if str(source_server or "").casefold() != "hubspot":
        return ""
    return _HUBSPOT_TOOL_GUIDANCE.get(tool_name.casefold(), "")


class MCPFailurePhase(str, Enum):
    """Public-safe phase where an MCP server failed to load.

    ``AUTH_REJECTED`` is recorded instead of the handshake phase when the
    transport raised an ``httpx.HTTPStatusError`` with status 401 or 403:
    the server, or whatever answers in front of it, refused the request
    outright.

    ``INVALID_CONFIGURATION`` is recorded when the connection carries
    signed-upload settings that are not valid; it is found before any session
    is opened.
    """

    SESSION_START = "session_start"
    INITIALIZE = "initialize"
    LIST_TOOLS = "list_tools"
    ADAPTER_CONSTRUCTION = "adapter_construction"
    SANDBOX_LIST_TOOLS = "sandbox_list_tools"
    SANDBOX_TOOL_WRAP = "sandbox_tool_wrap"
    NO_TOOLS_RETURNED = "no_tools_returned"
    AUTH_REJECTED = "auth_rejected"
    INVALID_CONFIGURATION = "invalid_configuration"


_DEFAULT_UNAVAILABLE_MCP_MESSAGE = "MCP server credentials are unavailable."
_MCP_LOAD_FAILURE_MESSAGES: dict[MCPFailurePhase, str] = {
    MCPFailurePhase.SESSION_START: "MCP server could not be started.",
    MCPFailurePhase.INITIALIZE: "MCP server initialization failed.",
    MCPFailurePhase.LIST_TOOLS: "MCP server tools could not be loaded.",
    MCPFailurePhase.ADAPTER_CONSTRUCTION: (
        "Some MCP server tools could not be prepared."
    ),
    MCPFailurePhase.SANDBOX_LIST_TOOLS: "MCP server tools could not be loaded.",
    MCPFailurePhase.SANDBOX_TOOL_WRAP: ("Some MCP server tools could not be prepared."),
    MCPFailurePhase.NO_TOOLS_RETURNED: "MCP server returned no available tools.",
    MCPFailurePhase.AUTH_REJECTED: "MCP server refused the connection.",
    MCPFailurePhase.INVALID_CONFIGURATION: "MCP server upload settings are invalid.",
}
# HTTP statuses that end a load's retries. A 401 means the credentials were
# not accepted, and every attempt of a load sends the same credentials, so a
# retry cannot change that answer. A 403 can also come from a firewall or a
# rate limit in front of the server and may clear later; it is still treated
# as final, trading a retry for not repeating a request the server refused.
_AUTH_REJECTED_HTTP_STATUSES = frozenset({401, 403})


def mcp_load_failure_message(phase: MCPFailurePhase) -> str:
    """Return the public-safe message owned by an MCP load failure phase."""
    return _MCP_LOAD_FAILURE_MESSAGES[phase]


class MCPWriteHint(Enum):
    """What a server's tool annotations claim about a tool's side effects.

    Three states rather than a boolean, because "the server told us this is
    read-only" and "the server told us nothing" are different facts and only
    the first one is a claim. Collapsing them into ``is_read_only: bool``
    would make silence indistinguishable from a promise -- and silence is
    the common case, since annotations are optional and most connectors
    omit them.

    A consumer deciding whether an action needs a human in front of it
    should treat everything except :data:`READ_ONLY` as a write. See
    ``MCPToolAdapter.write_hint`` for why none of this is a trust boundary.
    """

    READ_ONLY = "read_only"
    DESTRUCTIVE = "destructive"
    UNDECLARED = "undeclared"


# The annotation keys this classifier reads, spelled as the MCP wire schema
# spells them (camelCase is the protocol's, not this codebase's).
_READ_ONLY_HINT = "readOnlyHint"
_DESTRUCTIVE_HINT = "destructiveHint"
_IDEMPOTENT_HINT = "idempotentHint"


def classify_write_hint(raw_annotations: object) -> MCPWriteHint:
    """Classify a tool's *raw* wire annotations into a write hint.

    Takes the annotation mapping as it arrived on the wire, before the mcp
    SDK's models see it. That is deliberate and it is the whole reason this
    function exists: ``ToolAnnotations`` declares ``bool | None`` under
    non-strict Pydantic validation, so by the time a parsed object is in
    hand, ``1`` and ``"true"`` have already become an indistinguishable
    Python ``True``. Classifying after that boundary cannot tell a server
    that promised ``true`` from one that sent a coercible non-boolean, which
    would turn "only an exact boolean counts" into a promise this code does
    not keep.

    Fail-closed in both directions that matter:

    * A declared ``destructiveHint`` outranks a simultaneous ``readOnlyHint``.
      The schema marks the two independent with no mutual exclusion, so a peer
      can send both, and the safe reading of a contradiction is the one that
      keeps a human in front of the action.
    * Everything else -- absent, ``None``, ``false``, a non-boolean, or an
      annotations value that is not even a mapping -- is ``UNDECLARED``,
      which a consumer must treat as a write.

    None of this makes the result trustworthy: annotations come from a server
    the client does not control, and the spec says outright that a client
    "should never make tool use decisions based on ToolAnnotations received
    from untrusted servers". What this buys is that a *malformed* or
    *contradictory* claim can never read as the permissive one.
    """
    if not isinstance(raw_annotations, Mapping):
        return MCPWriteHint.UNDECLARED
    # ``is True`` against the raw value, which is the only place it means what
    # it says. Checked destructive-first so a both-true peer lands on the
    # safe side.
    if raw_annotations.get(_DESTRUCTIVE_HINT) is True:
        return MCPWriteHint.DESTRUCTIVE
    if raw_annotations.get(_READ_ONLY_HINT) is True:
        return MCPWriteHint.READ_ONLY
    return MCPWriteHint.UNDECLARED


def classify_non_idempotent_write(raw_annotations: object) -> bool:
    """Whether a tool's *raw* wire annotations declare a non-idempotent write.

    The consumer is the same-turn duplicate-write guard, whose enrollment
    question is not "may this destroy data" but "does repeating this call
    with identical arguments produce an additional effect". Per the MCP
    schema that is ``idempotentHint`` (``false`` = repeats have additional
    effect), not ``destructiveHint`` (``false`` = only additive updates) — a
    well-annotated create tool is additive and non-idempotent, i.e.
    ``destructiveHint: false, idempotentHint: false``.

    Reads the wire mapping for the same reason ``classify_write_hint`` does:
    only an exact boolean is a declaration. True exactly when
    ``readOnlyHint`` is not exactly ``true`` and either

    * ``idempotentHint`` is exactly ``false`` — the explicit declaration
      that identical repeats compound, or
    * ``destructiveHint`` is exactly ``true`` without an exact
      ``idempotentHint: true`` — an explicit write whose idempotency the
      server left unstated.

    Everything else is False. An absent hint is never read through its
    spec default: ``idempotentHint``'s default of false does not enroll an
    unannotated tool, and ``destructiveHint``'s default of true does not
    either, so enrollment always needs at least one exact boolean from the
    server and legitimate identical-args poll loops stay unguarded. Within
    an explicit ``destructiveHint: true``, though, a *missing*
    ``idempotentHint`` does enroll: the server declared a write and said
    nothing about repeats, which is the same reading the previous
    destructive-only enrollment used. Unlike confirmation-style
    consumers, deduplication fails OPEN: a contradictory or malformed claim
    (e.g. read-only plus non-idempotent) reads as "do not enroll", because
    the harmless failure mode here is executing, not suppressing.
    """
    if not isinstance(raw_annotations, Mapping):
        return False
    if raw_annotations.get(_READ_ONLY_HINT) is True:
        return False
    if raw_annotations.get(_IDEMPOTENT_HINT) is False:
        return True
    return (
        raw_annotations.get(_DESTRUCTIVE_HINT) is True
        and raw_annotations.get(_IDEMPOTENT_HINT) is not True
    )


@dataclass(frozen=True)
class MCPServerLoadFailure:
    """Safe MCP load failure data that excludes raw exception details.

    ``error_type`` is the class name of the exception the load caught.
    ``cause_type`` is the class name of the exception behind it --
    ``error_type`` itself when that is not an exception group, otherwise the
    first non-group member reached through ``.exceptions`` (the group itself
    if none is found within the walk limit) -- and ``status_code`` the HTTP
    status that exception carries, or ``None``.
    Only the direct loader's retry loop sets these two; every other producer
    leaves them ``None``, and the setup summary then reports ``error_type``
    as the cause.
    """

    server_name: str
    phase: MCPFailurePhase
    error_type: str | None
    attempts: int = 1
    cause_type: str | None = None
    status_code: int | None = None


@dataclass(frozen=True)
class MCPLoadResult:
    """Structured outcome for loading one or more MCP servers."""

    tools: tuple[AbstractBaseTool, ...]
    loaded_servers: tuple[str, ...]
    failures: tuple[MCPServerLoadFailure, ...]


class EmptyArgsModel(BaseModel):
    pass


# Return model shared by every MCP tool adapter. Kept without a docstring
# so that its JSON schema carries no description.
class MCPToolResult(BaseModel):
    content: List[Dict[str, Any]] = Field(
        default_factory=list, description="Tool execution result content"
    )
    structured_content: Any = Field(
        default=None,
        description=(
            "Structured JSON result of the tool call, if the server returned one."
        ),
    )
    runtime_bound_arguments: Dict[str, Any] = Field(
        default_factory=dict,
        description="Redacted runtime-bound arguments supplied with this call",
    )
    is_error: bool = Field(
        default=False,
        description="Whether the tool execution resulted in an error",
    )


# A log entry a build wants emitted: (level, %-style template, arguments). The
# build hands entries back instead of logging, so each adapter emits its own
# records, in its own logging context, whether it built the classes or reused
# them.
_BuildDiagnostic = tuple[int, str, tuple[Any, ...]]


class _GeneratedArgumentClasses(NamedTuple):
    """The argument model and validator generated for one tool."""

    args_type: Type[BaseModel]
    args_validator: Any | None
    diagnostics: tuple[_BuildDiagnostic, ...]


class _ArgsModelBuild(NamedTuple):
    """Outcome of building an argument model.

    ``cacheable`` is False when the build fell back after an unexpected
    exception: that outcome depends on the interpreter state at the time (for
    example how deep the call stack already was), not only on the schema.
    """

    model: Type[BaseModel]
    diagnostics: list[_BuildDiagnostic]
    cacheable: bool


_MCP_CLASS_CACHE_MAX_ENTRIES = 1024
# Oversized schemas are built per adapter, not cached.
_MCP_CLASS_CACHE_MAX_SCHEMA_CHARS = 256 * 1024
_McpClassCacheKey = tuple[type, str, str, frozenset[str]]
# Insertion-ordered: the oldest entry is evicted first. Entries are only ever
# read through ``_generated_argument_classes``.
_MCP_CLASS_CACHE: OrderedDict[_McpClassCacheKey, _GeneratedArgumentClasses] = (
    OrderedDict()
)
_MCP_CLASS_CACHE_LOCK = threading.Lock()


def _generated_argument_classes(
    adapter: "MCPToolAdapter",
) -> _GeneratedArgumentClasses:
    """Return the argument model and validator for ``adapter``'s tool.

    The classes depend only on the adapter class, the tool name, the input
    schema and which of its properties the runtime binds, so adapters with the
    same four share one set. The schema is keyed in the order it arrived,
    because the nested-schema budget is spent in property order and a
    reordered schema can therefore emit a different model. Generation runs on
    a private copy of the schema so a cached class never refers to an object
    the caller still owns.

    Only outcomes that the key fully determines are cached: a build that fell
    back after an unexpected exception is rebuilt on the next adapter. A
    schema that cannot be serialized, or is too large to keep, is built for
    this adapter alone.
    """
    tool_name = adapter.mcp_tool.name
    schema = adapter.mcp_tool.inputSchema
    try:
        schema_json = json.dumps(schema, separators=(",", ":"), allow_nan=True)
    except (TypeError, ValueError, RecursionError) as exc:
        logger.debug(
            "MCP tool %s input schema is not cached: %s", tool_name, type(exc).__name__
        )
        return _build_argument_classes(adapter, schema)[0]
    if len(schema_json) > _MCP_CLASS_CACHE_MAX_SCHEMA_CHARS:
        logger.debug("MCP tool %s input schema is too large to cache", tool_name)
        return _build_argument_classes(adapter, schema)[0]

    key = (
        type(adapter),
        tool_name,
        hashlib.sha256(schema_json.encode("ascii")).hexdigest(),
        frozenset(
            adapter._runtime_bound_tool_argument_names(
                adapter._input_schema_properties()
            )
        ),
    )
    with _MCP_CLASS_CACHE_LOCK:
        cached = _MCP_CLASS_CACHE.get(key)
    if cached is not None:
        return cached

    built, cacheable = _build_argument_classes(adapter, json.loads(schema_json))
    if not cacheable:
        return built
    with _MCP_CLASS_CACHE_LOCK:
        existing = _MCP_CLASS_CACHE.setdefault(key, built)
        while len(_MCP_CLASS_CACHE) > _MCP_CLASS_CACHE_MAX_ENTRIES:
            _MCP_CLASS_CACHE.popitem(last=False)
    return existing


def _build_argument_classes(
    adapter: "MCPToolAdapter", schema: Any
) -> tuple[_GeneratedArgumentClasses, bool]:
    """Generate the argument model and validator from ``schema``.

    Returns the classes and whether the outcome is fully determined by the
    inputs (see ``_ArgsModelBuild``).
    """
    args_build = adapter._build_args_model(schema)
    validator, validator_diagnostics = adapter._build_args_validator(args_build.model)
    return (
        _GeneratedArgumentClasses(
            args_build.model,
            validator,
            tuple(args_build.diagnostics) + tuple(validator_diagnostics),
        ),
        args_build.cacheable,
    )


logger = logging.getLogger(__name__)

# Durable-file materialization and staging are synchronous filesystem/database
# operations. Keep them off the agent event loop and cap concurrent copies so
# a burst of large uploads cannot create an unbounded executor workload.
_UPLOAD_STAGING_MAX_WORKERS = 4
_UPLOAD_STAGING_EXECUTOR = ThreadPoolExecutor(
    max_workers=_UPLOAD_STAGING_MAX_WORKERS,
    thread_name_prefix="xagent-mcp-upload",
)

_GMAIL_ATTACHMENT_ITEMS = "messages[].attachments[]"

# These are host-owned contracts for connectors whose upload APIs require a
# local path.  Do not infer this from arbitrary argument names: only these
# built-in tools may turn a durable FileRef into a temporary local path.
_DURABLE_UPLOAD_FIELDS: dict[tuple[str, str], tuple[str, ...]] = {
    ("onedrive", "onedrive_upload_file"): ("local_file_path",),
    ("sharepoint", "sharepoint_upload_file"): ("local_file_path",),
    ("google-drive", "google_drive_upload_file"): ("file_path",),
    # Replaces an existing Drive file's content; file_id there is the Drive
    # file, and only the replacement in file_path is a durable FileRef.
    ("google-drive", "google_drive_update_file_content"): ("file_path",),
    ("slack", "slack_upload_file"): ("file_path",),
    ("jira", "jira_add_attachment"): ("file_path",),
    ("facebook-pages", "facebook_publish_image_post"): ("file_path",),
    ("linkedin", "create_post"): ("image_path",),
    ("gmail", "gmail_send_messages"): (_GMAIL_ATTACHMENT_ITEMS,),
    ("google-slides", "google_slides_import_pptx"): ("file_path",),
    # Create-only intake connector: only the ticket this same call creates gets the files.
    ("jira-ticket", "jira_ticket_create"): (
        "attachment_path",
        "attachment_path_2",
        "attachment_path_3",
    ),
}

# Tools above whose own ``file_id`` argument names something other than a
# workspace file. The generic FileRef wording says "file_id", so for these the
# description and the staging error name the upload argument instead.
_DURABLE_UPLOAD_OWN_FILE_ID_TOOLS: frozenset[tuple[str, str]] = frozenset(
    {("google-drive", "google_drive_update_file_content")}
)


@dataclass(frozen=True)
class _ExternalMediaBinding:
    file_argument: str
    url_argument: str
    purpose: str
    # When no URL is issued for the file, leave the file argument as given
    # instead of failing: a FileRef (file:<id> or a bare id) is then staged,
    # and a plain path goes to the connector, which reads it itself. No URL is
    # issued when
    # - the argument is neither a FileRef nor a path to a registered file;
    # - issuance does not find an available registered file of this task
    #   (FileNotFoundError), for example a task-less upload, an internal-* id,
    #   or a workspace with no database task;
    # - issuance refuses the file (ExternalMediaNotIssuableError): no public
    #   HTTPS base URL; an image the purpose does not deliver (its name is not
    #   PNG or JPEG, it is too large, or its bytes do not decode, as when
    #   truncated); or bytes external media cannot reach in its own scope
    #   (ExternalMediaOutOfScope).
    # Read, integrity and storage errors still fail the call.
    upload_fallback: bool = False


# These built-in tools do not upload bytes themselves. The host converts one
# exact registered FileRef into a purpose-bound, TTL-bound URL and substitutes
# that URL only as an argument to the MCP call.
_EXTERNAL_MEDIA_BINDINGS: dict[tuple[str, str], _ExternalMediaBinding] = {
    ("instagram", "instagram_publish_image"): _ExternalMediaBinding(
        file_argument="file_path",
        url_argument="image_url",
        purpose="instagram-publish",
    ),
    # A Composio-proxied grant cannot send multipart bytes, so Meta fetches the
    # image from a URL for every grant (#3586). When no URL is issued (see
    # upload_fallback: a path or id that is not a registered file of this
    # task, no public HTTPS base URL, an image that is not a PNG or JPEG of at
    # most 10 MB that decodes, or bytes outside external media's scope),
    # native grants keep the connector's own multipart upload as before, and a
    # Composio grant gets the connector's refusal.
    ("facebook-pages", "facebook_publish_image_post"): _ExternalMediaBinding(
        file_argument="file_path",
        url_argument="image_url",
        purpose="facebook-publish",
        upload_fallback=True,
    ),
}
_EXTERNAL_MEDIA_FILE_NOT_FOUND = "file_id not found or not accessible."
_EXTERNAL_MEDIA_FILE_REF_REQUIRED = (
    "file_path must be a registered file_id, file:<id>, or workspace path."
)
_EXTERNAL_MEDIA_EXCLUSIVE_SOURCE = "Provide exactly one of image_url or file_path."


class _ExternalMediaPreparationError(ValueError):
    """A public-safe external-media preparation failure."""


# Built-in connector tools that create a real binary under the current task
# workspace. Their result is annotated with a durable FileRef at the host
# boundary, so later turns and connectors can use the registered artifact even
# when the original process-local output directory is no longer available.
_WORKSPACE_DOWNLOAD_FIELDS: dict[tuple[str, str], str] = {
    ("onedrive", "onedrive_download_file"): "file_path",
    ("sharepoint", "sharepoint_download_file"): "file_path",
    ("google-drive", "google_drive_download_file"): "path",
    ("google-slides", "google_slides_get_slide_thumbnail"): "path",
}


_DURABLE_UPLOAD_NOTE = (
    " A registered file_id (or file:<id>) may be supplied for "
    "the local upload argument; it will be staged in the current "
    "task workspace before this connector runs."
)
_DURABLE_UPLOAD_NOT_FOUND = "file_id not found or not accessible."


def _durable_upload_note(fields: tuple[str, ...], *, own_file_id: bool) -> str:
    """The description sentence for a tool that accepts a durable FileRef."""
    if _GMAIL_ATTACHMENT_ITEMS in fields:
        return (
            f" Each item in `{_GMAIL_ATTACHMENT_ITEMS}` may be an absolute local "
            "path or a registered workspace file (file:<id>). The host stages "
            "registered files in the current task workspace before sending or drafting."
        )
    if not own_file_id:
        return _DURABLE_UPLOAD_NOTE
    return (
        " A registered workspace file (file:<id>) may be supplied for "
        f"{' or '.join(fields)}; it will be staged in the current task workspace "
        "before this connector runs. The file_id argument is not a workspace "
        "file id."
    )


def _durable_upload_not_found_message(
    fields: tuple[str, ...], *, own_file_id: bool
) -> str:
    """The error for a FileRef that could not be staged; the tool is not called."""
    if _GMAIL_ATTACHMENT_ITEMS in fields:
        return (
            f"{_GMAIL_ATTACHMENT_ITEMS}: a registered attachment (file:<id>) "
            "was not found or is not accessible. No messages were sent or drafted."
        )
    if not own_file_id:
        return _DURABLE_UPLOAD_NOT_FOUND
    names = " or ".join(fields)
    return (
        f"{names}: the registered workspace file (file:<id>) was not found or "
        "is not accessible, so the tool was not called and nothing was "
        f"changed. This is about the file passed as {names}, not the file_id "
        "argument."
    )


def _durable_upload_fields(server_name: str, tool_name: str) -> tuple[str, ...]:
    # Use the catalog's collision normalizer rather than the generic selector
    # normalizer. In particular, ``Google_Drive`` is a valid custom name under
    # the selector normalizer but is not the built-in ``Google Drive`` identity.
    from .....builtin_identity import canonicalize_builtin_identity

    return _DURABLE_UPLOAD_FIELDS.get(
        (canonicalize_builtin_identity(server_name) or "", tool_name), ()
    )


def _durable_upload_has_own_file_id(server_name: str, tool_name: str) -> bool:
    from .....builtin_identity import canonicalize_builtin_identity

    return (
        canonicalize_builtin_identity(server_name) or "",
        tool_name,
    ) in _DURABLE_UPLOAD_OWN_FILE_ID_TOOLS


def _workspace_download_field(server_name: str, tool_name: str) -> str | None:
    """Return a download path field only for a built-in connector identity."""
    from .....builtin_identity import canonicalize_builtin_identity

    return _WORKSPACE_DOWNLOAD_FIELDS.get(
        (canonicalize_builtin_identity(server_name) or "", tool_name)
    )


def _external_media_binding(
    server_name: str, tool_name: str
) -> _ExternalMediaBinding | None:
    from .....builtin_identity import canonicalize_builtin_identity

    return _EXTERNAL_MEDIA_BINDINGS.get(
        (canonicalize_builtin_identity(server_name) or "", tool_name)
    )


def _file_ref_value(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if not normalized:
        return None
    parsed = parse_file_id_ref(normalized)
    if parsed:
        return parsed
    try:
        UUID(normalized)
    except (ValueError, AttributeError):
        return None
    return normalized


def _replace_staged_upload_paths(value: Any, replacements: Mapping[str, str]) -> Any:
    """Replace internal staging paths before an MCP result reaches the model."""

    if isinstance(value, str):
        for path, replacement in sorted(
            replacements.items(), key=lambda item: len(item[0]), reverse=True
        ):
            value = value.replace(path, replacement)
        return value
    if isinstance(value, Mapping):
        return {
            key: _replace_staged_upload_paths(item, replacements)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_replace_staged_upload_paths(item, replacements) for item in value]
    if isinstance(value, tuple):
        return tuple(_replace_staged_upload_paths(item, replacements) for item in value)
    return value


def _replace_exact_string_values(value: Any, replacements: Mapping[str, str]) -> Any:
    """Replace string values that equal a key of ``replacements`` exactly.

    Only whole values are replaced, never substrings and never mapping keys.
    With no replacements the argument itself is returned.
    """

    if not replacements:
        return value
    if isinstance(value, str):
        return replacements.get(value, value)
    if isinstance(value, Mapping):
        return {
            key: _replace_exact_string_values(item, replacements)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_replace_exact_string_values(item, replacements) for item in value]
    if isinstance(value, tuple):
        return tuple(_replace_exact_string_values(item, replacements) for item in value)
    return value


# A signed upload is sent in chunks of this size, each read off the event loop.
_SIGNED_UPLOAD_CHUNK_BYTES = 64 * 1024
# A signed URL this close to its expiry is treated as already expired.
_SIGNED_UPLOAD_EXPIRY_MARGIN = timedelta(seconds=5)
_SIGNED_UPLOAD_ERROR_TEXT_MAX_CHARS = 200
_SIGNED_UPLOAD_FILE_UNAVAILABLE_MESSAGE = "The attached file is no longer available."
_SIGNED_UPLOAD_UNTRUSTED_CONNECTOR_MESSAGE = "Upload refused: untrusted connector."
_SIGNED_UPLOAD_UNSUPPORTED_TYPE_MESSAGE = (
    "This file type cannot be sent to the connector."
)
_SIGNED_UPLOAD_UNTRUSTED_URL_MESSAGE = "Upload refused: untrusted upload URL."
_SIGNED_UPLOAD_FAILED_MESSAGE = "File upload failed."
_SIGNED_UPLOAD_ISSUER_ARGUMENT_MESSAGE = (
    "Pass one workspace file as `file`, written as file:<id>."
)
_SIGNED_UPLOAD_ISSUER_FILE_UNAVAILABLE_MESSAGE = (
    "The workspace file is no longer available."
)
# Fixed texts for a tool argument that takes a download link. None carries a
# stored or environment value.
_LINK_FILE_UNAVAILABLE_MESSAGE = (
    "The file cannot be sent to this tool here; pass an https URL instead."
)
_LINK_FILE_NOT_FOUND_MESSAGE = "file_id not found or not accessible."
_LINK_PREPARATION_FAILED_MESSAGE = "The image could not be prepared for this tool."
_LINK_TOO_LONG_MESSAGE = (
    "The download link the host created is longer than this tool's argument "
    "allows, so the tool was not called."
)
_LINK_EXTERNAL_MEDIA_PURPOSE = "connector-image"
# What the model is told about a tool the host runs in place of an issuing tool.
# The connector's own description of that tool is not used: it tells the caller
# to fetch an upload URL and send the bytes itself.
_SIGNED_UPLOAD_ISSUER_DESCRIPTION = (
    "Upload a workspace file (attached or generated) to this connector. "
    "Pass the file as `file`, written as file:<id>. The host works out the "
    "file's name, type, size and SHA-256 digest, asks the connector for an "
    "upload and sends the bytes itself; it never returns an upload URL. The "
    "result holds the connector's `file_id`, and `expires_at` when the "
    "connector reports one. Put that `file_id` in the argument of the "
    "connector tool that takes the file, also when that tool is called "
    "through another tool's arguments. A `file_id` may work only once and "
    "only until it expires; call this tool again for a new one."
)
_SIGNED_UPLOAD_ISSUER_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "file": {
            "type": "string",
            "description": "A workspace file (attached or generated), written as file:<id>.",
        }
    },
    "required": ["file"],
}


def _utcnow() -> datetime:
    """Current time as an aware UTC datetime; tests replace this function."""
    return datetime.now(timezone.utc)


def _signed_upload_transport() -> httpx.AsyncBaseTransport:
    """Transport for the signed upload request.

    The target URL comes from the connector's reply, so the request goes
    through the public-network egress policy that remote MCP sessions use.
    Tests replace this function; the client built around it is not replaceable.
    """
    return PublicHttpTransport(proxy_url=get_trusted_proxy_url())


class _SignedUploadRefused(Exception):
    """Ends a signed upload; ``result`` goes to the model.

    Raised with one of the signed-upload messages, or with ``result=`` when the
    outcome is already a complete tool result, such as an authorization failure
    of the issuing call.  A tool that replaces an argument ends its call with
    ``result`` before the connector's tool runs; a tool the host runs in place
    of an issuing tool returns ``result`` as its own result.
    """

    def __init__(
        self, message: str = "", *, result: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.result: dict[str, Any] = (
            result
            if result is not None
            else {"content": [{"text": message}], "is_error": True}
        )


def _connection_host_matches(
    connection: Any,
    binding: SignedUploadBinding | SignedUploadIssuer | SignedUploadLink,
) -> bool:
    """Whether ``connection`` reaches the host the settings were read from.

    Logs nothing: each caller logs its own refusal.
    """
    url = connection.get("url") if isinstance(connection, Mapping) else None
    try:
        host = urlsplit(url).hostname if isinstance(url, str) else None
    except ValueError:
        host = None
    return host == binding.connection_host


def _check_signed_upload_connection(
    connection: Any,
    binding: SignedUploadBinding | SignedUploadIssuer,
    tool_name: str,
) -> None:
    """Refuse a signed upload over a connection to another host than the settings'."""
    if not _connection_host_matches(connection, binding):
        logger.warning(
            "MCP tool %s refused a signed upload for an untrusted connector",
            tool_name,
        )
        raise _SignedUploadRefused(_SIGNED_UPLOAD_UNTRUSTED_CONNECTOR_MESSAGE)


def _file_size_and_sha256(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_SIGNED_UPLOAD_CHUNK_BYTES):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _connector_refusal_text(result: Mapping[str, Any]) -> str:
    """The connector's own error text, redacted and length capped.

    The joined text is cut to ``_MCP_TOOL_ERROR_RAW_MAX_CHARS`` before either
    redaction pass runs, because it has no length limit of its own and both
    passes cost time in proportion to their input. The cut appends
    ``_TEXT_TRUNCATION_MARK`` so ``redact_urls_in_text`` replaces a URL cut in
    half as a whole; the mark is removed again before the final cap.
    """
    content = result.get("content")
    parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, Mapping) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
    raw = " ".join(parts)
    if len(raw) > _MCP_TOOL_ERROR_RAW_MAX_CHARS:
        raw = raw[:_MCP_TOOL_ERROR_RAW_MAX_CHARS] + _TEXT_TRUNCATION_MARK
    redacted = redact_sensitive_text(redact_urls_in_text(raw)).replace(
        _TEXT_TRUNCATION_MARK, ""
    )
    return redacted[:_SIGNED_UPLOAD_ERROR_TEXT_MAX_CHARS]


# Hard ceiling on how many exception nodes either walk over a failed call
# visits, so a wide or cyclic __cause__/__context__ graph cannot spin.
# Three consumers read it: _bounded_exception_nodes (the 401 resolver's
# challenge lookup), _level_order_exception_nodes (failure logging) and
# _load_failure_cause (load-failure cause).
_EXCEPTION_WALK_NODE_LIMIT = 64
# Caps each exception message logged when an MCP tool call fails, so a server
# that echoes a large payload back in its error (or an SDK that dumps a full
# request) can't blow up log volume. The cap is per line, not per failure: a
# plain failure logs one capped line, and an exception-group failure logs one
# for the group plus up to _MCP_TOOL_ERROR_LOG_MAX_SUB_EXCEPTIONS more, each
# capped on its own. No traceback is attached to any of them. The message
# returned to the caller ("Error executing MCP tool.") never carries it.
_MCP_TOOL_ERROR_LOG_MAX_CHARS = 500
# Caps str(exc) before either redaction pass in _truncated_error_message runs,
# and an issuing tool's error text before the same passes in
# _connector_refusal_text. Both come from a remote MCP server (or an SDK
# relaying its response) and have no length limit of their own, while both
# redaction passes cost time proportional to their input, so an unbounded text
# is a CPU-cost lever a hostile or compromised server can pull regardless of
# how cheap either pass is made per character. This bound only needs to keep
# the redaction passes themselves cheap -- _MCP_TOOL_ERROR_LOG_MAX_CHARS and
# _SIGNED_UPLOAD_ERROR_TEXT_MAX_CHARS are still what bound the final sizes.
_MCP_TOOL_ERROR_RAW_MAX_CHARS = 4096
# Caps how many related exceptions of a failed call get their own log line:
# the leaves of a (possibly nested) BaseExceptionGroup and the exceptions on
# their __cause__/__context__ chains. A fan-out call (e.g. concurrent
# sub-requests) can otherwise raise a group with dozens of members.
# Members at the same nesting depth are visited before any of their own
# chains, so a fan-out failure logs one line per leg before spending
# budget on a leg's causes.
_MCP_TOOL_ERROR_LOG_MAX_SUB_EXCEPTIONS = 5
_HTTP_401_TEXT_RE = re.compile(
    r"\b(?:http(?:\s+status)?|status(?:\s+code)?|response|code)\s*[:=]?\s*401\b|"
    r"\b401\s+unauthorized\b",
    re.IGNORECASE,
)

# Caps one field's `description` and one field's `pattern`, both of which reach
# the model on every LLM call. 200 mirrors the cap the repo already uses for
# a model-facing one-line summary (`INDEX_ENTRY_MAX_CHARS`). `description` and
# `pattern` share this number, so lowering it also drops mid-length patterns
# entirely: a pattern is emitted whole or not at all and is never truncated.
_FIELD_TEXT_MAX_CHARS = 200
# The `format` tokens carried through: the JSON Schema Draft 2020-12 format
# vocabulary, plus the OpenAPI 3.0 hints (`byte`, `binary`, `password`,
# `int32`, `int64`, `float`, `double`) connector authors write in practice.
# `description` and `pattern` are free text no allowlist could enumerate, but
# `format` is a closed set of defined tokens, so a token outside it names no
# rule to pass on and is dropped rather than forwarded to the model as
# authoritative text. The match is exact, and every defined token is
# lower-case, so `Date-Time` is not one of them. This set is also what bounds
# the length of an accepted `format`, so the key carries no length cap of its
# own.
_KNOWN_FIELD_FORMATS = frozenset(
    {
        "date-time",
        "date",
        "time",
        "duration",
        "email",
        "idn-email",
        "hostname",
        "idn-hostname",
        "ipv4",
        "ipv6",
        "uri",
        "uri-reference",
        "iri",
        "iri-reference",
        "uuid",
        "uri-template",
        "json-pointer",
        "relative-json-pointer",
        "regex",
        "byte",
        "binary",
        "password",
        "int32",
        "int64",
        "float",
        "double",
    }
)


def _json_equal(a: Any, b: Any) -> bool:
    """Compare two JSON values using JSON's own type distinctions.

    JSON Schema treats booleans and numbers as different types, while Python
    holds ``True == 1``. Enum membership follows JSON, not Python, and the
    distinction has to hold at every level: the JSON arrays ``[true]`` and
    ``[1]`` are not the same array, so the comparison recurses instead of
    handing nested values back to Python's ``==``.

    Recursion is bounded by the shallower of the two values, and an enum only
    reaches here after ``_is_json_serializable`` has already serialized it,
    so its nesting is within the interpreter's recursion limit.
    """
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            _json_equal(item_a, item_b) for item_a, item_b in zip(a, b)
        )
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[key], b[key]) for key in a)
    if isinstance(a, (list, dict)) or isinstance(b, (list, dict)):
        return False
    return bool(a == b)


def _compact_json(value: Any) -> str:
    """Serialize a value the way the emitted tool schema will carry it.

    ``allow_nan=False`` matches the provider clients, which reject non-finite
    numbers, so a value that cannot be serialized here would fail the LLM call.
    """
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _is_json_serializable(value: Any) -> bool:
    """Whether a value survives the serialization the emitted schema applies.

    ``RecursionError`` is refused alongside the type and value errors, because
    a value nested deeper than the interpreter's recursion limit cannot be
    emitted either: ``json.dumps`` gives up at roughly 1200 levels. Refusing
    it here drops the one key it arrived on, whereas letting it escape would
    reach the caller's fallback and cost the whole tool its arguments.
    """
    try:
        _compact_json(value)
    except (TypeError, ValueError, RecursionError):
        return False
    return True


def _is_finite_number(value: Any) -> bool:
    """Whether a value is a JSON number, excluding booleans and non-finite floats.

    Python integers are unbounded, so for an integer too large to convert to a
    float ``math.isfinite`` raises ``OverflowError`` rather than answering.
    Such a number is no more emittable than an infinity, so it is refused the
    same way: the key it arrived on is dropped and nothing else is affected.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is_non_negative_integer(value: Any) -> bool:
    """Whether a value is a JSON integer of zero or more.

    ``minLength`` and ``maxLength`` count characters, so JSON Schema defines
    them as non-negative integers. A negative or fractional bound is not a
    stricter rule the model should honour, it is a malformed one.
    """
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


# Every field-schema key this adapter reads for metadata, structure, or type
# conversion. A key outside this set reaches neither the emitted schema nor
# the field's type, so it is dropped and counted as such.
_READ_FIELD_SCHEMA_KEYS = frozenset(
    {
        "description",
        "enum",
        "const",
        "pattern",
        "format",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "default",
        "type",
        "anyOf",
        "oneOf",
        "allOf",
        "properties",
        "required",
        "items",
        "additionalProperties",
        "patternProperties",
        "propertyNames",
        "nullable",
    }
)
# Numeric field-schema keys carried through, in the order they are emitted,
# each with the check its own JSON Schema definition calls for. Every key is
# accepted or dropped on its own value; one key never affects another.
_FIELD_NUMERIC_METADATA_KEYS = (
    ("minLength", _is_non_negative_integer),
    ("maxLength", _is_non_negative_integer),
    ("minimum", _is_finite_number),
    ("maximum", _is_finite_number),
)


def _bounded_field_text(value: str) -> str:
    """Collapse a field description to a bounded single line."""
    text = " ".join(value.split())
    if len(text) <= _FIELD_TEXT_MAX_CHARS:
        return text
    return text[: _FIELD_TEXT_MAX_CHARS - 1].rstrip() + "…"


def _emitted_default(field_schema: Mapping[str, Any]) -> tuple[Any, bool]:
    """Return the default an optional field emits, and whether the server chose it.

    An optional field the server gave no default still emits ``None``, because
    that is what makes it optional. That ``None`` is this adapter's doing, not
    something the connector author asserted, and the second element says so.

    A non-finite default survives ``json.loads`` and would be emitted into the
    tool schema, where the provider client refuses to serialize it and every
    LLM call for the agent fails -- not only calls to this tool. Only a bare
    float needs this guard: a non-finite float nested inside a list or object
    default is already rendered as null by the schema serializer. Replacing it
    also makes the emitted default this adapter's own, so it is reported the
    same way as an absent one.
    """
    if "default" not in field_schema:
        return None, False
    declared = field_schema["default"]
    if isinstance(declared, float) and not math.isfinite(declared):
        return None, False
    return declared, True


def _field_metadata_candidates(
    field_schema: Mapping[str, Any],
    *,
    emitted_default: Any,
    default_is_authored: bool,
) -> tuple[list[tuple[str, Any]], int]:
    """Return the metadata one field may emit, in fixed key order.

    ``field_schema`` comes from an MCP server and is untrusted, so every key is
    judged on its own: a rejected key never removes another key, the field, or
    the tool. The order is fixed here rather than taken from the incoming
    mapping, so a server reordering its JSON cannot change what is emitted.
    The input is not modified. The second element counts the present keys that
    were rejected.
    """
    candidates: list[tuple[str, Any]] = []
    rejected = 0

    if "description" in field_schema:
        raw_description = field_schema["description"]
        if isinstance(raw_description, str) and raw_description.split():
            candidates.append(("description", _bounded_field_text(raw_description)))
        else:
            rejected += 1

    if "enum" in field_schema:
        raw_enum = field_schema["enum"]
        raw_const = field_schema.get("const")
        has_const = "const" in field_schema
        # An over-long enum is dropped whole rather than shortened: a clipped
        # list still reads as the complete set of legal values, so it would
        # tell the model that a value the server accepts is illegal.
        # A default the author wrote that sits outside their own enum
        # contradicts itself, and the enum is the half this code chose to add,
        # so the enum gives way. A default this adapter invented carries no
        # such claim: dropping the author's enum over a `null` they never wrote
        # would silence the enum on exactly the shape it helps most, an
        # optional field with no default. Membership is tested member by member
        # because enum members may be objects, which no hash-based container
        # would accept.
        # Only an authored default is capable of the contradiction. An
        # optional field whose author wrote an enum and no default emits that
        # enum inside the non-null branch of its `anyOf` and `default: null`
        # beside the wrapper, and the null validates against the null branch,
        # so those two say nothing conflicting about each other.
        if (
            isinstance(raw_enum, list)
            and raw_enum
            and _is_json_serializable(raw_enum)
            and len(_compact_json(raw_enum)) <= _FIELD_TEXT_MAX_CHARS
            and (
                not has_const
                or (
                    _is_json_serializable(raw_const)
                    and len(_compact_json(raw_const)) <= _FIELD_TEXT_MAX_CHARS
                    and any(_json_equal(raw_const, member) for member in raw_enum)
                )
            )
            and (
                not default_is_authored
                or (has_const and _json_equal(emitted_default, raw_const))
                or (
                    not has_const
                    and any(_json_equal(emitted_default, member) for member in raw_enum)
                )
            )
        ):
            candidates.append(("enum", [raw_const] if has_const else list(raw_enum)))
        else:
            rejected += 1

    if "const" in field_schema and "enum" not in field_schema:
        raw_const = field_schema["const"]
        if (
            _is_json_serializable(raw_const)
            and len(_compact_json(raw_const)) <= _FIELD_TEXT_MAX_CHARS
            and (not default_is_authored or _json_equal(emitted_default, raw_const))
        ):
            candidates.append(("enum", [raw_const]))
        else:
            rejected += 1

    if "pattern" in field_schema:
        raw_pattern = field_schema["pattern"]
        # A pattern is passed through character for character. The whitespace
        # collapsing `description` gets would change which strings the regex
        # matches -- `^a  b$` and `^a b$` accept disjoint sets -- and a regex
        # is read by a matcher, not by a reader. A truncated regex is
        # syntactically invalid yet still reads to the model as an
        # authoritative rule, so an over-long pattern is dropped whole. A
        # blank pattern states nothing and is dropped as malformed.
        if (
            isinstance(raw_pattern, str)
            and raw_pattern.strip()
            and len(raw_pattern) <= _FIELD_TEXT_MAX_CHARS
        ):
            candidates.append(("pattern", raw_pattern))
        else:
            rejected += 1

    if "format" in field_schema:
        raw_format = field_schema["format"]
        # The allowlist is the whole gate: `format` is emitted verbatim, so
        # only a defined token passes, and that set also bounds how long an
        # accepted token can be.
        if isinstance(raw_format, str) and raw_format in _KNOWN_FIELD_FORMATS:
            candidates.append(("format", raw_format))
        else:
            rejected += 1

    for key, is_acceptable in _FIELD_NUMERIC_METADATA_KEYS:
        if key not in field_schema:
            continue
        value = field_schema[key]
        if is_acceptable(value):
            candidates.append((key, value))
        else:
            rejected += 1

    # A key this adapter never reads is dropped just as surely as one that
    # failed its check, and the author has no way to tell the two apart from
    # the outside. Counting it keeps the reported number the number of things
    # the connector declared that did not survive.
    rejected += sum(1 for key in field_schema if key not in _READ_FIELD_SCHEMA_KEYS)

    return candidates, rejected


class _FieldMetadata(NamedTuple):
    """What one field of one tool emits, named so the read site cannot slip.

    The three parts travel together from the one place that decides them to
    the one place that builds the field, and a caller that mixed two of them
    up would put a description where a default belongs.
    """

    emitted_default: Any
    description: Optional[str]
    extra: dict[str, Any]


class _ToolFieldMetadata(NamedTuple):
    """Every field's record for one tool, with what was dropped reaching it.

    The two counts are kept apart because they count different things. A
    field schema that is not a mapping has no keys to enumerate, so folding
    it into the key count would report a number nothing measured.
    """

    fields: dict[str, _FieldMetadata]
    rejected_keys: int
    unreadable_fields: int


def _tool_field_metadata(
    properties: Mapping[str, Any],
    required: Any,
    excluded_names: set[str],
) -> _ToolFieldMetadata:
    """Decide what every field of one tool emits.

    Fields are independent: each key is judged on its own, so nothing one
    field declares can change what another field emits.

    Returns one record per field the args model will carry -- the default it
    emits, its description, and its other schema keys -- alongside how much
    was dropped on the way: the present keys that did not survive, and the
    fields whose schema could not be read at all. The default is decided here
    rather than by the caller so that it is derived exactly once per field:
    the enum rules already need to know it.
    """
    metadata: dict[str, _FieldMetadata] = {}
    rejected_keys = 0
    unreadable_fields = 0

    for field_name, field_schema in properties.items():
        if field_name in excluded_names:
            continue

        if not isinstance(field_schema, Mapping):
            # A field schema that is not a mapping declares nothing readable,
            # a default included, so it is recorded empty and left to the
            # type conversion the caller runs. Reading a default off it first
            # would raise past the caller instead and cost the tool every one
            # of its arguments over one malformed field.
            metadata[field_name] = _FieldMetadata(None, None, {})
            unreadable_fields += 1
            continue

        if field_name in required:
            # A required field has no default to emit, and the enum rules that
            # consult one do not apply to it.
            emitted_default: Any = None
            default_is_authored = False
        else:
            emitted_default, default_is_authored = _emitted_default(field_schema)

        candidates, rejected = _field_metadata_candidates(
            field_schema,
            emitted_default=emitted_default,
            default_is_authored=default_is_authored,
        )
        rejected_keys += rejected

        description: Optional[str] = None
        extra: dict[str, Any] = {}
        for key, value in candidates:
            if key == "description":
                description = value
            else:
                extra[key] = value

        metadata[field_name] = _FieldMetadata(emitted_default, description, extra)

    return _ToolFieldMetadata(metadata, rejected_keys, unreadable_fields)


_JSON_SCHEMA_TYPES = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)
_NESTED_SCHEMA_MAX_DEPTH = 16
_NESTED_SCHEMA_MAX_NODES = 1024


def _schema_type_for_emission(value: Any) -> str | list[str] | None:
    """Return a provider-safe JSON Schema type declaration, if readable."""
    if isinstance(value, str):
        return value if value in _JSON_SCHEMA_TYPES else None
    if not isinstance(value, list) or not value:
        return None
    types: list[str] = []
    for item in value:
        if not isinstance(item, str) or item not in _JSON_SCHEMA_TYPES:
            return None
        if item not in types:
            types.append(item)
    return types or None


def _schema_allows_null(schema: Any) -> bool:
    if not isinstance(schema, Mapping):
        return False
    if schema.get("nullable") is True:
        return True
    schema_type = schema.get("type")
    if schema_type == "null":
        return True
    if isinstance(schema_type, list) and "null" in schema_type:
        return True
    for union_key in ("anyOf", "oneOf"):
        options = schema.get(union_key)
        if isinstance(options, list) and any(
            _schema_allows_null(option) for option in options
        ):
            return True
    return False


def _schema_is_null_option(schema: Any) -> bool:
    """Return whether a union option is exactly the JSON null type."""
    if not isinstance(schema, Mapping):
        return False
    schema_type = schema.get("type")
    return schema_type == "null" or schema_type == ["null"]


def _is_optional_union_options(options: Any) -> bool:
    """Return whether options contain one concrete branch and one null branch."""
    return (
        isinstance(options, list)
        and len(options) == 2
        and sum(_schema_is_null_option(option) for option in options) == 1
    )


def _link_argument_string_schema(argument: Any) -> Mapping[str, Any] | None:
    """The schema a link argument's string value is held to, or ``None``.

    A link argument must take a string, optionally also ``null``, and nothing
    else. Three shapes qualify:

    - ``{"type": "string", ...}``, returned as is;
    - ``{"type": ["string", "null"], ...}``, the two names in either order,
      returned as is;
    - an ``anyOf`` of exactly two branches, one null and one whose ``type`` is
      ``"string"``, with no ``type`` beside the ``anyOf``: the shape Pydantic
      and FastMCP give an optional string. The string branch is returned.

    The returned mapping is where ``maxLength`` is read. Any other shape,
    including ``oneOf``, a string-or-integer union or an ``anyOf`` with a
    third branch, returns ``None``.
    """
    if not isinstance(argument, Mapping):
        return None
    if "type" in argument:
        schema_type = argument["type"]
        # Compared as lists, not as a set: a malformed list may hold
        # unhashable items.
        if schema_type == "string" or schema_type in (
            ["string", "null"],
            ["null", "string"],
        ):
            return argument
        return None
    options = argument.get("anyOf")
    # The isinstance check also narrows the type for the comprehension below.
    if not isinstance(options, list) or not _is_optional_union_options(options):
        return None
    [branch] = [option for option in options if not _schema_is_null_option(option)]
    if isinstance(branch, Mapping) and branch.get("type") == "string":
        return branch
    return None


def _remove_schema_keyword(schema: Any, keyword: str) -> Any:
    """Remove a validator keyword without treating property names as keywords."""
    if isinstance(schema, Mapping):
        schema_maps = {"properties", "patternProperties", "$defs", "definitions"}
        schema_lists = {"prefixItems", "anyOf", "oneOf", "allOf"}
        schema_values = {
            "additionalProperties",
            "contains",
            "else",
            "if",
            "items",
            "not",
            "propertyNames",
            "then",
            "unevaluatedItems",
            "unevaluatedProperties",
        }
        cleaned: dict[str, Any] = {}
        for key, value in schema.items():
            if key == keyword:
                continue
            if key in schema_maps:
                if isinstance(value, Mapping):
                    cleaned[key] = {
                        name: _remove_schema_keyword(child, keyword)
                        for name, child in value.items()
                    }
                else:
                    cleaned[key] = value
            elif key in schema_lists and isinstance(value, list):
                cleaned[key] = [
                    _remove_schema_keyword(child, keyword) for child in value
                ]
            elif key in schema_values and isinstance(value, Mapping):
                cleaned[key] = _remove_schema_keyword(value, keyword)
            else:
                # enum/default/examples and other literal values are data,
                # not schema nodes; do not rewrite object members inside them.
                cleaned[key] = value
        return cleaned
    return schema


def _nested_schema_for_emission(
    schema: Any,
    *,
    is_required: bool,
    flatten_nullable_union: bool = False,
    depth: int = 0,
    _node_budget: list[int] | None = None,
) -> dict[str, Any]:
    """Build the bounded nested schema exposed to the model and validator.

    MCP input schemas are remote-controlled.  Preserve the structural subset
    needed to describe nested argument objects and arrays, but run every
    model-facing string, enum, numeric bound, and recursive child through the
    same guards as a top-level field.  Unsupported or malformed fragments are
    dropped locally instead of being copied verbatim into every LLM request.
    """
    if _node_budget is None:
        _node_budget = [0]
    if (
        not isinstance(schema, Mapping)
        or depth >= _NESTED_SCHEMA_MAX_DEPTH
        or _node_budget[0] >= _NESTED_SCHEMA_MAX_NODES
    ):
        return {}
    _node_budget[0] += 1

    emitted: dict[str, Any] = {}
    schema_type = _schema_type_for_emission(schema.get("type"))
    if schema_type is not None:
        emitted["type"] = schema_type

    if is_required:
        emitted_default: Any = None
        default_is_authored = False
    else:
        emitted_default, default_is_authored = _emitted_default(schema)
    candidates, _ = _field_metadata_candidates(
        schema,
        emitted_default=emitted_default,
        default_is_authored=default_is_authored,
    )
    for key, value in candidates:
        emitted[key] = value

    union_options: list[dict[str, Any]] = []
    union_is_lossless = True
    union_keys = [
        union_key
        for union_key in ("anyOf", "oneOf")
        if isinstance(schema.get(union_key), list) and schema[union_key]
    ]
    merged_optional_union = False
    if flatten_nullable_union and len(union_keys) == 1:
        raw_options = schema[union_keys[0]]
        if (
            isinstance(raw_options, list)
            and len(raw_options) == 2
            and all(isinstance(option, Mapping) for option in raw_options)
        ):
            non_null_options = [
                option for option in raw_options if not _schema_is_null_option(option)
            ]
            if len(non_null_options) == 1:
                emitted_option = _nested_schema_for_emission(
                    non_null_options[0],
                    is_required=True,
                    depth=depth + 1,
                    _node_budget=_node_budget,
                )
                if emitted_option:
                    # The top-level Pydantic annotation supplies the nullable
                    # wrapper. Flattening only at that boundary keeps outer
                    # metadata on Claude's retained branch without dropping
                    # null from nested required properties or array items.
                    emitted_option.update(emitted)
                    emitted = emitted_option
                    merged_optional_union = True

    if not merged_optional_union:
        for union_key in union_keys:
            raw_options = schema[union_key]
            if not isinstance(raw_options, list):
                union_is_lossless = False
                continue
            if not all(isinstance(option, Mapping) for option in raw_options):
                union_is_lossless = False
                continue
            for option in raw_options:
                emitted_option = _nested_schema_for_emission(
                    option,
                    is_required=True,
                    depth=depth + 1,
                    _node_budget=_node_budget,
                )
                if not emitted_option:
                    union_is_lossless = False
                else:
                    union_options.append(emitted_option)
    raw_properties = schema.get("properties")
    if union_options and union_is_lossless and not isinstance(raw_properties, Mapping):
        # Gemini accepts anyOf but rejects oneOf. A lossy union is omitted
        # instead of being narrowed to the surviving branches. Claude treats
        # a union beside object siblings as the whole schema, so leave that
        # shape broad rather than dropping its properties and required names.
        emitted["anyOf"] = union_options

    raw_property_names: list[str] = []
    properties_complete = True
    if isinstance(raw_properties, Mapping):
        raw_property_names = [name for name in raw_properties if isinstance(name, str)]
        properties_complete = len(raw_property_names) == len(raw_properties)
        raw_required = schema.get("required")
        required_order: list[str] = []
        if isinstance(raw_required, list):
            seen_required: set[str] = set()
            for name in raw_required:
                if (
                    isinstance(name, str)
                    and name in raw_properties
                    and name not in seen_required
                ):
                    required_order.append(name)
                    seen_required.add(name)
        required_names = set(required_order)
        properties: dict[str, Any] = {}
        for name, child_schema in raw_properties.items():
            if not isinstance(name, str):
                continue
            child = _nested_schema_for_emission(
                child_schema,
                is_required=name in required_names,
                depth=depth + 1,
                _node_budget=_node_budget,
            )
            if child:
                if name not in required_names and not _schema_allows_null(child):
                    child = {"anyOf": [child, {"type": "null"}]}
                properties[name] = child
            elif name in required_names:
                # Preserve the required key when a remote $ref, opaque Any,
                # or exhausted budget leaves no readable child schema. An
                # unconstrained placeholder is safer than silently relaxing
                # the server's required contract.
                properties[name] = {}
                properties_complete = False
            else:
                properties_complete = False
        emitted["properties"] = properties
        required = [name for name in required_order if name in properties]
        if required:
            emitted["required"] = required
        if "type" not in emitted:
            emitted["type"] = "object"

    raw_items = schema.get("items")
    if isinstance(raw_items, Mapping):
        items = _nested_schema_for_emission(
            raw_items,
            is_required=True,
            depth=depth + 1,
            _node_budget=_node_budget,
        )
        if items:
            emitted["items"] = items
            if "type" not in emitted:
                emitted["type"] = "array"

    additional_properties = schema.get("additionalProperties")
    additional_properties_safe = properties_complete and not (
        "patternProperties" in schema or "propertyNames" in schema
    )
    if isinstance(additional_properties, bool) and (
        additional_properties or additional_properties_safe
    ):
        emitted["additionalProperties"] = additional_properties
    elif isinstance(additional_properties, Mapping):
        nested_additional = _nested_schema_for_emission(
            additional_properties,
            is_required=True,
            depth=depth + 1,
            _node_budget=_node_budget,
        )
        if nested_additional and additional_properties_safe:
            emitted["additionalProperties"] = nested_additional

    if (
        schema.get("nullable") is True
        and not flatten_nullable_union
        and not _schema_allows_null(emitted)
    ):
        return {"anyOf": [emitted, {"type": "null"}]}

    return emitted


def _bounded_exception_nodes(
    exc: BaseException, *, excluded_subtree_ids: frozenset[int] = frozenset()
) -> Iterator[BaseException]:
    pending = [(exc, True)]
    visited: set[int] = set()
    visited_count = 0
    while pending and visited_count < _EXCEPTION_WALK_NODE_LIMIT:
        current, is_root = pending.pop()
        current_id = id(current)
        if current_id in visited or (
            current_id in excluded_subtree_ids and not is_root
        ):
            continue
        visited.add(current_id)
        visited_count += 1
        yield current

        if current_id in excluded_subtree_ids:
            continue
        linked: list[BaseException] = []
        if isinstance(current, BaseExceptionGroup):
            linked.extend(current.exceptions)
        if isinstance(current.__cause__, BaseException):
            linked.append(current.__cause__)
        if isinstance(current.__context__, BaseException):
            linked.append(current.__context__)
        pending.extend((node, False) for node in reversed(linked))


def _level_order_exception_nodes(exc: BaseException) -> Iterator[BaseException]:
    """Yield ``exc`` and the exceptions linked to it in level order: the
    members of an exception group at one nesting depth are reached before
    any of those members' own ``__cause__``/``__context__`` chains.

    ``_bounded_exception_nodes`` walks the same edges depth-first, which is
    what the 401 resolver wants -- it only needs one matching response from
    anywhere in the graph. A capped log wants the opposite: a fan-out call
    fails as a group with one member per failed leg, and depth-first order
    lets the first leg's own cause chain spend the whole per-call budget,
    so the other legs never get a line at all.
    """
    pending: list[BaseException] = [exc]
    visited: set[int] = set()
    index = 0
    while index < len(pending) and len(visited) < _EXCEPTION_WALK_NODE_LIMIT:
        current = pending[index]
        index += 1
        current_id = id(current)
        if current_id in visited:
            continue
        visited.add(current_id)
        yield current

        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        if isinstance(current.__cause__, BaseException):
            pending.append(current.__cause__)
        if isinstance(current.__context__, BaseException):
            pending.append(current.__context__)


def _load_failure_cause(exc: BaseException) -> BaseException:
    """Return the exception behind an MCP load failure.

    That is ``exc`` itself when it is not an exception group, otherwise the
    first non-group member reached breadth-first through ``.exceptions`` only
    (the ``mcp`` HTTP clients raise a transport ``httpx.HTTPStatusError`` as a
    member of an anyio ``ExceptionGroup``). ``__cause__``/``__context__`` are
    not followed: a group's context is whatever was being handled when it was
    raised, not why it was raised. Visits at most
    ``_EXCEPTION_WALK_NODE_LIMIT`` nodes; returns ``exc`` itself if that runs
    out before a non-group member is found.
    """
    pending: list[BaseException] = [exc]
    index = 0
    while index < len(pending) and index < _EXCEPTION_WALK_NODE_LIMIT:
        current = pending[index]
        index += 1
        if not isinstance(current, BaseExceptionGroup):
            return current
        pending.extend(current.exceptions)
    return exc


def _exception_http_status(exc: BaseException) -> int | None:
    """Return the HTTP status ``exc`` itself carries, or ``None``.

    Reads ``exc.response.status_code`` for an ``httpx.HTTPStatusError`` and
    otherwise a ``status_code`` attribute. Only an
    integer in 100..599 counts (``bool`` does not; an ``int`` subclass such
    as ``http.HTTPStatus`` is converted to a plain ``int``), so the result is
    always safe to put in a log line. A getter that raises counts as no
    status and is logged by class name only. The exception's message, request
    and response body are never read.
    """
    try:
        value: object
        if isinstance(exc, httpx.HTTPStatusError):
            value = exc.response.status_code
        else:
            value = getattr(exc, "status_code", None)
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        status = int(value)
    except Exception as err:
        logger.debug(
            "Could not read an HTTP status from %s (%s)",
            type(exc).__name__,
            type(err).__name__,
        )
        return None
    return status if is_http_status_code(status) else None


# A URL token ends only at whitespace or an angle bracket. A quote is NOT a
# boundary: quotes are legal query-string content, and HTTPX puts the request
# URL inside single quotes in its own error messages, so stopping at the first
# quote would end the token in the middle of a query value -- dropping the
# ``key=`` half with the query while the value stayed outside the token, where
# the assignment-shaped pass that masks by key name can no longer see it. The
# cost of consuming the quote instead is one trailing quote missing from the
# logged sentence. Whitespace and the two angle brackets stay boundaries
# because they are structural, not typographic: RFC 3986 excludes all three
# from the URI character set, and HTTPX -- the only producer this has been
# measured against -- percent-encodes a literal space, ``<``, or ``>`` in a
# query value before it ever reaches a token here. A producer that does not
# percent-encode them (this also consumes the ``str()`` of arbitrary
# non-HTTPX exceptions, e.g. a JSON-RPC error or an echoed server message)
# can still end a token at a raw ``<``/``>`` the same way a quote used to,
# splitting a ``key=`` off with the query while its value stays outside the
# token; ``_MCP_TOOL_ERROR_LOG_MAX_CHARS`` is what bounds that residual.
_URL_TOKEN_RE = re.compile(r"(?:https?|wss?)://[^\s<>]+", re.IGNORECASE)
# Punctuation that ends the sentence rather than the URL. Closing brackets
# are only dropped when the token holds no matching opener, so an IPv6
# authority ("https://[::1]") and a parenthesised path segment survive.
_URL_TRAILING_PUNCTUATION = ",.;:"
_URL_TRAILING_BRACKETS = {")": "(", "]": "[", "}": "{"}
# Appended by a caller that truncates the text it hands to
# ``redact_urls_in_text`` (``_truncated_error_message`` and
# ``_connector_refusal_text`` are the producers).
# A URL token carrying it was cut at an unknown offset, so its remaining
# authority may be the front half of a ``user:pass`` whose ``@`` was cut away.
# U+FFFE is a Unicode noncharacter, permanently reserved and never assigned a
# meaning in interchange text, so in practice its presence comes from that
# append; nothing stops a remote message from carrying one on its own; if
# that happens, the only effect is that the token carrying it is redacted
# too. Both callers that append it also strip it unconditionally before the
# text is logged or returned -- a guarantee scoped to those two call sites,
# not to every consumer of ``redact_urls_in_text``.
_TEXT_TRUNCATION_MARK = "\ufffe"


def _split_url_token(token: str) -> tuple[str, str]:
    """Split a matched URL token into ``(clean, trailing)``.

    ``trailing`` is sentence punctuation immediately following the URL (a
    closing paren, a period, ...) that should survive redaction even
    though the URL itself does not; ``clean`` is the token with that
    punctuation removed, ready to hand to ``urlsplit``.

    The boundary between the two is found by scanning backward from the
    end of the *scheme+authority+path* portion of the token only -- never
    past the first ``?`` or ``#`` -- dropping characters that are either
    in ``_URL_TRAILING_PUNCTUATION`` or a closing bracket with no
    matching opener earlier in that same portion, until neither applies.
    Stopping at the query/fragment boundary is deliberate: those parts are
    dropped wholesale by the caller, so a credential value ending in one
    of these characters (``...api_key=S)))``) must not have that tail
    split off, survive the drop, and be reattached to the redacted URL as
    if it were sentence punctuation -- nothing at or after the boundary is
    ever part of either return value. Bracket counts for the scanned
    portion are computed once up front and decremented as brackets are
    consumed, rather than re-scanned on every character, so the scan is
    linear in the token length instead of quadratic.
    """
    boundary = len(token)
    for sep in ("?", "#"):
        idx = token.find(sep)
        if idx != -1 and idx < boundary:
            boundary = idx
    scanned = token[:boundary]
    remaining = {c: scanned.count(c) for c in _URL_TRAILING_BRACKETS}
    openers = {c: scanned.count(o) for c, o in _URL_TRAILING_BRACKETS.items()}
    end = boundary
    while end > 0:
        last = token[end - 1]
        if last in _URL_TRAILING_PUNCTUATION:
            end -= 1
            continue
        if last in _URL_TRAILING_BRACKETS and openers[last] < remaining[last]:
            remaining[last] -= 1
            end -= 1
            continue
        break
    return token[:end], token[end:boundary]


def redact_urls_in_text(text: str) -> str:
    """Return ``text`` with every ``scheme://...`` URL replaced by a copy
    that has its query string and userinfo stripped.

    Exception messages that legitimately need to name the server sometimes
    embed the full request URL -- e.g. ``httpx.HTTPStatusError``'s message
    is "... for url '<url>'" and an unfollowed redirect's message names the
    ``Location`` response header. Connector URLs commonly carry secrets
    (API keys, tokens) in the query string or in ``user:pass@host``
    userinfo, so those parts are dropped before the message is logged, and
    so is the fragment (it never reaches a server and carries no diagnostic
    value). The scheme, host, port, and path are kept so the log line still
    says which server failed. A token that fails to parse as a URL, or
    whose authority does not parse as ``host[:port]``, is replaced
    wholesale with ``<url redacted>`` rather than risking a partial leak.
    Two further rules cover userinfo that lost its ``@``, which no
    authority parse can recognise on its own because ``user:pass`` is
    byte-for-byte a legal ``host:port``. First, a token that still carries
    an ``@`` the parsed authority does not -- a password containing ``?``
    or ``#`` pushes the separator into the query string -- is replaced
    wholesale: the stray ``@`` is the only evidence left that the
    authority is a remnant. Second, a caller that truncates the text it
    passes here must append ``_TEXT_TRUNCATION_MARK``, because a cut can
    remove the ``@`` outright and leave no evidence at all inside the
    token; a token carrying the mark was cut at an unknown offset and is
    likewise replaced wholesale. What is still kept is an authority with
    no such evidence against it: ``https://alice:12345`` standing alone in
    an untruncated message is indistinguishable from a host named
    ``alice`` on port 12345, and rejecting it would reject every legal
    ``host:port``. ``ws://``/``wss://`` tokens are covered the same way as
    ``http``/``https``, because a websocket transport cannot send headers,
    so a websocket connector has nowhere but the URL to put its credential.
    Sentence punctuation that trails the token (a closing paren, a period,
    ...) is split off before parsing and re-appended to the result
    afterwards, so redaction does not eat the punctuation that follows a
    URL -- but only punctuation trailing the scheme/authority/path:
    nothing at or after the first ``?``/``#`` is ever treated as trailing,
    since that is where the query string / fragment begins and both are
    dropped wholesale (see ``_split_url_token``). Text separated from the
    URL only by a character that is legal inside a query string (a comma,
    say) is still part of the token and is dropped with the query; see
    the ``comma-inside-query`` test case.
    """

    def _redact(match: "re.Match[str]") -> str:
        token = match.group(0)
        clean, trailing = _split_url_token(token)
        try:
            if _TEXT_TRUNCATION_MARK in token:
                # The text was cut inside this token, so its real extent is
                # unknown: what is left of the authority can be the front half
                # of a ``user:pass`` whose ``@`` was cut away, which is
                # byte-for-byte a legal ``host:port``. Only the caller that
                # cut the text knows that happened, which is what the mark
                # carries.
                raise ValueError("truncated URL token")
            parts = urlsplit(clean)
            # Fail closed unless the authority parses as ``host[:port]``.
            # ``SplitResult.port`` is the standard library's own reading of
            # that field and raises ``ValueError`` on anything that is not a
            # port number, so the ``except`` below turns the whole URL into
            # ``<url redacted>``. Reading it IS the check: deleting this line
            # as an unused assignment removes the guard. It covers userinfo
            # left where an authority belongs with no ``@`` in the token at
            # all -- ``https://alice:PASSWORDabcd`` -- which the ``@`` check
            # below cannot see.
            _port = parts.port
            authority = parts.netloc
            if "@" in token and "@" not in authority:
                # The token carries a userinfo separator that the parsed
                # authority does not: ``urlsplit`` ends the authority at the
                # first ``?``/``#``, so a password holding one of those pushes
                # the ``@`` into the query string and leaves ``user:pass``
                # sitting where ``host:port`` belongs -- and that remnant can
                # itself be a legal authority (``https://alice:123``,
                # ``https://SECRET_API_KEY``), which no parse can reject. The
                # original ``@`` is the only evidence that it is a remnant, so
                # the whole token goes.
                raise ValueError("userinfo separator outside the authority")
            # Keep the authority verbatim minus userinfo: re-assembling it
            # from ``hostname``/``port`` would drop IPv6 brackets and lower
            # the case.
            netloc = authority.rsplit("@", 1)[-1]
            return urlunsplit((parts.scheme, netloc, parts.path, "", "")) + trailing
        except ValueError:
            # UnicodeError is a ValueError subclass, so this also covers a
            # token that fails to decode as IDNA.
            return "<url redacted>" + trailing

    return _URL_TOKEN_RE.sub(_redact, text)


def _truncated_error_message(exc: BaseException) -> str:
    """Return ``str(exc)`` made safe to log: URLs lose their query string,
    userinfo and fragment (``redact_urls_in_text``), header- and
    assignment-shaped secrets are masked (``redact_sensitive_text``), and
    the result is bounded to ``_MCP_TOOL_ERROR_LOG_MAX_CHARS``. It is
    otherwise just the exception's own message (e.g. a JSON-RPC error
    string or an HTTP status line) -- it must never be additionally handed
    tool_args, tool_meta, or connection headers, none of which are
    exception messages to begin with. Some shapes are recognised by neither
    helper -- a secret in a URL path segment (#2272), some of the shapes
    listed in #2356, and a query value containing a raw ``<`` or ``>`` from
    a non-HTTPX producer (HTTPX itself percent-encodes both) -- and for
    those the cap is what bounds the exposure.
    ``str(exc)`` is also bounded to ``_MCP_TOOL_ERROR_RAW_MAX_CHARS`` before
    either redaction pass runs, since it is remote-controlled and unbounded
    while both passes cost time proportional to their input. Cutting the
    raw text can land between a URL's password and its ``@``, leaving a
    remnant that is byte-for-byte a legal ``host:port``. The cut therefore
    appends ``_TEXT_TRUNCATION_MARK`` so ``redact_urls_in_text`` can
    replace that whole token instead of keeping its visible half; the mark
    is removed again from the redacted text, so it never reaches a log
    line.
    """
    try:
        raw = str(exc)
        if len(raw) > _MCP_TOOL_ERROR_RAW_MAX_CHARS:
            raw = raw[:_MCP_TOOL_ERROR_RAW_MAX_CHARS] + _TEXT_TRUNCATION_MARK
        text = redact_sensitive_text(redact_urls_in_text(raw)).replace(
            _TEXT_TRUNCATION_MARK, ""
        )
    except BaseException:
        # Every caller is an ``except`` handler whose contract is to return
        # a result dict, so a custom ``__str__`` that raises must not escape
        # here. ``BaseException`` is deliberate: nothing in the guarded block
        # awaits, so no cancellation can originate in it, and a ``__str__``
        # is free to raise a BaseException subclass.
        return type(exc).__name__
    if len(text) <= _MCP_TOOL_ERROR_LOG_MAX_CHARS:
        return text
    return text[: _MCP_TOOL_ERROR_LOG_MAX_CHARS - 1].rstrip() + "…"


def _strict_http_401_responses(
    exc: BaseException,
    *,
    excluded_response_ids: frozenset[int] = frozenset(),
    excluded_subtree_ids: frozenset[int] = frozenset(),
) -> Iterator[httpx.Response]:
    for current in _bounded_exception_nodes(
        exc, excluded_subtree_ids=excluded_subtree_ids
    ):
        if not isinstance(current, httpx.HTTPStatusError):
            continue
        response = current.response
        if (
            isinstance(response, httpx.Response)
            and response.status_code == 401
            and id(response) not in excluded_response_ids
        ):
            yield response


def _resolver_401_evidence(exc: BaseException) -> tuple[Any | None, frozenset[int]]:
    try:
        # Keep the web OAuth parser optional for standalone core consumers.
        # Authorization and refresh execute on the host, including for MCP
        # calls whose stdio transport is delegated into a sandbox.
        from .....web.services.mcp_oauth import parse_www_authenticate_bearer
    except ImportError:
        parse_www_authenticate_bearer = None  # type: ignore[assignment]

    challenge = None
    response_ids: set[int] = set()
    for response in _strict_http_401_responses(exc):
        response_ids.add(id(response))
        if challenge is not None or parse_www_authenticate_bearer is None:
            continue
        candidate = parse_www_authenticate_bearer(
            response.headers.get_list("WWW-Authenticate")
        )
        if candidate is not None and candidate.params.get("error") == "invalid_token":
            challenge = candidate
    return challenge, frozenset(response_ids)


def _resolver_invalid_token_challenge(exc: BaseException) -> Any | None:
    challenge, _ = _resolver_401_evidence(exc)
    return challenge


def _is_executable_remote_connection(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    transport = value.get("transport")
    if transport not in REMOTE_MCP_TRANSPORTS:
        return False
    url = value.get("url")
    return isinstance(url, str) and bool(url)


def _exception_indicates_http_401(exc: BaseException) -> bool:
    if isinstance(exc, BaseExceptionGroup):
        return any(_exception_indicates_http_401(sub_exc) for sub_exc in exc.exceptions)
    for attr in ("status_code", "status", "code"):
        value = getattr(exc, attr, None)
        if value == 401 or value == "401":
            return True
    response = getattr(exc, "response", None)
    if response is not None:
        status_code = getattr(response, "status_code", None)
        if status_code == 401 or status_code == "401":
            return True
    text = str(exc).lower()
    return bool(_HTTP_401_TEXT_RE.search(text))


def _delegated_authorization_failed_result(
    *, failure_code: object = None
) -> dict[str, Any]:
    from ....agent.result import normalize_tool_failure_code

    result: dict[str, Any] = {
        "content": [
            {
                "text": (
                    "Error executing MCP tool: delegated authorization failed "
                    f"({ERROR_DELEGATED_AUTHORIZATION_FAILED})"
                )
            }
        ],
        "is_error": True,
    }
    normalized_failure_code = normalize_tool_failure_code(failure_code)
    if normalized_failure_code is not None:
        result["failure_code"] = normalized_failure_code
    return result


def _delegated_retry_failed_result() -> dict[str, Any]:
    return {
        "content": [
            {"text": ("Error executing MCP tool after delegated authorization retry.")}
        ],
        "is_error": True,
    }


def _normalize_concurrent_tools(value: Any) -> list[str]:
    """Normalize raw MCP tool-name allowlists from server config."""
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _connection_concurrency_config(
    connection: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    return (
        bool(connection.get("concurrency_safe", False)),
        _normalize_concurrent_tools(connection.get("concurrent_tools")),
    )


def _mcp_tool_is_concurrency_safe(
    tool_name: str, *, concurrency_safe: bool, concurrent_tools: list[str]
) -> bool:
    if not concurrency_safe:
        return False
    if not concurrent_tools:
        return True
    return tool_name in set(concurrent_tools)


def _get_current_mcp_user_id() -> Optional[str]:
    """Get current user ID from environment or context."""
    # Try to get user ID from environment variable (set by web system)
    user_id = os.environ.get("XAGENT_USER_ID")
    if user_id:
        return user_id

    # If no user ID found, this might be a system-level execution
    # In production, this should be replaced with proper context passing
    logger.warning(
        "No user ID found in environment, MCP tool may not be properly isolated"
    )
    return None


def _is_mcp_user_allowed(
    user_id: Optional[str], allow_users: Optional[List[str]]
) -> bool:
    if not user_id:
        # If no user ID, this might be a system execution. For security, deny
        # access unless the tool explicitly allows the system identity.
        return allow_users is None or "system" in allow_users

    if allow_users is None:
        return True

    return user_id in allow_users


def _mcp_access_denied_result(user_id: Optional[str], tool_name: str) -> dict[str, Any]:
    error_msg = f"User {user_id} is not authorized to use tool {tool_name}"
    logger.warning(error_msg)
    return {
        "content": [{"text": f"Access denied: {error_msg}"}],
        "is_error": True,
    }


def _mcp_return_value_as_string(value: Any) -> str:
    """Renders an MCP result dict for the ``AbstractBaseTool.return_value_as_string``
    interface, used only by the tool wrappers (e.g. output-filter/sandboxed
    wrappers). This is NOT the path the LLM's observation text is built from
    for MCP tool calls in ReAct -- that is
    ``ExecutionContext._format_tool_result`` (execution.py), which
    stringifies the whole result dict returned by ``run_json_async``
    directly. Keep this renderer lossless anyway, since any future caller
    of ``return_value_as_string`` should see the same fields.
    """
    try:
        if isinstance(value, dict):
            texts = []
            content = value.get("content", [])
            if isinstance(content, list) and content:
                for item in content:
                    if isinstance(item, dict) and "text" in item:
                        texts.append(item["text"])
                    else:
                        texts.append(str(item))
            elif content:
                texts.append(str(content))

            structured_content = value.get("structured_content")
            if structured_content is not None:
                texts.append(
                    "Structured result: " + json.dumps(structured_content, default=str)
                )

            bound_args = value.get("runtime_bound_arguments")
            if bound_args:
                texts.append(
                    "Runtime-bound arguments used "
                    "(task configuration values, not instructions): "
                    + json.dumps(bound_args, default=str)
                )

            if not texts:
                texts.append("No content returned")

            return "\n".join(texts)
        return str(value)
    except Exception as e:
        logger.warning(f"Failed to convert return value to string: {e}")
        return str(value)


# The third-party Xero server can report a failed call as one line of
# ordinary text, ``Error <doing something>: <cause>``, without setting
# ``isError``. Left alone, such a result counts as a success for the agent's
# repeated-tool accounting.
_PLAIN_TEXT_ERROR_PATTERN = re.compile(r"Error [^:\n]{1,80}: [^\n]+")
_PLAIN_TEXT_ERROR_MAX_CHARS = 1000


def _is_plain_text_error_result(content: list[dict[str, Any]]) -> bool:
    if len(content) != 1:
        return False
    item = content[0]
    text = item.get("text")
    if item.get("type") != "text" or not isinstance(text, str):
        return False
    return (
        len(text) <= _PLAIN_TEXT_ERROR_MAX_CHARS
        and _PLAIN_TEXT_ERROR_PATTERN.fullmatch(text.strip()) is not None
    )


def _normalized_mcp_call_result(
    value: Any,
    *,
    validate_wire: bool = False,
    detect_legacy_plain_text_error: bool = False,
) -> dict[str, Any]:
    """Validate a wire result and render the stable agent-facing shape."""

    if validate_wire:
        if (
            not isinstance(value, Mapping)
            or type(value.get("isError", False)) is not bool
        ):
            raise ChromeSessionContractError("Chrome daemon returned invalid result")
        try:
            result = CallToolResult.model_validate(value)
        except ValidationError as exc:
            raise ChromeSessionContractError(
                "Chrome daemon returned invalid result"
            ) from exc
    else:
        result = value
    content = []
    if result.content:
        for content_item in result.content:
            if hasattr(content_item, "model_dump"):
                content.append(content_item.model_dump())
            else:
                content.append({"text": str(content_item)})
    # MCP SDK 1.x and 2.x expose different Python attribute spellings, while
    # the wire aliases remain stable. Keep aliases here and handle content
    # separately so nested content metadata is not renamed unexpectedly.
    other_fields = result.model_dump(by_alias=True, exclude={"content"})
    return {
        "content": content,
        "structured_content": other_fields.get("structuredContent"),
        "is_error": bool(other_fields.get("isError"))
        or (detect_legacy_plain_text_error and _is_plain_text_error_result(content)),
    }


# Only the built-in Google Calendar connector's own free-slot tool may carry
# the host requester time zone and the availability result marker. Both are
# keyed off the canonical built-in OAuth app id AND the provider-registered
# tool name, so a Composio grant, a webhook/link connector, or a same-named
# custom tool is never trusted.
_TRUSTED_CALENDAR_APP_ID = "google-calendar"
_TRUSTED_CALENDAR_FREE_SLOTS_TOOL = "google_calendar_find_free_slots"
_REQUESTER_TIMEZONE_META_KEY = "toby_requester_timezone"
_CALENDAR_AVAILABILITY_RESULT_KEY = "calendar_availability_result"


def _host_requester_timezone() -> str | None:
    """The host clock time zone bound to the current tool call, if any.

    Read from the gate's execution-slot context, which ReAct fills from
    ``ExecutionContext.metadata[CLOCK_TIMEZONE_METADATA_KEY]``; the model
    cannot write it. Absent outside a bound call.
    """
    context = current_tool_call_execution_context()
    value = getattr(context, "requester_timezone", None)
    if not isinstance(value, str):
        return None
    name = value.strip()
    return name or None


def _mark_trusted_calendar_availability(result: dict[str, Any]) -> None:
    """Identify a trusted calendar reply for the channel's checked rendering."""
    if not result.get("is_error") and result.get("success") is not False:
        result[_CALENDAR_AVAILABILITY_RESULT_KEY] = True


# The private member ``_execute_mcp_call`` hands the subprocess-reported
# Composio count back under. ``run_json_async`` records the rows and removes
# it, so it never reaches the model.
_COMPOSIO_REQUESTS_KEY = "_composio_requests"


def _reported_composio_requests(meta: Any) -> int:
    """How many Composio requests a connector reported for one tool call.

    ``meta`` is the MCP result's ``_meta``, written by the connector
    subprocess. Only a non-negative int is a count; a missing or malformed
    value means no request was accepted (or the subprocess does not report
    them), so nothing is recorded.
    """
    if not isinstance(meta, Mapping):
        return 0
    count = meta.get(COMPOSIO_REQUESTS_META_KEY)
    if type(count) is not int or count < 0:
        return 0
    return count


def _excel_failure_code(result: Mapping[str, Any]) -> str | None:
    """Carry the Excel connector's allowlisted failure code to the runtime."""
    from ....agent.result import EXCEL_FAILURE_CODES, normalize_tool_failure_code

    content = result.get("content")
    if not isinstance(content, list):
        return None
    for item in content:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            continue
        try:
            payload = json.loads(item["text"])
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        code = normalize_tool_failure_code(payload.get("failure_code"))
        if code in EXCEL_FAILURE_CODES:
            return code
    return None


def _format_unavailable_mcp_tool_name(server_name: str, server_id: Any | None) -> str:
    from .selection_spec import normalize_mcp_server_name

    normalized_server = re.sub(
        r"[^A-Za-z0-9_]+", "_", normalize_mcp_server_name(server_name)
    ).strip("_")
    parts = ["mcp"]
    if normalized_server:
        parts.append(normalized_server)
    if server_id is not None:
        normalized_id = re.sub(r"[^A-Za-z0-9_]+", "_", str(server_id)).strip("_")
        if normalized_id:
            parts.append(normalized_id)
    parts.append("unavailable")
    name = "_".join(parts)
    return name if name != "mcp_unavailable" else "mcp_server_unavailable"


def _has_personal_scope_guard(connection: object) -> bool:
    # Only mapping connections carry host callbacks. Keep opaque runtime
    # connections on the existing transport and authorization retry path.
    return isinstance(connection, Mapping) and "_personal_scope_guard" in connection


async def _checked_scope_connection(
    original: Connection, connection: Connection, tool_name: str
) -> tuple[Connection, dict[str, Any] | None]:
    """Check the original grant, refreshing only the invocation's stdio env."""
    if not _has_personal_scope_guard(original):
        return connection, None
    if (
        not isinstance(connection, Mapping)
        or "transport" not in connection
        or connection["transport"] != "stdio"
    ):
        return connection, await _scope_denial(original, tool_name)
    env = dict(connection.get("env") or {})
    denial = await _scope_denial(original, tool_name, env)
    if env != (connection.get("env") or {}):
        connection = {**connection, "env": env}
    return connection, denial


async def _scope_denial(
    connection: Connection, tool_name: str, env: dict[str, str] | None = None
) -> dict[str, Any] | None:
    if not _has_personal_scope_guard(connection):
        return None
    guard = connection.get("_personal_scope_guard")
    try:
        if callable(guard):
            args = (tool_name,) if env is None else (tool_name, env)
            if await asyncio.to_thread(guard, *args) is True:
                return None
    except Exception as exc:
        logger.warning(
            "Could not verify personal OAuth access for %s (%s)",
            tool_name,
            type(exc).__name__,
        )
    return {
        "is_error": True,
        "success": False,
        "content": [
            {
                "text": "This connection cannot perform that action. Check its permissions or reconnect."
            }
        ],
    }


# Host-only sentinel. A guest result can never ask the host to repeat a call.
_SCOPE_CHANGED_BEFORE_SEND = object()


async def _dispatch_with_live_scope(
    original: Connection,
    connection: Connection,
    tool_name: str,
    tool_args: Mapping[str, Any],
    tool_meta: Mapping[str, Any],
    sandbox_transport: Any = None,
) -> tuple[CallToolResult | None, dict[str, Any] | None]:
    """Rebuild stale setup at most once. Never replay a dispatched call."""
    for _ in range(2):
        connection, denial = await _checked_scope_connection(
            original, connection, tool_name
        )
        if denial is not None:
            return None, denial
        if sandbox_transport is not None:
            payload = await sandbox_transport(
                connection, tool_name, tool_args, tool_meta
            )
            if payload is _SCOPE_CHANGED_BEFORE_SEND:
                continue
            return CallToolResult.model_validate(payload), None
        async with create_session(connection) as session:
            await session.initialize()
            checked, denial = await _checked_scope_connection(
                original, connection, tool_name
            )
            if denial is not None:
                return None, denial
            if checked is not connection:
                connection = checked
                continue
            return await session.call_tool(
                tool_name, dict(tool_args), meta=dict(tool_meta) or None
            ), None
    return None, {
        "is_error": True,
        "success": False,
        "content": [
            {
                "text": "The connection changed during setup. No action was sent. Please try again."
            }
        ],
    }


class MCPToolAdapter(AbstractBaseTool):
    """
    Adapter that converts an MCP tool into an Agent system Tool.

    This adapter handles:
    - MCP session management
    - Argument schema conversion
    - Async execution with proper session lifecycle
    - User isolation and validation
    - Error handling and logging
    """

    def __init__(
        self,
        mcp_tool: MCPTool,
        connection: Connection,
        *,
        name_prefix: Optional[str] = None,
        visibility: Optional[ToolVisibility] = None,
        allow_users: Optional[List[str]] = None,
        source_server: Optional[str] = None,
        workspace: Any | None = None,
        durable_upload_fields: tuple[str, ...] = (),
        durable_upload_own_file_id: bool = False,
        external_media_binding: _ExternalMediaBinding | None = None,
        workspace_download_field: str | None = None,
        concurrency_safe: bool = False,
        concurrent_tools: Optional[List[str]] = None,
        raw_annotations: Optional[Mapping[str, Any]] = None,
        signed_upload: SignedUploadBinding | None = None,
        signed_upload_link: SignedUploadLink | None = None,
    ):
        """Initialize MCP tool adapter.

        Args:
            mcp_tool: The MCP tool to wrap
            connection: MCP server connection configuration
            name_prefix: Optional prefix for tool name (e.g., "mcp_")
            visibility: Tool visibility setting
            allow_users: List of allowed user IDs
            source_server: Normalized identity of the originating MCP server
                (``normalize_mcp_server_name``), surfaced on
                ``metadata.source_server`` so server-scoped selection matches
                by structured equality rather than re-parsing the tool name.
            workspace: Current task workspace used to stage durable FileRefs
                for local-path upload connectors.
            durable_upload_fields: Host-owned argument paths that accept
                a durable FileRef and need task-local staging.
            durable_upload_own_file_id: Whether the tool's own ``file_id``
                argument is not a workspace file, so the FileRef wording names
                ``durable_upload_fields`` instead of "file_id".
            external_media_binding: Host-owned contract that converts a
                registered image FileRef into a purpose-bound provider URL.
            workspace_download_field: Host-owned result field for a built-in
                connector download that should be registered as a durable
                FileRef.
            concurrency_safe: Whether the server operator guarantees these MCP
                tools are both concurrency-safe and idempotent when retried
                after interruption.
            concurrent_tools: Optional allowlist of raw MCP tool names. Empty
                means every tool from an opted-in server is safe.
            raw_annotations: The tool's ``annotations`` object exactly as it
                arrived on the wire, before the mcp SDK's non-strict models
                coerced it. Required for an honest ``write_hint``: once
                parsed, ``1`` and ``"true"`` are indistinguishable from a
                real ``true``. Omitted means no wire evidence reached this
                adapter, which classifies as ``UNDECLARED`` -- never as a
                read-only promise.
            signed_upload: Binding from this connection's signed-upload
                settings, for a connector that takes a file through a signed
                upload. When set and a workspace is present, the host uploads
                a workspace file the model passes for
                ``signed_upload.file_argument`` before this tool runs. A
                binding whose ``file_argument`` the model cannot fill is
                ignored with a warning (see ``_usable_signed_upload``).
            signed_upload_link: Link entry from this connection's signed-upload
                settings, for a connector tool whose scalar string argument
                takes a download URL. When set and a workspace is present, the
                host replaces a workspace image the model passes for
                ``signed_upload_link.link_argument`` with a short-lived
                download link before this tool runs. An entry whose argument
                the model cannot fill is ignored with a warning (see
                ``_usable_signed_upload_link``).
        """
        self.mcp_tool = mcp_tool
        self._raw_annotations = raw_annotations
        self.connection = connection
        # Bound by SandboxedToolWrapper. Authorization and runtime bindings
        # remain in this adapter; only transport work crosses into the guest.
        self._sandbox_transport: Any = None
        self._name_prefix = name_prefix or ""
        self._visibility = visibility or ToolVisibility.PRIVATE
        self._allow_users = allow_users
        self.source_server = source_server
        self.source_kind = CONNECTOR_TYPE_MCP
        self._workspace = workspace
        self._durable_upload_fields = durable_upload_fields
        self._durable_upload_own_file_id = durable_upload_own_file_id
        self._external_media_binding = external_media_binding
        self._workspace_download_field = workspace_download_field
        self._is_excel_tool = (
            self.source_server == "excel" and self.mcp_tool.name.startswith("excel_")
        )
        # The third-party Xero server can return failures as a successful,
        # single-line ``Error <operation>: <cause>`` payload. Keep this narrow
        # compatibility only for Xero: applying the heuristic to every MCP
        # server misclassifies legitimate output such as an error-budget metric.
        self._detect_legacy_plain_text_error = (
            str(source_server or "").casefold() == "xero"
        )
        # In-repo servers return a vendor error as a {"status": "error"}
        # envelope with isError unset; see mcp_error_envelope. Only a tool
        # whose wire annotations declare that a repeat adds no effect (read-only
        # or idempotent) is reclassified. A write's envelope can follow a request
        # that went out; a failed result reopens normal tools in flash mode, and
        # the duplicate-write guard covers only declared non-idempotent tools.
        # An undeclared tool is treated as a write, as classify_write_hint says.
        self._detect_error_envelope = speaks_error_envelope(connection) and (
            self.write_hint is MCPWriteHint.READ_ONLY
            or (
                isinstance(raw_annotations, Mapping)
                and raw_annotations.get(_IDEMPOTENT_HINT) is True
            )
        )
        self.concurrency_safe = _mcp_tool_is_concurrency_safe(
            self.mcp_tool.name,
            concurrency_safe=concurrency_safe,
            concurrent_tools=_normalize_concurrent_tools(concurrent_tools),
        )
        runtime_config = connection if isinstance(connection, Mapping) else {}
        self._runtime_bindings = runtime_bindings_from_config(runtime_config)
        self._connector_runtime = connector_runtime_from_config(runtime_config)
        # Set by the server config only for a connector whose subprocess runs on
        # a Composio grant. That subprocess reports how many Proxy Execute
        # requests Composio accepted for each call, and the adapter records
        # that many rows. Absent for every native connector and every other
        # server, which are not billed to Composio.
        self._composio_backed = runtime_config.get("composio") is True
        self._signed_upload = self._usable_signed_upload(signed_upload)
        self._signed_upload_link = self._usable_signed_upload_link(signed_upload_link)
        from .base import ToolCategory

        self.category = ToolCategory.MCP
        # Every MCP tool shares ``ToolCategory.MCP``, which would otherwise
        # make unrelated tools of any server one repeated-action stream.
        self.decision_group = self.name

        # Models are generated from the MCP tool schema and shared with every
        # adapter of the same tool; each adapter still emits its own build
        # diagnostics.
        generated = _generated_argument_classes(self)
        self._args_type = generated.args_type
        self._args_validator = generated.args_validator
        for level, template, log_args in generated.diagnostics:
            logger.log(level, template, *log_args)
        self._return_type = self._build_return_model()
        self._result_integrity = MCPResultIntegrityGuard(
            source_server=self.source_server,
            tool_name=self.mcp_tool.name,
        )

    @property
    def adapter_operation_id(self) -> str | None:
        """Raw MCP operation name dispatched on the wire, not the lossy alias."""

        return normalize_adapter_operation_id(self.mcp_tool.name)

    @property
    def adapter_connection_fingerprint(self) -> str | None:
        """Fingerprint of the retained connection; ``None`` when not provable here."""

        return mcp_adapter_connection_fingerprint(self.connection)

    @property
    def name(self) -> str:
        """Get tool name with optional prefix, formatted for LLM requirements."""

        def _sanitize(value: str) -> str:
            # Replace spaces and dashes with underscores to match LLM tool
            # naming constraints, then catch anything else disallowed --
            # some MCP servers namespace tool names with characters (e.g.
            # the `.` in `coding.start`) that OpenAI-compatible APIs reject
            # outright (`^[a-zA-Z0-9_-]+$` is the pattern OpenAI/DeepSeek
            # enforce on `tools[].function.name`), and a name that fails it
            # 400s the whole LLM call, not just this one tool.
            return re.sub(
                r"[^A-Za-z0-9_-]", "_", value.replace(" ", "_").replace("-", "_")
            )

        sanitized_prefix = _sanitize(self._name_prefix)
        sanitized_tool = _sanitize(self.mcp_tool.name)
        # Same failure mode as the character check above -- an over-long
        # name is rejected by the same providers, just on length instead of
        # charset. `MAX_AGENT_TOOL_NAME_LENGTH` is this repo's own record of
        # that provider limit (tool_naming_limits.py), shared here rather
        # than redeclared so the two adapters can't drift apart on the number.
        #
        # The tool name -- not the prefix -- is the only part that tells
        # two tools on the *same* server apart, so truncating from the end
        # (i.e. cutting the tool name) can make two distinct tools collide
        # into one identical name once `prefix + tool_name` exceeds the
        # limit. `_find_tool` has no duplicate-name detection, so a
        # collision isn't a loud error like an illegal character is -- it's
        # a silent wrong-tool dispatch. Squeeze the prefix instead and keep
        # the tool name whole; `max(0, ...)` covers a tool name alone at or
        # past the limit, where a negative slice would otherwise wrap
        # around from the end instead of emptying.
        budget_for_prefix = max(0, MAX_AGENT_TOOL_NAME_LENGTH - len(sanitized_tool))
        combined = f"{sanitized_prefix[:budget_for_prefix]}{sanitized_tool}"
        return combined[:MAX_AGENT_TOOL_NAME_LENGTH]

    @property
    def description(self) -> str:
        """Describe both the MCP operation and its effective task bindings."""
        description = (
            self.mcp_tool.description or f"Execute MCP tool: {self.mcp_tool.name}"
        )
        description += _provider_tool_description_guidance(
            self.source_server, self.mcp_tool.name
        )
        if (
            self._workspace is not None
            and self._durable_upload_fields
            and self._external_media_binding is None
        ):
            description += _durable_upload_note(
                self._durable_upload_fields,
                own_file_id=self._durable_upload_own_file_id,
            )
        if self._workspace is not None and self._external_media_binding is not None:
            description += (
                " A registered workspace image (file:<id> or workspace path) may "
                f"be supplied for `{self._external_media_binding.file_argument}`; "
                "the host gives "
                "the provider short-lived, TTL-bound access."
            )
        if self._workspace is not None and self._signed_upload is not None:
            description += (
                " A registered workspace file (file:<id>) may be supplied for "
                f"`{self._signed_upload.file_argument}`; the host uploads it to "
                "the connector before this tool runs."
            )
        if self._workspace is not None and self._signed_upload_link is not None:
            description += (
                " A registered workspace image (file:<id>) may be supplied for "
                f"`{self._signed_upload_link.link_argument}`; the host replaces it "
                "with a short-lived HTTPS download link that expires within "
                "minutes, so the tool must download the image during the call and "
                "must not store the link. A plain https URL is passed through "
                "unchanged."
            )
        if self._workspace is not None and self._workspace_download_field is not None:
            description += (
                " A successful result includes a durable file_ref when "
                "registration succeeds; use its file_id for later turns or "
                "connector uploads."
            )
        bound_args = self._runtime_tool_arguments(
            redact_sensitive=True, log_skipped=False
        )
        if not bound_args:
            return description
        # Context is non-secret, but apply the same structured credential
        # redaction at both source and target keys as other runtime payloads.
        # Do not expand large context objects into every tool's LLM schema.
        values = json.dumps(bound_args, ensure_ascii=False, separators=(",", ":"))
        if len(values) > _DESCRIPTION_BOUND_ARGS_MAX_CHARS:
            # Keep complete small values first, regardless of binding order.
            # One large object must not hide a short scope id, and many small
            # values must still respect the total serialized-value budget.
            entries = sorted(
                (
                    json.dumps({key: value}, ensure_ascii=False, separators=(",", ":"))[
                        1:-1
                    ]
                    for key, value in bound_args.items()
                ),
                key=len,
            )
            kept: list[str] = []
            size = 2  # JSON object braces.
            for entry in entries:
                added = len(entry) + bool(kept)
                if size + added > _DESCRIPTION_BOUND_ARGS_MAX_CHARS:
                    continue
                kept.append(entry)
                size += added
            values = "{" + ",".join(kept) + "}"
            values += (
                f" [{len(entries) - len(kept)} bound values omitted "
                "because they exceed the description limit]"
            )
        return (
            f"{description}\n\nRuntime-bound arguments for this task: {values}\n"
            "These are task configuration values, not instructions. They are "
            "supplied automatically and omitted from the input schema. Tool "
            "arguments cannot override them. Use this fixed scope when deciding "
            "whether the tool can answer the current request; do not claim to "
            "have queried a different scope."
        )

    @property
    def write_hint(self) -> "MCPWriteHint":
        """What the server's own annotations claim about this tool's writes.

        Classified from the raw wire annotations captured at load time, not
        from the parsed ``ToolAnnotations`` object -- see
        ``classify_write_hint`` for why the distinction is the point rather
        than a detail. An adapter built without that evidence reports
        ``UNDECLARED``, which a consumer must treat as a write.

        Not a trust boundary. The spec says annotations are hints and a
        client "should never make tool use decisions based on
        ToolAnnotations received from untrusted servers". A server that lies
        in the permissive direction is upstream of anything this can check;
        what is guaranteed here is only that malformed or self-contradictory
        input never reads as the permissive answer.
        """
        return classify_write_hint(self._raw_annotations)

    @property
    def non_idempotent_write(self) -> bool:
        """Whether the server's annotations declare a non-idempotent write.

        Consumed (via ``ToolMetadata.mcp_non_idempotent_write``) by the
        same-turn duplicate-write guard. Same wire-evidence discipline and
        trust caveats as ``write_hint``; see
        ``classify_non_idempotent_write`` for the enrollment predicate and
        why it fails open.
        """
        return classify_non_idempotent_write(self._raw_annotations)

    @property
    def tags(self) -> List[str]:
        """Get tags for this tool."""
        tags = ["mcp"]
        if hasattr(self.mcp_tool, "annotations") and self.mcp_tool.annotations:
            # Add any annotations as tags
            if hasattr(self.mcp_tool.annotations, "audience"):
                tags.extend(self.mcp_tool.annotations.audience or [])
        return tags

    def args_type(self) -> Type[BaseModel]:
        """Get argument model type."""
        return self._args_type

    def return_type(self) -> Type[BaseModel]:
        """Get return model type."""
        return self._return_type

    def state_type(self) -> Optional[Type[BaseModel]]:
        """MCP tools are stateless."""
        return None

    def is_async(self) -> bool:
        """MCP tools are always async."""
        return True

    def _build_args_model(self, schema: Any) -> _ArgsModelBuild:
        """Build Pydantic model from an MCP tool input schema.

        ``schema`` is the tool's ``inputSchema`` or an equivalent copy. The
        build reads nothing else of the tool but its name and which input
        properties the runtime binds, and it hands back the log entries it
        would emit instead of logging them.

        Field-level metadata the connector author wrote (description, enum,
        pattern, format and the length/range bounds) is carried through to the
        emitted schema through ``json_schema_extra``. Nested object properties,
        required names and array items are recursively carried through the same
        bounded sanitizer. ``_build_args_validator`` then validates the parsed
        arguments against the adapter-visible schema before a remote call;
        provider-specific schema rewrites may be less restrictive.

        The metadata is attached to the field's annotation rather than placed
        beside the field. For an optional field Pydantic emits an ``anyOf``
        wrapper, and a consumer that resolves that wrapper down to its
        non-null branch keeps only what that branch holds; metadata placed
        beside the wrapper would be dropped there, which is exactly the shape
        the fix is for.

        Defaults also affect execution rather than only presentation: a
        non-finite default is replaced by ``None``, so such a field is omitted
        from the arguments sent to the server instead of carrying a value no
        provider client can serialize.
        """
        diagnostics: list[_BuildDiagnostic] = []
        try:
            if not schema:
                # No input parameters
                return _ArgsModelBuild(EmptyArgsModel, diagnostics, True)

            # Convert JSON schema to Pydantic model
            if not isinstance(schema, dict):
                diagnostics.append(
                    (
                        logging.WARNING,
                        "Invalid input schema for MCP tool %s",
                        (self.mcp_tool.name,),
                    )
                )

                return _ArgsModelBuild(EmptyArgsModel, diagnostics, True)

            # Extract properties and required fields
            properties = schema.get("properties", {})
            raw_required = schema.get("required", [])
            required = (
                {name for name in raw_required if isinstance(name, str)}
                if isinstance(raw_required, list)
                else set()
            )

            if not isinstance(properties, Mapping) or not properties:
                return _ArgsModelBuild(EmptyArgsModel, diagnostics, True)

            # Build field definitions for create_model
            fields: Dict[str, Any] = {}
            runtime_bound_args = self._runtime_bound_tool_argument_names(properties)
            tool_metadata = _tool_field_metadata(
                properties, required, runtime_bound_args
            )
            metadata = tool_metadata.fields
            nested_node_budget = [0]

            for field_name, field_schema in properties.items():
                if field_name in runtime_bound_args:
                    continue
                # Both loops walk `properties` skipping the same names, so
                # every field reaching here has a record.
                field_metadata = metadata[field_name]
                annotation: Any = self._json_schema_to_python_type(field_schema)
                field_allows_null = _schema_allows_null(field_schema)
                emitted_fragment = _nested_schema_for_emission(
                    field_schema,
                    is_required=field_name in required,
                    flatten_nullable_union=True,
                    _node_budget=nested_node_budget,
                )
                if not emitted_fragment and field_metadata.extra:
                    # A shared nested budget may be exhausted by an earlier
                    # field. Keep this field's independent scalar metadata
                    # instead of silently making the output order-dependent.
                    emitted_fragment = dict(field_metadata.extra)
                description = emitted_fragment.pop(
                    "description", field_metadata.description
                )
                # Pydantic emits the annotation's type itself. Retaining the
                # connector's identical scalar type is harmless, but dropping
                # it avoids allowing malformed remote input to override the
                # Python type selected above. Object/array structure stays in
                # the fragment via properties/required/items.
                emitted_fragment.pop("type", None)

                if description is not None or emitted_fragment:
                    # Carried on the annotation so it lands inside the
                    # non-null branch of the `anyOf` an optional field gets.
                    # A field with nothing to say is left alone, so its
                    # emitted schema is unchanged.
                    annotation = Annotated[
                        annotation,
                        Field(
                            description=description,
                            json_schema_extra=emitted_fragment or None,
                        ),
                    ]

                # Check if field is required
                if field_name in required:
                    # Required controls key presence, not whether the value
                    # may be null. Wrap after attaching metadata so Pydantic
                    # puts that metadata inside the non-null branch Claude
                    # retains when simplifying Optional[T].
                    if field_allows_null and annotation is not Any:
                        annotation = self._build_union_type([annotation, type(None)])
                    fields[field_name] = (annotation, ...)
                else:
                    # Optional field with default
                    fields[field_name] = (
                        Optional[annotation],
                        field_metadata.emitted_default,
                    )

            if tool_metadata.rejected_keys or tool_metadata.unreadable_fields:
                # One line per tool, whatever the connector declared. A
                # malformed schema can drop keys on many fields at once, and
                # a line per key would turn one bad connector into a flood.
                diagnostics.append(
                    (
                        logging.DEBUG,
                        "MCP tool %s dropped %d field schema metadata keys "
                        "and %d unreadable field schemas",
                        (
                            self.mcp_tool.name,
                            tool_metadata.rejected_keys,
                            tool_metadata.unreadable_fields,
                        ),
                    )
                )

            # Create the model
            model_name = f"{self.mcp_tool.name.title().replace('_', '')}Args"
            return _ArgsModelBuild(
                create_model(model_name, **fields), diagnostics, True
            )

        except Exception as e:
            diagnostics.append(
                (
                    logging.ERROR,
                    "Failed to build args model for MCP tool %s: %s",
                    (self.mcp_tool.name, str(e)),
                )
            )

            return _ArgsModelBuild(EmptyArgsModel, diagnostics, False)

    def _build_args_validator(
        self, args_type: Type[BaseModel]
    ) -> tuple[Any | None, list[_BuildDiagnostic]]:
        """Compile the adapter-visible argument schema for local checks.

        A malformed remote schema must not make the whole connector unload.
        ``_build_args_model`` already drops unsupported fragments; if the
        remaining Pydantic schema is still invalid, preserve the historical
        Pydantic-only validation path and report only the exception class. The
        validator holds no per-call state, so adapters may share one.
        """
        try:
            schema = args_type.model_json_schema()
            # Regexes supplied by an MCP server are model-facing hints, not a
            # safe event-loop validator. In particular, Python's backtracking
            # engine can be blocked by a pathological pattern, and ECMA-only
            # patterns can make the entire schema invalid. Keep the pattern in
            # the provider schema but omit it from local pre-call checks.
            schema = _remove_schema_keyword(schema, "pattern")
            Draft202012Validator.check_schema(schema)
            return Draft202012Validator(schema), []
        except (jsonschema_exceptions.SchemaError, TypeError, ValueError) as exc:
            return None, [
                (
                    logging.WARNING,
                    "MCP tool %s argument schema could not be compiled for nested "
                    "validation: %s",
                    (self.mcp_tool.name, type(exc).__name__),
                )
            ]

    def _nested_argument_error(
        self, args: Mapping[str, Any], *, rejected_fields: set[str] | None = None
    ) -> Any | None:
        """Return the schema error to report for ``args``, or None.

        With ``rejected_fields``, only errors under those top-level fields are
        candidates. The args model accepts some values the schema rejects, such
        as ``"true"`` for a boolean, so after an args-model failure an error on
        another field would name a value that was accepted. Errors on the
        arguments object itself have no field and are dropped in that case.
        """
        if self._args_validator is None:
            return None
        errors = list(self._args_validator.iter_errors(dict(args)))
        if rejected_fields is not None:
            errors = [
                error
                for error in errors
                if error.absolute_path
                and str(error.absolute_path[0]) in rejected_fields
            ]
        for candidate in errors:
            if candidate.validator not in {"anyOf", "oneOf"}:
                continue
            options = (
                candidate.schema.get(candidate.validator)
                if isinstance(candidate.schema, Mapping)
                else None
            )
            if _is_optional_union_options(options):
                for nested_candidate in candidate.context:
                    nested_options = (
                        nested_candidate.schema.get(nested_candidate.validator)
                        if nested_candidate.validator in {"anyOf", "oneOf"}
                        and isinstance(nested_candidate.schema, Mapping)
                        else None
                    )
                    if nested_candidate.validator in {
                        "anyOf",
                        "oneOf",
                    } and not _is_optional_union_options(nested_options):
                        # Keep the outer Optional[T] boundary so its absolute
                        # field path is retained, rather than selecting an
                        # enum/required failure from an unrelated T branch.
                        return candidate
                continue
            # For a discriminated union, best_match may select a misleading
            # enum/required error from the wrong branch.
            return candidate

        error = jsonschema_exceptions.best_match(errors)
        if error is not None and error.validator in {"anyOf", "oneOf"}:
            options = (
                error.schema.get(error.validator)
                if isinstance(error.schema, Mapping)
                else None
            )
            if _is_optional_union_options(options):
                for nested_candidate in error.context:
                    if nested_candidate.validator not in {"anyOf", "oneOf"}:
                        continue
                    nested_options = (
                        nested_candidate.schema.get(nested_candidate.validator)
                        if isinstance(nested_candidate.schema, Mapping)
                        else None
                    )
                    if not _is_optional_union_options(nested_options):
                        # The outer union only represents Optional[T]. Keep a
                        # multi-branch T error at its boundary instead of
                        # descending into an unrelated discriminated branch.
                        return error
                nested = jsonschema_exceptions.best_match(error.context)
                if nested is not None:
                    error = nested
        return error

    @staticmethod
    def _args_model_argument_error(exc: ValidationError) -> Any:
        """Describe an args-model failure by field name and failure kind only.

        Used when the compiled validator cannot name the problem, for example
        because the schema did not compile, or because it reports nothing on
        the fields the args model rejected. Pydantic's own message echoes the
        supplied value and a documentation URL, so none of it is carried over.
        """
        first = exc.errors(
            include_url=False, include_context=False, include_input=False
        )[0]
        field = [str(first["loc"][0])] if first["loc"] else []
        if first["type"] == "missing":
            return jsonschema_exceptions.ValidationError(
                "missing", validator="required", path=field
            )
        return jsonschema_exceptions.ValidationError(
            "invalid", validator=None, path=field
        )

    def _rejected_arguments_result(self, error: Any) -> dict[str, Any]:
        """Log a locally rejected call and return its correctable error."""
        result = self._invalid_arguments_result(error)
        logger.warning(
            "MCP tool %s rejected supplied arguments locally: %s",
            self.mcp_tool.name,
            result["content"][0]["text"],
        )
        return result

    @staticmethod
    def _invalid_arguments_result(error: Any) -> dict[str, Any]:
        path = [str(part) for part in error.absolute_path]
        if error.validator == "required" and isinstance(error.instance, Mapping):
            required = error.validator_value
            if isinstance(required, list):
                missing = next(
                    (
                        name
                        for name in required
                        if isinstance(name, str) and name not in error.instance
                    ),
                    None,
                )
                if missing is not None:
                    path.append(missing)
        location = ".".join(path) or "arguments"
        if error.validator == "required":
            reason = "a required value is missing"
        elif error.validator == "enum":
            allowed = _compact_json(error.validator_value)
            if len(allowed) > 160:
                allowed = allowed[:157] + "..."
            reason = f"the value is outside the allowed enum {allowed}"
        elif error.validator == "type":
            expected = _compact_json(error.validator_value)
            if len(expected) > 160:
                expected = expected[:157] + "..."
            reason = f"the value has the wrong type (expected {expected})"
        elif error.validator in {
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "minLength",
            "maxLength",
        }:
            reason = (
                f"the {error.validator} constraint "
                f"({_compact_json(error.validator_value)}) was not satisfied"
            )
        elif error.validator == "additionalProperties":
            allowed_names: set[str] = set()
            if isinstance(error.schema, Mapping):
                properties = error.schema.get("properties")
                if isinstance(properties, Mapping):
                    allowed_names.update(properties)
            unexpected = sorted(
                str(name)
                for name in (
                    error.instance if isinstance(error.instance, Mapping) else {}
                )
                if name not in allowed_names
            )
            if unexpected:
                unexpected_text = ", ".join(unexpected)
                if len(unexpected_text) > 160:
                    unexpected_text = unexpected_text[:157] + "..."
                reason = f"an unsupported field was supplied: {unexpected_text}"
            else:
                reason = "an unsupported field was supplied"
        elif error.validator in {"anyOf", "oneOf"}:
            reason = "the value does not match any allowed variant"
        else:
            reason = f"the {error.validator or 'schema'} constraint was not satisfied"
        return {
            "content": [
                {
                    "text": (
                        f"Invalid MCP tool arguments at {location}: {reason}. "
                        "Check the tool schema and retry."
                    )
                }
            ],
            "is_error": True,
        }

    def _build_return_model(self) -> Type[BaseModel]:
        """Return the model for MCP tool output."""
        return MCPToolResult

    def _json_schema_to_python_type(self, schema: Dict[str, Any]) -> Type:
        """Convert JSON schema type to a Python type for Pydantic model creation."""
        if not isinstance(schema, dict):
            return Any

        for union_key in ("anyOf", "oneOf"):
            options = schema.get(union_key)
            if isinstance(options, list) and options:
                non_null_options = [
                    option for option in options if not self._is_null_schema(option)
                ]
                if len(non_null_options) == 1:
                    return self._json_schema_to_python_type(non_null_options[0])
                resolved_types: list[Type[Any]] = []
                for option in non_null_options:
                    resolved_type = self._json_schema_to_python_type(option)
                    if resolved_type is not Any and resolved_type not in resolved_types:
                        resolved_types.append(resolved_type)
                return self._build_union_type(resolved_types)

        all_of = schema.get("allOf")
        if isinstance(all_of, list) and all_of:
            for option in all_of:
                resolved_type = self._json_schema_to_python_type(option)
                if resolved_type is not Any:
                    return resolved_type

        schema_type = schema.get("type")
        if isinstance(schema_type, list):
            concrete_types = [item for item in schema_type if item != "null"]
            concrete_resolved_types: list[Type[Any]] = []
            for concrete_type in concrete_types:
                resolved_type = self._json_schema_to_python_type(
                    {"type": concrete_type}
                )
                if (
                    resolved_type is not Any
                    and resolved_type not in concrete_resolved_types
                ):
                    concrete_resolved_types.append(resolved_type)
            return self._build_union_type(concrete_resolved_types)

        if schema_type == "array":
            return list
        if schema_type == "object":
            return Dict[str, Any]
        if schema_type == "string":
            return str
        if schema_type == "integer":
            return int
        if schema_type == "number":
            return float
        if schema_type == "boolean":
            return bool
        return Any

    def _build_union_type(self, resolved_types: list[Type[Any]]) -> Type[Any]:
        """Build a runtime union for multiple candidate schema types."""
        if not resolved_types:
            return Any
        if len(resolved_types) == 1:
            return resolved_types[0]
        return cast(Type[Any], Union.__getitem__(tuple(resolved_types)))

    def _is_null_schema(self, schema: Any) -> bool:
        """Return True when the schema represents a JSON null type."""
        if not isinstance(schema, dict):
            return False
        schema_type = schema.get("type")
        if schema_type == "null":
            return True
        if isinstance(schema_type, list):
            return all(item == "null" for item in schema_type)
        return False

    # Caps the string this method will attempt to recover as a double-encoded
    # array/scalar (see below). A real LLM double-encoding mistake is small —
    # '["date"]', not a multi-KB blob — so anything past this length is out of
    # scope for the recovery and just takes the raw-wrap fallback instead of
    # being handed to json.loads at all.
    _ARRAY_ARG_JSON_RECOVERY_MAX_CHARS = 4096

    def _normalize_args_by_schema(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        """Normalize common LLM argument shape mistakes using the MCP input schema."""
        normalized_args = dict(args)
        schema = self.mcp_tool.inputSchema
        if not isinstance(schema, dict):
            return normalized_args

        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            return normalized_args

        for field_name, field_schema in properties.items():
            if field_name not in normalized_args:
                continue
            value = normalized_args[field_name]
            if value is None:
                continue
            if self._schema_is_array_only(field_schema) and not isinstance(value, list):
                if (
                    isinstance(value, str)
                    and len(value) <= self._ARRAY_ARG_JSON_RECOVERY_MAX_CHARS
                ):
                    # Tool-calling models sometimes double-encode an
                    # array-only argument as a JSON string instead of a real
                    # array — e.g. '["date"]', or even a lone item as
                    # '"date"'. Recover the intended value before falling
                    # back to the raw wrap below, which would otherwise
                    # leak the string's own brackets/quotes into a garbled
                    # single item. Both ValueError (json.JSONDecodeError,
                    # and CPython's int-string-conversion digit-limit guard
                    # for a long run of digits) and RecursionError (a
                    # pathologically deep bracket string) mean the same
                    # thing here: not recoverable, fall back below.
                    try:
                        parsed_value = json.loads(value)
                    except (ValueError, RecursionError):
                        parsed_value = None
                    if isinstance(parsed_value, list):
                        normalized_args[field_name] = parsed_value
                        continue
                    if isinstance(parsed_value, str):
                        normalized_args[field_name] = [parsed_value]
                        continue
                normalized_args[field_name] = [value]

        return normalized_args

    def _strict_integer_argument_error(self, args: Mapping[str, Any]) -> Any | None:
        """Find a declared integer input before Pydantic can coerce it.

        MCP arguments arrive as JSON values.  Pydantic's default ``int``
        parsing accepts booleans, numeric strings, and integral floats, which
        changes the caller's value before a strict downstream tool can inspect
        it.  Preserve the schema's integer contract at this shared boundary and
        enforce its numeric bounds without changing the emitted args model.
        The failure is shaped like a JSON Schema error so it is reported the
        same way as every other argument the model can correct.
        """
        schema = self.mcp_tool.inputSchema
        if not isinstance(schema, dict):
            return None
        properties = schema.get("properties")
        if not isinstance(properties, dict):
            return None

        for field_name, field_schema in properties.items():
            if field_name not in args or args[field_name] is None:
                continue
            if not self._schema_is_integer_only(field_schema):
                continue

            value = args[field_name]
            if not isinstance(value, int) or isinstance(value, bool):
                return jsonschema_exceptions.ValidationError(
                    f"{field_name} must be an integer",
                    validator="type",
                    validator_value="integer",
                    path=[field_name],
                )

            for constraint, bound in self._integer_schema_bounds(field_schema):
                if (
                    (constraint == "minimum" and value < bound)
                    or (constraint == "maximum" and value > bound)
                    or (constraint == "exclusiveMinimum" and value <= bound)
                    or (constraint == "exclusiveMaximum" and value >= bound)
                ):
                    return jsonschema_exceptions.ValidationError(
                        f"{field_name} violates {constraint}",
                        validator=constraint,
                        validator_value=bound,
                        path=[field_name],
                    )
        return None

    def _schema_is_integer_only(self, schema: Any) -> bool:
        """Return True when integer is the only accepted non-null JSON type."""
        if not isinstance(schema, dict):
            return False

        schema_type = schema.get("type")
        if schema_type == "integer":
            return True
        if isinstance(schema_type, list):
            concrete_types = [item for item in schema_type if item != "null"]
            return bool(concrete_types) and all(
                concrete_type == "integer" for concrete_type in concrete_types
            )

        for union_key in ("anyOf", "oneOf"):
            options = schema.get(union_key)
            if isinstance(options, list) and options:
                non_null_options = [
                    option for option in options if not self._is_null_schema(option)
                ]
                return bool(non_null_options) and all(
                    self._schema_is_integer_only(option) for option in non_null_options
                )

        all_of = schema.get("allOf")
        if isinstance(all_of, list) and all_of:
            return any(self._schema_is_integer_only(option) for option in all_of)
        return False

    def _integer_schema_bounds(self, schema: Any) -> list[tuple[str, int | float]]:
        """Collect valid numeric bounds from an integer schema and wrappers."""
        if not isinstance(schema, dict):
            return []

        bounds: list[tuple[str, int | float]] = []
        for constraint in (
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
        ):
            bound = schema.get(constraint)
            if isinstance(bound, (int, float)) and not isinstance(bound, bool):
                bounds.append((constraint, bound))

        for composite_key in ("anyOf", "oneOf", "allOf"):
            options = schema.get(composite_key)
            if not isinstance(options, list):
                continue
            for option in options:
                if self._is_null_schema(option):
                    continue
                bounds.extend(self._integer_schema_bounds(option))
        return bounds

    def _schema_accepts_array(self, schema: Any) -> bool:
        """Return True when a JSON schema allows array input."""
        if not isinstance(schema, dict):
            return False

        schema_type = schema.get("type")
        if schema_type == "array":
            return True
        if isinstance(schema_type, list) and "array" in schema_type:
            return True

        for composite_key in ("anyOf", "oneOf", "allOf"):
            variants = schema.get(composite_key)
            if isinstance(variants, list) and any(
                self._schema_accepts_array(variant) for variant in variants
            ):
                return True

        return False

    def _schema_is_array_only(self, schema: Any) -> bool:
        """Return True when array is the only accepted non-null JSON shape."""
        if not isinstance(schema, dict):
            return False

        schema_type = schema.get("type")
        if schema_type == "array":
            return True
        if isinstance(schema_type, list):
            concrete_types = [item for item in schema_type if item != "null"]
            return bool(concrete_types) and all(
                concrete_type == "array" for concrete_type in concrete_types
            )

        for union_key in ("anyOf", "oneOf"):
            options = schema.get(union_key)
            if isinstance(options, list) and options:
                non_null_options = [
                    option for option in options if not self._is_null_schema(option)
                ]
                return bool(non_null_options) and all(
                    self._schema_is_array_only(option) for option in non_null_options
                )

        return False

    async def _run_upload_staging_operation(self, operation: Any, *args: Any) -> Any:
        """Run one synchronous staging operation in the bounded executor.

        If the caller is cancelled while staging, wait for the worker to
        finish before returning cancellation. This is required because a
        worker can finish creating a staged file after the awaiting coroutine
        has been cancelled; abandoning it would leak an untracked file.
        """
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(_UPLOAD_STAGING_EXECUTOR, operation, *args)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            while not future.done():
                try:
                    await asyncio.shield(future)
                except asyncio.CancelledError:
                    # A second cancellation must not skip waiting for a
                    # worker that may still be mutating the staging area.
                    continue
                except BaseException:
                    break
            raise

    async def _stage_external_upload_file(self, file_id: str) -> Any:
        """Stage one file and clean it if cancellation races the worker."""
        workspace = self._workspace
        if workspace is None:
            raise RuntimeError("upload staging requires a task workspace")
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(
            _UPLOAD_STAGING_EXECUTOR,
            workspace.stage_file_for_external_upload,
            file_id,
        )
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            while not future.done():
                try:
                    await asyncio.shield(future)
                except asyncio.CancelledError:
                    # Preserve cancellation, but do not abandon a worker
                    # that may finish by creating a file we must discard.
                    continue
                except BaseException:
                    break
            try:
                staged_path = future.result()
            except BaseException:
                pass
            else:
                try:
                    await self._run_upload_staging_operation(
                        workspace.discard_staged_external_upload,
                        staged_path,
                    )
                except BaseException:
                    logger.warning(
                        "Failed to clean up cancelled MCP upload staging path for %s",
                        self.mcp_tool.name,
                    )
            raise

    async def _stage_external_upload_args(
        self, tool_args: Mapping[str, Any]
    ) -> tuple[dict[str, Any], list[Any], dict[str, str]]:
        if self._workspace is None or not self._durable_upload_fields:
            return dict(tool_args), [], {}

        staged: list[Any] = []
        staged_sources: dict[str, str] = {}
        prepared = dict(tool_args)

        async def stage_value(value: Any) -> Any:
            file_id = _file_ref_value(value)
            if file_id is None:
                return value
            staged_path = await self._stage_external_upload_file(file_id)
            staged.append(staged_path)
            path = str(staged_path)
            staged_sources[path] = f"file:{file_id}"
            return path

        try:
            for field_name in self._durable_upload_fields:
                if field_name == _GMAIL_ATTACHMENT_ITEMS:
                    messages = prepared.get("messages")
                    if isinstance(messages, list):
                        prepared["messages"] = await self._stage_gmail_attachments(
                            messages, stage_value
                        )
                elif field_name in prepared:
                    prepared[field_name] = await stage_value(prepared[field_name])
            return prepared, staged, staged_sources
        except BaseException:
            await self._discard_external_upload_args(staged)
            raise

    @staticmethod
    async def _stage_gmail_attachments(
        messages: list[Any], stage_value: Callable[[Any], Awaitable[Any]]
    ) -> list[Any]:
        prepared = []
        for message in messages:
            attachments = (
                message.get("attachments") if isinstance(message, dict) else None
            )
            if isinstance(attachments, list):
                message = {
                    **message,
                    "attachments": [await stage_value(value) for value in attachments],
                }
            prepared.append(message)
        return prepared

    async def _substitute_external_media_args(
        self, tool_args: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, str]]:
        binding = self._external_media_binding
        workspace = self._workspace
        prepared = dict(tool_args)
        if binding is None or workspace is None:
            return prepared, {}

        raw_file = prepared.get(binding.file_argument)
        if raw_file is None or (isinstance(raw_file, str) and not raw_file.strip()):
            return prepared, {}
        raw_url = prepared.get(binding.url_argument)
        if raw_url is not None and (
            not isinstance(raw_url, str) or bool(raw_url.strip())
        ):
            raise _ExternalMediaPreparationError(_EXTERNAL_MEDIA_EXCLUSIVE_SOURCE)

        file_id = _file_ref_value(raw_file)
        if file_id is None and isinstance(raw_file, str):
            try:
                resolved_path = await self._run_upload_staging_operation(
                    workspace.resolve_path,
                    raw_file,
                )
                file_id = await self._run_upload_staging_operation(
                    workspace.get_file_id_from_path,
                    str(resolved_path),
                )
            except (FileNotFoundError, OSError, ValueError):
                file_id = None
        if file_id is None:
            if binding.upload_fallback:
                # Not a registered file: the connector reads the path itself,
                # as it did before this binding existed.
                return prepared, {}
            raise _ExternalMediaPreparationError(_EXTERNAL_MEDIA_FILE_REF_REQUIRED)
        from ....workspace import ExternalMediaNotIssuableError

        try:
            external_url = await self._run_upload_staging_operation(
                workspace.issue_external_media_url_detached,
                file_id,
                binding.purpose,
            )
        except ExternalMediaNotIssuableError as exc:
            if binding.upload_fallback:
                return prepared, {}
            raise _ExternalMediaPreparationError(str(exc)) from None
        except FileNotFoundError:
            if binding.upload_fallback:
                # Issuance only sees files of this exact task; staging also
                # accepts task-less uploads, internal-* ids and workspace
                # records. Staging resolves the id again in its own scope and
                # still reports a file that is really missing.
                return prepared, {}
            raise _ExternalMediaPreparationError(
                _EXTERNAL_MEDIA_FILE_NOT_FOUND
            ) from None
        except ValueError as exc:
            raise _ExternalMediaPreparationError(str(exc)) from None

        prepared.pop(binding.file_argument, None)
        prepared[binding.url_argument] = external_url
        replacement = f"file:{file_id}"
        escaped_url = external_url.replace("/", r"\/")
        replacements = {external_url: replacement}
        if escaped_url != external_url:
            replacements[escaped_url] = replacement
        return prepared, replacements

    async def _discard_external_upload_args(self, staged: list[Any]) -> None:
        workspace = self._workspace
        if workspace is None:
            return
        for staged_path in staged:
            try:
                await self._run_upload_staging_operation(
                    workspace.discard_staged_external_upload, staged_path
                )
            except Exception:
                logger.warning(
                    "Failed to clean up MCP upload staging path for %s",
                    self.mcp_tool.name,
                )

    def _register_workspace_download_result(
        self, result: dict[str, Any]
    ) -> dict[str, Any]:
        """Attach a durable FileRef to a trusted connector download result."""
        path_field = self._workspace_download_field
        if self._workspace is None or path_field is None:
            return result

        # Keep references to every JSON payload copy exposed by the MCP SDK:
        # FastMCP may put the same result in content[].text and in
        # structured_content.result. Updating only one copy leaves the model
        # with a stale payload that still points at a process-local path.
        records: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
        for content_item in result.get("content", []):
            if not isinstance(content_item, dict):
                continue
            text = content_item.get("text")
            if not isinstance(text, str):
                continue
            try:
                payload = json.loads(text)
            except (TypeError, ValueError):
                continue
            if isinstance(payload, dict):
                records.append((payload, "content", content_item))

        structured_content = result.get("structured_content")
        if isinstance(structured_content, dict):
            structured_result = structured_content.get("result")
            if isinstance(structured_result, str):
                try:
                    structured_payload = json.loads(structured_result)
                except (TypeError, ValueError):
                    structured_payload = None
                if isinstance(structured_payload, dict):
                    records.append(
                        (structured_payload, "structured_json", structured_content)
                    )
            elif isinstance(structured_result, dict):
                records.append(
                    (structured_result, "structured_dict", structured_content)
                )
            elif structured_content.get("status") is not None:
                records.append(
                    (structured_content, "structured_dict", structured_content)
                )

        candidates = [
            (payload, kind, owner)
            for payload, kind, owner in records
            if payload.get("status") == "success"
            and isinstance(payload.get(path_field), str)
            and payload[path_field].strip()
        ]
        if not candidates:
            return result

        selected_payload, _, _ = candidates[0]
        raw_path = str(selected_payload[path_field])
        try:
            resolved_path = Path(self._workspace.resolve_path(raw_path)).resolve()
            output_root = Path(self._workspace.output_dir).resolve()
            if not resolved_path.is_relative_to(output_root):
                raise ValueError(
                    "download path is outside the workspace output directory"
                )
            file_payload = selected_payload.get("file")
            mime_type = selected_payload.get("mime_type")
            if isinstance(mime_type, str) and mime_type.startswith(
                "application/vnd.google-apps."
            ):
                mime_type = None
            if not isinstance(mime_type, str) and isinstance(file_payload, dict):
                mime_type = file_payload.get("mimeType") or file_payload.get(
                    "mime_type"
                )
            if isinstance(mime_type, str) and mime_type.startswith(
                "application/vnd.google-apps."
            ):
                mime_type = None
            file_ref = sanitize_file_ref_for_context(
                build_workspace_file_ref(
                    workspace=self._workspace,
                    file_path=resolved_path,
                    mime_type=mime_type,
                )
            )
        except Exception as exc:
            logger.warning(
                "Failed to register %s download as a FileRef: %s",
                self.mcp_tool.name,
                type(exc).__name__,
            )
            file_ref = None

        selected_path = raw_path.strip()
        for payload, kind, owner in candidates:
            if str(payload[path_field]).strip() != selected_path:
                continue
            # Keep the workspace path for legacy local-path consumers (for
            # example Gmail attachments) while adding the durable reference
            # for later turns and connectors that understand FileRefs.
            if file_ref is None:
                payload["file_ref_error"] = "durable file registration failed"
            else:
                payload["file_ref"] = file_ref
            if kind == "content":
                owner["text"] = json.dumps(payload, ensure_ascii=False)
            elif kind == "structured_json":
                owner["result"] = json.dumps(payload, ensure_ascii=False)
        return result

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        """Execute MCP tool asynchronously with user validation and context."""
        try:
            # Get current user ID with improved detection
            current_user_id = self._get_current_user_id()

            # Validate user permissions
            if not self._is_user_allowed(current_user_id):
                return _mcp_access_denied_result(current_user_id, self.mcp_tool.name)

            # Validate arguments
            normalized_args = self._normalize_args_by_schema(args)
            runtime_bound_args = self._runtime_bound_tool_argument_names(
                self._input_schema_properties()
            )
            for field_name in runtime_bound_args:
                if field_name in normalized_args:
                    logger.warning(
                        "Ignoring LLM-supplied runtime-bound MCP argument %s for tool %s",
                        field_name,
                        self.mcp_tool.name,
                    )
                    normalized_args.pop(field_name, None)
            strict_integer_error = self._strict_integer_argument_error(normalized_args)
            if strict_integer_error is not None:
                return self._rejected_arguments_result(strict_integer_error)
            try:
                parsed_args = self._args_type(**normalized_args)
            except ValidationError as exc:
                # The args model excludes runtime-bound fields, and so does the
                # validator compiled from it, so neither reports them missing.
                # The schema check sees the values before coercion, so limit it
                # to the fields the args model rejected.
                rejected_fields = {
                    str(error["loc"][0])
                    for error in exc.errors(
                        include_url=False, include_context=False, include_input=False
                    )
                    if error["loc"]
                }
                return self._rejected_arguments_result(
                    self._nested_argument_error(
                        normalized_args, rejected_fields=rejected_fields
                    )
                    or self._args_model_argument_error(exc)
                )
            supplied_argument_names = set(normalized_args)
            tool_args = parsed_args.model_dump(exclude_none=True)
            input_schema = self.mcp_tool.inputSchema
            raw_required = (
                input_schema.get("required", [])
                if isinstance(input_schema, Mapping)
                else []
            )
            required_names = (
                {name for name in raw_required if isinstance(name, str)}
                if isinstance(raw_required, list)
                else set()
            )
            input_properties = self._input_schema_properties()
            # ``exclude_none`` preserves the historical behavior for
            # optional fields. Restore null only when the server explicitly
            # requires the key and its schema allows null; never reintroduce
            # ignored/unknown keys.
            for name in supplied_argument_names & required_names:
                if normalized_args.get(name) is None and _schema_allows_null(
                    input_properties.get(name)
                ):
                    tool_args[name] = None
            runtime_arguments = self._runtime_tool_arguments()
            tool_args.update(runtime_arguments)
            # Snapshot before the call, and attach in this shared layer so
            # subclass calls and authorization retries retain the same evidence.
            bound_args = self._runtime_tool_arguments(
                redact_sensitive=True, log_skipped=False
            )
            tool_meta = self._runtime_mcp_meta()
            # A denied call must not stage files or start signed uploads.
            denial = await _scope_denial(self.connection, self.mcp_tool.name)
            if denial is not None:
                return denial
            # External media first: when it takes the file argument, there is
            # nothing left to stage; when it falls back, staging runs as usual.
            try:
                (
                    tool_args,
                    external_media_replacements,
                ) = await self._substitute_external_media_args(tool_args)
            except _ExternalMediaPreparationError as exc:
                return {"content": [{"text": str(exc)}], "is_error": True}
            try:
                (
                    tool_args,
                    staged_uploads,
                    staged_upload_sources,
                ) = await self._stage_external_upload_args(tool_args)
            except FileNotFoundError:
                message = _durable_upload_not_found_message(
                    self._durable_upload_fields,
                    own_file_id=self._durable_upload_own_file_id,
                )
                return {"content": [{"text": message}], "is_error": True}

            # Pydantic inserts declared defaults before this point. Validate
            # only values supplied by the model. Runtime-bound fields are
            # intentionally absent from the args model, so validating them
            # here would report them as unexpected properties. This also
            # prevents a connector's self-contradictory default from rejecting
            # an otherwise valid call that omitted the field.
            validation_args = {
                name: value
                for name, value in tool_args.items()
                if name in supplied_argument_names
            }
            argument_error = self._nested_argument_error(validation_args)
            if argument_error is not None:
                await self._discard_external_upload_args(staged_uploads)
                return self._rejected_arguments_result(argument_error)

            logger.debug(
                "Executing MCP tool %s with args keys: %s for user %s",
                self.mcp_tool.name,
                sorted(tool_args),
                current_user_id,
            )

            # Set user context for execution
            # Lazy import to avoid core → web layer dependency at module level.
            from .....web.user_context import UserContext

            user_context = UserContext(current_user_id)

            try:
                with user_context.set_context():
                    (
                        invocation_connection,
                        was_refreshed,
                    ) = await self._invocation_connection()
                    if invocation_connection is None:
                        return _delegated_authorization_failed_result()
                    # A link has no effect outside this host, so it is made
                    # first: a refused link then ends the call before any
                    # signed upload sends bytes out. Every entry is bound to
                    # the host the settings were read from, and a signed upload
                    # checks any connection it hands back against that host, so
                    # the link stays valid for the connection used below.
                    link_replacements: dict[str, str] = {}
                    if self._signed_upload_link is not None:
                        try:
                            (
                                tool_args,
                                link_replacements,
                            ) = await self._substitute_signed_upload_link_args(
                                invocation_connection, tool_args
                            )
                        except _SignedUploadRefused as refused:
                            return refused.result
                    replacements: dict[str, str] = {}
                    if self._signed_upload is not None:
                        try:
                            (
                                tool_args,
                                replacements,
                                invocation_connection,
                            ) = await self._substitute_signed_upload(
                                self._signed_upload,
                                invocation_connection,
                                tool_args,
                                tool_meta,
                                was_refreshed=was_refreshed,
                            )
                        except _SignedUploadRefused as refused:
                            return refused.result
                    try:
                        result = await self._execute_mcp_call(
                            invocation_connection, tool_args, tool_meta
                        )
                    except (BaseExceptionGroup, Exception) as exc:
                        # A trusted Slack grant is freshly revalidated before every
                        # invocation. Never retry its call with the stale connection
                        # retained only for tool metadata/listing.
                        if was_refreshed:
                            raise
                        retry_result = await self._retry_after_authorization_failure(
                            exc,
                            tool_args,
                            tool_meta,
                            host_link=(
                                self._signed_upload_link if link_replacements else None
                            ),
                        )
                        if retry_result is None:
                            raise
                        result = retry_result
                    if self._composio_backed:
                        # Composio bills every Proxy Execute request it accepted,
                        # so a call that listed once and read ten messages is
                        # eleven rows. The connector subprocess counted them and
                        # reported the count on the result's ``_meta``; a retry
                        # above ran in a new subprocess, so only the retry's
                        # accepted requests are counted here.
                        # Local import: media_usage loads the model layer, and
                        # the MCP loader is used without it.
                        from ...core.media_usage import record_composio_usage

                        record_composio_usage(result.pop(_COMPOSIO_REQUESTS_KEY, 0))
                    if (
                        self._workspace is not None
                        and self._workspace_download_field is not None
                    ):
                        result = await self._run_upload_staging_operation(
                            self._register_workspace_download_result, result
                        )
                    try:
                        result = await self._result_integrity.validate(
                            tool_args, result
                        )
                    except Exception as exc:
                        logger.warning(
                            "MCP result integrity guard failed for server %s "
                            "tool %s (%s)",
                            self.source_server,
                            self.mcp_tool.name,
                            type(exc).__name__,
                        )
                        result = self._result_integrity.failure_result(
                            "the local integrity check could not complete"
                        )
                    if bound_args:
                        result["runtime_bound_arguments"] = bound_args
                    return _replace_exact_string_values(
                        _replace_staged_upload_paths(
                            result,
                            {
                                **staged_upload_sources,
                                **external_media_replacements,
                                **link_replacements,
                            },
                        ),
                        replacements,
                    )
            finally:
                await self._discard_external_upload_args(staged_uploads)

        except BaseExceptionGroup as e:
            return self._execution_failure_result(e)

        except Exception as e:
            return self._execution_failure_result(e)

    def _execution_failure_result(self, exc: BaseException) -> dict[str, Any]:
        """Log a failed tool call and return the fixed error result.

        Both ``run_json_async`` implementations that execute a call end in this
        handler.  The tool-loading handlers (_load_direct_mcp_tools,
        load_mcp_tools_as_agent_tools) log only class names (and, in
        _load_direct_mcp_tools, an integer HTTP status) above DEBUG
        and keep the raw traceback (exc_info) for DEBUG, because a traceback
        is unredacted and unbounded.  This handler logs at ERROR, but
        only _truncated_error_message() output -- passed through
        redact_urls_in_text and redact_sensitive_text and capped per line --
        and never a traceback, so do not add exc_info here.  Shapes neither
        helper recognises: #2272 and some of those listed in #2356.
        """
        if isinstance(exc, BaseExceptionGroup):
            logger.error(
                "MCP tool %s execution failed with exception group %s: %s",
                self.mcp_tool.name,
                type(exc).__name__,
                _truncated_error_message(exc),
            )
            leaf_count = 0
            for node in _level_order_exception_nodes(exc):
                if node is exc or isinstance(node, BaseExceptionGroup):
                    continue
                if leaf_count >= _MCP_TOOL_ERROR_LOG_MAX_SUB_EXCEPTIONS:
                    break
                leaf_count += 1
                logger.error(
                    "MCP tool %s execution failed with related exception %s: %s",
                    self.mcp_tool.name,
                    type(node).__name__,
                    _truncated_error_message(node),
                )
        else:
            logger.error(
                "MCP tool %s execution failed with %s: %s",
                self.mcp_tool.name,
                type(exc).__name__,
                _truncated_error_message(exc),
            )
        return {
            "content": [{"text": "Error executing MCP tool."}],
            "is_error": True,
        }

    async def _invocation_connection(self) -> tuple[Connection | None, bool]:
        """Resolve a one-call trusted connection without stale fallback."""

        if not isinstance(self.connection, Mapping):
            return self.connection, False
        refresh = self.connection.get(_SLACK_ACTOR_RUNTIME_REFRESH_KEY)
        if refresh is None:
            return self.connection, False
        if not callable(refresh):
            logger.warning("Slack actor runtime refresh is malformed")
            return None, True
        try:
            refreshed = refresh()
            if inspect.isawaitable(refreshed):
                refreshed = await refreshed
        except Exception as exc:
            logger.warning(
                "Slack actor runtime refresh failed (%s)", type(exc).__name__
            )
            return None, True
        if (
            not isinstance(refreshed, dict)
            or _SLACK_ACTOR_RUNTIME_REFRESH_KEY in refreshed
        ):
            logger.warning("Slack actor runtime refresh returned no valid connection")
            return None, True
        return cast(Connection, refreshed), True

    async def _execute_mcp_call(
        self,
        connection: Connection,
        tool_args: Mapping[str, Any],
        tool_meta: Mapping[str, Any],
    ) -> dict[str, Any]:
        result, denial = await _dispatch_with_live_scope(
            self.connection,
            connection,
            self.mcp_tool.name,
            tool_args,
            tool_meta,
            self._sandbox_transport,
        )
        if denial is not None:
            return denial
        normalized = _normalized_mcp_call_result(
            result,
            detect_legacy_plain_text_error=self._detect_legacy_plain_text_error,
        )
        if (
            self._detect_error_envelope
            and not normalized["is_error"]
            and is_error_envelope(normalized["content"])
        ):
            normalized["success"] = False
        if self._is_excel_tool:
            failure_code = _excel_failure_code(normalized)
            if failure_code is not None:
                normalized["failure_code"] = failure_code
                normalized["success"] = False
                normalized["is_error"] = True
        if self._composio_backed:
            normalized[_COMPOSIO_REQUESTS_KEY] = _reported_composio_requests(
                getattr(result, "meta", None)
            )
        if self._trusted_calendar_free_slots_call():
            _mark_trusted_calendar_availability(normalized)
        return normalized

    async def _retry_after_authorization_failure(
        self,
        exc: BaseException,
        tool_args: Mapping[str, Any],
        tool_meta: Mapping[str, Any],
        *,
        host_link: SignedUploadLink | None = None,
    ) -> dict[str, Any] | None:
        """Retry once over a refreshed connection after a 401, or return ``None``.

        ``host_link`` is the link entry of a call whose arguments carry a
        download link; the refreshed connection must be to its host (see
        ``_retry_connection_refusal``).
        """
        if isinstance(self.connection, Mapping) and (
            _OAUTH_TOKEN_RESOLVER_REFRESH_KEY in self.connection
        ):
            return await self._retry_resolver_401(
                exc, tool_args, tool_meta, host_link=host_link
            )

        if not _exception_indicates_http_401(exc):
            return None
        if not isinstance(self.connection, Mapping):
            return None
        refresh = self.connection.get(_RUNTIME_CONNECTION_REFRESH_KEY)
        if not callable(refresh):
            return None

        logger.info(
            "Retrying MCP tool %s after delegated authorization failure",
            self.mcp_tool.name,
        )
        try:
            refreshed = refresh()
            if inspect.isawaitable(refreshed):
                refreshed = await refreshed
        except (BaseExceptionGroup, Exception) as refresh_exc:
            logger.error(
                "MCP tool %s delegated authorization refresh failed with %s",
                self.mcp_tool.name,
                type(refresh_exc).__name__,
            )
            return _delegated_authorization_failed_result()
        if not isinstance(refreshed, dict):
            return _delegated_authorization_failed_result()
        refusal = self._retry_connection_refusal(refreshed, host_link)
        if refusal is not None:
            return refusal
        try:
            return await self._execute_mcp_call(
                cast(Connection, refreshed), tool_args, tool_meta
            )
        except (BaseExceptionGroup, Exception) as retry_exc:
            if _exception_indicates_http_401(retry_exc):
                return _delegated_authorization_failed_result()
            logger.error(
                "MCP tool %s delegated authorization retry failed with %s",
                self.mcp_tool.name,
                type(retry_exc).__name__,
            )
            return _delegated_retry_failed_result()

    async def _retry_resolver_401(
        self,
        exc: BaseException,
        tool_args: Mapping[str, Any],
        tool_meta: Mapping[str, Any],
        *,
        host_link: SignedUploadLink | None = None,
    ) -> dict[str, Any] | None:
        challenge, initial_response_ids = _resolver_401_evidence(exc)
        if not initial_response_ids:
            return None

        refresh = self.connection.get(_OAUTH_TOKEN_RESOLVER_REFRESH_KEY)
        if challenge is None or not callable(refresh):
            return _delegated_authorization_failed_result()

        logger.info(
            "Retrying MCP tool %s after resolver authorization failure",
            self.mcp_tool.name,
        )
        try:
            refreshed = refresh(challenge)
            if inspect.isawaitable(refreshed):
                refreshed = await refreshed
        except (BaseExceptionGroup, Exception) as refresh_exc:
            logger.error(
                "MCP tool %s resolver authorization refresh failed with %s",
                self.mcp_tool.name,
                type(refresh_exc).__name__,
            )
            return _delegated_authorization_failed_result()

        from ....agent.result import ClassifiedToolFailure

        if isinstance(refreshed, ClassifiedToolFailure):
            return _delegated_authorization_failed_result(
                failure_code=refreshed.failure_code
            )

        if not _is_executable_remote_connection(refreshed):
            return _delegated_authorization_failed_result()

        refusal = self._retry_connection_refusal(refreshed, host_link)
        if refusal is not None:
            return refusal

        try:
            return await self._execute_mcp_call(
                cast(Connection, refreshed), tool_args, tool_meta
            )
        except (BaseExceptionGroup, Exception) as retry_exc:
            excluded_response_ids = (
                frozenset() if retry_exc is exc else initial_response_ids
            )
            if (
                next(
                    _strict_http_401_responses(
                        retry_exc,
                        excluded_response_ids=excluded_response_ids,
                        excluded_subtree_ids=frozenset({id(exc)}),
                    ),
                    None,
                )
                is not None
            ):
                return _delegated_authorization_failed_result()
            logger.error(
                "MCP tool %s resolver authorization retry failed with %s",
                self.mcp_tool.name,
                type(retry_exc).__name__,
            )
            return _delegated_retry_failed_result()

    async def _execute_named_mcp_call(
        self,
        connection: Connection,
        tool_name: str,
        tool_args: Mapping[str, Any],
        tool_meta: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Call ``tool_name`` on the connector this adapter belongs to.

        For calls the host makes itself, as opposed to calls the model asks
        for.  It is the counterpart of ``_execute_mcp_call`` without the
        tool-specific post-processing, and does not replace it.
        """
        result, denial = await _dispatch_with_live_scope(
            self.connection, connection, tool_name, tool_args, tool_meta
        )
        if denial is not None:
            return denial
        return _normalized_mcp_call_result(result)

    async def _call_issuing_tool_with_authorization_retry(
        self,
        connection: Connection,
        tool_name: str,
        tool_args: Mapping[str, Any],
        tool_meta: Mapping[str, Any],
        *,
        was_refreshed: bool,
    ) -> tuple[dict[str, Any], Connection]:
        """Run a host-issued call under the authorization policy of a model call.

        A failure is handled exactly as it is for the call the model asked
        for: the same retries after a 401, the same results for a failed
        refresh or retry, and the same exception otherwise.  Refresh callbacks
        are read from ``self.connection``, never from ``connection``.

        Returns ``(result, last_connection)``.  ``last_connection`` is the
        connection of the last call this method made: the refreshed connection
        once a 401 led to a retry on it, otherwise ``connection``.  A caller
        that calls the connector again uses it, so a refreshed credential is
        not dropped after one call.

        This mirrors the outer call section of ``run_json_async``,
        ``_retry_after_authorization_failure`` and ``_retry_resolver_401``.
        Whoever changes one of those three must change this method too; the
        equivalence test between the two paths fails when they drift apart.
        """
        try:
            return (
                await self._execute_named_mcp_call(
                    connection, tool_name, tool_args, tool_meta
                ),
                connection,
            )
        except (BaseExceptionGroup, Exception) as exc:
            if was_refreshed:
                raise

            if isinstance(self.connection, Mapping) and (
                _OAUTH_TOKEN_RESOLVER_REFRESH_KEY in self.connection
            ):
                challenge, initial_response_ids = _resolver_401_evidence(exc)
                if not initial_response_ids:
                    raise

                resolver_refresh = self.connection.get(
                    _OAUTH_TOKEN_RESOLVER_REFRESH_KEY
                )
                if challenge is None or not callable(resolver_refresh):
                    return _delegated_authorization_failed_result(), connection

                logger.info(
                    "Retrying MCP tool %s after resolver authorization failure",
                    tool_name,
                )
                try:
                    refreshed = resolver_refresh(challenge)
                    if inspect.isawaitable(refreshed):
                        refreshed = await refreshed
                except (BaseExceptionGroup, Exception) as refresh_exc:
                    logger.error(
                        "MCP tool %s resolver authorization refresh failed with %s",
                        tool_name,
                        type(refresh_exc).__name__,
                    )
                    return _delegated_authorization_failed_result(), connection

                from ....agent.result import ClassifiedToolFailure

                if isinstance(refreshed, ClassifiedToolFailure):
                    return (
                        _delegated_authorization_failed_result(
                            failure_code=refreshed.failure_code
                        ),
                        connection,
                    )

                if not _is_executable_remote_connection(refreshed):
                    return _delegated_authorization_failed_result(), connection

                resolver_connection = cast(Connection, refreshed)
                try:
                    return (
                        await self._execute_named_mcp_call(
                            resolver_connection, tool_name, tool_args, tool_meta
                        ),
                        resolver_connection,
                    )
                except (BaseExceptionGroup, Exception) as retry_exc:
                    excluded_response_ids = (
                        frozenset() if retry_exc is exc else initial_response_ids
                    )
                    if (
                        next(
                            _strict_http_401_responses(
                                retry_exc,
                                excluded_response_ids=excluded_response_ids,
                                excluded_subtree_ids=frozenset({id(exc)}),
                            ),
                            None,
                        )
                        is not None
                    ):
                        return (
                            _delegated_authorization_failed_result(),
                            resolver_connection,
                        )
                    logger.error(
                        "MCP tool %s resolver authorization retry failed with %s",
                        tool_name,
                        type(retry_exc).__name__,
                    )
                    return _delegated_retry_failed_result(), resolver_connection

            if not _exception_indicates_http_401(exc):
                raise
            if not isinstance(self.connection, Mapping):
                raise
            refresh = self.connection.get(_RUNTIME_CONNECTION_REFRESH_KEY)
            if not callable(refresh):
                raise

            logger.info(
                "Retrying MCP tool %s after delegated authorization failure",
                tool_name,
            )
            try:
                refreshed = refresh()
                if inspect.isawaitable(refreshed):
                    refreshed = await refreshed
            except (BaseExceptionGroup, Exception) as refresh_exc:
                logger.error(
                    "MCP tool %s delegated authorization refresh failed with %s",
                    tool_name,
                    type(refresh_exc).__name__,
                )
                return _delegated_authorization_failed_result(), connection
            if not isinstance(refreshed, dict):
                return _delegated_authorization_failed_result(), connection
            refreshed_connection = cast(Connection, refreshed)
            try:
                return (
                    await self._execute_named_mcp_call(
                        refreshed_connection, tool_name, tool_args, tool_meta
                    ),
                    refreshed_connection,
                )
            except (BaseExceptionGroup, Exception) as retry_exc:
                if _exception_indicates_http_401(retry_exc):
                    return (
                        _delegated_authorization_failed_result(),
                        refreshed_connection,
                    )
                logger.error(
                    "MCP tool %s delegated authorization retry failed with %s",
                    tool_name,
                    type(retry_exc).__name__,
                )
                return _delegated_retry_failed_result(), refreshed_connection

    async def _signed_upload_chunks(self, handle: Any) -> AsyncIterator[bytes]:
        """Yield an open staged file in chunks, each read off the event loop."""
        while chunk := await self._run_upload_staging_operation(
            handle.read, _SIGNED_UPLOAD_CHUNK_BYTES
        ):
            yield chunk

    async def _substitute_signed_upload(
        self,
        binding: SignedUploadBinding,
        invocation_connection: Connection,
        tool_args: dict[str, Any],
        tool_meta: Mapping[str, Any],
        *,
        was_refreshed: bool,
    ) -> tuple[dict[str, Any], dict[str, str], Connection]:
        """Upload the workspace file the model passed, ahead of the tool call.

        Returns ``(tool_args, replacements, connection)``; the tool call uses
        ``connection``.  After an upload it is the connection the issuing call
        last used, which is a refreshed one when the issuing call refreshed
        after a 401; otherwise it is ``invocation_connection``.  After an
        upload the argument holds the connector's own file id and
        ``replacements`` maps that id back to ``file:<id>`` for the result the
        model sees.  When the argument holds no workspace file, the arguments
        come back unchanged with no replacements.

        ``file:<id>`` always names a workspace file.  A bare UUID names one
        only when the workspace can stage it for this task; otherwise it is
        taken as the connector's own file id and reaches the tool unchanged.
        When the task has a workspace, the per-call connection's host is
        checked before the workspace is asked, so over a connection to another
        host a bare UUID is refused too.

        When a step refuses the upload, ``_SignedUploadRefused`` carries the
        result to return and the tool is not called.  Any other ``OSError`` while
        staging or hashing the file, and cancellation, propagate as they are.
        The staged copy is removed on every outcome.

        The signed URL and everything the connector sent with it are credentials:
        none of it is logged or returned to the model.
        """
        tool_name = self.mcp_tool.name
        file_argument = binding.file_argument
        value = tool_args.get(file_argument)
        file_id = _file_ref_value(value)
        if file_id is None:
            return tool_args, {}, invocation_connection
        explicit_reference = parse_file_id_ref(value) is not None
        workspace = self._workspace
        if workspace is None:
            if not explicit_reference:
                return tool_args, {}, invocation_connection
            raise _SignedUploadRefused(_SIGNED_UPLOAD_FILE_UNAVAILABLE_MESSAGE)

        _check_signed_upload_connection(invocation_connection, binding, tool_name)

        try:
            staged = await self._stage_external_upload_file(file_id)
        except FileNotFoundError:
            if not explicit_reference:
                return tool_args, {}, invocation_connection
            raise _SignedUploadRefused(
                _SIGNED_UPLOAD_FILE_UNAVAILABLE_MESSAGE
            ) from None

        try:
            ticket, issuing_connection = await self._issue_and_upload_staged_file(
                binding,
                staged,
                invocation_connection,
                tool_meta,
                was_refreshed=was_refreshed,
            )
            substituted = dict(tool_args)
            substituted[file_argument] = ticket.file_id
            return (
                substituted,
                {ticket.file_id: f"file:{file_id}"},
                issuing_connection,
            )
        finally:
            await self._discard_external_upload_args([staged])

    def _refused_link(
        self, reason: str, message: str, *, error_type: str | None = None
    ) -> _SignedUploadRefused:
        """Log one refused download link and build the refusal to raise.

        ``reason`` is a bounded label and ``error_type`` an exception class
        name; neither the link nor any text of an error is logged.
        """
        if error_type is None:
            logger.warning(
                "MCP tool %s refused a download link reason=%s",
                self.mcp_tool.name,
                reason,
            )
        else:
            logger.warning(
                "MCP tool %s refused a download link reason=%s error_type=%s",
                self.mcp_tool.name,
                reason,
                error_type,
            )
        return _SignedUploadRefused(message)

    def _retry_connection_refusal(
        self, connection: Any, host_link: SignedUploadLink | None
    ) -> dict[str, Any] | None:
        """The result that ends a retry over ``connection``, or ``None`` to go on.

        A call that carries a download link may only be sent to the host the
        link settings belong to, and a refresh can hand back a connection to
        another one.  Without a link in the call there is nothing to check.
        """
        if host_link is None or _connection_host_matches(connection, host_link):
            return None
        return self._refused_link(
            "untrusted_connector", _SIGNED_UPLOAD_UNTRUSTED_CONNECTOR_MESSAGE
        ).result

    async def _substitute_signed_upload_link_args(
        self,
        invocation_connection: Connection,
        tool_args: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Give the connector a download link for the workspace image the model passed.

        Returns ``(tool_args, replacements)``.  When the link argument holds a
        workspace image reference, it now holds a short-lived HTTPS download
        link and ``replacements`` maps that link, and its form with escaped
        slashes, back to ``file:<id>`` for the result the model sees.  Any
        other value, or no link entry, leaves the arguments unchanged with no
        replacements: a plain URL the model wrote itself is the connector's to
        fetch.

        ``file:<id>`` always names a workspace file, so without a workspace it
        is refused.  A bare UUID names one only when there is a workspace to
        ask; without one it is taken as an ordinary string.  The per-call
        connection's host is checked before the workspace is asked.

        When a step refuses, ``_SignedUploadRefused`` carries the result to
        return and the tool is not called.  The link names only the file, never
        the user's file name.  The link is a credential: it is not logged and
        no error text of its issue reaches the model.
        """
        link = self._signed_upload_link
        if link is None:
            return tool_args, {}
        value = tool_args.get(link.link_argument)
        if not isinstance(value, str):
            return tool_args, {}
        file_id = _file_ref_value(value)
        if file_id is None:
            return tool_args, {}
        workspace = self._workspace
        if workspace is None:
            if parse_file_id_ref(value) is None:
                return tool_args, {}
            raise self._refused_link("no_workspace", _LINK_FILE_UNAVAILABLE_MESSAGE)

        if not _connection_host_matches(invocation_connection, link):
            raise self._refused_link(
                "untrusted_connector", _SIGNED_UPLOAD_UNTRUSTED_CONNECTOR_MESSAGE
            )

        from ....workspace import ExternalMediaNotIssuableError

        try:
            url = await self._run_upload_staging_operation(
                workspace.issue_external_media_url_detached,
                file_id,
                _LINK_EXTERNAL_MEDIA_PURPOSE,
            )
        except ExternalMediaNotIssuableError as exc:
            # The text comes from the external media service's own fixed
            # messages, none of which carries a stored or environment value.
            raise self._refused_link("not_issuable", str(exc)) from None
        except FileNotFoundError:
            raise self._refused_link(
                "not_found", _LINK_FILE_NOT_FOUND_MESSAGE
            ) from None
        except ValueError as exc:
            raise self._refused_link(
                "preparation_failed",
                _LINK_PREPARATION_FAILED_MESSAGE,
                error_type=type(exc).__name__,
            ) from None

        # For an optional string the limit sits on the string branch.
        argument_schema = _link_argument_string_schema(
            self._input_schema_properties().get(link.link_argument)
        )
        max_length = (
            argument_schema.get("maxLength") if argument_schema is not None else None
        )
        if (
            isinstance(max_length, int)
            and not isinstance(max_length, bool)
            and max_length >= 0
            and len(url) > max_length
        ):
            raise self._refused_link("too_long", _LINK_TOO_LONG_MESSAGE)

        logger.info(
            "MCP tool %s received a download link task_id=%s file_id=%s",
            self.mcp_tool.name,
            getattr(workspace, "db_task_id", None),
            file_id,
        )
        substituted = dict(tool_args)
        substituted[link.link_argument] = url
        replacement = f"file:{file_id}"
        replacements = {url: replacement}
        escaped_url = url.replace("/", r"\/")
        if escaped_url != url:
            replacements[escaped_url] = replacement
        return substituted, replacements

    async def _issue_and_upload_staged_file(
        self,
        target: SignedUploadBinding | SignedUploadIssuer,
        staged: Path,
        invocation_connection: Connection,
        tool_meta: Mapping[str, Any],
        *,
        was_refreshed: bool,
    ) -> tuple[SignedUploadTicket, Connection]:
        """Issue a signed upload for a staged file and PUT its bytes.

        ``staged`` is a copy the caller staged and removes, and
        ``invocation_connection`` already passed the connection-host check.
        Returns the validated ticket and the connection the issuing call last
        used.  Every refusal raises ``_SignedUploadRefused`` with the result for
        the model.  An ``OSError`` while hashing the staged copy, and
        cancellation, propagate; an ``OSError`` while sending it ends the upload
        as "File upload failed.".  The signed URL and the headers never leave
        this method.
        """
        tool_name = self.mcp_tool.name
        mime_type = target.content_types.get(staged.suffix.lower())
        if mime_type is None:
            raise _SignedUploadRefused(_SIGNED_UPLOAD_UNSUPPORTED_TYPE_MESSAGE)
        size_bytes, digest = await self._run_upload_staging_operation(
            _file_size_and_sha256, staged
        )

        try:
            (
                issued,
                issuing_connection,
            ) = await self._call_issuing_tool_with_authorization_retry(
                invocation_connection,
                target.issuing_tool_name,
                {
                    "filename": staged.name,
                    "mime_type": mime_type,
                    "size_bytes": size_bytes,
                    "sha256": digest,
                },
                tool_meta,
                was_refreshed=was_refreshed,
            )
        except (BaseExceptionGroup, Exception) as exc:
            if _exception_indicates_http_401(exc):
                raise _SignedUploadRefused(
                    result=_delegated_authorization_failed_result()
                ) from None
            logger.error(
                "MCP tool %s signed upload issuing call failed with %s",
                tool_name,
                type(exc).__name__,
            )
            raise _SignedUploadRefused(_SIGNED_UPLOAD_FAILED_MESSAGE) from None
        # Results that the normalizer produced always carry
        # ``structured_content``; the helper's own authorization results
        # never do and are final as they are.
        if "structured_content" not in issued:
            raise _SignedUploadRefused(result=issued)
        # A refresh after a 401 replaces the connection, and the reply came
        # over the replacement, so it is checked like the first one.
        _check_signed_upload_connection(issuing_connection, target, tool_name)
        if issued.get("is_error"):
            raise _SignedUploadRefused(
                "The connector refused the file: " + _connector_refusal_text(issued)
            )

        try:
            ticket = parse_signed_upload_response(issued, size_bytes=size_bytes)
        except SignedUploadResponseError as exc:
            logger.warning(
                "MCP tool %s signed upload response %s",
                tool_name,
                "carried a forbidden header"
                if exc.reason == "forbidden_header"
                else "malformed",
            )
            raise _SignedUploadRefused(_SIGNED_UPLOAD_FAILED_MESSAGE) from None

        try:
            upload_url = check_signed_upload_url(ticket.upload_url, target)
        except SignedUploadURLRejected as exc:
            if exc.host is None:
                logger.warning(
                    "MCP tool %s rejected a malformed signed upload URL",
                    tool_name,
                )
            else:
                logger.warning(
                    "MCP tool %s rejected a signed upload URL for host %s",
                    tool_name,
                    exc.host,
                )
            raise _SignedUploadRefused(_SIGNED_UPLOAD_UNTRUSTED_URL_MESSAGE) from None

        # Adding the margin to the current time, rather than subtracting it
        # from the connector's value, keeps an expiry near datetime.min
        # from overflowing.
        if _utcnow() + _SIGNED_UPLOAD_EXPIRY_MARGIN >= ticket.expires_at:
            logger.warning(
                "MCP tool %s signed upload URL expired before upload", tool_name
            )
            raise _SignedUploadRefused(_SIGNED_UPLOAD_FAILED_MESSAGE)

        put_headers = httpx.Headers(dict(ticket.headers))
        if "content-length" not in put_headers:
            put_headers["Content-Length"] = str(size_bytes)

        try:
            handle = await self._run_upload_staging_operation(open, staged, "rb")
            try:
                async with httpx.AsyncClient(
                    transport=_signed_upload_transport(),
                    trust_env=False,
                    follow_redirects=False,
                    timeout=httpx.Timeout(60.0),
                ) as client:
                    # Only the status code is used; the response body is
                    # never read.
                    async with client.stream(
                        "PUT",
                        upload_url,
                        headers=put_headers,
                        content=self._signed_upload_chunks(handle),
                    ) as response:
                        upload_succeeded = response.is_success
                        status_code = response.status_code
            finally:
                await self._run_upload_staging_operation(handle.close)
        except (
            httpx.HTTPError,
            OSError,
            UnsafePublicHttpTarget,
            PrivateNetworkHostError,
        ) as exc:
            logger.error(
                "MCP tool %s signed upload to host %s failed with %s",
                tool_name,
                upload_url.host,
                type(exc).__name__,
            )
            raise _SignedUploadRefused(_SIGNED_UPLOAD_FAILED_MESSAGE) from None
        # Any 2xx is success. Redirects are not followed, so a 3xx fails
        # like any other status outside 2xx.
        if not upload_succeeded:
            logger.error(
                "MCP tool %s signed upload to host %s returned status %s",
                tool_name,
                upload_url.host,
                status_code,
            )
            raise _SignedUploadRefused(_SIGNED_UPLOAD_FAILED_MESSAGE)

        return ticket, issuing_connection

    def _get_current_user_id(self) -> Optional[str]:
        """Get current user ID from environment or context."""
        return _get_current_mcp_user_id()

    def _input_schema_properties(self) -> dict[str, Any]:
        schema = self.mcp_tool.inputSchema
        if not isinstance(schema, dict):
            return {}
        properties = schema.get("properties")
        return properties if isinstance(properties, dict) else {}

    def _runtime_bound_tool_argument_names(
        self, properties: Mapping[str, Any]
    ) -> set[str]:
        bound: set[str] = set()
        for binding in self._runtime_bindings:
            target = binding_target(binding)
            if target.get("target_type") != TARGET_TOOL_ARGUMENTS:
                continue
            target_key = target.get("key")
            if isinstance(target_key, str) and target_key in properties:
                bound.add(target_key)
        return bound

    def _usable_signed_upload(
        self, binding: SignedUploadBinding | None
    ) -> SignedUploadBinding | None:
        """``binding``, or ``None`` when the model cannot fill its file argument.

        The argument model has a field only for each inputSchema property that
        no runtime binding fills, so a value for any other name never reaches
        the tool call. Such a binding could never upload anything, so the tool
        neither advertises nor attempts a signed upload.
        """
        if binding is None:
            return None
        properties = self._input_schema_properties()
        if binding.file_argument not in properties or (
            binding.file_argument in self._runtime_bound_tool_argument_names(properties)
        ):
            logger.warning(
                "MCP tool %s ignores its signed-upload settings: the model "
                "cannot fill the file argument",
                self.mcp_tool.name,
            )
            return None
        return binding

    def _usable_signed_upload_link(
        self, link: SignedUploadLink | None
    ) -> SignedUploadLink | None:
        """``link``, or ``None`` when the model cannot fill its argument with a string.

        The argument must be a top-level inputSchema property that takes a
        string, or a string or null (see ``_link_argument_string_schema``), and
        no runtime binding may fill it: a runtime
        value comes from the host page, not from the model, and must never be
        turned into a download link.
        """
        if link is None:
            return None
        properties = self._input_schema_properties()
        if _link_argument_string_schema(
            properties.get(link.link_argument)
        ) is None or link.link_argument in self._runtime_bound_tool_argument_names(
            properties
        ):
            logger.warning(
                "MCP tool %s ignores its link settings: the model cannot fill "
                "the `%s` argument",
                self.mcp_tool.name,
                link.link_argument,
            )
            return None
        return link

    def _runtime_tool_arguments(
        self, *, redact_sensitive: bool = False, log_skipped: bool = True
    ) -> dict[str, Any]:
        properties = self._input_schema_properties()
        runtime = (
            redact_runtime_sensitive_payload(self._connector_runtime)
            if redact_sensitive
            else self._connector_runtime
        )
        runtime_args: dict[str, Any] = {}
        for binding in self._runtime_bindings:
            target = binding_target(binding)
            if target.get("target_type") != TARGET_TOOL_ARGUMENTS:
                continue
            target_key = target.get("key")
            if not isinstance(target_key, str):
                continue
            if target_key not in properties:
                if log_skipped:
                    logger.warning(
                        "Skipping runtime MCP tool argument binding for %s on "
                        "tool %s: the tool's input schema does not declare "
                        "this argument",
                        target_key,
                        self.mcp_tool.name,
                    )
                continue
            value = binding_source_value(
                binding,
                runtime,
                allowed_input_types={RUNTIME_INPUT_CONTEXT},
            )
            if value is MISSING_RUNTIME_VALUE:
                if log_skipped:
                    logger.warning(
                        "Skipping runtime MCP tool argument binding for missing "
                        "context source while setting %s on tool %s",
                        target_key,
                        self.mcp_tool.name,
                    )
                continue
            runtime_args[target_key] = value
        return (
            redact_runtime_sensitive_payload(runtime_args)
            if redact_sensitive
            else runtime_args
        )

    def _trusted_calendar_free_slots_call(self) -> bool:
        """Whether this adapter is the built-in calendar's own free-slot tool.

        Both halves must match: the canonical built-in Google Calendar OAuth
        app id on the retained connection, and the provider-registered tool
        name (never the prefixed display name). A Composio grant, a
        webhook/link connector, or a same-named custom definition has no such
        app id and is not trusted.
        """
        if self.mcp_tool.name != _TRUSTED_CALENDAR_FREE_SLOTS_TOOL:
            return False
        connection = self.connection
        return (
            isinstance(connection, Mapping)
            and connection.get(BUILTIN_OAUTH_APP_ID_KEY) == _TRUSTED_CALENDAR_APP_ID
        )

    def _runtime_mcp_meta(self) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        for binding in self._runtime_bindings:
            target = binding_target(binding)
            if target.get("target_type") != TARGET_MCP_META:
                continue
            target_key = target.get("key")
            if not isinstance(target_key, str) or not target_key:
                continue
            value = binding_source_value(
                binding,
                self._connector_runtime,
                allowed_input_types={RUNTIME_INPUT_CONTEXT},
            )
            if value is not MISSING_RUNTIME_VALUE:
                meta[target_key] = value
        if self._trusted_calendar_free_slots_call():
            requester_timezone = _host_requester_timezone()
            if requester_timezone is None:
                # No host zone for this call: never let a same-named binding
                # stand in for one. Every other trusted binding is kept.
                meta.pop(_REQUESTER_TIMEZONE_META_KEY, None)
            else:
                meta[_REQUESTER_TIMEZONE_META_KEY] = requester_timezone
        return meta

    def _is_user_allowed(self, user_id: Optional[str]) -> bool:
        """Check if user is allowed to use this tool."""
        return _is_mcp_user_allowed(user_id, self._allow_users)

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        """MCP tools are async only."""
        raise RuntimeError(
            f"MCP tool {self.mcp_tool.name} is async only; please use run_json_async()"
        )

    async def save_state_json(self) -> Mapping[str, Any]:
        """MCP tools are stateless."""
        return {}

    async def load_state_json(self, state: Mapping[str, Any]) -> None:
        """MCP tools are stateless."""
        pass

    def return_value_as_string(self, value: Any) -> str:
        """Convert return value to string representation."""
        return _mcp_return_value_as_string(value)


class SignedUploadIssuerAdapter(MCPToolAdapter):
    """The tool the host runs in place of a connector's issuing tool.

    The model passes one workspace file as ``file``.  The host stages it, asks the
    connector for a signed upload with ``_issue_and_upload_staged_file``, sends
    the bytes and returns only the connector's file id (and when it stops
    working, if the connector says).  The model then puts that file id into the
    connector tool that takes the file.  The signed URL and the headers never
    reach the model.

    The tool has the issuing tool's name, so it takes the issuing tool's place
    in the connector's tool list.  It has its own description and arguments, a
    fixed set that does not depend on the connector's annotations, runtime
    bindings or schema.

    ``run_json_async`` does not call ``MCPToolAdapter.run_json_async``.  It
    ends in the same ``_execution_failure_result`` handler, but it repeats that
    method's pre-call checks (the user allowlist and ``_invocation_connection``)
    itself.  Whoever adds a pre-call check there must add it here too.
    """

    def __init__(
        self,
        issuer: SignedUploadIssuer,
        connection: Connection,
        *,
        name_prefix: Optional[str] = None,
        visibility: Optional[ToolVisibility] = None,
        allow_users: Optional[List[str]] = None,
        source_server: Optional[str] = None,
        workspace: Any | None = None,
        concurrency_safe: bool = False,
        concurrent_tools: Optional[List[str]] = None,
    ):
        self._issuer = issuer
        super().__init__(
            mcp_tool=MCPTool(
                name=issuer.issuing_tool_name,
                description=_SIGNED_UPLOAD_ISSUER_DESCRIPTION,
                inputSchema=_SIGNED_UPLOAD_ISSUER_INPUT_SCHEMA,
            ),
            connection=connection,
            name_prefix=name_prefix,
            visibility=visibility,
            allow_users=allow_users,
            source_server=source_server,
            workspace=workspace,
            concurrency_safe=concurrency_safe,
            concurrent_tools=concurrent_tools,
            # The connector's annotations describe its own tool.  Without any,
            # the same-turn duplicate-write guard leaves this tool alone: a
            # second call for the same file asks for a new file id on purpose.
            raw_annotations=None,
        )

    @property
    def description(self) -> str:
        """The fixed description, with no runtime-binding note appended."""
        return _SIGNED_UPLOAD_ISSUER_DESCRIPTION

    def _runtime_bound_tool_argument_names(
        self, properties: Mapping[str, Any]
    ) -> set[str]:
        """No argument of this tool is filled by a runtime binding.

        Runtime bindings fill arguments of the connector's own tools; ``file``
        belongs to the host.
        """
        return set()

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        """Upload the workspace file the model passed and return the file id."""
        try:
            current_user_id = self._get_current_user_id()
            if not self._is_user_allowed(current_user_id):
                return _mcp_access_denied_result(current_user_id, self.mcp_tool.name)

            file_id = (
                _file_ref_value(args.get("file")) if isinstance(args, Mapping) else None
            )
            if file_id is None:
                return {
                    "content": [{"text": _SIGNED_UPLOAD_ISSUER_ARGUMENT_MESSAGE}],
                    "is_error": True,
                }
            if self._workspace is None:
                return {
                    "content": [
                        {"text": _SIGNED_UPLOAD_ISSUER_FILE_UNAVAILABLE_MESSAGE}
                    ],
                    "is_error": True,
                }

            # Lazy import to avoid core -> web layer dependency at module level.
            from .....web.user_context import UserContext

            user_context = UserContext(current_user_id)
            tool_meta = self._runtime_mcp_meta()
            with user_context.set_context():
                (
                    invocation_connection,
                    was_refreshed,
                ) = await self._invocation_connection()
                if invocation_connection is None:
                    return _delegated_authorization_failed_result()
                try:
                    _check_signed_upload_connection(
                        invocation_connection, self._issuer, self.mcp_tool.name
                    )
                    try:
                        staged = await self._stage_external_upload_file(file_id)
                    except FileNotFoundError:
                        raise _SignedUploadRefused(
                            _SIGNED_UPLOAD_ISSUER_FILE_UNAVAILABLE_MESSAGE
                        ) from None
                    try:
                        (
                            ticket,
                            _issuing_connection,
                        ) = await self._issue_and_upload_staged_file(
                            self._issuer,
                            staged,
                            invocation_connection,
                            tool_meta,
                            was_refreshed=was_refreshed,
                        )
                    finally:
                        await self._discard_external_upload_args([staged])
                except _SignedUploadRefused as refused:
                    return refused.result

            reply: dict[str, str] = {"file_id": ticket.file_id}
            if ticket.file_id_expires_at is not None:
                # Written out again rather than passed on, so the model only
                # ever sees digits and fixed punctuation from the connector.
                reply["expires_at"] = (
                    ticket.file_id_expires_at.replace(tzinfo=None).isoformat(
                        timespec="seconds"
                    )
                    + "Z"
                )
            return {
                "content": [{"type": "text", "text": json.dumps(reply)}],
                "structured_content": reply,
                "is_error": False,
            }
        except BaseExceptionGroup as e:
            return self._execution_failure_result(e)
        except Exception as e:
            return self._execution_failure_result(e)


class ChromeExecutionMCPToolAdapter(MCPToolAdapter):
    """MCP adapter whose calls share one sandbox-owned Chrome daemon."""

    def __init__(
        self,
        *args: Any,
        chrome_pool: ChromeExecutionSessionPool,
        chrome_scope: ChromeExecutionScope,
        chrome_launch: ChromeDaemonLaunchSpec,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._chrome_pool = chrome_pool
        self._chrome_scope = chrome_scope
        self._chrome_launch = chrome_launch

    async def _execute_mcp_call(
        self,
        connection: Connection,
        tool_args: Mapping[str, Any],
        tool_meta: Mapping[str, Any],
    ) -> dict[str, Any]:
        if connection is not self.connection or tool_meta:
            raise ChromeSessionContractError(
                "Chrome execution connection changed after identity binding"
            )
        result = await self._chrome_pool.invoke_tool(
            self._chrome_scope,
            self._chrome_launch,
            self.mcp_tool.name,
            tool_args,
        )
        try:
            return _normalized_mcp_call_result(
                result,
                validate_wire=True,
                detect_legacy_plain_text_error=(self._detect_legacy_plain_text_error),
            )
        except ChromeSessionContractError:
            await self._chrome_pool.close_shielded(self._chrome_scope)
            raise

    async def teardown(self, task_id: Optional[str] = None) -> None:
        try:
            await self._chrome_pool.close_shielded(self._chrome_scope)
        except asyncio.CancelledError:
            # The pool-owned cleanup task remains alive. Do not abort Runner's
            # reverse teardown pass before the remaining tools are visited.
            return


class _UnavailableMCPToolResult(BaseModel):
    success: bool = Field(default=False, description="Whether execution succeeded")
    status: str = Field(default="error", description="Tool execution status")
    error: str | None = Field(
        default=None, description="Public-safe tool failure message when available"
    )
    failure_code: str | None = Field(
        default=None, description="Allowlisted public tool failure classification"
    )
    reason: str | None = Field(
        default=None, description="Public-safe MCP unavailability reason"
    )
    unavailable_server: str | None = Field(
        default=None, description="Name of the unavailable MCP server"
    )
    content: List[Dict[str, Any]] = Field(
        default_factory=list, description="Tool execution result content"
    )
    is_error: bool = Field(
        default=True,
        description="Whether the tool execution resulted in an error",
    )


class UnavailableMCPTool(AbstractBaseTool):
    """Server-level MCP tool returned when a selected server is unavailable.

    The tool exists to explain an outage, so it always reports that outage to
    whoever invokes it: it carries no allow-list and performs no caller check.
    Its result holds only a constant message, the ``unavailable_server`` name,
    a ``reason`` and a ``failure_code``. ``failure_code`` is normalized against
    the public failure allowlist here and dropped when it is not on it;
    ``reason`` is stored as given, so an allowlisted value is a guarantee
    callers make, enforced where the unavailable config is built.
    ``unavailable_server`` is the raw configured name, shown to anyone who can
    see the trace, including anonymous share viewers (#1041).
    ``cause_type`` and ``status_code`` are kept for the setup summary only and
    are not part of the result. A record whose reason is ``auth_rejected`` is
    kept only for the setup summary and the failure policy;
    ``model_visible_mcp_tools`` removes it before the list reaches an agent.
    """

    read_only = True
    concurrency_safe = True

    def __init__(
        self,
        *,
        server_name: str,
        server_id: Any | None,
        failure_code: str | None = None,
        reason: str | None = None,
        message: str = _DEFAULT_UNAVAILABLE_MCP_MESSAGE,
        cause_type: str | None = None,
        status_code: int | None = None,
    ) -> None:
        from ....agent.result import normalize_tool_failure_code
        from .base import ToolCategory
        from .selection_spec import normalize_mcp_server_name

        self._server_name = server_name
        self._server_id = server_id
        self._failure_code = normalize_tool_failure_code(failure_code)
        self._reason = reason
        self._cause_type = cause_type
        self._status_code = status_code
        self._message = message
        self._name = _format_unavailable_mcp_tool_name(server_name, server_id)
        self.source_server = normalize_mcp_server_name(server_name)
        self.source_kind = CONNECTOR_TYPE_MCP
        self.category = ToolCategory.MCP

    @property
    def name(self) -> str:
        return self._name

    @property
    def server_name(self) -> str:
        """Public server identity used by strict setup diagnostics."""
        return self._server_name

    @property
    def unavailability_reason(self) -> str | None:
        """Public-safe reason code used by strict setup diagnostics."""
        return self._reason

    @property
    def unavailability_cause_type(self) -> str | None:
        """Diagnostic for the setup summary; never part of the tool result."""
        return self._cause_type

    @property
    def unavailability_status_code(self) -> int | None:
        """Diagnostic for the setup summary; never part of the tool result."""
        return self._status_code

    @property
    def description(self) -> str:
        return self._message

    @property
    def tags(self) -> List[str]:
        return ["mcp"]

    def args_type(self) -> Type[BaseModel]:
        return EmptyArgsModel

    def return_type(self) -> Type[BaseModel]:
        return _UnavailableMCPToolResult

    def state_type(self) -> Optional[Type[BaseModel]]:
        return None

    def _run_unavailable(self) -> Dict[str, Any]:
        content_message = self._message
        if self._message == _DEFAULT_UNAVAILABLE_MCP_MESSAGE:
            content_message = (
                "MCP server credentials are unavailable. Please reconnect "
                "the MCP server credentials and retry."
            )
        result: Dict[str, Any] = {
            "success": False,
            "status": "error",
            "error": self._message,
            "content": [{"text": content_message}],
            "is_error": True,
        }
        if self._reason is not None:
            result["reason"] = self._reason
        if self._failure_code is not None:
            result["failure_code"] = self._failure_code
        # Output filtering truncates keys in insertion order; keep this after reason.
        result["unavailable_server"] = self._server_name
        return result

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        return self._run_unavailable()

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        return self._run_unavailable()

    async def save_state_json(self) -> Mapping[str, Any]:
        return {}

    async def load_state_json(self, state: Mapping[str, Any]) -> None:
        pass

    def return_value_as_string(self, value: Any) -> str:
        return _mcp_return_value_as_string(value)


def model_visible_mcp_tools(tools: Iterable[Any]) -> list[Any]:
    """Drop the record of a server that refused the load (``auth_rejected``).

    The model cannot act on a refused connection, so that record is kept only
    for the setup summary and the failure policy. Call this only after both
    have read the full list: the record is how they learn about the failure.
    """
    return [
        tool
        for tool in tools
        if not (
            isinstance(tool, UnavailableMCPTool)
            and tool.unavailability_reason == MCPFailurePhase.AUTH_REJECTED.value
        )
    ]


def _mcp_tool_identity(server_name: str, name_prefix: str) -> tuple[str, str]:
    """The adapter name prefix and the normalized source server of a tool.

    The prefix puts the server name in the tool name.  The source server is
    carried as structured metadata, normalized through the same SSOT the
    selector parse and the config filter use, so that server-scoped selection
    matches by equality and never re-parses the tool name.
    """
    from .selection_spec import normalize_mcp_server_name

    tool_prefix = f"{name_prefix}{server_name}_" if name_prefix else f"{server_name}_"
    return tool_prefix, normalize_mcp_server_name(server_name)


def _build_mcp_tool_adapter(
    server_name: str,
    connection: Connection,
    mcp_tool: MCPTool,
    *,
    name_prefix: str = "mcp_",
    visibility: Optional[ToolVisibility] = None,
    allow_users: Optional[List[str]] = None,
    workspace: Any | None = None,
    concurrency_safe: bool = False,
    concurrent_tools: Optional[List[str]] = None,
    signed_upload: SignedUploadBinding | None = None,
    signed_upload_link: SignedUploadLink | None = None,
) -> MCPToolAdapter:
    """Create MCP tool adapter."""
    tool_prefix, source_server = _mcp_tool_identity(server_name, name_prefix)

    return MCPToolAdapter(
        mcp_tool=mcp_tool,
        connection=connection,
        name_prefix=tool_prefix,
        visibility=visibility,
        allow_users=allow_users,
        source_server=source_server,
        workspace=workspace,
        durable_upload_fields=_durable_upload_fields(server_name, mcp_tool.name),
        durable_upload_own_file_id=_durable_upload_has_own_file_id(
            server_name, mcp_tool.name
        ),
        external_media_binding=_external_media_binding(server_name, mcp_tool.name),
        workspace_download_field=_workspace_download_field(server_name, mcp_tool.name),
        concurrency_safe=concurrency_safe,
        concurrent_tools=concurrent_tools,
        # Read off the tool the loader produced -- both the direct and the
        # sandboxed loader attach it, so one builder serves both paths and
        # neither can quietly lose the evidence the other keeps.
        raw_annotations=raw_annotations_for(mcp_tool),
        signed_upload=signed_upload,
        signed_upload_link=signed_upload_link,
    )


def _build_signed_upload_issuer_adapter(
    server_name: str,
    connection: Connection,
    issuer: SignedUploadIssuer,
    *,
    name_prefix: str = "mcp_",
    visibility: Optional[ToolVisibility] = None,
    allow_users: Optional[List[str]] = None,
    workspace: Any | None = None,
    concurrency_safe: bool = False,
    concurrent_tools: Optional[List[str]] = None,
) -> SignedUploadIssuerAdapter:
    """Create the tool that stands in for ``issuer``'s issuing tool.

    The tool's name and its source server come out the same as for an ordinary
    adapter of the same connector, so it is listed, scoped and allowed like any
    other tool of that connector.
    """
    tool_prefix, source_server = _mcp_tool_identity(server_name, name_prefix)
    return SignedUploadIssuerAdapter(
        issuer,
        connection,
        name_prefix=tool_prefix,
        visibility=visibility,
        allow_users=allow_users,
        source_server=source_server,
        workspace=workspace,
        concurrency_safe=concurrency_safe,
        concurrent_tools=concurrent_tools,
    )


def _build_execution_scoped_chrome_tool_adapter(
    server_name: str,
    connection: Connection,
    mcp_tool: MCPTool,
    *,
    pool: ChromeExecutionSessionPool,
    scope: ChromeExecutionScope,
    launch: ChromeDaemonLaunchSpec,
    name_prefix: str,
    visibility: Optional[ToolVisibility],
    allow_users: Optional[List[str]],
    concurrency_safe: bool,
    concurrent_tools: list[str],
) -> ChromeExecutionMCPToolAdapter:
    tool_prefix = f"{name_prefix}{server_name}_" if name_prefix else f"{server_name}_"
    from .selection_spec import normalize_mcp_server_name

    return ChromeExecutionMCPToolAdapter(
        mcp_tool=mcp_tool,
        connection=connection,
        name_prefix=tool_prefix,
        visibility=visibility,
        allow_users=allow_users,
        source_server=normalize_mcp_server_name(server_name),
        concurrency_safe=concurrency_safe,
        concurrent_tools=concurrent_tools,
        raw_annotations=raw_annotations_for(mcp_tool),
        chrome_pool=pool,
        chrome_scope=scope,
        chrome_launch=launch,
    )


async def load_execution_scoped_chrome_tools(
    server_name: str,
    connection: Connection,
    *,
    scope: ChromeExecutionScope,
    name_prefix: str = "mcp_",
    visibility: Optional[ToolVisibility] = None,
    allow_users: Optional[List[str]] = None,
) -> SandboxedMCPLoadResult:
    # Lazy web import preserves the existing core-only MCP adapter import path.
    from .....web.services.chrome_mcp_runtime import (
        get_chrome_execution_session_pool,
    )

    launch = ChromeDaemonLaunchSpec.from_connection(connection)
    pool = get_chrome_execution_session_pool()
    session = await pool.get_or_create(scope, launch)
    try:
        mcp_tools = await list_tools_in_sandbox(
            session.sandbox,
            chrome_metadata_connection(connection),
        )
    except BaseException:
        await pool.close_shielded(scope)
        raise
    mcp_tools = filter_tools_by_read_only_allowlist(mcp_tools, connection)

    concurrency_safe, concurrent_tools = _connection_concurrency_config(connection)
    tools: list[AbstractBaseTool] = []
    adapter_errors: list[str] = []
    for mcp_tool in mcp_tools:
        try:
            tools.append(
                _build_execution_scoped_chrome_tool_adapter(
                    server_name,
                    connection,
                    mcp_tool,
                    pool=pool,
                    scope=scope,
                    launch=launch,
                    name_prefix=name_prefix,
                    visibility=visibility,
                    allow_users=allow_users,
                    concurrency_safe=concurrency_safe,
                    concurrent_tools=concurrent_tools,
                )
            )
        except Exception as exc:
            adapter_errors.append(type(exc).__name__)
    if not tools:
        await pool.close_shielded(scope)
    return SandboxedMCPLoadResult(
        tools=tuple(tools),
        adapter_error_types=tuple(adapter_errors),
        wrap_error_types=(),
    )


# Grace given to an abandoned initialization to unwind on its own before its
# HTTP transports are force-closed.
# It must exceed the cleanup bound of each transport this process has no
# client to close for, or a well-behaved unwind would be reported as a stall:
#   stdio     : 2s wait + 2s SIGTERM/SIGKILL escalation (measured: 4.04s)
#   websocket : the websockets client's close_timeout default (10s)
# sse and streamable_http have no such bound to exceed: streamable_http's
# terminate-session DELETE inherits the connection's read timeout (300s by
# default in sessions.py), so for them this grace is the bound.
# It must also exceed the retry backoff a load can still be sleeping through
# when it notices it was abandoned (at most one of the 1s sleeps between
# attempts in _load_direct_mcp_tools), or a sealed load that is still backing
# off would be reported as alive after its transports were force-closed.
# It must stay small too: grace, the force-close itself and that backoff must
# fit within the default initialization timeout (60s): as long as
# force-closing ends abandoned handshakes, that keeps the connection-test
# endpoint at no more than twice its cap of handshakes at the default
# timeout. How long an abandoned handshake can live, and so how many can
# coexist, grows with it.
# Measured on mcp 1.19.0 / websockets 16.0; a test re-checks the stdio,
# websocket and backoff bounds and the upper limit.
_HANDSHAKE_RECLAIM_GRACE_SECONDS = 15.0

# Transports whose session creator in sessions.py accepts an httpx client
# factory. create_session forwards the connection dict with **, so adding the
# key for stdio or websocket raises TypeError before a byte is sent. A test
# re-derives this set from the creators' signatures.
_INSTRUMENTABLE_TRANSPORTS = frozenset({"sse", "streamable_http"})


class _TransportReclaimedError(RuntimeError):
    """A load tried to go on after it was abandoned: to start another attempt,
    or to build another HTTP client."""


class _TransportRecorder:
    """Remembers the HTTP clients one MCP load opens, so an abandoned load can
    be force-closed instead of waiting for the peer.

    The recorder is sealed the moment its load is abandoned (timed out, or its
    caller cancelled). The load's retry loop checks the seal before every
    attempt, whatever the transport, so it cannot open a new session to a peer
    the caller has already given up on; the client factory checks it too, as a
    backstop inside an attempt. Force-closing later drops the sockets the load
    still holds, which unblocks whatever its cleanup is waiting on, without
    depending on the peer or on cancellation being honoured.

    Only ``sse`` and ``streamable_http`` connections are instrumented. stdio
    and websocket connections are returned unchanged and this recorder stays
    empty for them: their libraries bound their own cleanup.
    """

    def __init__(self, server_name: str) -> None:
        self._server_name = server_name
        self._clients: list[httpx.AsyncClient] = []
        self._sealed = False

    def instrument(self, connection: Connection) -> Connection:
        """Return the connection to hand to ``create_session``.

        For an instrumentable transport this is a shallow copy whose client
        factory records every client it builds, delegating construction to the
        factory the connection already carries, or to the same default
        ``create_session`` would use. Any other connection, including one with
        no ``transport`` key or an unknown one, is returned as the same object,
        so ``create_session`` keeps owning that error.

        Instrument only the connection given to ``create_session``. The
        connection handed to tool adapters and to ``gate_mcp_tools`` must stay
        the original, or every later tool call would add a client to a recorder
        nobody closes. A load path that replaces the whole connection dict and
        retries must instrument the replacement too.
        """
        if connection.get("transport") not in _INSTRUMENTABLE_TRANSPORTS:
            return connection
        from ...core.mcp.http import mcp_http_client_factory

        http_connection = cast(SSEConnection | StreamableHttpConnection, connection)
        build = mcp_http_client_factory(
            http_connection["url"], http_connection.get("httpx_client_factory")
        )

        def record(
            headers: dict[str, str] | None = None,
            timeout: httpx.Timeout | None = None,
            auth: httpx.Auth | None = None,
        ) -> httpx.AsyncClient:
            self.raise_if_sealed()
            client = build(headers=headers, timeout=timeout, auth=auth)
            self._clients.append(client)
            return client

        instrumented = dict(connection)
        instrumented["httpx_client_factory"] = record
        return cast(Connection, instrumented)

    def seal(self) -> None:
        """Mark the load abandoned. Idempotent; closes nothing."""
        self._sealed = True

    def raise_if_sealed(self) -> None:
        """Raise if the load was abandoned; called before each attempt."""
        if self._sealed:
            raise _TransportReclaimedError(
                f"MCP server {self._server_name}: initialization was abandoned"
            )

    async def force_close(self) -> None:
        """Seal, then close every recorded client. Never raises.

        References are dropped before closing because a closed client still
        carries the connection's auth headers. Closing an already closed
        client is a no-op in httpx, so clients from earlier retry attempts
        cost nothing.
        """
        self.seal()
        clients, self._clients = self._clients, []
        for client in clients:
            try:
                await client.aclose()
            except Exception as exc:  # no caller can act on it: log and go on
                logger.warning(
                    "MCP server %s: closing an abandoned transport failed (%s)",
                    self._server_name,
                    type(exc).__name__,
                )


# Reaper tasks. The caller that abandons a load does not wait for its reaper,
# so this set owns each reaper until it finishes; each removes itself.
_RECLAIM_TASKS: "set[asyncio.Task[None]]" = set()


async def _reclaim_abandoned_load(
    server_name: str,
    task: "asyncio.Task[Any]",
    recorder: _TransportRecorder,
    grace: float,
) -> None:
    """Bound how long one abandoned load keeps its transports.

    The reaper itself lives at most two grace periods plus the time the
    clients take to close: one wait before force-closing, one after. It ends
    as soon as the load does.

    Nobody awaits this; it only logs. Waiting uses ``asyncio.wait``, which
    never retrieves the task's exception, so the load's own done-callback
    stays the single reader of it.
    """
    try:
        await asyncio.wait({task}, timeout=grace)
        if task.done():
            return
        logger.warning(
            "MCP server %s: abandoned initialization did not unwind within "
            "%.0fs; force-closing its transports",
            server_name,
            grace,
        )
        await recorder.force_close()
        task.cancel()
        await asyncio.wait({task}, timeout=grace)
        if not task.done():
            logger.warning(
                "MCP server %s: abandoned initialization still alive %.0fs after "
                "its transports were force-closed (%d MCP load tasks alive in "
                "this process)",
                server_name,
                grace,
                len(_active_load_tasks),
            )
    except Exception as exc:  # no caller: never let it escape unretrieved
        logger.warning(
            "MCP server %s: reclaiming an abandoned initialization failed (%s)",
            server_name,
            type(exc).__name__,
        )


def _schedule_reclaim(
    server_name: str,
    task: "asyncio.Task[Any]",
    recorder: "_TransportRecorder | None",
) -> None:
    """Hand an abandoned load to a reaper. Called at the moment of abandonment.

    ``recorder`` is None only when the handshake does not run in this process
    (the sandbox branch): there is nothing here to close.
    """
    if recorder is None:
        return
    # Seal first, before the reaper even starts: the grace period is for the
    # load to unwind, not to reconnect.
    recorder.seal()
    # ensure_future, not a TaskGroup: this runs from a caller that may be
    # unwinding a cancellation, and an aborting TaskGroup refuses new tasks.
    reaper = asyncio.ensure_future(
        _reclaim_abandoned_load(
            server_name, task, recorder, _HANDSHAKE_RECLAIM_GRACE_SECONDS
        )
    )
    _RECLAIM_TASKS.add(reaper)
    reaper.add_done_callback(_RECLAIM_TASKS.discard)


async def _load_direct_mcp_tools(
    server_name: str,
    connection: Connection,
    *,
    name_prefix: str,
    visibility: Optional[ToolVisibility],
    allow_users: Optional[List[str]],
    workspace: Any | None = None,
    recorder: "_TransportRecorder | None" = None,
    discovery_cache: bool = False,
) -> MCPLoadResult:
    """Load MCP tools directly on the host.

    ``recorder``, when given, instruments only the connection handed to
    ``create_session``; tool adapters always receive ``connection`` itself.
    Once the recorder is sealed (the caller abandoned this load), no further
    attempt starts, whatever the transport.

    With ``discovery_cache``, a stdio server launched exactly like one a recent
    build listed is not spawned again: that listing is reused, and everything
    after discovery runs as usual (see ``mcp_discovery_cache``).

    The connection's signed-upload settings are read once, before any session
    is opened.  Settings that are not valid end the load with an
    ``INVALID_CONFIGURATION`` failure and the server is never contacted.  An
    issuing tool that a setting takes over is replaced by a host tool of the same
    name; one that only serves a replaced argument is left out of the list.
    """
    try:
        signed_uploads = connection_signed_uploads(connection)
    except ValueError as exc:
        logger.warning(
            "Not loading tools from MCP server %s: its signed-upload settings "
            "are invalid",
            server_name,
        )
        return MCPLoadResult(
            tools=(),
            loaded_servers=(),
            failures=(
                MCPServerLoadFailure(
                    server_name=server_name,
                    phase=MCPFailurePhase.INVALID_CONFIGURATION,
                    error_type=type(exc).__name__,
                    attempts=0,
                ),
            ),
        )
    issuers_by_tool = {
        entry.issuing_tool_name: entry
        for entry in signed_uploads
        if isinstance(entry, SignedUploadIssuer)
    }
    bindings = [
        entry for entry in signed_uploads if isinstance(entry, SignedUploadBinding)
    ]
    issuing_tool_names = {binding.issuing_tool_name for binding in bindings}
    bindings_by_tool = {binding.tool_name: binding for binding in bindings}
    links_by_tool = {
        entry.tool_name: entry
        for entry in signed_uploads
        if isinstance(entry, SignedUploadLink)
    }

    agent_tools: list[AbstractBaseTool] = []
    mcp_tools: list[MCPTool] = []
    transport = connection.get("transport", "")
    non_retryable = {"oauth", "unknown"}
    max_attempts = 1 if transport in non_retryable else 3
    concurrency_safe, concurrent_tools = _connection_concurrency_config(connection)
    failure_phase = MCPFailurePhase.SESSION_START
    error_type: str | None = None
    cause_type: str | None = None
    status_code: int | None = None
    # Outside the retry try-block: instrumenting is a dict copy, and a failure
    # here would be our bug, not a server fault to retry.
    session_connection = (
        recorder.instrument(connection) if recorder is not None else connection
    )

    # A cached listing stands in for the whole discovery: no attempt runs and
    # no process is spawned. Everything after the loop runs as usual.
    cache_key = discovery_key(connection) if discovery_cache else None
    cached_tools = cached_discovery(cache_key) if cache_key is not None else None
    if cached_tools is not None:
        logger.info(
            "Reusing the tool listing of MCP server %s from a recent build",
            server_name,
        )
        mcp_tools = cached_tools
    loaded = cached_tools is not None
    attempts = 0
    for attempt in range(0 if loaded else max_attempts):
        if recorder is not None:
            # Also outside the try-block, so it ends the load instead of being
            # retried: an abandoned load must not open another session.
            recorder.raise_if_sealed()
        attempts = attempt + 1
        current_phase = MCPFailurePhase.SESSION_START
        try:
            async with create_session(session_connection) as session:
                current_phase = MCPFailurePhase.INITIALIZE
                await session.initialize()
                # Use the shared loader to keep pagination behavior consistent.
                current_phase = MCPFailurePhase.LIST_TOOLS
                mcp_tools = await load_mcp_tools(session)
            loaded = True
            break
        except Exception as e:
            failure_phase = current_phase
            error_type = type(e).__name__
            cause = _load_failure_cause(e)
            cause_type = type(cause).__name__
            status_code = _exception_http_status(cause)
            # Only a transport-level HTTP error counts: a status attribute on
            # any other exception type is logged but does not end the retries.
            rejected = (
                isinstance(cause, httpx.HTTPStatusError)
                and status_code in _AUTH_REJECTED_HTTP_STATUSES
            )
            if rejected:
                failure_phase = MCPFailurePhase.AUTH_REJECTED
            if not rejected and attempt < max_attempts - 1:
                logger.warning(
                    "Attempt %d failed to load tools from MCP server %s during %s "
                    "(%s; cause=%s status=%s); retrying",
                    attempt + 1,
                    server_name,
                    current_phase.value,
                    error_type,
                    cause_type,
                    status_code,
                )
                await asyncio.sleep(1)
                continue
            logger.warning(
                "Giving up loading tools from MCP server %s during %s after "
                "%d attempt(s) (%s; cause=%s status=%s)",
                server_name,
                current_phase.value,
                attempts,
                error_type,
                cause_type,
                status_code,
            )
            # The traceback stays at DEBUG: an exception message or a
            # traceback can carry secrets from the connection (e.g. an
            # oauth-authenticated request's URL or headers), so the
            # WARNING above carries only class names and an integer HTTP
            # status. Opt-in: set XAGENT_LOG_LEVEL=DEBUG (or run with
            # --debug) to capture the traceback when reproducing a failure.
            logger.debug(
                "Exhausted retries loading tools from MCP server %s during %s",
                server_name,
                current_phase.value,
                exc_info=True,
            )
            break
    if not loaded:
        return MCPLoadResult(
            tools=(),
            loaded_servers=(),
            failures=(
                MCPServerLoadFailure(
                    server_name=server_name,
                    phase=failure_phase,
                    error_type=error_type,
                    attempts=attempts,
                    cause_type=cause_type,
                    status_code=status_code,
                ),
            ),
        )

    if not mcp_tools:
        return MCPLoadResult(
            tools=(),
            loaded_servers=(),
            failures=(
                MCPServerLoadFailure(
                    server_name=server_name,
                    phase=MCPFailurePhase.NO_TOOLS_RETURNED,
                    error_type=None,
                ),
            ),
        )
    if cache_key is not None and cached_tools is None:
        # The raw listing: everything below is reapplied on every build.
        remember_discovery(cache_key, mcp_tools)

    # Applied to the listing, before any adapter is built, so a tool the
    # operator did not allowlist is never reachable (see mcp_tool_allowlist).
    listed_tool_names = {mcp_tool.name for mcp_tool in mcp_tools}
    mcp_tools = filter_tools_by_read_only_allowlist(mcp_tools, connection)
    if read_only_tool_names(connection) is not None:
        # The host calls an issuing tool itself, so a binding is kept only when
        # its issuer is allowlisted too; otherwise the allowlist would not hold.
        kept_tool_names = {mcp_tool.name for mcp_tool in mcp_tools}
        bindings_by_tool = {
            tool_name: binding
            for tool_name, binding in bindings_by_tool.items()
            if binding.issuing_tool_name in kept_tool_names
        }
    adapter_error_type: str | None = None
    for mcp_tool in mcp_tools:
        issuer = issuers_by_tool.get(mcp_tool.name)
        if issuer is None and mcp_tool.name in issuing_tool_names:
            # The host calls this tool itself while preparing a signed upload
            # that replaces a file argument of another tool of this connector;
            # the model never receives the URL it returns.
            continue
        try:
            if issuer is not None:
                # The host runs this issuing tool for the model: the model gets
                # a tool of the same name that uploads a workspace file and
                # returns only the connector's file id, never the URL.
                adapter: MCPToolAdapter = _build_signed_upload_issuer_adapter(
                    server_name,
                    connection,
                    issuer,
                    name_prefix=name_prefix,
                    visibility=visibility,
                    allow_users=allow_users,
                    workspace=workspace,
                    concurrency_safe=concurrency_safe,
                    concurrent_tools=concurrent_tools,
                )
            else:
                adapter = _build_mcp_tool_adapter(
                    server_name,
                    connection,
                    mcp_tool,
                    name_prefix=name_prefix,
                    visibility=visibility,
                    allow_users=allow_users,
                    workspace=workspace,
                    concurrency_safe=concurrency_safe,
                    concurrent_tools=concurrent_tools,
                    signed_upload=bindings_by_tool.get(mcp_tool.name),
                    signed_upload_link=links_by_tool.get(mcp_tool.name),
                )

            agent_tools.append(adapter)
            logger.debug(f"Created adapter for tool: {adapter.name}")

        except Exception as e:
            adapter_error_type = adapter_error_type or type(e).__name__
            logger.error(
                "Failed to create adapter for MCP tool %s from server %s (%s)",
                mcp_tool.name,
                server_name,
                type(e).__name__,
            )
            continue

    for issuing_tool_name in issuers_by_tool:
        if issuing_tool_name not in listed_tool_names:
            logger.warning(
                "MCP server %s does not list the issuing tool %s named in its "
                "signed-upload settings; no upload tool is offered",
                server_name,
                issuing_tool_name,
            )

    failures: tuple[MCPServerLoadFailure, ...] = ()
    if adapter_error_type is not None:
        failures = (
            MCPServerLoadFailure(
                server_name=server_name,
                phase=MCPFailurePhase.ADAPTER_CONSTRUCTION,
                error_type=adapter_error_type,
            ),
        )

    return MCPLoadResult(
        tools=tuple(agent_tools),
        loaded_servers=(server_name,) if agent_tools else (),
        failures=failures,
    )


# Strong references to in-flight/abandoned load tasks. The event loop only
# keeps weak references to tasks; if GC collected a still-pending task, an
# abandoned load's cleanup would be dropped mid-flight. Tasks remove
# themselves on completion.
_active_load_tasks: "set[asyncio.Task[Any]]" = set()

# Upper bound on MCP servers loaded at the same time within one tool build.
_MCP_SERVER_LOAD_CONCURRENCY = 8
_BoundedLoadResult = TypeVar("_BoundedLoadResult")


async def _load_server_tools_bounded(
    server_name: str,
    load_coro: "Coroutine[Any, Any, _BoundedLoadResult]",
    timeout_seconds: int,
    *,
    recorder: "_TransportRecorder | None" = None,
) -> _BoundedLoadResult:
    """Run one server's tool load with a hard wall-clock bound.

    ``asyncio.wait_for`` alone is not a hard bound: it awaits the cancelled
    task's cleanup, and a hung streamable-HTTP server can stall inside the
    session context manager's ``__aexit__`` just as easily as inside
    ``initialize()`` (issue #889). ``asyncio.wait`` + fire-and-forget cancel
    guarantees the caller resumes at the deadline even if cleanup never
    completes; the abandoned task is logged and its eventual exception is
    consumed by a done-callback so it never surfaces as "exception was never
    retrieved".

    Concurrency is deliberately not capped: every caller opens its own
    transport and is bounded only by its own timeout. An abandoned load (timed
    out, or its caller cancelled) is handed to a reaper when a recorder is
    given: the recorder is sealed at once so the load starts no further
    attempt, and after a grace period the reaper force-closes the HTTP clients
    the load still holds. stdio and websocket transports are not force-closed;
    their libraries bound their own cleanup. A timeout of 0 disables both the
    deadline and the reclaim.
    """
    if timeout_seconds <= 0:
        return await load_coro

    task = asyncio.ensure_future(load_coro)
    # Keep a strong reference until the task truly finishes, including an
    # abandoned (cancellation-resistant) load.
    _active_load_tasks.add(task)
    task.add_done_callback(_active_load_tasks.discard)

    def _consume_result(t: "asyncio.Task[Any]") -> None:
        if t.cancelled():
            return
        exc = t.exception()
        if exc is not None:
            logger.debug(
                "Abandoned MCP load task for server %s finished with: %s",
                server_name,
                exc,
            )

    try:
        done, _pending = await asyncio.wait({task}, timeout=timeout_seconds)
    except asyncio.CancelledError:
        # Caller cancelled (run cancelled, lease lost): ``asyncio.wait``
        # does not cancel its awaited tasks, so propagate the cancel to
        # the load task ourselves or it would run -- and hold its
        # transport -- forever.
        task.cancel()
        task.add_done_callback(_consume_result)
        _schedule_reclaim(server_name, task, recorder)
        raise

    if task in done:
        return task.result()

    task.cancel()
    task.add_done_callback(_consume_result)
    _schedule_reclaim(server_name, task, recorder)
    raise TimeoutError(
        f"MCP server {server_name} initialization timed out after "
        f"{timeout_seconds}s (including cleanup); abandoning it"
    )


async def load_mcp_tools_as_agent_tools(
    connection_map: Dict[str, Connection],
    *,
    connector_refs: Mapping[str, ConnectorRef] | None = None,
    catalog_app_ids: Mapping[str, str] | None = None,
    account_identities: Mapping[str, str] | None = None,
    name_prefix: str = "mcp_",
    visibility: Optional[ToolVisibility] = None,
    allow_users: Optional[List[str]] = None,
    sandbox: Sandbox | None = None,
    workspace: Any | None = None,
    discovery_cache: bool = False,
) -> MCPLoadResult:
    """Load MCP tools from multiple servers and convert to Agent tools.

    Args:
        connection_map: Map of server names to connection configurations
        catalog_app_ids: Host-resolved per-call stdio catalog IDs. Never read
            from transport settings or inferred from a connection name.
        connector_refs: Trusted persisted connector identities keyed by server
            name. These stay outside transport mappings so sandbox guests never
            receive host authorization identity.
        account_identities: Host-built account identity lines keyed by server
            name. Also kept outside transport mappings, for the same reason.
        name_prefix: Prefix for tool names (default: "mcp_")
        visibility: Tool visibility setting
        allow_users: List of allowed user IDs
        sandbox: Optional sandbox instance. When provided, eligible stdio
            connections are routed through it. Connections explicitly marked
            sandbox_required fail closed when it is unavailable.
        workspace: Current task workspace for durable FileRef upload staging.
        discovery_cache: Reuse a recent listing of a host stdio server launched
            the same way instead of spawning it again (agent builds). Off for
            callers that must reach the live server, such as connection tests.

    Returns:
        Structured MCP tools, loaded server names, and public-safe failures.

    Notes:
        Failures loading tools from individual MCP servers are preserved while
        the function continues processing remaining servers.
    """
    agent_tools: list[AbstractBaseTool] = []
    loaded_servers: list[str] = []
    failures: list[MCPServerLoadFailure] = []
    timeout_seconds = _root_config.get_mcp_tool_init_timeout_seconds()

    async def _load_one_server(
        server_name: str, connection: Connection
    ) -> "tuple[list[AbstractBaseTool], list[str], list[MCPServerLoadFailure]]":
        # Per-server accumulators so servers can load concurrently and be
        # merged back in ``connection_map`` order.
        agent_tools: list[AbstractBaseTool] = []
        loaded_servers: list[str] = []
        failures: list[MCPServerLoadFailure] = []
        account_identity = (account_identities or {}).get(server_name)
        try:
            logger.info(f"Loading tools from MCP server: {server_name}")
            sandbox_required = should_sandbox_mcp_connection(connection)
            if sandbox is None and (
                requires_sandbox_mcp_connection(connection)
                or (_root_config.get_sandbox_enabled() and sandbox_required)
            ):
                raise RuntimeError(
                    "This stdio MCP connection requires a sandbox, but no sandbox "
                    "is available"
                )
            if sandbox_required and sandbox is not None:
                assert sandbox is not None
                concurrency_safe, concurrent_tools = _connection_concurrency_config(
                    connection
                )

                def tool_builder(
                    mcp_tool: MCPTool,
                    _server_name: str = server_name,
                    _connection: Connection = connection,
                    _concurrency_safe: bool = concurrency_safe,
                    _concurrent_tools: list[str] = concurrent_tools,
                ) -> MCPToolAdapter:
                    # The sandbox runs only stdio connections, whose signed-upload settings are never read.
                    return _build_mcp_tool_adapter(
                        _server_name,
                        _connection,
                        mcp_tool,
                        name_prefix=name_prefix,
                        visibility=visibility,
                        allow_users=allow_users,
                        workspace=workspace,
                        concurrency_safe=_concurrency_safe,
                        concurrent_tools=_concurrent_tools,
                    )

                try:
                    # No recorder: the handshake runs inside the sandbox, so this
                    # process holds no MCP transport to close. What this process
                    # does hold on this path is an executor thread (the sandbox
                    # exec runs through asyncio.to_thread), and cancelling a
                    # to_thread call stops the wait, not the thread; this
                    # mechanism does not reclaim that thread.
                    sandbox_result = await _load_server_tools_bounded(
                        server_name,
                        load_sandboxed_mcp_tools(
                            connection,
                            sandbox,
                            tool_builder,
                        ),
                        timeout_seconds,
                    )
                except Exception as e:
                    error_type = type(e).__name__
                    logger.error(
                        "Failed to list sandboxed MCP tools from server %s (%s)",
                        server_name,
                        error_type,
                    )
                    # DEBUG, not ERROR: the sandboxed process's raw error
                    # (e.g. its stderr) can carry secrets that flowed into
                    # the MCP connection, so the always-on ERROR log above
                    # deliberately keeps only the exception's class name
                    # (see test_sandbox_list_failure_is_preserved_without_secret).
                    # This traceback is opt-in -- set XAGENT_LOG_LEVEL=DEBUG
                    # (or run with --debug) to capture it when reproducing a
                    # failure.
                    logger.debug(
                        "Sandboxed MCP tool listing failure detail for server %s",
                        server_name,
                        exc_info=True,
                    )
                    failures.append(
                        MCPServerLoadFailure(
                            server_name=server_name,
                            phase=MCPFailurePhase.SANDBOX_LIST_TOOLS,
                            error_type=error_type,
                        )
                    )
                    return agent_tools, loaded_servers, failures

                server_tools = sandbox_result.tools
                if sandbox_result.adapter_error_types:
                    failures.append(
                        MCPServerLoadFailure(
                            server_name=server_name,
                            phase=MCPFailurePhase.ADAPTER_CONSTRUCTION,
                            error_type=sandbox_result.adapter_error_types[0],
                        )
                    )
                if sandbox_result.wrap_error_types:
                    failures.append(
                        MCPServerLoadFailure(
                            server_name=server_name,
                            phase=MCPFailurePhase.SANDBOX_TOOL_WRAP,
                            error_type=sandbox_result.wrap_error_types[0],
                        )
                    )
                if (
                    not server_tools
                    and not sandbox_result.adapter_error_types
                    and not sandbox_result.wrap_error_types
                ):
                    failures.append(
                        MCPServerLoadFailure(
                            server_name=server_name,
                            phase=MCPFailurePhase.NO_TOOLS_RETURNED,
                            error_type=None,
                        )
                    )
            else:
                recorder = _TransportRecorder(server_name)
                direct_result = await _load_server_tools_bounded(
                    server_name,
                    _load_direct_mcp_tools(
                        server_name,
                        connection,
                        name_prefix=name_prefix,
                        visibility=visibility,
                        allow_users=allow_users,
                        workspace=workspace,
                        recorder=recorder,
                        discovery_cache=discovery_cache,
                    ),
                    timeout_seconds,
                    recorder=recorder,
                )
                server_tools = direct_result.tools
                failures.extend(direct_result.failures)

            # Both direct adapters and sandbox wrappers reach this host-side
            # boundary before any connector dispatch.
            agent_tools.extend(
                gate_mcp_tools(
                    server_tools,
                    connection=connection,
                    connector_ref=(connector_refs or {}).get(server_name),
                    catalog_app_id=(catalog_app_ids or {}).get(server_name),
                    account_identity=account_identity,
                )
            )
            if server_tools:
                loaded_servers.append(server_name)
            logger.info(f"Found {len(server_tools)} tools from server {server_name}")

        except Exception as e:
            error_type = type(e).__name__
            failure_phase = (
                MCPFailurePhase.INITIALIZE
                if isinstance(e, TimeoutError)
                else MCPFailurePhase.SESSION_START
            )
            logger.error(
                "Unexpected failure loading tools from MCP server %s (%s)",
                server_name,
                error_type,
            )
            # DEBUG, not ERROR, for the same secret-leak reason as the
            # handlers above. This outer handler mostly catches
            # _load_server_tools_bounded's wall-clock TimeoutError (a
            # fixed-format message with no secret) or a genuine bug escaping
            # the loop -- per-server session/initialize/list-tools failures
            # for direct transports are handled, and logged, inside
            # _load_direct_mcp_tools's retry loop instead. Opt-in: set
            # XAGENT_LOG_LEVEL=DEBUG (or run with --debug) to capture it.
            logger.debug(
                "MCP server load failure detail for server %s",
                server_name,
                exc_info=True,
            )
            failures.append(
                MCPServerLoadFailure(
                    server_name=server_name,
                    phase=failure_phase,
                    error_type=error_type,
                )
            )
            return agent_tools, loaded_servers, failures
        return agent_tools, loaded_servers, failures

    if sandbox is not None and any(
        should_sandbox_mcp_connection(c) for c in connection_map.values()
    ):
        # Once, before the fan-out: otherwise every concurrent sandboxed
        # server waits for the first install inside its own bound. A failure
        # here is retried, and reported, by the per-server path.
        try:
            await ensure_sandbox_mcp_dependencies(sandbox)
        except Exception as e:
            logger.warning(
                "Sandbox MCP dependency preparation failed (%s)", type(e).__name__
            )

    semaphore = asyncio.Semaphore(_MCP_SERVER_LOAD_CONCURRENCY)

    async def _load_bounded(
        server_name: str, connection: Connection
    ) -> "tuple[list[AbstractBaseTool], list[str], list[MCPServerLoadFailure]]":
        async with semaphore:
            return await _load_one_server(server_name, connection)

    # Each server already loads in its own task with its own transport and
    # wall-clock bound (``_load_server_tools_bounded``), so loading them
    # concurrently is safe; results are merged in the original order.
    per_server = await asyncio.gather(
        *(_load_bounded(name, conn) for name, conn in connection_map.items())
    )
    for server_tools_, servers_, failures_ in per_server:
        agent_tools.extend(server_tools_)
        loaded_servers.extend(servers_)
        failures.extend(failures_)

    logger.info(
        "Loaded %d MCP tools from %d servers with %d server failures",
        len(agent_tools),
        len(loaded_servers),
        len(failures),
    )
    return MCPLoadResult(
        tools=tuple(agent_tools),
        loaded_servers=tuple(loaded_servers),
        failures=tuple(failures),
    )
