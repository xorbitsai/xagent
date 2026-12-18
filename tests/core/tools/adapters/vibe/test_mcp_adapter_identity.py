"""Trusted adapter identity on GatedCall: raw MCP operation and live connection."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp.types import CallToolResult
from mcp.types import Tool as MCPTool
from pydantic import BaseModel

from xagent.config import MCP_TOOL_DISCOVERY_CACHE_SECONDS
from xagent.core.tools.adapters.vibe import (
    connector_runtime as connector_runtime_module,
)
from xagent.core.tools.adapters.vibe import mcp_adapter as mcp_adapter_module
from xagent.core.tools.adapters.vibe import mcp_approval_gate as approval_gate_module
from xagent.core.tools.adapters.vibe.base import AbstractBaseTool, ToolMetadata
from xagent.core.tools.adapters.vibe.connector_runtime import (
    BUILTIN_OAUTH_APP_ID_KEY,
    BUILTIN_OAUTH_LAUNCHER_KEY,
    DISPATCHER_ENV_KEYS_KEY,
    MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH,
    MAX_ADAPTER_OPERATION_ID_LENGTH,
    OAUTH_CREDENTIAL_ENV_KEYS_KEY,
    builtin_oauth_launcher_identity,
    mcp_adapter_connection_fingerprint,
)
from xagent.core.tools.adapters.vibe.mcp_adapter import _build_mcp_tool_adapter
from xagent.core.tools.adapters.vibe.mcp_approval_gate import (
    GatedCall,
    GateDecision,
    MCPApprovalReplayContext,
    ToolCallExecutionContext,
    ToolInteractionSettlement,
    bind_tool_call_execution_context,
    current_mcp_approval_replay_context,
    gate_mcp_tools,
    register_mcp_approval_gate,
    unregister_mcp_approval_gate,
)
from xagent.core.tools.adapters.vibe.output_filter_wrapper import (
    OutputFilteredToolWrapper,
)
from xagent.core.tools.adapters.vibe.sandboxed_tool import (
    sandboxed_tool_wrapper as wrapper_module,
)
from xagent.core.tools.adapters.vibe.sandboxed_tool.sandbox_config import SandboxConfig
from xagent.core.tools.adapters.vibe.sandboxed_tool.sandboxed_tool_wrapper import (
    SandboxedToolWrapper,
)
from xagent.core.tools.adapters.vibe.signed_upload import SignedUploadIssuer
from xagent.core.tools.core.mcp import sessions as sessions_module


class _Args(BaseModel):
    text: str = ""


class _FakeTarget(AbstractBaseTool):
    def __init__(
        self,
        *,
        operation_id: object = None,
        connection_fingerprint: object = None,
    ) -> None:
        self._operation_id = operation_id
        self._connection_fingerprint = connection_fingerprint
        self.calls: list[dict[str, Any]] = []
        self.replay_contexts: list[Any] = []
        self._metadata = ToolMetadata(name=self.name)

    @property
    def adapter_operation_id(self) -> object:
        return self._operation_id

    @property
    def adapter_connection_fingerprint(self) -> object:
        return self._connection_fingerprint

    @property
    def metadata(self) -> ToolMetadata:
        return self._metadata

    @property
    def name(self) -> str:
        return "mcp_docs_save_file"

    @property
    def description(self) -> str:
        return "Test tool"

    def args_type(self) -> type[BaseModel]:
        return _Args

    def return_type(self) -> type[BaseModel]:
        return BaseModel

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        self.calls.append(dict(args))
        return {"success": True}

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        self.calls.append(dict(args))
        self.replay_contexts.append(current_mcp_approval_replay_context())
        return {"success": True}


def _context() -> ToolCallExecutionContext:
    return ToolCallExecutionContext(
        task_source="slack",
        task_id="248032",
        run_id="run-1",
        turn_id="turn-1",
        tool_call_id="call-1",
        pattern="react",
        react_step_id="react-1",
    )


async def _unused_resume(**_: Any) -> None:
    raise AssertionError("resume hook should not run")


@pytest.fixture
def registrations() -> list[Any]:
    handles: list[Any] = []
    yield handles
    for handle in reversed(handles):
        unregister_mcp_approval_gate(handle)


def _register(
    registrations: list[Any], gate: Any, resume: Any = _unused_resume
) -> None:
    registrations.append(
        register_mcp_approval_gate(task_source="slack", gate=gate, resume=resume)
    )


def _mcp_tool(name: str) -> MCPTool:
    return MCPTool(
        name=name,
        description="",
        inputSchema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
        },
    )


def _custom_connection(url: str = "https://mcp.example.test/rpc") -> dict[str, Any]:
    return {
        "transport": "streamable_http",
        "url": url,
        "headers": {"Authorization": "Bearer top-secret-token"},
        "env": {"SERVICE_TOKEN": "top-secret-env"},
    }


def _expected_custom_fingerprint(
    transport: str = "streamable_http", endpoint: str = "https://mcp.example.test/rpc"
) -> str:
    return hashlib.sha256(f"{transport}\n{endpoint}".encode()).hexdigest()


def _expected_stdio_fingerprint(
    command: str,
    args: list[str] | tuple[str, ...] | None = None,
    cwd: str | None = None,
    destination_env: list[tuple[str, str]] | None = None,
) -> str:
    """The documented stdio identity: one JSON array, no whitespace."""

    identity = json.dumps(
        [
            command,
            list(args or ()),
            cwd,
            [list(pair) for pair in destination_env or ()],
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(f"stdio\n{identity}".encode()).hexdigest()


# A lone surrogate: the shape ``os.fsdecode`` gives a POSIX file name that is
# not valid UTF-8 (``\udcff`` for a raw ``0xff`` byte). A POSIX child can
# receive it, but strict UTF-8 cannot encode it. It is written as a literal
# instead of decoding raw bytes at module scope, because default Windows CPython
# runs UTF-8 with ``surrogatepass`` and rejects a raw ``0xff``, which would fail
# collection for every test in this module.
_FILESYSTEM_SURROGATE_PATH = "/srv/\udcff"


def test_gated_call_identity_fields_are_optional_and_backward_compatible() -> None:
    connector_ref = approval_gate_module._connector_ref({"id": 41})
    assert connector_ref is not None
    context = _context()

    legacy = GatedCall.from_arguments(
        connector_ref=connector_ref,
        tool_name="mcp_docs_save_file",
        arguments={"text": "hi"},
        execution_context=context,
    )
    assert legacy.adapter_operation_id is None
    assert legacy.adapter_connection_fingerprint is None

    identified = GatedCall.from_arguments(
        connector_ref=connector_ref,
        tool_name="mcp_docs_save_file",
        arguments={"text": "hi"},
        execution_context=context,
        adapter_operation_id="save-file",
        adapter_connection_fingerprint="a" * 64,
    )
    assert identified.adapter_operation_id == "save-file"
    assert identified.adapter_connection_fingerprint == "a" * 64


@pytest.mark.parametrize(
    "value",
    ["", "   ", "x" * (MAX_ADAPTER_OPERATION_ID_LENGTH + 1), 42],
)
def test_gated_call_rejects_malformed_operation_identity(value: object) -> None:
    connector_ref = approval_gate_module._connector_ref({"id": 41})
    assert connector_ref is not None
    with pytest.raises(ValueError, match="adapter_operation_id"):
        GatedCall.from_arguments(
            connector_ref=connector_ref,
            tool_name="mcp_docs_save_file",
            arguments={"text": "hi"},
            execution_context=_context(),
            adapter_operation_id=value,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "value",
    ["", "   ", "x" * (MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH + 1), 42],
)
def test_gated_call_rejects_malformed_connection_identity(value: object) -> None:
    connector_ref = approval_gate_module._connector_ref({"id": 41})
    assert connector_ref is not None
    with pytest.raises(ValueError, match="adapter_connection_fingerprint"):
        GatedCall.from_arguments(
            connector_ref=connector_ref,
            tool_name="mcp_docs_save_file",
            arguments={"text": "hi"},
            execution_context=_context(),
            adapter_connection_fingerprint=value,  # type: ignore[arg-type]
        )


def test_custom_connection_fingerprint_matches_policy_algorithm_without_secrets() -> (
    None
):
    connection = _custom_connection()
    fingerprint = mcp_adapter_connection_fingerprint(connection)

    assert fingerprint == _expected_custom_fingerprint()
    assert "top-secret" not in str(fingerprint)
    assert "mcp.example" not in str(fingerprint)

    # Env/header credentials and runtime callbacks are not part of a remote
    # connection's identity; stdio-only launch fields are covered separately.
    changed_credentials = dict(connection)
    changed_credentials["headers"] = {"Authorization": "Bearer another-token"}
    changed_credentials["env"] = {"SERVICE_TOKEN": "another-env"}
    changed_credentials["_connector_runtime_refresh"] = object()
    assert mcp_adapter_connection_fingerprint(changed_credentials) == fingerprint


def test_stdio_connection_fingerprint_covers_the_launch_command_and_args() -> None:
    connection = {
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "server-a"],
    }
    first = mcp_adapter_connection_fingerprint(connection)
    assert first == _expected_stdio_fingerprint("npx", ["-y", "server-a"])
    assert "server-a" not in str(first)

    # ``args`` choose the package or entry point the launcher starts. The row
    # and the raw operation can stay the same while the server changes, so a
    # different argv must be a different identity.
    for changed_args in (
        ["-y", "server-b"],
        ["-y", "server-a", "--stdio-flag"],
        ["server-a"],
        ["-y", "server-a "],
        [],
    ):
        changed = mcp_adapter_connection_fingerprint(
            {**connection, "args": changed_args}
        )
        assert changed == _expected_stdio_fingerprint("npx", changed_args)
        assert changed != first

    # Argument order is part of the launch, not an incidental encoding.
    reordered = mcp_adapter_connection_fingerprint(
        {**connection, "args": ["server-a", "-y"]}
    )
    assert reordered == _expected_stdio_fingerprint("npx", ["server-a", "-y"])
    assert reordered != first

    changed_command = {**connection, "command": "node"}
    changed = mcp_adapter_connection_fingerprint(changed_command)
    assert changed == _expected_stdio_fingerprint("node", ["-y", "server-a"])
    assert changed != first


def test_stdio_fingerprint_canonicalizes_equivalent_launch_fields() -> None:
    expected = _expected_stdio_fingerprint("python", ["-m", "server"], "/srv/app")

    assert (
        mcp_adapter_connection_fingerprint(
            {
                "transport": "stdio",
                "command": "python",
                "args": ["-m", "server"],
                "cwd": "/srv/app",
            }
        )
        == expected
    )
    # A tuple is the same argv, and a Path cwd is the same directory.
    assert (
        mcp_adapter_connection_fingerprint(
            {
                "transport": "stdio",
                "command": "python",
                "args": ("-m", "server"),
                "cwd": Path("/srv/app"),
            }
        )
        == expected
    )
    # Absent, None and empty args all launch the same process.
    for empty_args in (None, []):
        assert mcp_adapter_connection_fingerprint(
            {"transport": "stdio", "command": "python", "args": empty_args}
        ) == _expected_stdio_fingerprint("python")
    assert mcp_adapter_connection_fingerprint(
        {"transport": "stdio", "command": "python"}
    ) == _expected_stdio_fingerprint("python")


def test_stdio_fingerprint_hashes_non_ascii_fields_as_compact_utf8() -> None:
    """Pin the bytes; ``ensure_ascii=True`` would produce another digest."""

    connection = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "server"],
        "cwd": "/srv/工具",
        "env": {"SERVICE_TENANT": "租户一"},
    }

    # Literal value computed independently of the test-side mirror: it fails if
    # the codec, the separators or ``ensure_ascii=False`` change.
    assert (
        mcp_adapter_connection_fingerprint(connection)
        == "772c825806688329deb18cedd55a7e47a7dff0f59c438435e242e43d33fc3cc9"
    )
    assert (
        _expected_stdio_fingerprint(
            "python",
            ["-m", "server"],
            "/srv/工具",
            [("SERVICE_TENANT", "租户一")],
        )
        == "772c825806688329deb18cedd55a7e47a7dff0f59c438435e242e43d33fc3cc9"
    )


def test_stdio_fingerprint_includes_cwd_and_excludes_credentials() -> None:
    base = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "server"],
        "cwd": "/srv/one",
    }
    first = mcp_adapter_connection_fingerprint(base)
    assert first == _expected_stdio_fingerprint("python", ["-m", "server"], "/srv/one")

    # The same launcher started from another directory can resolve a different
    # entry point or local configuration, so cwd is part of the launch.
    changed = mcp_adapter_connection_fingerprint({**base, "cwd": "/srv/two"})
    assert changed == _expected_stdio_fingerprint(
        "python", ["-m", "server"], "/srv/two"
    )
    assert changed != first

    # Credentials carried outside the launch stay excluded.
    with_credentials = {
        **base,
        "env": {"SERVICE_TOKEN": "another-env-secret"},
        "headers": {"Authorization": "Bearer another-header-secret"},
        "encoding": "ascii",
        "encoding_error_handler": "replace",
        "session_kwargs": {"read_timeout_seconds": 1},
    }
    assert mcp_adapter_connection_fingerprint(with_credentials) == first


def test_stdio_fingerprint_binds_the_destination_env_not_credentials() -> None:
    """A Magento store edit and a token-only rotation must differ."""

    connection = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "xagent.web.tools.mcp.magento"],
        "env": {
            "MAGENTO_BASE_URL": "https://store-one.example.test",
            "MAGENTO_STORE_CODE": "default",
            "MAGENTO_ACCESS_TOKEN": "token-one",
            # Written by the dispatcher for this connection, not configured by
            # the connector row, so they are not part of the destination proof.
            "XAGENT_MCP_CALLER_ID": "41",
            "XAGENT_TOOL_MAX_OUTPUT_LENGTH": "50000",
        },
        DISPATCHER_ENV_KEYS_KEY: [
            "XAGENT_MCP_CALLER_ID",
            "XAGENT_TOOL_MAX_OUTPUT_LENGTH",
        ],
    }
    destination_env = [
        ("MAGENTO_BASE_URL", "https://store-one.example.test"),
        ("MAGENTO_STORE_CODE", "default"),
    ]
    first = mcp_adapter_connection_fingerprint(connection)
    assert first == _expected_stdio_fingerprint(
        "python",
        ["-m", "xagent.web.tools.mcp.magento"],
        None,
        destination_env,
    )

    # Rotating the credential is a refresh of the same destination, so the
    # earlier approval still covers the call and keeps its allow rule.
    rotated = {
        **connection,
        "env": {**connection["env"], "MAGENTO_ACCESS_TOKEN": "token-two"},
    }
    assert mcp_adapter_connection_fingerprint(rotated) == first

    # The recorded provenance is what excludes these names: a value the row
    # supplied instead is connector-owned and must change the proof.
    row_owned = {
        key: value
        for key, value in connection.items()
        if key != DISPATCHER_ENV_KEYS_KEY
    }
    bound = mcp_adapter_connection_fingerprint(row_owned)
    assert bound == _expected_stdio_fingerprint(
        "python",
        ["-m", "xagent.web.tools.mcp.magento"],
        None,
        sorted(
            [
                *destination_env,
                ("XAGENT_MCP_CALLER_ID", "41"),
                ("XAGENT_TOOL_MAX_OUTPUT_LENGTH", "50000"),
            ]
        ),
    )
    assert bound != first
    updated_row = {
        **row_owned,
        "env": {**row_owned["env"], "XAGENT_MCP_CALLER_ID": "99"},
    }
    changed = mcp_adapter_connection_fingerprint(updated_row)
    assert changed is not None and changed != bound

    # The platform's own injected controls describe the dispatcher, not the
    # connector row, so a different caller or output budget keeps the proof
    # reproducible by a host that only has the stored row.
    other_runtime = {
        **connection,
        "env": {
            **connection["env"],
            "XAGENT_MCP_CALLER_ID": "99",
            "XAGENT_TOOL_MAX_OUTPUT_LENGTH": "1000",
        },
    }
    assert mcp_adapter_connection_fingerprint(other_runtime) == first

    # The origin and the store view both select where the same launcher sends
    # the call. Editing either must not reuse the earlier approval.
    for key, value in (
        ("MAGENTO_BASE_URL", "https://store-two.example.test"),
        ("MAGENTO_STORE_CODE", "wholesale"),
    ):
        edited = {**connection, "env": {**connection["env"], key: value}}
        changed = mcp_adapter_connection_fingerprint(edited)
        assert changed is not None and changed != first

    # Neither the destination nor the credential is emitted in the clear.
    assert "store-one" not in str(first)
    assert "token-one" not in str(first)


def test_stdio_destination_env_is_ordered_and_stable() -> None:
    base = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "server"],
        "env": {
            "STORE": "one",
            "REGION": "eu",
            "SERVICE_TOKEN": "secret-a",
        },
    }
    expected = _expected_stdio_fingerprint(
        "python", ["-m", "server"], None, [("REGION", "eu"), ("STORE", "one")]
    )
    assert mcp_adapter_connection_fingerprint(base) == expected

    # A dict order change is not an identity change, and a credential-shaped
    # key neither enters the digest nor changes it when rotated.
    reordered = {
        **base,
        "env": {"SERVICE_TOKEN": "secret-b", "STORE": "one", "REGION": "eu"},
    }
    assert mcp_adapter_connection_fingerprint(reordered) == expected

    # A non-secret value is part of the digest even when its key is unrelated
    # to Magento: every such value can select the destination, so the proof
    # cannot pick and choose.
    changed = {**base, "env": {**base["env"], "REGION": "us"}}
    assert mcp_adapter_connection_fingerprint(changed) != expected


def test_stdio_fingerprint_excludes_dispatcher_env_by_recorded_provenance() -> None:
    """Provenance, not spelling, decides which XAGENT_ env values are excluded."""

    dispatcher_written = {
        "XAGENT_MCP_CALLER_ID": "41",
        "XAGENT_TOOL_MAX_OUTPUT_LENGTH": "50000",
        "XAGENT_JIRA_FILE_ALLOWED_DIRS": "[]",
    }
    connector_owned = {
        "XAGENT_CUSTOM_BASE_URL": "https://dest-one.example.test",
        "XAGENT_CUSTOM_STORE_TENANT": "tenant-one",
    }
    connection = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "custom_server"],
        "env": {**dispatcher_written, **connector_owned},
        DISPATCHER_ENV_KEYS_KEY: sorted(dispatcher_written),
    }
    expected = _expected_stdio_fingerprint(
        "python",
        ["-m", "custom_server"],
        None,
        sorted(connector_owned.items()),
    )
    assert mcp_adapter_connection_fingerprint(connection) == expected

    # The dispatcher rewrites these three names after reading the row; a host
    # recomputing from its stored row cannot see them.
    other_runtime = {
        **connection,
        "env": {
            **connection["env"],
            "XAGENT_MCP_CALLER_ID": "99",
            "XAGENT_TOOL_MAX_OUTPUT_LENGTH": "1000",
            "XAGENT_JIRA_FILE_ALLOWED_DIRS": '["/tmp"]',
        },
    }
    assert mcp_adapter_connection_fingerprint(other_runtime) == expected

    # Without recorded provenance the same names are connector-owned: a custom
    # row may keep one of them as its own routing setting, so the proof must
    # change when that value does.
    unrecorded = {
        key: value
        for key, value in connection.items()
        if key != DISPATCHER_ENV_KEYS_KEY
    }
    bound = mcp_adapter_connection_fingerprint(unrecorded)
    assert bound == _expected_stdio_fingerprint(
        "python",
        ["-m", "custom_server"],
        None,
        sorted({**dispatcher_written, **connector_owned}.items()),
    )
    assert bound != expected
    for key, value in dispatcher_written.items():
        edited = {**unrecorded, "env": {**unrecorded["env"], key: value + "-edited"}}
        changed = mcp_adapter_connection_fingerprint(edited)
        assert changed is not None and changed != bound

    # Malformed provenance is not evidence either: withhold the proof.
    malformed = {**connection, DISPATCHER_ENV_KEYS_KEY: "XAGENT_MCP_CALLER_ID"}
    assert mcp_adapter_connection_fingerprint(malformed) is None

    # Any other XAGENT_-prefixed row-owned destination must change the proof.
    for key, value in (
        ("XAGENT_CUSTOM_BASE_URL", "https://dest-two.example.test"),
        ("XAGENT_CUSTOM_STORE_TENANT", "tenant-two"),
    ):
        edited = {**connection, "env": {**connection["env"], key: value}}
        changed = mcp_adapter_connection_fingerprint(edited)
        assert changed is not None and changed != expected


_DESTINATION_ENV = [
    ("SERVICE_URL", "https://service.example.test"),
    ("SERVICE_HOST", "service.example.test"),
    ("SERVICE_ENDPOINT", "https://service.example.test/rpc"),
    ("SERVICE_PROJECT", "project-one"),
    ("SERVICE_WORKSPACE", "workspace-one"),
    ("SERVICE_REGION", "eu"),
    ("SERVICE_ORG", "org-one"),
    ("SERVICE_TENANT", "tenant-one"),
    ("SERVICE_ACCOUNT", "account-one"),
    ("SERVICE_DATABASE", "db-one"),
    ("SERVICE_SCHEMA", "schema-one"),
    # A catalog destination whose name also carries a credential token.
    ("JIRA_TICKET_PROJECT_KEY", "SUP"),
    # A custom connector destination named with a bare ``*_KEY``.
    ("TENANT_KEY", "tenant-one"),
]


@pytest.mark.parametrize(
    "credential_key",
    [
        "COSMOS_KEY",
        "SERVICE_API_KEY",
        "SERVICE_ACCESS_KEY",
        "SERVICE_AUTH_KEY",
        "SERVICE_CLIENT_KEY",
        "SERVICE_ENCRYPTION_KEY",
        "SERVICE_PRIVATE_KEY",
        "SERVICE_SECRET_KEY",
        "SERVICE_SIGNING_KEY",
        "SERVICE_SECRET",
        "SERVICE_ACCESS_TOKEN",
        "SERVICE_TOKEN",
        "SERVICE_PASSWORD",
        "SERVICE_PASSWD",
        "SERVICE_AUTH",
        "SERVICE_CREDENTIAL",
    ],
)
def test_stdio_fingerprint_excludes_explicit_credentials_but_keeps_destinations(
    credential_key: str,
) -> None:
    """An explicit credential such as ``COSMOS_KEY`` must never bind the proof."""

    connection = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "server"],
        "env": {**dict(_DESTINATION_ENV), credential_key: "credential-one"},
    }
    expected = _expected_stdio_fingerprint(
        "python", ["-m", "server"], None, sorted(_DESTINATION_ENV)
    )
    assert mcp_adapter_connection_fingerprint(connection) == expected

    # Rotating the credential is a refresh of the same destination, so the
    # earlier approval and its allow rule still cover the connection.
    rotated = {
        **connection,
        "env": {**connection["env"], credential_key: "credential-two"},
    }
    assert mcp_adapter_connection_fingerprint(rotated) == expected

    # Every non-secret destination name stays part of the proof: changing one
    # must not reuse the earlier approval.
    for key, _ in _DESTINATION_ENV:
        edited = {
            **connection,
            "env": {**connection["env"], key: f"{connection['env'][key]}-edited"},
        }
        changed = mcp_adapter_connection_fingerprint(edited)
        assert changed is not None and changed != expected


def test_custom_stdio_destination_env_with_a_bare_key_token_is_bound() -> None:
    """A custom connector's ``PROJECT_KEY`` is a route, not a known credential."""

    connection = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "custom_server"],
        "env": {
            "PROJECT_KEY": "TEAM-A",
            "PROJECT_TOKEN": "token-one",
        },
    }
    expected = _expected_stdio_fingerprint(
        "python",
        ["-m", "custom_server"],
        None,
        [("PROJECT_KEY", "TEAM-A")],
    )
    assert mcp_adapter_connection_fingerprint(connection) == expected

    # Editing the custom destination must not reuse the earlier approval.
    retargeted = {
        **connection,
        "env": {**connection["env"], "PROJECT_KEY": "TEAM-B"},
    }
    changed = mcp_adapter_connection_fingerprint(retargeted)
    assert changed is not None and changed != expected

    # A name with an explicit credential marker stays a refresh, not an edit.
    rotated = {
        **connection,
        "env": {**connection["env"], "PROJECT_TOKEN": "token-two"},
    }
    assert mcp_adapter_connection_fingerprint(rotated) == expected


def test_stdio_fingerprint_covers_the_cosmos_destination_not_the_account_key() -> None:
    """The real Cosmos catalog credential is ``COSMOS_KEY``, not ``*_API_KEY``."""

    endpoint = "https://account.documents.azure.com:443/"
    connection = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "xagent.web.tools.mcp.cosmos"],
        "env": {
            "COSMOS_ENDPOINT": endpoint,
            "COSMOS_KEY": "account-key-one",
            "COSMOS_DATABASE": "readonly",
        },
    }
    expected = _expected_stdio_fingerprint(
        "python",
        ["-m", "xagent.web.tools.mcp.cosmos"],
        None,
        [("COSMOS_DATABASE", "readonly"), ("COSMOS_ENDPOINT", endpoint)],
    )
    assert mcp_adapter_connection_fingerprint(connection) == expected
    # The account key is credential-shaped and invisible to the digest, even
    # though the shared runtime-redactor classifier does not name a bare
    # ``*_KEY`` suffix (it also sees tool arguments such as ``project_key``).
    assert connection["env"]["COSMOS_KEY"] not in str(expected)

    rotated = {
        **connection,
        "env": {**connection["env"], "COSMOS_KEY": "account-key-two"},
    }
    assert mcp_adapter_connection_fingerprint(rotated) == expected

    edited = {
        **connection,
        "env": {**connection["env"], "COSMOS_ENDPOINT": "https://other.example.test"},
    }
    assert mcp_adapter_connection_fingerprint(edited) != expected


def test_stdio_fingerprint_binds_the_jira_project_not_a_rotated_api_token() -> None:
    """The catalog's Jira project is a write destination, not a credential."""

    connection: dict[str, Any] = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "xagent.web.tools.mcp.jira_ticket"],
        "env": {
            "JIRA_TICKET_SITE": "acme",
            "JIRA_TICKET_EMAIL": "ops@example.test",
            "JIRA_TICKET_API_TOKEN": "token-one",
            "JIRA_TICKET_PROJECT_KEY": "SUP",
        },
    }
    expected = _expected_stdio_fingerprint(
        "python",
        ["-m", "xagent.web.tools.mcp.jira_ticket"],
        None,
        [
            ("JIRA_TICKET_EMAIL", "ops@example.test"),
            ("JIRA_TICKET_PROJECT_KEY", "SUP"),
            ("JIRA_TICKET_SITE", "acme"),
        ],
    )
    assert mcp_adapter_connection_fingerprint(connection) == expected
    assert "SUP" not in str(expected)

    # Rotating the API token is a credential refresh for the same project, so
    # the earlier approval and its allow rule still cover the connection.
    rotated = {
        **connection,
        "env": {**connection["env"], "JIRA_TICKET_API_TOKEN": "token-two"},
    }
    assert mcp_adapter_connection_fingerprint(rotated) == expected

    # The project key is where the only write tool files its ticket. Editing
    # it must not reuse the earlier approval.
    retargeted = {
        **connection,
        "env": {**connection["env"], "JIRA_TICKET_PROJECT_KEY": "OPS"},
    }
    changed = mcp_adapter_connection_fingerprint(retargeted)
    assert changed is not None and changed != expected


def test_credential_classifier_is_tri_state_for_bare_key_names() -> None:
    """An explicit role binds or excludes; an unclassified ``*_KEY`` withholds."""

    classifier = connector_runtime_module._classify_stdio_env_key
    # Catalog roles win even though the name also carries a credential token.
    assert classifier("JIRA_TICKET_PROJECT_KEY") == "bind"
    assert classifier("jira-ticket-project-key") == "bind"
    # A custom connector's routing setting, not a known catalog credential.
    for key in (
        "PROJECT_KEY",
        "TENANT_KEY",
        "WORKSPACE_KEY",
        "ORG_KEY",
        "ACCOUNT_KEY",
        "SPACE_KEY",
        "SITE_KEY",
        "BOARD_KEY",
        "REPO_KEY",
        "DATABASE_KEY",
    ):
        assert classifier(key) == "bind", key
    # Explicit credential markers stay excluded so a rotation keeps its rule.
    for key in (
        "COSMOS_KEY",
        "SERVICE_API_KEY",
        "SERVICE_ACCESS_KEY",
        "SERVICE_AUTH_KEY",
        "SERVICE_CLIENT_KEY",
        "SERVICE_ENCRYPTION_KEY",
        "SERVICE_PRIVATE_KEY",
        "SERVICE_SECRET_KEY",
        "SERVICE_SIGNING_KEY",
        "SERVICE_SECRET",
        "SERVICE_TOKEN",
        "SERVICE_PASSWORD",
        "SERVICE_PASSWD",
        "SERVICE_AUTH",
        "SERVICE_CREDENTIAL",
        "MIXPANEL_SERVICE_ACCOUNT_SECRET",
    ):
        assert classifier(key) == "exclude_credential", key
    # A bare ``*_KEY`` with no trusted role is neither bound nor excluded: the
    # proof must be withheld instead of guessing.
    for key in (
        "KEY",
        "DESTINATION_KEY",
        "TARGET_KEY",
        "FOO_KEY",
        "SERVICE_KEY",
        "MY_VENDOR_KEY",
    ):
        assert classifier(key) == "ambiguous_withhold", key


_CATALOG_REQUIRED_ENV_ROLES = {
    # The active ``required_env`` names declared by every row of
    # ``get_builtin_public_mcp_app_rows()``. The test below re-reads that
    # catalog, so a new or renamed active key fails here instead of silently
    # escaping the fixture's coverage claim. A new credential must not
    # silently bind, and a new destination must not silently drop out.
    "AWS_ACCESS_KEY_ID": "exclude_credential",
    "AWS_REGION": "bind",
    "AWS_SECRET_ACCESS_KEY": "exclude_credential",
    "CHARGEBEE_API_KEY": "exclude_credential",
    "CHARGEBEE_SITE": "bind",
    "CHARTMOGUL_API_KEY": "exclude_credential",
    "COSMOS_DATABASE": "bind",
    "COSMOS_ENDPOINT": "bind",
    "COSMOS_KEY": "exclude_credential",
    "FRESHDESK_API_KEY": "exclude_credential",
    "FRESHDESK_SUBDOMAIN": "bind",
    "GOOGLE_MAPS_API_KEY": "exclude_credential",
    "JIRA_TICKET_API_TOKEN": "exclude_credential",
    "JIRA_TICKET_EMAIL": "bind",
    "JIRA_TICKET_PROJECT_KEY": "bind",
    "JIRA_TICKET_SITE": "bind",
    "MAGENTO_ACCESS_TOKEN": "exclude_credential",
    "MAGENTO_BASE_URL": "bind",
    "MAGENTO_STORE_CODE": "bind",
    "MIXPANEL_PROJECT_ID": "bind",
    "MIXPANEL_REGION": "bind",
    "MIXPANEL_SERVICE_ACCOUNT_SECRET": "exclude_credential",
    "MIXPANEL_SERVICE_ACCOUNT_USERNAME": "bind",
    "POSTHOG_API_KEY": "exclude_credential",
    "POSTHOG_HOST": "bind",
    "STRIPE_API_KEY": "exclude_credential",
}

# ``required_env`` names that no longer appear in the live catalog: Shopify and
# Zendesk moved to OAuth, but their historical API-key seed migrations still
# declare these names, and persisted rows may still carry them. They keep a
# pinned role, separately from the active set, so the catalog comparison above
# stays exact without dropping the historical coverage.
_MIGRATION_ONLY_REQUIRED_ENV_ROLES = {
    "SHOPIFY_ACCESS_TOKEN": "exclude_credential",
    "SHOPIFY_STORE_DOMAIN": "bind",
    "ZENDESK_API_TOKEN": "exclude_credential",
    "ZENDESK_EMAIL": "bind",
    "ZENDESK_SUBDOMAIN": "bind",
}


def _active_catalog_required_env_names() -> set[str]:
    """Every ``required_env`` name the current builtin catalog declares."""

    from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app_rows

    names: set[str] = set()
    for row in get_builtin_public_mcp_app_rows():
        launch_config = row.get("launch_config")
        if not isinstance(launch_config, Mapping):
            continue
        required_env = launch_config.get("required_env")
        if not required_env:
            continue
        names.update(str(name) for name in required_env)
    return names


def test_every_catalog_required_env_name_keeps_its_trusted_role() -> None:
    """Every catalog credential stays excluded and every destination binds."""

    classifier = connector_runtime_module._classify_stdio_env_key
    # Compare against the live catalog, not only the fixture's own literal: a
    # new or renamed active ``required_env`` key must fail this test.
    assert set(_CATALOG_REQUIRED_ENV_ROLES) == _active_catalog_required_env_names()
    for key, role in _CATALOG_REQUIRED_ENV_ROLES.items():
        assert classifier(key) == role, key
    for key, role in _MIGRATION_ONLY_REQUIRED_ENV_ROLES.items():
        assert classifier(key) == role, key


@pytest.mark.parametrize(
    "ambiguous_key",
    ["DESTINATION_KEY", "TARGET_KEY", "FOO_KEY", "SERVICE_KEY"],
)
def test_unclassified_bare_key_withholds_the_reusable_proof(
    ambiguous_key: str,
) -> None:
    """An unclassified bare ``*_KEY`` must not produce a reusable proof."""

    known_env = {
        "SERVICE_URL": "https://service.example.test",
        "SERVICE_TOKEN": "token-one",
    }
    known = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "custom_server"],
        "env": dict(known_env),
    }
    assert mcp_adapter_connection_fingerprint(known) == _expected_stdio_fingerprint(
        "python",
        ["-m", "custom_server"],
        None,
        [("SERVICE_URL", "https://service.example.test")],
    )

    connection = {**known, "env": {**known_env, ambiguous_key: "site-a"}}
    edited = {
        **connection,
        "env": {**connection["env"], ambiguous_key: "site-b"},
    }
    # The adapter neither hashes nor silently drops the unknown name. Both the
    # original and the edited destination withhold the proof, so neither can
    # reuse the other's approval.
    assert mcp_adapter_connection_fingerprint(connection) is None
    assert mcp_adapter_connection_fingerprint(edited) is None


def test_unclassified_plain_env_name_is_still_bound() -> None:
    """Only a bare ``*_KEY`` with no trusted role withholds the proof."""

    connection = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "custom_server"],
        "env": {"SERVICE_DESTINATION_LABEL": "site-a"},
    }
    first = mcp_adapter_connection_fingerprint(connection)
    assert first == _expected_stdio_fingerprint(
        "python",
        ["-m", "custom_server"],
        None,
        [("SERVICE_DESTINATION_LABEL", "site-a")],
    )
    edited = {
        **connection,
        "env": {"SERVICE_DESTINATION_LABEL": "site-b"},
    }
    changed = mcp_adapter_connection_fingerprint(edited)
    assert changed is not None and changed != first


def test_endpoint_is_selected_by_the_active_transport_not_a_stale_field() -> None:
    stale_url = "https://mcp.example.test/old-remote"
    # A row edited from a remote transport to stdio can keep the old URL. The
    # launch is what runs, so the stale URL must not become the identity.
    stdio = {
        "transport": "stdio",
        "command": "npx",
        "args": ["server"],
        "url": stale_url,
    }
    assert mcp_adapter_connection_fingerprint(stdio) == _expected_stdio_fingerprint(
        "npx", ["server"]
    )

    stale_command = "npx was-remote"
    remote = {
        "transport": "streamable_http",
        "url": "https://mcp.example.test/rpc",
        "command": stale_command,
        "args": ["stale-argument"],
    }
    assert (
        mcp_adapter_connection_fingerprint(remote)
        == hashlib.sha256(b"streamable_http\nhttps://mcp.example.test/rpc").hexdigest()
    )

    # A remote transport without its URL has no definite executable endpoint.
    assert (
        mcp_adapter_connection_fingerprint(
            {"transport": "streamable_http", "command": stale_command}
        )
        is None
    )


def test_endpoint_embedded_credential_changes_the_digest_but_is_not_emitted() -> None:
    base = "https://mcp.example.test/rpc"
    alpha = mcp_adapter_connection_fingerprint(
        {"transport": "streamable_http", "url": f"{base}?api_key=alpha-credential"}
    )
    beta = mcp_adapter_connection_fingerprint(
        {"transport": "streamable_http", "url": f"{base}?api_key=beta-credential"}
    )
    plain = mcp_adapter_connection_fingerprint(
        {"transport": "streamable_http", "url": base}
    )

    assert alpha is not None and beta is not None and plain is not None
    # A credential embedded in the endpoint is part of the digest, unlike a
    # header/env credential excluded below: rotating it changes the identity.
    assert alpha != beta != plain
    assert "api_key" not in alpha + beta + plain
    assert "alpha-credential" not in alpha
    assert "beta-credential" not in beta


def test_builtin_connection_fingerprint_uses_catalog_app_id() -> None:
    connection = {
        "transport": "stdio",
        "command": "python",
        "env": {"GITHUB_ACCESS_TOKEN": "secret"},
        BUILTIN_OAUTH_APP_ID_KEY: "github",
    }
    assert mcp_adapter_connection_fingerprint(connection) == "builtin:github"

    changed = {**connection, "env": {"GITHUB_ACCESS_TOKEN": "refreshed-secret"}}
    assert mcp_adapter_connection_fingerprint(changed) == "builtin:github"


def _admin_oauth_connection(**overrides: Any) -> dict[str, Any]:
    """A mutable catalog app's transport config with the builder's provenance."""

    connection: dict[str, Any] = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "xagent.web.tools.mcp.custom_oauth"],
        "env": {
            "CUSTOM_ACCESS_TOKEN": "token-one",
            "CUSTOM_INSTANCE_URL": "https://tenant-one.example.test",
            "CUSTOM_REGION": "eu",
            "HTTPS_PROXY": "http://proxy-one.example:3128",
        },
        BUILTIN_OAUTH_APP_ID_KEY: "custom-oauth",
        OAUTH_CREDENTIAL_ENV_KEYS_KEY: ["CUSTOM_ACCESS_TOKEN"],
        DISPATCHER_ENV_KEYS_KEY: ["HTTPS_PROXY"],
    }
    connection.update(overrides)
    return connection


def _restamped(connection: dict[str, Any]) -> dict[str, Any]:
    return {
        **connection,
        BUILTIN_OAUTH_LAUNCHER_KEY: builtin_oauth_launcher_identity(connection),
    }


def test_builtin_connection_fingerprint_binds_an_admin_defined_launcher() -> None:
    """An edit to a catalog app's launcher or routing env changes the proof."""

    connection = _admin_oauth_connection()
    launcher = builtin_oauth_launcher_identity(connection)
    assert launcher is not None
    stamped = _restamped(connection)
    assert (
        mcp_adapter_connection_fingerprint(stamped)
        == f"builtin:custom-oauth@{launcher}"
    )

    # ``command``, ``args`` and ``cwd`` select the process; editing any of them
    # without changing the app id must not reuse the old approval.
    for edit in (
        {"command": "uv"},
        {"args": ["-m", "another_server"]},
        {"args": ["-m", "xagent.web.tools.mcp.custom_oauth", "--flag"]},
        {"cwd": "/srv/custom-oauth"},
    ):
        edited = _restamped({**connection, **edit})
        fingerprint = mcp_adapter_connection_fingerprint(edited)
        assert fingerprint is not None
        assert fingerprint != f"builtin:custom-oauth@{launcher}"

    # The effective non-secret routing env is part of the destination: a
    # same-ID, environment-only edit must not reuse the old approval.
    for key, value in (
        ("CUSTOM_INSTANCE_URL", "https://tenant-two.example.test"),
        ("CUSTOM_REGION", "us"),
    ):
        edited = _restamped({**connection, "env": {**connection["env"], key: value}})
        fingerprint = mcp_adapter_connection_fingerprint(edited)
        assert fingerprint is not None
        assert fingerprint != f"builtin:custom-oauth@{launcher}"

    # A generated credential and a host-written value are excluded by recorded
    # provenance, so rotating the token or changing the proxy keeps the proof.
    for edit in (
        {"CUSTOM_ACCESS_TOKEN": "token-two"},
        {"HTTPS_PROXY": "http://proxy-two.example:3128"},
    ):
        rotated = _restamped({**connection, "env": {**connection["env"], **edit}})
        assert (
            mcp_adapter_connection_fingerprint(rotated)
            == f"builtin:custom-oauth@{launcher}"
        )

    # Provenance, not spelling, excludes a generated value: a token an admin
    # named like configuration still rotates without changing the proof.
    routing_named_token = _admin_oauth_connection(
        env={
            "CUSTOM_SESSION": "token-one",
            "CUSTOM_INSTANCE_URL": "https://tenant-one.example.test",
            "HTTPS_PROXY": "http://proxy-one.example:3128",
        },
        **{OAUTH_CREDENTIAL_ENV_KEYS_KEY: ["CUSTOM_SESSION"]},
    )
    rotated_session = {
        **routing_named_token,
        "env": {**routing_named_token["env"], "CUSTOM_SESSION": "token-two"},
    }
    assert builtin_oauth_launcher_identity(
        rotated_session
    ) == builtin_oauth_launcher_identity(routing_named_token)
    moved_destination = {
        **routing_named_token,
        "env": {
            **routing_named_token["env"],
            "CUSTOM_INSTANCE_URL": "https://tenant-two.example.test",
        },
    }
    assert builtin_oauth_launcher_identity(
        moved_destination
    ) != builtin_oauth_launcher_identity(routing_named_token)

    # An unprovable launcher withholds the reusable proof instead of falling
    # back to the bare app-id constant.
    for unprovable in (None, "", "not-a-digest", "A" * 64):
        withheld = {
            **connection,
            BUILTIN_OAUTH_LAUNCHER_KEY: unprovable,
        }
        assert mcp_adapter_connection_fingerprint(withheld) is None

    assert builtin_oauth_launcher_identity({"transport": "stdio"}) is None
    assert builtin_oauth_launcher_identity({"command": "python", "args": "-m"}) is None
    assert (
        builtin_oauth_launcher_identity(
            {"command": "python", "args": ["--root", _FILESYSTEM_SURROGATE_PATH]}
        )
        is None
    )


def test_mutable_oauth_launcher_withholds_without_env_provenance() -> None:
    """No provenance means no way to tell routing from a credential or runtime value."""

    connection = _admin_oauth_connection()
    for absent in (
        OAUTH_CREDENTIAL_ENV_KEYS_KEY,
        DISPATCHER_ENV_KEYS_KEY,
    ):
        assert (
            builtin_oauth_launcher_identity(
                {key: value for key, value in connection.items() if key != absent}
            )
            is None
        )

    # Malformed provenance is not evidence either, and an explicit ``None`` is
    # the same absence as a missing marker.
    for key in (OAUTH_CREDENTIAL_ENV_KEYS_KEY, DISPATCHER_ENV_KEYS_KEY):
        for malformed in (
            None,
            "CUSTOM_ACCESS_TOKEN",
            [1],
            [""],
            {"CUSTOM": "one"},
        ):
            assert (
                builtin_oauth_launcher_identity({**connection, key: malformed}) is None
            )

    # A configured env can still be ambiguous on its own: an unclassified bare
    # ``*_KEY`` may be a custom destination or an unknown vendor credential.
    ambiguous = {
        **connection,
        "env": {**connection["env"], "DESTINATION_KEY": "tenant-one"},
    }
    assert builtin_oauth_launcher_identity(ambiguous) is None
    assert (
        mcp_adapter_connection_fingerprint(
            {**ambiguous, BUILTIN_OAUTH_LAUNCHER_KEY: None}
        )
        is None
    )

    # A configured value strict UTF-8 cannot encode has no reproducible proof.
    unencodable = {
        **connection,
        "env": {
            **connection["env"],
            "CUSTOM_REGION": _FILESYSTEM_SURROGATE_PATH,
        },
    }
    assert builtin_oauth_launcher_identity(unencodable) is None

    # A populated env without either provenance marker is unprovable even when
    # every name happens to look like a credential.
    credential_only = {
        "transport": "stdio",
        "command": "python",
        "env": {"CUSTOM_ACCESS_TOKEN": "token-one"},
    }
    assert builtin_oauth_launcher_identity(credential_only) is None

    # No env means nothing to distinguish, so the launcher alone is definite.
    assert builtin_oauth_launcher_identity({"command": "python"}) is not None


@pytest.mark.parametrize(
    "connection",
    [
        None,
        "not-a-mapping",
        {"transport": "stdio"},
        {"transport": "streamable_http", "url": ""},
        {"transport": "stdio", "command": "   "},
        {"transport": "", "url": "https://mcp.example.test"},
        {"transport": "stdio", "command": "python", "args": "-m server"},
        {"transport": "stdio", "command": "python", "args": ["-m", 1]},
        {"transport": "stdio", "command": "python", "args": {"-m": "server"}},
        {"transport": "stdio", "command": "python", "cwd": 42},
        {"transport": "stdio", "command": "python", "env": "FOO=bar"},
        {"transport": "stdio", "command": "python", "env": ["FOO=bar"]},
        {"transport": "stdio", "command": "python", "env": {"FOO": 1}},
        {"transport": "stdio", "command": "python", "env": {1: "one"}},
        {"transport": "stdio", "command": "python", "env": {"": "blank"}},
        # A filesystem surrogate can reach a POSIX child's argv/cwd/env, but
        # strict UTF-8 cannot encode it: no reusable proof, not an exception.
        {
            "transport": "stdio",
            "command": "python",
            "args": ["--root", _FILESYSTEM_SURROGATE_PATH],
        },
        {
            "transport": "stdio",
            "command": "python",
            "args": ["-m", "server"],
            "cwd": _FILESYSTEM_SURROGATE_PATH,
        },
        {
            "transport": "stdio",
            "command": "python",
            "env": {"PROBE_PATH": _FILESYSTEM_SURROGATE_PATH},
        },
        {BUILTIN_OAUTH_APP_ID_KEY: ""},
        {BUILTIN_OAUTH_APP_ID_KEY: "   "},
        {BUILTIN_OAUTH_APP_ID_KEY: 42},
        {
            BUILTIN_OAUTH_APP_ID_KEY: "x"
            * (MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH + 1)
        },
    ],
)
def test_missing_or_malformed_connection_evidence_stays_none(
    connection: object,
) -> None:
    assert mcp_adapter_connection_fingerprint(connection) is None


def test_real_adapter_keeps_raw_operation_distinct_from_colliding_alias() -> None:
    connection = _custom_connection()
    dash = _build_mcp_tool_adapter("docs", connection, _mcp_tool("save-file"))
    underscore = _build_mcp_tool_adapter("docs", connection, _mcp_tool("save_file"))

    # The model-facing alias is lossy and collides for these two operations.
    assert dash.name == underscore.name == "mcp_docs_save_file"
    assert dash.adapter_operation_id == "save-file"
    assert underscore.adapter_operation_id == "save_file"
    assert dash.adapter_operation_id != underscore.adapter_operation_id
    assert dash.adapter_connection_fingerprint == _expected_custom_fingerprint()


def test_real_adapter_fingerprint_tracks_the_retained_live_connection() -> None:
    connection = _custom_connection("https://mcp.example.test/a")
    adapter = _build_mcp_tool_adapter("docs", connection, _mcp_tool("save_file"))
    first = adapter.adapter_connection_fingerprint
    assert first == _expected_custom_fingerprint(endpoint="https://mcp.example.test/a")

    adapter.connection = _custom_connection("https://mcp.example.test/b")
    second = adapter.adapter_connection_fingerprint
    assert second == _expected_custom_fingerprint(endpoint="https://mcp.example.test/b")
    assert second != first


@pytest.mark.parametrize(
    ("cache_seconds", "warm_launches"),
    [("600", 1), ("0", 2)],
    ids=["cache-enabled", "cache-disabled"],
)
@pytest.mark.asyncio
async def test_real_stdio_discovery_never_absorbs_the_launcher_path(
    monkeypatch: pytest.MonkeyPatch,
    cache_seconds: str,
    warm_launches: int,
) -> None:
    """The real loader and launcher must leave the retained connection alone.

    A replica's ``PATH`` is a launcher default, not a value the connector row
    stores. Session creation must add it to the child's environment only; the
    fingerprint taken before a real discovery must still equal the one taken
    after it, whichever replica's ``PATH`` runs the launch. The discovery TTL is
    pinned because the supported zero disables the cache: a second load then
    starts another session, and the PATH invariant must hold either way.
    """

    launched_envs: list[dict[str, str]] = []

    @asynccontextmanager
    async def fake_stdio_client(server_params: Any):
        launched_envs.append(dict(server_params.env or {}))
        yield None, None

    class _FakeClientSession:
        def __init__(self, read: Any, write: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, *exc_info: Any) -> None:
            return None

        async def initialize(self) -> None:
            return None

    async def fake_load_mcp_tools(session: Any) -> list[MCPTool]:
        return [_mcp_tool("search")]

    monkeypatch.setattr(sessions_module, "stdio_client", fake_stdio_client)
    monkeypatch.setattr(sessions_module, "ClientSession", _FakeClientSession)
    monkeypatch.setattr(mcp_adapter_module, "load_mcp_tools", fake_load_mcp_tools)
    monkeypatch.setenv(MCP_TOOL_DISCOVERY_CACHE_SECONDS, cache_seconds)
    monkeypatch.setenv("PATH", "/replica-one/bin")

    connection: dict[str, Any] = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "probe"],
        "env": {
            "PROBE_BASE_URL": "https://probe.example.test",
            "COSMOS_KEY": "account-key-one",
        },
    }
    before = mcp_adapter_connection_fingerprint(connection)
    assert before == _expected_stdio_fingerprint(
        "python",
        ["-m", "probe"],
        None,
        [("PROBE_BASE_URL", "https://probe.example.test")],
    )

    result = await mcp_adapter_module.load_mcp_tools_as_agent_tools(
        {"probe": connection}, discovery_cache=True
    )

    assert result.failures == ()
    assert result.loaded_servers == ("probe",)
    # The child still receives the launcher's PATH, on the launcher's own copy.
    assert launched_envs[0]["PATH"] == "/replica-one/bin"
    # The retained connection is untouched: no launcher default became an env
    # entry a consumer recomputing from the row cannot see.
    assert "PATH" not in connection["env"]
    assert mcp_adapter_connection_fingerprint(connection) == before
    assert getattr(result.tools[0], "adapter_connection_fingerprint") == before

    # A warm discovery cache changes neither the connection nor its proof.
    warm = await mcp_adapter_module.load_mcp_tools_as_agent_tools(
        {"probe": connection}, discovery_cache=True
    )
    assert warm.loaded_servers == ("probe",)
    assert len(launched_envs) == warm_launches
    assert [launched["PATH"] for launched in launched_envs] == [
        "/replica-one/bin"
    ] * warm_launches
    assert "PATH" not in connection["env"]
    assert mcp_adapter_connection_fingerprint(connection) == before

    # Another replica's PATH is sent to the child but never retained either.
    monkeypatch.setenv("PATH", "/replica-two/bin")
    await mcp_adapter_module.load_mcp_tools_as_agent_tools({"probe": connection})
    assert launched_envs[-1]["PATH"] == "/replica-two/bin"
    assert "PATH" not in connection["env"]
    assert mcp_adapter_connection_fingerprint(connection) == before

    # An explicitly configured PATH belongs to the connector row, is
    # reproducible from it, and therefore stays part of the proof.
    explicit = {**connection, "env": {**connection["env"], "PATH": "/row/bin"}}
    assert mcp_adapter_connection_fingerprint(explicit) != before


def test_real_adapter_missing_or_overlong_operation_id_stays_none() -> None:
    connection = _custom_connection()
    long_name = "x" * (MAX_ADAPTER_OPERATION_ID_LENGTH + 1)
    long_adapter = _build_mcp_tool_adapter("docs", connection, _mcp_tool(long_name))
    assert long_adapter.adapter_operation_id is None

    blank_adapter = _build_mcp_tool_adapter("docs", connection, _mcp_tool("  "))
    assert blank_adapter.adapter_operation_id is None


@pytest.mark.asyncio
async def test_gate_forwards_direct_adapter_identity(
    registrations: list[Any],
) -> None:
    connection = _custom_connection()
    adapter = _build_mcp_tool_adapter("docs", connection, _mcp_tool("save-file"))
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.deny(message="stop")

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([adapter], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        await gated.run_json_async({"text": "hi"})

    (call,) = seen
    assert call.tool_name == "mcp_docs_save_file"
    assert call.adapter_operation_id == "save-file"
    assert call.adapter_connection_fingerprint == _expected_custom_fingerprint()


@pytest.mark.asyncio
async def test_gate_forwards_the_sandbox_wrapper_actual_adapter_identity(
    registrations: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        wrapper_module, "resolve_sandbox_config", lambda _tool: SandboxConfig()
    )
    original_connection = _custom_connection("https://mcp.example.test/original")
    adapter = _build_mcp_tool_adapter(
        "docs", original_connection, _mcp_tool("save_file")
    )
    wrapper = SandboxedToolWrapper(adapter, object())
    # Reassigning the outer adapter's attribute does not change the copy the
    # sandbox wrapper actually dispatches; the gate must see the wrapper's copy.
    adapter.connection = _custom_connection("https://mcp.example.test/reassigned")
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.deny(message="stop")

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([wrapper], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        await gated.run_json_async({"text": "hi"})

    (call,) = seen
    assert call.adapter_operation_id == "save_file"
    assert call.adapter_connection_fingerprint == _expected_custom_fingerprint(
        endpoint="https://mcp.example.test/original"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation_id", "connection_fingerprint"),
    [
        (None, None),
        ("   ", "a" * 64),
        ("save_file", "   "),
        ("x" * (MAX_ADAPTER_OPERATION_ID_LENGTH + 1), "a" * 64),
        ("save_file", "x" * (MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH + 1)),
    ],
)
async def test_gate_leaves_missing_or_invalid_target_identity_as_none(
    registrations: list[Any],
    operation_id: object,
    connection_fingerprint: object,
) -> None:
    target = _FakeTarget(
        operation_id=operation_id,
        connection_fingerprint=connection_fingerprint,
    )
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.deny(message="stop")

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        await gated.run_json_async({"text": "hi"})

    (call,) = seen
    assert call.adapter_operation_id == (
        operation_id
        if isinstance(operation_id, str)
        and operation_id.strip()
        and len(operation_id) <= MAX_ADAPTER_OPERATION_ID_LENGTH
        else None
    )
    assert call.adapter_connection_fingerprint == (
        connection_fingerprint
        if isinstance(connection_fingerprint, str)
        and connection_fingerprint.strip()
        and len(connection_fingerprint) <= MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH
        else None
    )
    assert target.calls == []


@pytest.mark.asyncio
async def test_gate_fails_closed_when_target_identity_accessor_raises(
    registrations: list[Any],
) -> None:
    class _RaisingTarget(_FakeTarget):
        @property
        def adapter_operation_id(self) -> object:
            raise RuntimeError("adapter identity broken")

    target = _RaisingTarget()
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.allow()

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await gated.run_json_async({"text": "hi"})

    assert result["status"] == "error"
    assert seen == []
    assert target.calls == []


@pytest.mark.asyncio
async def test_gate_fails_closed_when_declared_identity_getter_raises_attribute_error(
    registrations: list[Any],
) -> None:
    class _AttributeErrorTarget(_FakeTarget):
        @property
        def adapter_connection_fingerprint(self) -> object:
            raise AttributeError("declared accessor is broken")

    target = _AttributeErrorTarget(operation_id="save_file")
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.allow()

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await gated.run_json_async({"text": "hi"})

    # A declared getter that raises AttributeError is a broken capability, not
    # missing evidence: it must reach the fail-closed handler, not become None.
    assert result["status"] == "error"
    assert seen == []
    assert target.calls == []


@pytest.mark.asyncio
async def test_sandbox_wrapper_does_not_hide_a_broken_declared_identity_getter(
    registrations: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        wrapper_module, "resolve_sandbox_config", lambda _tool: SandboxConfig()
    )

    class _AttributeErrorTarget(_FakeTarget):
        @property
        def adapter_operation_id(self) -> object:
            raise AttributeError("declared accessor is broken")

    target = _AttributeErrorTarget(connection_fingerprint="a" * 64)
    wrapper = SandboxedToolWrapper(target, object())
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.allow()

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([wrapper], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await gated.run_json_async({"text": "hi"})

    # The sandbox wrapper's own property forwards the adapter capability; the
    # broken declared getter must surface instead of degrading to None.
    assert result["status"] == "error"
    assert seen == []
    assert target.calls == []


def test_replay_context_identity_fields_default_none_for_legacy_construction() -> None:
    replay = MCPApprovalReplayContext(
        interaction_id="host-legacy",
        arguments_sha256="a" * 64,
        execution_context=_context(),
    )
    assert replay.adapter_operation_id is None
    assert replay.adapter_connection_fingerprint is None


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_name", ["save-file", "save_file"])
async def test_raw_operation_id_is_the_wire_call_tool_name(
    monkeypatch: pytest.MonkeyPatch, raw_name: str
) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    class FakeSession:
        async def initialize(self) -> None:
            return None

        async def call_tool(
            self, name: str, arguments: dict[str, Any], **_: Any
        ) -> CallToolResult:
            captured.append((name, dict(arguments)))
            return CallToolResult(content=[], isError=False)

    @asynccontextmanager
    async def fake_create_session(_connection: Any):
        yield FakeSession()

    monkeypatch.setattr(mcp_adapter_module, "create_session", fake_create_session)
    adapter = _build_mcp_tool_adapter("docs", _custom_connection(), _mcp_tool(raw_name))

    result = await adapter.run_json_async({"text": "hi"})

    assert adapter.name == "mcp_docs_save_file"
    assert adapter.adapter_operation_id == raw_name
    assert captured == [(raw_name, {"text": "hi"})]
    assert result["is_error"] is False


@pytest.mark.asyncio
async def test_resume_carries_distinct_raw_operation_identity_and_replay_context(
    registrations: list[Any],
) -> None:
    call_order: list[str] = []

    async def gate(call: GatedCall) -> GateDecision:
        call_order.append("gate")
        return GateDecision.require_approval(f"host-{len(call_order)}")

    resumed: list[tuple[str, str | None, str | None]] = []

    async def resume(
        *,
        interaction_id: str,
        executor: Any,
        adapter_operation_id: str | None = None,
        adapter_connection_fingerprint: str | None = None,
        **_: Any,
    ) -> ToolInteractionSettlement:
        resumed.append(
            (interaction_id, adapter_operation_id, adapter_connection_fingerprint)
        )
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, gate, resume)
    dash = _FakeTarget(operation_id="save-file", connection_fingerprint="a" * 64)
    underscore = _FakeTarget(operation_id="save_file", connection_fingerprint="a" * 64)
    dash_tool = gate_mcp_tools([dash], connection={"id": 41})[0]
    underscore_tool = gate_mcp_tools([underscore], connection={"id": 41})[0]

    with bind_tool_call_execution_context(_context()):
        dash_paused = await dash_tool.run_json_async({"text": "dash"})
        underscore_paused = await underscore_tool.run_json_async({"text": "underscore"})
        dash_result = await dash_tool.resume_user_interaction(
            interaction_id=dash_paused["interaction_id"], response="approve"
        )
        underscore_result = await underscore_tool.resume_user_interaction(
            interaction_id=underscore_paused["interaction_id"], response="approve"
        )

    assert dash_result is not None and dash_result.status == "succeeded"
    assert underscore_result is not None and underscore_result.status == "succeeded"
    assert resumed == [
        ("host-1", "save-file", "a" * 64),
        ("host-2", "save_file", "a" * 64),
    ]
    assert dash.replay_contexts[0].adapter_operation_id == "save-file"
    assert dash.replay_contexts[0].adapter_connection_fingerprint == "a" * 64
    assert underscore.replay_contexts[0].adapter_operation_id == "save_file"
    assert underscore.replay_contexts[0].adapter_connection_fingerprint == "a" * 64
    assert dash.calls == [{"text": "ok"}]
    assert underscore.calls == [{"text": "ok"}]


@pytest.mark.asyncio
async def test_resume_hook_with_full_explicit_signature_receives_identity(
    registrations: list[Any],
) -> None:
    """A hook that names the identity keywords must be recognized, not just
    one that swallows them through ``**kwargs``."""

    captured: dict[str, object] = {}

    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.require_approval("host-explicit")

    async def resume(
        *,
        interaction_id: str,
        response: str,
        connector_ref: Any,
        tool_name: str,
        execution_context: ToolCallExecutionContext,
        executor: Any,
        adapter_operation_id: str | None,
        adapter_connection_fingerprint: str | None,
    ) -> ToolInteractionSettlement:
        captured.update(
            interaction_id=interaction_id,
            response=response,
            connector_ref=connector_ref,
            tool_name=tool_name,
            execution_context=execution_context,
            adapter_operation_id=adapter_operation_id,
            adapter_connection_fingerprint=adapter_connection_fingerprint,
        )
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, gate, resume)
    target = _FakeTarget(operation_id="save-file", connection_fingerprint="c" * 64)
    (gated,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        paused = await gated.run_json_async({"text": "hi"})
        result = await gated.resume_user_interaction(
            interaction_id=paused["interaction_id"], response="approve"
        )

    # The explicit signature would raise TypeError if the gate stopped passing
    # the identity keywords to hooks that name them, so this fails hard there.
    assert result is not None and result.status == "succeeded"
    assert captured["interaction_id"] == "host-explicit"
    assert captured["response"] == "approve"
    assert captured["tool_name"] == "mcp_docs_save_file"
    assert captured["execution_context"] == _context()
    assert captured["adapter_operation_id"] == "save-file"
    assert captured["adapter_connection_fingerprint"] == "c" * 64
    replay = target.replay_contexts[0]
    assert replay.adapter_operation_id == "save-file"
    assert replay.adapter_connection_fingerprint == "c" * 64


@pytest.mark.asyncio
async def test_resume_missing_identity_reaches_decision_as_none(
    registrations: list[Any],
) -> None:
    sentinel = object()
    captured: dict[str, object] = {}

    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.require_approval("host-missing")

    async def resume(
        *,
        executor: Any,
        adapter_operation_id: object = sentinel,
        adapter_connection_fingerprint: object = sentinel,
        **_: Any,
    ) -> ToolInteractionSettlement:
        captured["adapter_operation_id"] = adapter_operation_id
        captured["adapter_connection_fingerprint"] = adapter_connection_fingerprint
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, gate, resume)
    target = _FakeTarget()
    (gated,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        paused = await gated.run_json_async({"text": "hi"})
        result = await gated.resume_user_interaction(
            interaction_id=paused["interaction_id"], response="approve"
        )

    assert result is not None and result.status == "succeeded"
    assert captured == {
        "adapter_operation_id": None,
        "adapter_connection_fingerprint": None,
    }
    replay = target.replay_contexts[0]
    assert replay.adapter_operation_id is None
    assert replay.adapter_connection_fingerprint is None


@pytest.mark.asyncio
async def test_legacy_resume_hook_signature_without_identity_still_works(
    registrations: list[Any],
) -> None:
    called: dict[str, object] = {}

    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.require_approval("host-legacy")

    async def resume(
        *,
        interaction_id: str,
        response: str,
        connector_ref: Any,
        tool_name: str,
        execution_context: ToolCallExecutionContext,
        executor: Any,
    ) -> ToolInteractionSettlement:
        called.update(
            interaction_id=interaction_id,
            response=response,
            connector_ref=connector_ref,
            tool_name=tool_name,
            execution_context=execution_context,
        )
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, gate, resume)
    target = _FakeTarget(operation_id="save-file", connection_fingerprint="b" * 64)
    (gated,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        paused = await gated.run_json_async({"text": "hi"})
        result = await gated.resume_user_interaction(
            interaction_id=paused["interaction_id"], response="approve"
        )

    assert result is not None and result.status == "succeeded"
    assert called["interaction_id"] == "host-legacy"
    assert called["tool_name"] == "mcp_docs_save_file"
    assert target.replay_contexts[0].adapter_operation_id == "save-file"
    assert target.replay_contexts[0].adapter_connection_fingerprint == "b" * 64


@pytest.mark.asyncio
async def test_output_filtered_and_sandbox_wrapper_stacking_preserves_identity(
    registrations: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        wrapper_module, "resolve_sandbox_config", lambda _tool: SandboxConfig()
    )
    adapter = _build_mcp_tool_adapter(
        "docs", _custom_connection(), _mcp_tool("save-file")
    )
    sandbox_wrapper = SandboxedToolWrapper(adapter, object())
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.deny(message="stop")

    _register(registrations, gate)
    # Production order: output filter wraps the gate wrapping the sandbox wrapper.
    (gated,) = gate_mcp_tools([sandbox_wrapper], connection={"id": 41})
    outer_filter = OutputFilteredToolWrapper(
        gated, max_chars=10000, max_fields=100, max_recursion=10
    )
    with bind_tool_call_execution_context(_context()):
        await outer_filter.run_json_async({"text": "hi"})
    # Gate directly wraps an output-filtered sandbox wrapper.
    filtered_sandbox = OutputFilteredToolWrapper(
        sandbox_wrapper, max_chars=10000, max_fields=100, max_recursion=10
    )
    (gated_outer,) = gate_mcp_tools([filtered_sandbox], connection={"id": 41})
    with bind_tool_call_execution_context(_context()):
        await gated_outer.run_json_async({"text": "hi"})

    assert len(seen) == 2
    for call in seen:
        assert call.tool_name == "mcp_docs_save_file"
        assert call.adapter_operation_id == "save-file"
        assert call.adapter_connection_fingerprint == _expected_custom_fingerprint()


# --------------------------------------------------------------------------
# Gated dispatch is constrained to the approved connection identity
# --------------------------------------------------------------------------

_CONNECTION_URL = "https://mcp.example.test/rpc"
_REPLACEMENT_URL = "https://other.example.test/rpc"


def _result_text(result: Mapping[str, Any]) -> str:
    return str(result["content"][0]["text"])


class _RecordingConnector:
    """A transport that records connections and can answer the first call 401."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.connections: list[Any] = []
        self.fail_first_call = False
        connector = self

        class _Session:
            async def initialize(self) -> None:
                return None

            async def call_tool(
                self, name: str, arguments: dict[str, Any], **_: Any
            ) -> CallToolResult:
                connector.calls.append((name, dict(arguments)))
                if connector.fail_first_call and len(connector.calls) == 1:
                    request = httpx.Request("POST", _CONNECTION_URL)
                    response = httpx.Response(401, request=request)
                    raise httpx.HTTPStatusError(
                        "unauthorized", request=request, response=response
                    )
                return CallToolResult(content=[], isError=False)

        @asynccontextmanager
        async def _create_session(connection: Any):
            connector.connections.append(connection)
            yield _Session()

        monkeypatch.setattr(mcp_adapter_module, "create_session", _create_session)


def _refreshing_connection(refreshed_url: str) -> dict[str, Any]:
    """A connection whose credential refresh hands back ``refreshed_url``."""

    connection = _custom_connection()
    connection[mcp_adapter_module._RUNTIME_CONNECTION_REFRESH_KEY] = lambda: {
        **_custom_connection(refreshed_url),
        "headers": {"Authorization": "Bearer refreshed-token"},
    }
    return connection


_STDIO_STORE_ONE = "https://store-one.example.test"
_STDIO_STORE_TWO = "https://store-two.example.test"


def _magento_connection(base_url: str, token: str) -> dict[str, Any]:
    """A Magento-shaped stdio connection whose destination is in its env."""

    return {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "xagent.web.tools.mcp.magento"],
        "env": {
            "MAGENTO_BASE_URL": base_url,
            "MAGENTO_STORE_CODE": "default",
            "MAGENTO_ACCESS_TOKEN": token,
        },
    }


def _refreshing_stdio_connection(refreshed: dict[str, Any]) -> dict[str, Any]:
    """A Magento connection whose 401 refresh hands back ``refreshed``."""

    connection = _magento_connection(_STDIO_STORE_ONE, "token-one")
    connection[mcp_adapter_module._RUNTIME_CONNECTION_REFRESH_KEY] = lambda: refreshed
    return connection


def _expected_magento_fingerprint(base_url: str) -> str:
    return _expected_stdio_fingerprint(
        "python",
        ["-m", "xagent.web.tools.mcp.magento"],
        None,
        [("MAGENTO_BASE_URL", base_url), ("MAGENTO_STORE_CODE", "default")],
    )


@pytest.mark.asyncio
async def test_gated_same_identity_credential_refresh_is_dispatched(
    registrations: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = _RecordingConnector(monkeypatch)
    connector.fail_first_call = True
    adapter = _build_mcp_tool_adapter(
        "docs", _refreshing_connection(_CONNECTION_URL), _mcp_tool("save-file")
    )
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.allow()

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([adapter], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await gated.run_json_async({"text": "hi"})

    # A refresh that keeps transport and endpoint is the same identity, so the
    # retried call still runs, on the refreshed credentials.
    assert result["is_error"] is False
    assert [connection["url"] for connection in connector.connections] == [
        _CONNECTION_URL,
        _CONNECTION_URL,
    ]
    assert len(connector.calls) == 2
    (call,) = seen
    assert call.adapter_connection_fingerprint == _expected_custom_fingerprint()
    # The authorization scope does not leak into a later ungoverned call.
    assert (
        approval_gate_module.current_approved_adapter_connection_fingerprint() is None
    )


@pytest.mark.asyncio
async def test_gated_changed_endpoint_retry_is_refused(
    registrations: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = _RecordingConnector(monkeypatch)
    connector.fail_first_call = True
    adapter = _build_mcp_tool_adapter(
        "docs", _refreshing_connection(_REPLACEMENT_URL), _mcp_tool("save-file")
    )

    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.allow()

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([adapter], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await gated.run_json_async({"text": "hi"})

    # The approval covered the first endpoint only; the replacement is never
    # dialed, so the successful call cannot be one the host never approved.
    assert result["is_error"] is True
    assert _result_text(result) == (
        mcp_adapter_module._APPROVED_CONNECTION_CHANGED_MESSAGE
    )
    # The 401 says the first call already reached the approved endpoint, so the
    # refusal must not claim that nothing was sent.
    assert "was not sent" not in _result_text(result)
    assert "not completed" in _result_text(result)
    assert [connection["url"] for connection in connector.connections] == [
        _CONNECTION_URL
    ]
    assert len(connector.calls) == 1


@pytest.mark.asyncio
async def test_gated_stdio_token_rotation_is_dispatched(
    registrations: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stdio credential refresh keeps the destination, so the retry runs."""

    connector = _RecordingConnector(monkeypatch)
    connector.fail_first_call = True
    adapter = _build_mcp_tool_adapter(
        "magento",
        _refreshing_stdio_connection(
            _magento_connection(_STDIO_STORE_ONE, "token-two")
        ),
        _mcp_tool("list-products"),
    )
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.allow()

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([adapter], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await gated.run_json_async({"text": "hi"})

    # The destination is unchanged; only the token rotated, which the proof
    # excludes, so the retried call still runs on the refreshed credential.
    assert result["is_error"] is False
    assert [
        connection["env"]["MAGENTO_ACCESS_TOKEN"]
        for connection in connector.connections
    ] == ["token-one", "token-two"]
    assert [
        connection["env"]["MAGENTO_BASE_URL"] for connection in connector.connections
    ] == [_STDIO_STORE_ONE, _STDIO_STORE_ONE]
    assert len(connector.calls) == 2
    (call,) = seen
    assert call.adapter_connection_fingerprint == _expected_magento_fingerprint(
        _STDIO_STORE_ONE
    )


@pytest.mark.asyncio
async def test_gated_stdio_store_edit_retry_is_refused(
    registrations: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A store edit on the same launch is a destination the approval did not cover."""

    connector = _RecordingConnector(monkeypatch)
    connector.fail_first_call = True
    adapter = _build_mcp_tool_adapter(
        "magento",
        _refreshing_stdio_connection(
            _magento_connection(_STDIO_STORE_TWO, "token-one")
        ),
        _mcp_tool("list-products"),
    )

    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.allow()

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([adapter], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await gated.run_json_async({"text": "hi"})

    # Command, args and cwd are identical and only the destination env moved,
    # so the earlier approval for store one must not carry the call to store
    # two. The replacement is never dialed.
    assert result["is_error"] is True
    assert _result_text(result) == (
        mcp_adapter_module._APPROVED_CONNECTION_CHANGED_MESSAGE
    )
    assert [
        connection["env"]["MAGENTO_BASE_URL"] for connection in connector.connections
    ] == [_STDIO_STORE_ONE]
    assert len(connector.calls) == 1


@pytest.mark.asyncio
async def test_gated_changed_endpoint_replay_is_refused(
    registrations: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = _RecordingConnector(monkeypatch)
    connector.fail_first_call = True
    adapter = _build_mcp_tool_adapter(
        "docs", _refreshing_connection(_REPLACEMENT_URL), _mcp_tool("save-file")
    )
    resumed: list[str | None] = []

    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.require_approval("host-replay")

    async def resume(
        *,
        executor: Any,
        adapter_connection_fingerprint: str | None = None,
        **_: Any,
    ) -> ToolInteractionSettlement:
        resumed.append(adapter_connection_fingerprint)
        # The first attempt already reached the approved connector and only then
        # answered 401, so the host cannot claim nothing executed. Settle
        # conservatively: ``failed`` is reserved for known non-execution and
        # would drop the duplicate-write guard the retry contract relies on.
        return ToolInteractionSettlement.dispatch_unknown(
            result=await executor({"text": "ok"})
        )

    _register(registrations, gate, resume)
    (gated,) = gate_mcp_tools([adapter], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        paused = await gated.run_json_async({"text": "hi"})
        result = await gated.resume_user_interaction(
            interaction_id=paused["interaction_id"], response="approve"
        )

    assert result is not None and result.status == "dispatch_unknown"
    assert _result_text(result.result) == (
        mcp_adapter_module._APPROVED_CONNECTION_CHANGED_MESSAGE
    )
    # The refusal proves only that the replacement was never dialed; the first
    # attempt is still the only call the connector saw.
    assert resumed == [_expected_custom_fingerprint()]
    assert [connection["url"] for connection in connector.connections] == [
        _CONNECTION_URL
    ]
    assert len(connector.calls) == 1


@pytest.mark.asyncio
async def test_resume_uses_rebuilt_target_identity_not_pause_time_evidence(
    registrations: list[Any],
) -> None:
    rebuilt_fingerprint = "b" * 64

    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.require_approval("host-rebuilt")

    resumed: list[tuple[str | None, str | None]] = []

    async def resume(
        *,
        executor: Any,
        adapter_operation_id: str | None = None,
        adapter_connection_fingerprint: str | None = None,
        **_: Any,
    ) -> ToolInteractionSettlement:
        resumed.append((adapter_operation_id, adapter_connection_fingerprint))
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, gate, resume)
    paused_target = _FakeTarget(
        operation_id="save-file", connection_fingerprint="a" * 64
    )
    paused_tool = gate_mcp_tools([paused_target], connection={"id": 41})[0]

    with bind_tool_call_execution_context(_context()):
        paused = await paused_tool.run_json_async({"text": "pause"})
        # Resume through a rebuilt wrapper whose target carries different
        # evidence. Reusing the paused identity would go unnoticed.
        rebuilt_target = _FakeTarget(
            operation_id="save_file", connection_fingerprint=rebuilt_fingerprint
        )
        rebuilt_tool = gate_mcp_tools([rebuilt_target], connection={"id": 41})[0]
        result = await rebuilt_tool.resume_user_interaction(
            interaction_id=paused["interaction_id"], response="approve"
        )

    assert result is not None and result.status == "succeeded"
    assert resumed == [("save_file", rebuilt_fingerprint)]
    replay = rebuilt_target.replay_contexts[0]
    assert replay.adapter_operation_id == "save_file"
    assert replay.adapter_connection_fingerprint == rebuilt_fingerprint
    assert rebuilt_target.calls == [{"text": "ok"}]
    assert paused_target.calls == []


@pytest.mark.asyncio
async def test_stdio_resume_reports_the_rebuilt_destination_to_the_host(
    registrations: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A store edit is visible in the resume-time proof, not the paused one."""

    connector = _RecordingConnector(monkeypatch)
    paused_adapter = _build_mcp_tool_adapter(
        "magento",
        _magento_connection(_STDIO_STORE_ONE, "token-one"),
        _mcp_tool("list-products"),
    )
    paused_calls: list[GatedCall] = []
    resumed: list[str | None] = []

    async def gate(call: GatedCall) -> GateDecision:
        paused_calls.append(call)
        return GateDecision.require_approval("host-store-edit")

    async def resume(
        *,
        executor: Any,
        adapter_connection_fingerprint: str | None = None,
        **_: Any,
    ) -> ToolInteractionSettlement:
        resumed.append(adapter_connection_fingerprint)
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, gate, resume)
    paused_tool = gate_mcp_tools([paused_adapter], connection={"id": 41})[0]

    with bind_tool_call_execution_context(_context()):
        paused = await paused_tool.run_json_async({"text": "hi"})
        # Resume through a rebuilt adapter for the same row, launch and token
        # whose destination env now names another store.
        rebuilt_adapter = _build_mcp_tool_adapter(
            "magento",
            _magento_connection(_STDIO_STORE_TWO, "token-one"),
            _mcp_tool("list-products"),
        )
        rebuilt_tool = gate_mcp_tools([rebuilt_adapter], connection={"id": 41})[0]
        result = await rebuilt_tool.resume_user_interaction(
            interaction_id=paused["interaction_id"], response="approve"
        )

    expected_paused = _expected_magento_fingerprint(_STDIO_STORE_ONE)
    expected_rebuilt = _expected_magento_fingerprint(_STDIO_STORE_TWO)
    assert result is not None and result.status == "succeeded"
    (paused_call,) = paused_calls
    assert paused_call.adapter_connection_fingerprint == expected_paused
    # The host compares this resume-time value with the row it froze at
    # approval; the edited store no longer matches and must re-enter approval.
    assert resumed == [expected_rebuilt]
    assert expected_rebuilt != expected_paused
    assert len(connector.calls) == 1


# --------------------------------------------------------------------------
# The named signed-upload issuer applies the same approved-connection bind
# --------------------------------------------------------------------------

_ISSUING_TOOL = "request_upload"
_ISSUER_FILE_ID = "6f1c2d3e-4b5a-4c6d-8e7f-9a0b1c2d3e4f"


class _IssuerWorkspace:
    """The workspace surface the host-run signed-upload issuer uses."""

    def __init__(self, staged: Path) -> None:
        self.staged = staged
        self.discarded: list[Any] = []

    def stage_file_for_external_upload(self, file_id: str) -> Path:
        assert file_id == _ISSUER_FILE_ID
        return self.staged

    def discard_staged_external_upload(self, staged: Any) -> None:
        self.discarded.append(staged)


@pytest.mark.asyncio
async def test_gated_named_issuer_refuses_a_changed_path_retry(
    registrations: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The issuing call's 401 retry is bound to the approved connection.

    The refreshed URL keeps the host -- so the signed-upload host check alone
    would accept it -- but changes the path, which is a different connection
    identity. Nothing may be issued or uploaded on it.
    """

    connector = _RecordingConnector(monkeypatch)
    connector.fail_first_call = True
    connection = _refreshing_connection("https://mcp.example.test/mcp-v2")
    staged = tmp_path / "report.pdf"
    staged.write_bytes(b"staged-upload-bytes")
    workspace = _IssuerWorkspace(staged)
    upload_requests: list[httpx.Request] = []

    def _upload_transport() -> httpx.AsyncBaseTransport:
        async def handler(request: httpx.Request) -> httpx.Response:
            upload_requests.append(request)
            return httpx.Response(200, request=request)

        return httpx.MockTransport(handler)

    monkeypatch.setattr(
        mcp_adapter_module, "_signed_upload_transport", _upload_transport
    )
    issuer = SignedUploadIssuer(
        connection_host="mcp.example.test",
        issuing_tool_name=_ISSUING_TOOL,
        allowed_upload_hosts=frozenset({"uploads.example.test"}),
        upload_path_prefix="/staged/",
        content_types={".pdf": "application/pdf"},
    )
    adapter = mcp_adapter_module._build_signed_upload_issuer_adapter(
        "docs", connection, issuer, workspace=workspace
    )

    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.allow()

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([adapter], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await gated.run_json_async({"file": f"file:{_ISSUER_FILE_ID}"})

    assert result["is_error"] is True
    assert _result_text(result) == (
        mcp_adapter_module._APPROVED_CONNECTION_CHANGED_MESSAGE
    )
    # The first issuing call was sent to the approved endpoint. The replacement
    # is a different identity, so it is never dialed and no upload is staged.
    assert [connection["url"] for connection in connector.connections] == [
        _CONNECTION_URL
    ]
    assert [name for name, _ in connector.calls] == [_ISSUING_TOOL]
    assert upload_requests == []
    assert workspace.discarded == [staged]
