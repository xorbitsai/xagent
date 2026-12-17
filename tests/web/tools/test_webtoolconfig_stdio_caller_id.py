"""Coverage for the caller-id env injection site inside
WebToolConfig._build_mcp_server_config's plain-stdio branch.

Every other test of this mechanism exercises
mcp_runtime.build_mcp_runtime_connection only; this file targets the
independent injection at config.py's stdio branch, whose only other caller
is _build_oauth_mcp_stdio_transport_config (a different code path). Deleting
that line previously failed nothing in the suite.

The same builder owns the dispatcher-env provenance the adapter connection
proof reads: it records the caller id and the Jira Ticket file allowlist it
writes, and nothing else, so a connector-row value that merely shares a
dispatcher-looking name stays bound."""

import asyncio
from types import SimpleNamespace

from xagent.core.tools.adapters.vibe.connector_runtime import (
    DISPATCHER_ENV_KEYS_KEY,
    mcp_adapter_connection_fingerprint,
)
from xagent.web.tools.config import WebToolConfig


def _stdio_server(**overrides):
    defaults = dict(
        id=5,
        name="Test Stdio Server",
        transport="stdio",
        description="",
        command="python",
        args=["-m", "xagent.web.tools.mcp.aws"],
        env={"FOO": "bar"},
        cwd=None,
        managed="external",
        docker_url=None,
        docker_image=None,
        docker_environment=None,
        docker_working_dir=None,
        volumes=None,
        bind_ports=None,
        restart_policy=None,
        auto_start=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_build_mcp_server_config_injects_caller_id_for_plain_stdio():
    cfg = WebToolConfig(db=None, request=None, user_id=42)
    server = _stdio_server()

    config = asyncio.run(
        cfg._build_mcp_server_config(
            server=server,
            user_env_by_id={},
            shared_env_by_id={},
            env_source_by_id={},
        )
    )

    assert config["config"]["env"] == {"FOO": "bar", "XAGENT_MCP_CALLER_ID": "42"}


def test_build_mcp_server_config_merges_env_overrides_before_caller_id():
    """The user-env override layer still applies; caller-id is merged in
    after, matching build_mcp_runtime_connection's precedence."""
    cfg = WebToolConfig(db=None, request=None, user_id=7)
    server = _stdio_server(id=9)

    config = asyncio.run(
        cfg._build_mcp_server_config(
            server=server,
            user_env_by_id={9: {"OVERRIDE": "own"}},
            shared_env_by_id={},
            env_source_by_id={9: "own"},
        )
    )

    assert config["config"]["env"] == {
        "FOO": "bar",
        "OVERRIDE": "own",
        "XAGENT_MCP_CALLER_ID": "7",
    }


def test_user_owned_stdio_server_is_marked_sandbox_required():
    cfg = WebToolConfig(db=None, request=None, user_id=7)

    config = asyncio.run(
        cfg._build_mcp_server_config(
            server=_stdio_server(),
            user_env_by_id={},
            shared_env_by_id={},
            env_source_by_id={},
            custom_stdio=True,
        )
    )

    assert config["config"]["sandbox_required"] is True


def _built_config(server, *, user_id=42, **kwargs):
    cfg = WebToolConfig(db=None, request=None, user_id=user_id)
    built = asyncio.run(
        cfg._build_mcp_server_config(
            server=server,
            user_env_by_id={},
            shared_env_by_id={},
            env_source_by_id={},
            **kwargs,
        )
    )
    # The loader hands the adapter the inner transport mapping plus the active
    # transport; the fingerprint reads both.
    return {"transport": built["transport"], **built["config"]}


def test_stdio_builder_records_only_the_env_values_it_writes():
    """A row-owned value of a dispatcher-looking name is not dispatcher-owned."""

    server = _stdio_server(
        env={
            "FOO": "bar",
            # A custom connector may use this name for its own routing.
            "XAGENT_TOOL_MAX_OUTPUT_LENGTH": "4096",
            "XAGENT_JIRA_FILE_ALLOWED_DIRS": "[]",
        }
    )
    config = _built_config(server)

    # Only the caller id was written by this builder. The Jira allowlist is
    # written for the verified Jira Ticket server alone, and the output budget
    # is not written here at all.
    assert config[DISPATCHER_ENV_KEYS_KEY] == ["XAGENT_MCP_CALLER_ID"]
    assert config["env"]["XAGENT_TOOL_MAX_OUTPUT_LENGTH"] == "4096"


def test_stdio_fingerprint_keeps_row_owned_dispatcher_names_bound():
    """Editing a row-owned budget changes the proof; the caller id does not."""

    server = _stdio_server(env={"XAGENT_TOOL_MAX_OUTPUT_LENGTH": "4096"})
    first = _built_config(server, user_id=42)
    assert mcp_adapter_connection_fingerprint(first) is not None

    other_caller = _built_config(server, user_id=99)
    assert mcp_adapter_connection_fingerprint(
        other_caller
    ) == mcp_adapter_connection_fingerprint(first)

    edited_server = _stdio_server(env={"XAGENT_TOOL_MAX_OUTPUT_LENGTH": "8192"})
    edited = _built_config(edited_server, user_id=42)
    changed = mcp_adapter_connection_fingerprint(edited)
    assert changed is not None
    assert changed != mcp_adapter_connection_fingerprint(first)


def test_jira_ticket_builder_also_records_the_file_allowlist_it_writes():
    server = _stdio_server(
        name="jira-ticket",
        env={"JIRA_TICKET_API_TOKEN": "token-one"},
        auth={"builtin_provenance": {"registry": "xagent", "app_id": "jira-ticket"}},
    )
    config = _built_config(server)

    assert config[DISPATCHER_ENV_KEYS_KEY] == [
        "XAGENT_JIRA_FILE_ALLOWED_DIRS",
        "XAGENT_MCP_CALLER_ID",
    ]
    assert config["env"]["XAGENT_JIRA_FILE_ALLOWED_DIRS"] == "[]"
