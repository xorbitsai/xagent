"""Exact read/write declarations of each builtin MCP server's tools.

A tool missing from its server's table must be read-only; a write's entry
names the constant it must carry.
"""

import pytest

from tests.web.connector_checks.builtin_servers import registered_tools
from xagent.core.tools.adapters.vibe.mcp_error_envelope import IN_REPO_SERVER_PACKAGE
from xagent.web.tools.mcp.annotations import (
    ADDITIVE_WRITE,
    MOVING_WRITE,
    OVERWRITING_WRITE,
    READ_ONLY,
)

_WRITES = {
    "aws": {},
    "calendar": {
        "google_calendar_create_events": ADDITIVE_WRITE,
        "google_calendar_delete_events": OVERWRITING_WRITE,
        "google_calendar_respond_to_event": OVERWRITING_WRITE,
        "google_calendar_update_events": MOVING_WRITE,
    },
    "chartmogul": {
        "chartmogul_create_contact": ADDITIVE_WRITE,
        "chartmogul_create_customer": ADDITIVE_WRITE,
        "chartmogul_create_opportunity": ADDITIVE_WRITE,
        "chartmogul_delete_contact": OVERWRITING_WRITE,
        "chartmogul_delete_customer": OVERWRITING_WRITE,
        "chartmogul_delete_opportunity": OVERWRITING_WRITE,
        "chartmogul_update_contact": OVERWRITING_WRITE,
        "chartmogul_update_customer": OVERWRITING_WRITE,
        "chartmogul_update_opportunity": OVERWRITING_WRITE,
    },
    "deputy": {
        "deputy_add_employee": ADDITIVE_WRITE,
        "deputy_create_resource": ADDITIVE_WRITE,
        "deputy_update_resource": OVERWRITING_WRITE,
    },
    "excel": {
        "excel_add_table": ADDITIVE_WRITE,
        "excel_add_table_rows": ADDITIVE_WRITE,
        "excel_add_worksheet": ADDITIVE_WRITE,
        "excel_clear_range": OVERWRITING_WRITE,
        "excel_delete_columns": MOVING_WRITE,
        "excel_delete_rows": MOVING_WRITE,
        "excel_delete_table_row": MOVING_WRITE,
        "excel_delete_worksheet": OVERWRITING_WRITE,
        "excel_update_range": OVERWRITING_WRITE,
    },
    "facebook": {
        "facebook_publish_image_post": ADDITIVE_WRITE,
        "facebook_publish_text_post": ADDITIVE_WRITE,
    },
    "freshdesk": {
        "freshdesk_add_note_to_ticket": ADDITIVE_WRITE,
        "freshdesk_create_ticket": ADDITIVE_WRITE,
        "freshdesk_reply_to_ticket": ADDITIVE_WRITE,
        "freshdesk_update_ticket": OVERWRITING_WRITE,
    },
    "github": {
        "github_comment_on_issue": ADDITIVE_WRITE,
        "github_create_branch": ADDITIVE_WRITE,
        "github_create_issue": ADDITIVE_WRITE,
        "github_create_or_update_file": MOVING_WRITE,
        "github_create_pull_request": ADDITIVE_WRITE,
        "github_create_release": ADDITIVE_WRITE,
        "github_update_release": OVERWRITING_WRITE,
        "github_update_submodule": ADDITIVE_WRITE,
    },
    "gmail": {
        "gmail_manage_labels": OVERWRITING_WRITE,
        "gmail_send_messages": ADDITIVE_WRITE,
    },
    "google_drive": {
        "google_drive_create_file": ADDITIVE_WRITE,
        "google_drive_create_folder": ADDITIVE_WRITE,
        "google_drive_delete_file": OVERWRITING_WRITE,
        "google_drive_move_file": OVERWRITING_WRITE,
        "google_drive_remove_permission": OVERWRITING_WRITE,
        "google_drive_rename_file": OVERWRITING_WRITE,
        "google_drive_share_file": ADDITIVE_WRITE,
        "google_drive_update_file_content": OVERWRITING_WRITE,
        "google_drive_update_permission": OVERWRITING_WRITE,
        "google_drive_upload_file": ADDITIVE_WRITE,
    },
    "instagram": {
        "instagram_publish_image": ADDITIVE_WRITE,
    },
    "intercom": {
        "intercom_add_internal_note": ADDITIVE_WRITE,
        "intercom_close_conversation": MOVING_WRITE,
        "intercom_reply_to_conversation": ADDITIVE_WRITE,
    },
}


@pytest.mark.parametrize("module", sorted(_WRITES))
def test_each_tool_carries_its_exact_annotation(module):
    tools = {
        tool.name: tool
        for tool in registered_tools(f"{IN_REPO_SERVER_PACKAGE}.{module}")
    }
    writes = _WRITES[module]

    assert writes.keys() <= tools.keys()
    for name, tool in tools.items():
        assert tool.annotations == writes.get(name, READ_ONLY), name
