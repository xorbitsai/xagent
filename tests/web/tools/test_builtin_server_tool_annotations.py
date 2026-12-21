"""Exact read/write declarations of each builtin MCP server's tools.

A tool missing from its server's table must be read-only; a write's entry
names the constant it must carry.
"""

import pytest

from tests.web.connector_checks.builtin_servers import registered_tools
from tests.web.connector_checks.test_builtin_tool_annotations import _in_repo_modules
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
    "jira": {
        "jira_add_attachment": ADDITIVE_WRITE,
        "jira_add_comment": ADDITIVE_WRITE,
        "jira_create_issue": ADDITIVE_WRITE,
        "jira_delete_issue": OVERWRITING_WRITE,
        "jira_transition_issue": MOVING_WRITE,
        "jira_update_issue": OVERWRITING_WRITE,
    },
    "jira_ticket": {
        "jira_ticket_create": ADDITIVE_WRITE,
    },
    "linear": {
        "linear_add_comment": ADDITIVE_WRITE,
        "linear_create_issue": ADDITIVE_WRITE,
        "linear_update_issue": OVERWRITING_WRITE,
    },
    "linkedin": {
        "create_article_post": ADDITIVE_WRITE,
        "create_comment": ADDITIVE_WRITE,
        "create_post": ADDITIVE_WRITE,
        "delete_post": OVERWRITING_WRITE,
    },
    "magento": {
        "magento_add_order_comment": ADDITIVE_WRITE,
        "magento_create_product": ADDITIVE_WRITE,
        "magento_update_product": OVERWRITING_WRITE,
    },
    "meta_ads": {},
    "mixpanel": {
        "mixpanel_create_annotation": ADDITIVE_WRITE,
    },
    "myob": {
        "myob_create_customer": ADDITIVE_WRITE,
        "myob_create_purchase_bill": ADDITIVE_WRITE,
        "myob_create_sales_invoice": ADDITIVE_WRITE,
        "myob_create_supplier": ADDITIVE_WRITE,
        "myob_update_customer": OVERWRITING_WRITE,
        "myob_update_purchase_bill": OVERWRITING_WRITE,
        "myob_update_sales_invoice": OVERWRITING_WRITE,
        "myob_update_supplier": OVERWRITING_WRITE,
    },
    "onedrive": {
        "onedrive_create_folder": ADDITIVE_WRITE,
        "onedrive_delete_item": OVERWRITING_WRITE,
        "onedrive_move_item": OVERWRITING_WRITE,
        "onedrive_rename_item": OVERWRITING_WRITE,
        "onedrive_upload_file": OVERWRITING_WRITE,
        "onedrive_upload_text_file": OVERWRITING_WRITE,
    },
    "outlook": {
        "outlook_create_event": ADDITIVE_WRITE,
        "outlook_delete_event": OVERWRITING_WRITE,
        "outlook_send_message": ADDITIVE_WRITE,
        "outlook_update_event": OVERWRITING_WRITE,
    },
    "planner": {
        "planner_add_checklist_item": ADDITIVE_WRITE,
        "planner_assign_task": OVERWRITING_WRITE,
        "planner_create_bucket": ADDITIVE_WRITE,
        "planner_create_plan": ADDITIVE_WRITE,
        "planner_create_task": ADDITIVE_WRITE,
        "planner_delete_bucket": OVERWRITING_WRITE,
        "planner_delete_checklist_item": OVERWRITING_WRITE,
        "planner_delete_plan": OVERWRITING_WRITE,
        "planner_delete_task": OVERWRITING_WRITE,
        "planner_set_checklist_item_checked": OVERWRITING_WRITE,
        "planner_unassign_task": OVERWRITING_WRITE,
        "planner_update_task": OVERWRITING_WRITE,
        "planner_update_task_description": OVERWRITING_WRITE,
    },
    "posthog": {
        "posthog_create_annotation": ADDITIVE_WRITE,
    },
    "powerpoint": {
        "powerpoint_add_slide": ADDITIVE_WRITE,
        "powerpoint_create_presentation": ADDITIVE_WRITE,
        "powerpoint_delete_slide": MOVING_WRITE,
        "powerpoint_set_shape_text": OVERWRITING_WRITE,
    },
    "quickbooks": {
        "quickbooks_create_entity": ADDITIVE_WRITE,
        "quickbooks_delete_entity": OVERWRITING_WRITE,
        "quickbooks_send_entity": ADDITIVE_WRITE,
        "quickbooks_update_entity": OVERWRITING_WRITE,
        "quickbooks_void_entity": OVERWRITING_WRITE,
    },
    "salesforce": {
        "salesforce_create_record": ADDITIVE_WRITE,
        "salesforce_update_record": OVERWRITING_WRITE,
    },
    "sharepoint": {
        "sharepoint_create_list_item": ADDITIVE_WRITE,
        "sharepoint_delete_list_item": OVERWRITING_WRITE,
        "sharepoint_move_item": OVERWRITING_WRITE,
        "sharepoint_update_list_item": OVERWRITING_WRITE,
        "sharepoint_upload_file": OVERWRITING_WRITE,
        "sharepoint_upload_text_file": OVERWRITING_WRITE,
    },
    "shopify": {
        "shopify_create_product": ADDITIVE_WRITE,
        "shopify_update_order": OVERWRITING_WRITE,
        "shopify_update_product": OVERWRITING_WRITE,
    },
    "slack": {
        "slack_add_reaction": OVERWRITING_WRITE,
        "slack_join_channel": OVERWRITING_WRITE,
        "slack_post_message": ADDITIVE_WRITE,
        "slack_remove_reaction": OVERWRITING_WRITE,
        "slack_upload_file": ADDITIVE_WRITE,
    },
    "stripe": {
        "stripe_create_customer": ADDITIVE_WRITE,
        "stripe_create_refund": MOVING_WRITE,
    },
    "teams": {
        "send_channel_message": ADDITIVE_WRITE,
        "send_chat_message": ADDITIVE_WRITE,
    },
    "whatsapp": {
        "whatsapp_mark_message_read": OVERWRITING_WRITE,
        "whatsapp_send_media_message": ADDITIVE_WRITE,
        "whatsapp_send_template_message": ADDITIVE_WRITE,
        "whatsapp_send_text_message": ADDITIVE_WRITE,
    },
    "word": {
        "word_add_heading": ADDITIVE_WRITE,
        "word_append_paragraph": ADDITIVE_WRITE,
        "word_create_document": ADDITIVE_WRITE,
        "word_insert_page_break": ADDITIVE_WRITE,
        "word_replace_text": MOVING_WRITE,
        "word_set_paragraph_text": OVERWRITING_WRITE,
    },
    "xero": {
        "create_bank_transaction": ADDITIVE_WRITE,
        "create_contact": ADDITIVE_WRITE,
        "create_credit_note": ADDITIVE_WRITE,
        "create_invoice": ADDITIVE_WRITE,
        "create_item": ADDITIVE_WRITE,
        "create_manual_journal": ADDITIVE_WRITE,
        "create_payment": ADDITIVE_WRITE,
        "create_quote": ADDITIVE_WRITE,
        "create_tracking_category": ADDITIVE_WRITE,
        "create_tracking_options": ADDITIVE_WRITE,
        "update_bank_transaction": OVERWRITING_WRITE,
        "update_contact": OVERWRITING_WRITE,
        "update_credit_note": OVERWRITING_WRITE,
        "update_invoice": OVERWRITING_WRITE,
        "update_item": OVERWRITING_WRITE,
        "update_manual_journal": OVERWRITING_WRITE,
        "update_quote": OVERWRITING_WRITE,
        "update_tracking_category": OVERWRITING_WRITE,
        "update_tracking_options": OVERWRITING_WRITE,
    },
    "zendesk": {
        "zendesk_add_internal_note": ADDITIVE_WRITE,
        "zendesk_apply_macro": MOVING_WRITE,
        "zendesk_create_side_conversation": ADDITIVE_WRITE,
        "zendesk_create_ticket": ADDITIVE_WRITE,
        "zendesk_delete_ticket": OVERWRITING_WRITE,
        "zendesk_reply_to_side_conversation": ADDITIVE_WRITE,
        "zendesk_reply_to_ticket": ADDITIVE_WRITE,
        "zendesk_update_side_conversation": OVERWRITING_WRITE,
        "zendesk_update_ticket": OVERWRITING_WRITE,
    },
    "zoho_desk": {
        "zoho_desk_add_comment": ADDITIVE_WRITE,
        "zoho_desk_create_ticket": ADDITIVE_WRITE,
        "zoho_desk_send_reply": ADDITIVE_WRITE,
        "zoho_desk_update_ticket": OVERWRITING_WRITE,
    },
    "zoom": {
        "zoom_create_meeting": ADDITIVE_WRITE,
    },
}


@pytest.mark.parametrize("module", sorted(_WRITES))
def test_each_tool_carries_its_exact_annotation(module):
    tools = {
        tool.name: tool
        for tool in registered_tools(f"{IN_REPO_SERVER_PACKAGE}.{module}")
    }
    writes = _WRITES[module]

    assert tools
    assert writes.keys() <= tools.keys()
    for name, tool in tools.items():
        assert tool.annotations == writes.get(name, READ_ONLY), name


# Pinned exactly by their own server tests.
_COVERED_ELSEWHERE = frozenset(
    {
        "employment_hero",
        "google_docs",
        "google_sheets",
        "google_slides",
    }
)


def test_every_server_with_writes_has_an_exact_table():
    prefix = f"{IN_REPO_SERVER_PACKAGE}."
    untabled = sorted(
        module.removeprefix(prefix)
        for module in _in_repo_modules()
        if module.removeprefix(prefix) not in _WRITES.keys() | _COVERED_ELSEWHERE
        and any(tool.annotations != READ_ONLY for tool in registered_tools(module))
    )

    assert untabled == []
