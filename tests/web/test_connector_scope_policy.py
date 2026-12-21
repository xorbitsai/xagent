from itertools import product

import pytest

from xagent.web.connector_scope_policy import InvalidSelection, policy_for, resolve


def test_linear_matrix():
    for issues, comments in product([False, True], repeat=2):
        decision = resolve(
            "linear",
            "linear",
            {
                "policy_version": "linear.v1",
                "choices": {"issues_manage": issues, "comments_create": comments},
            },
        )
        assert decision.requested == {"read"} | (
            {"issues:create"} if issues else set()
        ) | ({"comments:create"} if comments else set())
        assert decision.accepts(list(decision.requested))
        assert not decision.accepts(["read", "write"])
        assert ("linear_add_comment" in decision.tools) == comments
        assert ("linear_update_issue" in decision.tools) == issues


def test_outlook_matrix():
    for read, send, contacts, calendar in product(
        [False, True], [False, True], [False, True], ["none", "read", "write"]
    ):
        choices = {
            "mail_read": read,
            "mail_send": send,
            "contacts_read": contacts,
            "calendar": calendar,
        }
        selection = {"policy_version": "outlook.v1", "choices": choices}
        if not (read or send or contacts or calendar != "none"):
            with pytest.raises(InvalidSelection):
                resolve("outlook", "microsoft", selection)
            continue
        d = resolve("outlook", "microsoft", selection)
        assert ("outlook_get_message" in d.tools) == read
        assert ("outlook_send_message" in d.tools) == send
        assert ("outlook_list_events" in d.tools) == (calendar != "none")
        assert ("outlook_delete_event" in d.tools) == (calendar == "write")
        assert ("outlook_list_contacts" in d.tools) == contacts
        assert d.accepts(
            " ".join(
                "https://graph.microsoft.com/" + s
                for s in d.requested - {"offline_access"}
            )
        )
        assert not d.accepts("User.Read")
        assert not d.accepts(" ".join(d.requested) + " Files.ReadWrite")
        assert not d.accepts(None)


def test_unknown_policy_or_bad_input():
    assert policy_for("outlook", "google") is None
    assert policy_for("linear", "linear")["required"] == ["read"]
    for bad in [
        None,
        {},
        {"policy_version": "linear.v2", "choices": {}},
        {
            "policy_version": "linear.v1",
            "choices": {"issues_manage": 1, "comments_create": False},
        },
        {
            "policy_version": "linear.v1",
            "choices": {
                "issues_manage": False,
                "comments_create": False,
                "write": True,
            },
        },
    ]:
        with pytest.raises(InvalidSelection):
            resolve("linear", "linear", bad)
