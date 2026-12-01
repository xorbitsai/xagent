"""GitHub trigger hooks are torn down when their workforce is discarded."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from xagent.web.models.user_oauth import UserOAuth

from ..services.test_github_trigger_provider import BASE_URL, FakeGithub
from .conftest import _admin_headers, _direct_db_session, client
from .test_workforce_triggers import _create_workforce, _user_id

pytestmark = pytest.mark.usefixtures("_test_db")


def _connect_github(user_id: int) -> int:
    db = _direct_db_session()
    try:
        account = UserOAuth(
            user_id=user_id,
            provider="github",
            access_token="gho_test",
            provider_user_id="42",
        )
        db.add(account)
        db.commit()
        return int(account.id)
    finally:
        db.close()


def test_discarding_a_draft_workforce_removes_its_github_hook() -> None:
    fake = FakeGithub()
    headers = _admin_headers()
    workforce_id = _create_workforce(headers)  # an unpublished draft
    account_id = _connect_github(_user_id())

    with (
        patch("xagent.web.services.github_provisioning.requests", fake),
        patch(
            "xagent.web.services.trigger_providers.github.get_trigger_callback_base_url",
            return_value=BASE_URL,
        ),
    ):
        created = client.post(
            f"/api/workforces/{workforce_id}/triggers",
            headers=headers,
            json={
                "type": "github",
                "config": {
                    "repository": "Acme/Widgets",
                    "oauth_account_id": account_id,
                },
            },
        )
        assert created.status_code == 200, created.text
        assert len(fake.hooks) == 1

        discarded = client.post(
            f"/api/workforces/{workforce_id}/discard", headers=headers
        )

    assert discarded.status_code == 204, discarded.text
    assert fake.hooks == {}
