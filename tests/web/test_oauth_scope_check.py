from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from tests.shared.oauth_browser_fixture import (
    create_access_token,
    generic_oauth_callback,
)
from xagent.core.utils.encryption import encrypt_value
from xagent.web.api import auth as auth_api
from xagent.web.models.database import Base
from xagent.web.models.public_mcp import PublicMCPApp
from xagent.web.models.user import User
from xagent.web.models.user_oauth import UserOAuth
from xagent.web.oauth_scope_check import missing_required_scopes

GITHUB_REQUIRED = ["read:user", "repo", "user:email"]


@pytest.mark.parametrize(
    ("token_scope", "missing"),
    [
        # Doc-shaped: comma-separated, as in `scope=repo,gist`.
        ("read:user,repo,user:email", []),
        ("repo,user:email,read:user", []),
        # `user` includes `user:email` and read access to the profile.
        ("repo,user", []),
        (["repo", "user"], []),
        # The user unticked a permission.
        ("read:user,repo", ["user:email"]),
        ("repo", ["read:user", "user:email"]),
        ("", GITHUB_REQUIRED),
        # No `scope` field: never blocks.
        (None, []),
    ],
)
def test_github_missing_required_scopes(token_scope, missing):
    assert missing_required_scopes("github", GITHUB_REQUIRED, token_scope) == missing


@pytest.mark.parametrize(
    ("parent", "child"),
    [
        ("repo", "repo:status"),
        ("repo", "repo_deployment"),
        ("repo", "public_repo"),
        ("repo", "repo:invite"),
        ("repo", "security_events"),
        ("repo", "admin:repo_hook"),
        ("repo", "read:repo_hook"),  # transitive
        ("repo", "admin:org_hook"),
        ("repo", "project"),
        ("repo", "read:project"),  # transitive
        ("public_repo", "admin:repo_hook"),
        ("admin:org", "write:org"),
        ("admin:org", "read:org"),  # transitive
        ("write:org", "read:org"),
        ("admin:repo_hook", "read:repo_hook"),
        ("admin:public_key", "read:public_key"),
        ("admin:gpg_key", "read:gpg_key"),
        ("user", "read:user"),
        ("user", "user:email"),
        ("user", "user:follow"),
        ("write:packages", "read:packages"),
        ("project", "read:project"),
    ],
)
def test_github_parent_scope_covers_child(parent, child):
    assert missing_required_scopes("github", [child], parent) == []


def test_github_child_scope_does_not_cover_parent():
    assert missing_required_scopes("github", ["admin:org"], "read:org") == ["admin:org"]
    assert missing_required_scopes("github", ["repo"], "repo:status,public_repo") == [
        "repo"
    ]
    assert missing_required_scopes("github", ["repo"], "read:user") == ["repo"]
    # `repo` does not cover organization membership.
    assert missing_required_scopes("github", ["read:org"], "repo") == ["read:org"]


def test_providers_without_a_verified_scope_format_are_not_checked():
    assert missing_required_scopes("slack", ["chat:write"], "channels:read") == []
    assert missing_required_scopes("microsoft", ["Mail.Read"], "User.Read") == []


@pytest.fixture()
def db_session(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'scope-check.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
    user = User(username="alice", password_hash="x", is_admin=False)
    db.add(user)
    db.add(
        PublicMCPApp(
            app_id="github",
            name="GitHub",
            transport="oauth",
            provider_name="github",
            oauth_scopes=["repo", "repo:status", "admin:repo_hook", "user:email"],
        )
    )
    db.commit()
    db.refresh(user)
    yield db, user
    db.close()
    engine.dispose()


def _provider() -> SimpleNamespace:
    return SimpleNamespace(
        provider_name="github",
        client_id=encrypt_value("gh-client-id"),
        client_secret=encrypt_value("gh-client-secret"),
        token_url="https://github.com/login/oauth/access_token",
        redirect_uri="https://app.example.com/api/auth/github/callback",
        userinfo_url="https://api.github.com/user",
        user_id_path="id",
        email_path="email",
        default_scopes=["read:user"],
    )


def _run_callback(db, user, monkeypatch, token_scope):
    state = create_access_token(
        data={
            "type": "oauth_state",
            "user_id": user.id,
            "provider": "github",
            "app_id": "github",
            "session_epoch": user.session_epoch,
        },
        expires_delta=timedelta(minutes=10),
    )
    request = SimpleNamespace(query_params={"code": "gh-code", "state": state})
    token = {"access_token": "gho_token", "token_type": "bearer"}
    if token_scope is not None:
        token["scope"] = token_scope
    monkeypatch.setattr(
        auth_api.requests,
        "post",
        Mock(return_value=SimpleNamespace(status_code=200, json=lambda: token)),
    )
    monkeypatch.setattr(
        auth_api.requests,
        "get",
        Mock(
            return_value=SimpleNamespace(
                status_code=200, json=lambda: {"id": 7, "email": "a@example.com"}
            )
        ),
    )
    rejection = Mock()
    monkeypatch.setattr(auth_api, "_log_oauth_callback_rejection", rejection)
    return generic_oauth_callback("github", request, db, _provider()), rejection


def test_callback_with_a_reduced_grant_is_rejected_and_stores_nothing(
    db_session, monkeypatch
):
    db, user = db_session
    response, rejection = _run_callback(db, user, monkeypatch, "read:user,repo")

    body = response.body.decode()
    assert response.status_code == 400
    assert "user:email" in body
    assert "approve all" in body
    assert db.query(UserOAuth).count() == 0
    rejection.assert_called_once_with(
        "github", "scope_missing", app_id="github", actor_flow=False
    )


@pytest.mark.parametrize(
    "token_scope", ["read:user,repo,user:email", "repo,user", None]
)
def test_callback_with_a_full_or_unreadable_grant_connects(
    db_session, monkeypatch, token_scope
):
    db, user = db_session
    response, rejection = _run_callback(db, user, monkeypatch, token_scope)

    assert response.status_code == 200
    assert db.query(UserOAuth).count() == 1
    rejection.assert_not_called()
