"""Public deployment-target configuration exposed to the owner frontend."""

from fastapi.testclient import TestClient

from xagent.web.api.deployment_config import get_deployment_config
from xagent.web.app import app


def test_deployment_config_preserves_standalone_client_origins(monkeypatch):
    monkeypatch.setenv(
        "XAGENT_PUBLIC_API_BASE_URL",
        " https://api.example.test/ ",
    )
    monkeypatch.setenv(
        "XAGENT_APP_BASE_URL",
        " https://app.example.test/ ",
    )

    response = TestClient(app).get("/api/deployment-config")

    assert response.status_code == 200
    assert response.json() == {
        # Standalone installations may host API and widget assets separately.
        # Leaving the common override unset preserves each client's existing
        # API-config or browser-origin fallback.
        "deployment_origin": None,
        "app_origin": "https://app.example.test",
        "region": None,
        "oauth_authorization_origins": None,
    }


def test_deployment_config_allows_an_unconfigured_standalone_app_origin(
    monkeypatch,
):
    monkeypatch.delenv("XAGENT_APP_BASE_URL", raising=False)

    assert get_deployment_config().model_dump() == {
        "deployment_origin": None,
        "app_origin": None,
        "region": None,
        "oauth_authorization_origins": None,
    }


def _two_entries(monkeypatch):
    import json

    old, new = "https://cloud.xagent.co", "https://tobybot.ai"
    monkeypatch.setenv("XAGENT_APP_BASE_URL", old)
    monkeypatch.delenv("XAGENT_PUBLIC_API_BASE_URL", raising=False)
    monkeypatch.delenv("XAGENT_OAUTH_AUTHORIZATION_ENTRY_BASE_URL", raising=False)
    monkeypatch.setenv("XAGENT_DUAL_ENTRY_OAUTH_ENABLED", "true")
    monkeypatch.setenv(
        "XAGENT_PUBLIC_ENTRIES_JSON",
        json.dumps(
            [
                {
                    "origin": origin,
                    "region_cookie_domain": None,
                    "google_oidc_redirect_uri": origin
                    + "/api/auth/oidc/google/callback",
                }
                for origin in [new, old]
            ]
        ),
    )
    return old, new


def test_regional_oauth_lists_only_the_default_entry(monkeypatch):
    old, _ = _two_entries(monkeypatch)
    monkeypatch.delenv("XAGENT_OAUTH_ALIAS_ENTRY_ENABLED", raising=False)

    assert get_deployment_config().oauth_authorization_origins == [old]


def test_alias_entries_are_allowed_authorization_origins(monkeypatch):
    old, new = _two_entries(monkeypatch)
    monkeypatch.setenv("XAGENT_OAUTH_ALIAS_ENTRY_ENABLED", "true")

    assert get_deployment_config().oauth_authorization_origins == [old, new]
