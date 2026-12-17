"""The served OpenAPI document must be self-contained.

A route that parses its own request body declares its ``requestBody`` by hand,
which takes it outside the framework's schema inference: nothing walks the
model, so its definitions never reach ``components.schemas``. A hand-declared
body that references one is then a dangling pointer in the assembled document,
and a client generator or a reader of ``/openapi.json`` cannot resolve it.
"""

from __future__ import annotations

from typing import Any, Iterator

import pytest

from tests.web.api.v1.structured_output_shared import TODAY_TASK_INFO_KEYS
from xagent.web.app import app
from xagent.web.services.global_memory_embedding_authority import (
    AuthorityConfiguration,
    CredentialSource,
)

AUTHORITY_PATH = "/api/admin/memory/embedding-authority"


@pytest.fixture(scope="module")
def document() -> dict[str, Any]:
    return app.openapi()


def _refs(node: Any) -> Iterator[str]:
    """Every ``$ref`` in the document, wherever it is nested."""
    if isinstance(node, dict):
        target = node.get("$ref")
        if isinstance(target, str):
            yield target
        for value in node.values():
            yield from _refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _refs(value)


def _resolve(document: dict[str, Any], ref: str) -> Any:
    assert ref.startswith("#/"), f"non-local $ref is not resolvable: {ref}"
    node: Any = document
    for segment in ref[2:].split("/"):
        segment = segment.replace("~1", "/").replace("~0", "~")
        assert isinstance(node, dict) and segment in node, (
            f"{ref} does not resolve: no {segment!r}"
        )
        node = node[segment]
    return node


def test_every_ref_in_the_document_resolves(document):
    unresolved = []
    for ref in set(_refs(document)):
        try:
            _resolve(document, ref)
        except AssertionError as failure:
            unresolved.append(str(failure))
    assert not unresolved, "\n".join(sorted(unresolved))


def test_the_authority_request_body_resolves_to_its_own_fields(document):
    body = document["paths"][AUTHORITY_PATH]["put"]["requestBody"]
    schema = _resolve(document, body["content"]["application/json"]["schema"]["$ref"])

    assert set(schema["properties"]) == set(AuthorityConfiguration.model_fields)
    # The nested definition is the point: this is the reference that used to
    # dangle, because a standalone schema's "$defs" has no root to hang from.
    credential_source = _resolve(
        document, schema["properties"]["credential_source"]["$ref"]
    )
    assert set(credential_source["enum"]) == {
        source.value for source in CredentialSource
    }


def test_the_document_carries_no_root_defs(document):
    """``$defs`` is a schema-local keyword; nothing may reference it as a root."""
    assert "$defs" not in document
    assert not [ref for ref in _refs(document) if ref.startswith("#/$defs/")]


def test_task_info_openapi_keeps_properties(document):
    schemas = document["components"]["schemas"]
    task_info = schemas["TaskInfoResponse"]

    assert list(task_info["properties"]) == [
        *TODAY_TASK_INFO_KEYS,
        "completion_outcome",
    ]
    assert task_info["required"] == ["task_id", "agent_id", "status", "created_at"]
    assert not [name for name in schemas if name.startswith("TaskInfoResponse-")]


def test_agent_update_documents_the_logo_write_failure(document):
    operation = document["paths"]["/api/agents/{agent_id}"]["put"]
    schemas = document["components"]["schemas"]

    failure = operation["responses"]["500"]["description"]
    assert "`Failed to save logo`" in failure
    assert "does not say whether the update was applied" in failure
    logo_field = schemas["AgentUpdateRequest"]["properties"]["logo_base64"]
    assert "keeps the current logo" in logo_field["description"]
    assert "empty or unreadable input clears it" in logo_field["description"]
    assert "500" in logo_field["description"]


def test_agent_update_documents_the_limits_of_the_base_version(document):
    schema = document["components"]["schemas"]["AgentUpdateRequest"]
    description = schema["properties"]["base_version_no"]["description"]

    assert "A base above the newest version is always refused." in description
    assert "Only versioned fields are compared" in description
    assert "such as the name, description or visibility" in description
