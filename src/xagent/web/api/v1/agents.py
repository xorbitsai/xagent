"""SDK management endpoints for user-owned agents."""

import logging
from typing import Any, assert_never

from fastapi import APIRouter, Depends, Path, Query, Request
from sqlalchemy.orm import Session

from ...models.database import get_session_local
from ...schemas.agent import (
    AGENT_VERSION_NO_MAX,
    AgentRollbackPreview,
    AgentRollbackRequest,
    AgentRollbackResult,
    AgentVersionDetail,
    AgentVersionList,
)
from ...schemas.v1 import (
    V1_AGENT_ALLOWED_DOMAIN_MAX_CHARS,
    AgentRuntimeKeyCreateRequest,
    AgentRuntimeKeyCreateResponse,
    AgentRuntimeKeyItem,
    AgentRuntimeKeyRevokeResponse,
    RuntimeKeyResponse,
    V1AgentConnectorsResponse,
    V1AgentConnectorsUpdateRequest,
    V1AgentCreateRequest,
    V1AgentCreateResponse,
    V1AgentDetail,
    V1AgentResponse,
    V1AgentSkillsResponse,
    V1AgentSkillsUpdateRequest,
    V1AgentSkillsUpdateResponse,
    V1AgentSummary,
    V1AgentTemplateCreateRequest,
    V1AgentUpdateRequest,
    V1ModelForAgent,
)
from ...services import agent_rollback, agent_versions
from ...services.agent_management import (
    AddedRuntimeKeySnapshot,
    AgentChangeForbiddenError,
    AgentConnectorsNotSharedError,
    AgentConnectorsSnapshot,
    AgentCreateSpec,
    AgentDetailSnapshot,
    AgentListLimitError,
    AgentManagementRuntime,
    AgentResponseSnapshot,
    AgentSummarySnapshot,
    AgentTextTooLongError,
    AgentToolsUnconfiguredError,
    DuplicateAgentNameError,
    InvalidAgentConnectorsError,
    InvalidAgentModelConfigError,
    InvalidAgentSkillNamesError,
    InvalidKnowledgeBaseError,
    InvalidWidgetDomainError,
    ModelSlotsUnusableError,
    RuntimeKeySnapshot,
    TemplateNotFoundError,
    VisibilityNotApplicableError,
    WorkforceTemplateNotSupportedError,
)
from ...services.agent_store import AgentStore
from ...services.agent_team_scope import get_agent_team_scope
from ...services.agent_versions import ConfigActor, VersionConflict
from ...services.api_keys import (
    AgentKeyMetadata,
    AgentKeyRevocation,
    AgentRuntimeKeyNotFoundError,
    KeyRotationConflict,
)
from ...services.db_runtime import run_db_io_cancellation_safe
from ..agents import OPERATIONS_MAX_PAGE
from .deps import (
    PersonalApiKeySnapshot,
    UserPrincipalSnapshot,
    get_user_from_personal_key,
)
from .errors import V1ApiError, V1ErrorCode

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agents")


def _runtime_key_response(api_key: RuntimeKeySnapshot) -> RuntimeKeyResponse:
    return RuntimeKeyResponse(
        full_key=api_key.full_key,
        key_prefix=api_key.key_prefix,
        created_at=api_key.created_at,
    )


def _added_runtime_key_response(
    api_key: AddedRuntimeKeySnapshot,
) -> AgentRuntimeKeyCreateResponse:
    return AgentRuntimeKeyCreateResponse(
        id=api_key.id,
        label=api_key.label,
        key_prefix=api_key.key_prefix,
        full_key=api_key.full_key,
        created_at=api_key.created_at,
    )


def _runtime_key_item(key: AgentKeyMetadata) -> AgentRuntimeKeyItem:
    return AgentRuntimeKeyItem(
        id=key.id,
        label=key.label,
        key_prefix=key.key_prefix,
        masked_key=key.masked_key,
        status=key.status,
        created_at=key.created_at,
        last_used_at=key.last_used_at,
        revoked_at=key.revoked_at,
    )


def _runtime_key_revoke_response(
    revocation: AgentKeyRevocation,
) -> AgentRuntimeKeyRevokeResponse:
    return AgentRuntimeKeyRevokeResponse(
        id=revocation.key_id,
        key_prefix=revocation.key_prefix,
        revoked=revocation.revoked,
        revoked_at=revocation.revoked_at,
    )


def _agent_response(agent: AgentResponseSnapshot) -> V1AgentResponse:
    return V1AgentResponse.model_validate(agent.to_response_dict())


def _agent_summary(agent: AgentSummarySnapshot) -> V1AgentSummary:
    return V1AgentSummary(
        id=agent.id,
        name=agent.name,
        description=agent.description,
        logo_url=agent.logo_url,
        status=agent.status,
        created_at=agent.created_at,
        updated_at=agent.updated_at,
        widget_enabled=agent.widget_enabled,
        allowed_domains=list(agent.allowed_domains),
        share_enabled=agent.share_enabled,
        share_updated_at=agent.share_updated_at,
    )


@router.get("", response_model=list[V1AgentSummary])
async def list_agents(
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> list[V1AgentSummary]:
    user, _key = authed
    agents = await AgentManagementRuntime().list_agents(user_id=int(user.id))
    return [_agent_summary(agent) for agent in agents]


@router.post("", response_model=V1AgentCreateResponse)
async def create_agent(
    request: V1AgentCreateRequest,
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> V1AgentCreateResponse:
    user, key = authed
    try:
        result = await AgentManagementRuntime().create_agent(
            user_id=int(user.id),
            is_admin=bool(user.is_admin),
            actor=ConfigActor.api_key(int(user.id), key.key_prefix),
            spec=AgentCreateSpec.from_values(
                name=request.name,
                description=request.description,
                instructions=request.instructions,
                execution_mode=request.execution_mode,
                models=request.models,
                knowledge_bases=request.knowledge_bases,
                skills=request.skills,
                tool_categories=request.tool_categories,
                suggested_prompts=request.suggested_prompts,
                prompt_context_fields=[
                    declaration.model_dump()
                    for declaration in request.prompt_context_fields
                ],
                generate_runtime_key=request.generate_runtime_key,
            ),
        )
    except DuplicateAgentNameError:
        raise V1ApiError(
            V1ErrorCode.INVALID_INPUT, 400, "Agent with this name already exists."
        )
    except InvalidAgentModelConfigError:
        raise V1ApiError(
            V1ErrorCode.INVALID_INPUT,
            400,
            "Agent models must use integer DB model ids for known model slots.",
        )
    except InvalidKnowledgeBaseError as e:
        raise V1ApiError(V1ErrorCode.INVALID_INPUT, 400, str(e))
    except KeyRotationConflict:
        raise V1ApiError(
            V1ErrorCode.INTERNAL_ERROR, 409, "Runtime key rotation conflict."
        )

    return V1AgentCreateResponse(
        agent=_agent_response(result.agent),
        api_key=(
            _runtime_key_response(result.api_key)
            if result.api_key is not None
            else None
        ),
    )


@router.post("/from-template", response_model=V1AgentCreateResponse)
async def create_agent_from_template(
    request: V1AgentTemplateCreateRequest,
    fastapi_request: Request,
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> V1AgentCreateResponse:
    user, key = authed
    template_manager = getattr(fastapi_request.app.state, "template_manager", None)
    try:
        result = await AgentManagementRuntime(
            template_manager=template_manager
        ).create_agent_from_template(
            user_id=int(user.id),
            is_admin=bool(user.is_admin),
            actor=ConfigActor.api_key(int(user.id), key.key_prefix),
            template_id=request.template_id,
            name=request.name,
            description=request.description,
            instructions=request.instructions,
            execution_mode=request.execution_mode,
            models=request.models,
            knowledge_bases=request.knowledge_bases,
            skills=request.skills,
            tool_categories=request.tool_categories,
            suggested_prompts=request.suggested_prompts,
            generate_runtime_key=request.generate_runtime_key,
        )
    except TemplateNotFoundError:
        raise V1ApiError(V1ErrorCode.TEMPLATE_NOT_FOUND, 404)
    except WorkforceTemplateNotSupportedError:
        raise V1ApiError(
            V1ErrorCode.INVALID_INPUT,
            400,
            "This template creates a workforce, not a single agent, and "
            "cannot be used with this endpoint.",
        )
    except DuplicateAgentNameError:
        raise V1ApiError(
            V1ErrorCode.INVALID_INPUT, 400, "Agent with this name already exists."
        )
    except InvalidAgentModelConfigError:
        raise V1ApiError(
            V1ErrorCode.INVALID_INPUT,
            400,
            "Agent models must use integer DB model ids for known model slots.",
        )
    except InvalidKnowledgeBaseError as e:
        raise V1ApiError(V1ErrorCode.INVALID_INPUT, 400, str(e))
    except KeyRotationConflict:
        raise V1ApiError(
            V1ErrorCode.INTERNAL_ERROR, 409, "Runtime key rotation conflict."
        )

    return V1AgentCreateResponse(
        agent=_agent_response(result.agent),
        api_key=(
            _runtime_key_response(result.api_key)
            if result.api_key is not None
            else None
        ),
    )


def _agent_detail(detail: AgentDetailSnapshot) -> V1AgentDetail:
    return V1AgentDetail.model_validate(
        {
            **detail.agent.to_response_dict(),
            "unresolved_models": list(detail.unresolved_models),
        }
    )


@router.get("/{agent_id}", response_model=V1AgentDetail)
async def get_agent(
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> V1AgentDetail:
    """Read the full configuration of an agent the key holder can see."""
    user, _key = authed
    detail = await AgentManagementRuntime().get_agent_detail(
        user_id=int(user.id), agent_id=agent_id
    )
    if detail is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return _agent_detail(detail)


def _reject_null_fields(request: V1AgentUpdateRequest) -> None:
    """Refuse a field sent as null: sending nothing is how to keep a value."""
    for field in V1AgentUpdateRequest.model_fields:
        if field in request.model_fields_set and getattr(request, field) is None:
            raise V1ApiError(
                V1ErrorCode.INVALID_INPUT,
                400,
                f"{field} cannot be null; omit it to keep the stored value.",
            )


def _unusable_models_message(rejections: list[dict[str, Any]]) -> str:
    message = (
        "These model slots cannot use the requested model: "
        + ", ".join(f"{r['slot']} ({r['reason']})" for r in rejections)
        + "."
    )
    if any(r["reason"] == "owner_cannot_use" for r in rejections):
        message += (
            " The agent's owner cannot use this model, so tasks started with the "
            "agent's runtime keys would fall back to another model. Choose a model "
            "with owner_can_use true in GET /v1/agents/{agent_id}/assignable-models, "
            "or change it in the web app."
        )
    return message


@router.patch("/{agent_id}", response_model=V1AgentDetail)
async def update_agent(
    request: V1AgentUpdateRequest,
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> V1AgentDetail:
    """Change the name, description, instructions, execution mode, model
    slots, suggested prompts, prompt context fields, widget switch, allowed
    domains or visibility of an agent.

    Only the fields sent are changed, and of ``models`` only the slots named.
    ``suggested_prompts``, ``prompt_context_fields`` and ``allowed_domains``
    are replaced as a whole.
    The response is the configuration after the change, read again once it is
    stored. It is 404 if the holder can no longer see the agent by then,
    although the change is stored.
    """
    user, key = authed
    _reject_null_fields(request)
    changes = request.model_dump(exclude_unset=True)
    if request.prompt_context_fields is not None:
        # Stored in the shape POST /v1/agents and the web app store, every
        # key present: exclude_unset above would drop a declaration's unset
        # description.
        changes["prompt_context_fields"] = [
            declaration.model_dump() for declaration in request.prompt_context_fields
        ]
    if changes.get("models") == {}:
        # Naming no slot changes nothing, as an empty body does.
        del changes["models"]
    try:
        detail = await AgentManagementRuntime().update_agent(
            user_id=int(user.id),
            key_prefix=key.key_prefix,
            agent_id=agent_id,
            changes=changes,
        )
    except AgentTextTooLongError as e:
        raise V1ApiError(
            V1ErrorCode.INVALID_INPUT,
            400,
            f"{e.field} can be at most {e.limit} characters unless it is no "
            f"longer than the stored {e.field}.",
        )
    except AgentListLimitError as e:
        if e.kind == "count":
            message = (
                f"{e.field} can have at most {e.limit} entries unless it has "
                f"no more than the stored {e.field}."
            )
        elif e.kind == "item_length":
            message = (
                f"A new entry of {e.field} must be 1 to {e.limit} characters "
                "long and not only whitespace."
            )
        else:
            assert_never(e.kind)
        raise V1ApiError(V1ErrorCode.INVALID_INPUT, 400, message)
    except InvalidWidgetDomainError as e:
        raise V1ApiError(
            V1ErrorCode.INVALID_INPUT,
            400,
            f"allowed_domains[{e.index}] must be * or a host name with an "
            "optional port, such as example.com or localhost:3000, or an IPv6 "
            "address in brackets with an optional port, such as [::1]:8080, "
            "written in hexadecimal without a zone and not IPv4-mapped. A "
            "host whose last label is a number must be an IPv4 address in "
            "canonical dotted form, such as 127.0.0.1. The "
            "entry cannot be null, a port must be 1 to 65535 without a leading "
            "zero, and the entry must be at most "
            f"{V1_AGENT_ALLOWED_DOMAIN_MAX_CHARS} characters as sent, whitespace "
            "included, without a scheme or a path.",
        )
    except DuplicateAgentNameError:
        raise V1ApiError(
            V1ErrorCode.INVALID_INPUT, 400, "Agent with this name already exists."
        )
    except ModelSlotsUnusableError as e:
        raise V1ApiError(
            V1ErrorCode.MODEL_NOT_ASSIGNABLE,
            400,
            _unusable_models_message(e.rejections),
            details={"models": e.rejections},
        )
    except VisibilityNotApplicableError:
        raise V1ApiError(
            V1ErrorCode.INVALID_INPUT,
            400,
            "visibility applies only to team agents; this agent is personal "
            "(team_id is null).",
        )
    except AgentChangeForbiddenError as e:
        raise V1ApiError(
            V1ErrorCode.AGENT_FORBIDDEN,
            403,
            "Only a team admin can set visibility to admins or change the "
            "visibility of an admins-only agent.",
            details={"reason": e.reason},
        )
    if detail is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return _agent_detail(detail)


@router.post("/{agent_id}/publish", response_model=V1AgentDetail)
async def publish_agent(
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> V1AgentDetail:
    """Publish an agent the key holder can manage, as the web app does.

    A published agent can be used through the public chat widget (when it is
    enabled and the request's origin is allowed), the share link (when sharing
    is on), A2A, by other agents that call it, and in workforces. Starting a task with a
    runtime key or a personal key does not depend on this.

    A request that sends a body is accepted and the body is ignored. An agent
    that is already published is returned as it is: nothing is written and
    ``published_at`` keeps its value. The response is the configuration read
    again once the change is stored. It is 404 if the holder can no longer see
    the agent by then, although the change is stored. A 500 may come after the
    change was stored; sending the request again is safe.
    """
    user, key = authed
    detail = await AgentManagementRuntime().set_agent_published(
        user_id=int(user.id),
        key_prefix=key.key_prefix,
        agent_id=agent_id,
        published=True,
    )
    if detail is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return _agent_detail(detail)


@router.post("/{agent_id}/unpublish", response_model=V1AgentDetail)
async def unpublish_agent(
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> V1AgentDetail:
    """Unpublish an agent the key holder can manage, as the web app does.

    The public chat widget, the share link, A2A, other agents and workforces
    no longer take this agent into new work. Work they already started is not
    stopped: a chat turn in progress finishes, and an agent or workforce run
    that could call this agent when it started may still call it. Starting a
    task with a runtime key or a personal key is not affected.

    A request that sends a body is accepted and the body is ignored. An agent
    that is not published is returned as it is and nothing is written. The
    response is the configuration read again once the change is stored. It is
    404 if the holder can no longer see the agent by then, although the change
    is stored. A 500 may come after the change was stored; sending the request
    again is safe.
    """
    user, key = authed
    detail = await AgentManagementRuntime().set_agent_published(
        user_id=int(user.id),
        key_prefix=key.key_prefix,
        agent_id=agent_id,
        published=False,
    )
    if detail is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return _agent_detail(detail)


@router.get("/{agent_id}/assignable-models", response_model=list[V1ModelForAgent])
async def list_agent_assignable_models(
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> list[V1ModelForAgent]:
    """List the slot models the key holder can use, for an agent it can see.

    Only ``llm`` models are listed, each with ``owner_can_use``; a model the
    agent's owner cannot use is marked, not left out. Order is not guaranteed.
    """
    user, _key = authed
    models = await AgentManagementRuntime().list_models_for_agent(
        user_id=int(user.id), agent_id=agent_id
    )
    if models is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return [
        V1ModelForAgent.model_validate(snapshot, from_attributes=True)
        for snapshot in models
    ]


@router.post("/{agent_id}/api-key", response_model=RuntimeKeyResponse)
async def rotate_agent_runtime_key(
    agent_id: int,
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> RuntimeKeyResponse:
    user, _key = authed
    try:
        api_key = await AgentManagementRuntime().rotate_agent_runtime_key(
            user_id=int(user.id), agent_id=agent_id
        )
    except KeyRotationConflict:
        raise V1ApiError(
            V1ErrorCode.INTERNAL_ERROR, 409, "Runtime key rotation conflict."
        )
    if api_key is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return _runtime_key_response(api_key)


@router.post("/{agent_id}/api-keys", response_model=AgentRuntimeKeyCreateResponse)
async def add_agent_runtime_key(
    request: AgentRuntimeKeyCreateRequest,
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> AgentRuntimeKeyCreateResponse:
    """Add one runtime key to an agent the key holder can manage.

    The agent's other keys are not revoked and keep working; revoke an old
    key with ``DELETE /v1/agents/{agent_id}/api-keys/{key_id}`` once nothing
    uses it. This is the opposite of ``POST /v1/agents/{agent_id}/api-key``
    (singular), which revokes all of the agent's keys, the one added here
    included, and issues a single new one.

    ``full_key`` is in this response only. If the call times out or returns a
    5xx error, the key may still have been created: wait a few seconds, list
    the agent's keys, and revoke any key with this label that you do not hold
    before retrying.
    """
    user, key = authed
    try:
        api_key = await AgentManagementRuntime().add_agent_runtime_key(
            user_id=int(user.id),
            credential_ref=f"personal_key:{key.key_prefix}",
            agent_id=agent_id,
            label=request.label,
        )
    except KeyRotationConflict:
        raise V1ApiError(
            V1ErrorCode.INTERNAL_ERROR, 409, "Runtime key creation conflict."
        )
    if api_key is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return _added_runtime_key_response(api_key)


@router.get("/{agent_id}/api-keys", response_model=list[AgentRuntimeKeyItem])
async def list_agent_runtime_keys(
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    include_revoked: bool = Query(False),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> list[AgentRuntimeKeyItem]:
    """List the runtime keys of an agent the key holder can manage.

    Revoked keys are left out unless ``include_revoked`` is set. No response
    carries a key's secret.
    """
    user, _key = authed
    keys = await AgentManagementRuntime().list_agent_runtime_keys(
        user_id=int(user.id), agent_id=agent_id, include_revoked=include_revoked
    )
    if keys is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return [_runtime_key_item(key) for key in keys]


@router.delete(
    "/{agent_id}/api-keys/{key_id}", response_model=AgentRuntimeKeyRevokeResponse
)
async def revoke_agent_runtime_key(
    # ``agents.id`` and ``agent_api_keys.id`` are 32-bit integer columns.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    key_id: int = Path(gt=0, le=2**31 - 1),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> AgentRuntimeKeyRevokeResponse:
    """Revoke one runtime key of an agent the key holder can manage.

    The agent's other keys keep working. Revoking an already revoked key is
    a no-op that reports ``revoked=false``. A key id that is not bound to
    this agent is ``api_key_not_found`` whether or not it exists elsewhere.
    """
    user, key = authed
    try:
        revocation = await AgentManagementRuntime().revoke_agent_runtime_key(
            user_id=int(user.id),
            credential_ref=f"personal_key:{key.key_prefix}",
            agent_id=agent_id,
            key_id=key_id,
        )
    except AgentRuntimeKeyNotFoundError:
        raise V1ApiError(V1ErrorCode.API_KEY_NOT_FOUND, 404)
    if revocation is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return _runtime_key_revoke_response(revocation)


@router.get("/{agent_id}/skills", response_model=V1AgentSkillsResponse)
async def get_agent_skills(
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> V1AgentSkillsResponse:
    """Read the skill names of an agent the key holder can see."""
    user, _key = authed
    skills = await AgentManagementRuntime().get_agent_skills(
        user_id=int(user.id), agent_id=agent_id
    )
    if skills is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return V1AgentSkillsResponse(agent_id=agent_id, skills=list(skills))


@router.put("/{agent_id}/skills", response_model=V1AgentSkillsUpdateResponse)
async def set_agent_skills(
    request: V1AgentSkillsUpdateRequest,
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> V1AgentSkillsUpdateResponse:
    """Replace the skill names of an agent the key holder can see."""
    user, key = authed
    try:
        result = await AgentManagementRuntime().set_agent_skills(
            user_id=int(user.id),
            key_prefix=key.key_prefix,
            agent_id=agent_id,
            skills=request.skills,
        )
    except InvalidAgentSkillNamesError as e:
        raise V1ApiError(V1ErrorCode.INVALID_INPUT, 400, str(e))
    if result is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return V1AgentSkillsUpdateResponse(
        agent_id=agent_id,
        skills=list(result.skills),
        unresolved_for_caller=list(result.unresolved_for_caller),
    )


def _connectors_response(
    agent_id: int, selection: AgentConnectorsSnapshot
) -> V1AgentConnectorsResponse:
    return V1AgentConnectorsResponse(
        agent_id=agent_id,
        connectors=list(selection.connectors),
        all_connectors=selection.all_connectors,
        unresolved=list(selection.unresolved),
    )


@router.get("/{agent_id}/connectors", response_model=V1AgentConnectorsResponse)
async def get_agent_connectors(
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> V1AgentConnectorsResponse:
    """Read the connectors of an agent the key holder can see."""
    user, _key = authed
    selection = await AgentManagementRuntime().get_agent_connectors(
        user_id=int(user.id), agent_id=agent_id
    )
    if selection is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return _connectors_response(agent_id, selection)


@router.put("/{agent_id}/connectors", response_model=V1AgentConnectorsResponse)
async def set_agent_connectors(
    request: V1AgentConnectorsUpdateRequest,
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> V1AgentConnectorsResponse:
    """Replace the connectors of an agent the key holder can see."""
    user, key = authed
    try:
        selection = await AgentManagementRuntime().set_agent_connectors(
            user_id=int(user.id),
            key_prefix=key.key_prefix,
            agent_id=agent_id,
            connectors=request.connectors,
            all_connectors=request.all_connectors,
        )
    except AgentToolsUnconfiguredError:
        raise V1ApiError(V1ErrorCode.AGENT_TOOLS_UNCONFIGURED, 409)
    except InvalidAgentConnectorsError as e:
        raise V1ApiError(V1ErrorCode.INVALID_INPUT, 400, str(e))
    except AgentConnectorsNotSharedError as e:
        raise V1ApiError(
            V1ErrorCode.CONNECTOR_NOT_SHARED,
            400,
            str(e),
            details={"connectors": e.connectors},
        )
    if selection is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return _connectors_response(agent_id, selection)


def _owned_agent_exists(db: Session, user_id: int, agent_id: int) -> bool:
    team_scope = get_agent_team_scope(db, user_id)
    return AgentStore(db).get_owned_agent(user_id, agent_id, team_scope) is not None


def _version_page_sync(
    user_id: int, agent_id: int, page: int, size: int
) -> AgentVersionList | None:
    SessionLocal = get_session_local()
    with SessionLocal() as db:
        if not _owned_agent_exists(db, user_id, agent_id):
            return None
        return AgentVersionList.model_validate(
            agent_versions.version_page(db, agent_id, page=page, size=size)
        )


def _version_sync(
    user_id: int, agent_id: int, version_no: int
) -> tuple[bool, AgentVersionDetail | None]:
    """Whether the agent is visible, and its version ``version_no``."""
    SessionLocal = get_session_local()
    with SessionLocal() as db:
        if not _owned_agent_exists(db, user_id, agent_id):
            return False, None
        version = agent_versions.get_agent_version(db, agent_id, version_no)
        if version is None:
            return True, None
        return True, AgentVersionDetail.model_validate(version)


@router.get("/{agent_id}/versions", response_model=AgentVersionList)
async def list_agent_versions(
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    page: int = Query(1, ge=1, le=OPERATIONS_MAX_PAGE),
    size: int = Query(50, ge=1, le=100),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> AgentVersionList:
    """Versions of an agent the key holder can see, newest first.

    Readable by the agent's owner and its team, like the other ``/v1`` agent
    reads; an agent without versions answers an empty list and
    ``current_version_no`` 0.
    """
    user, _key = authed
    try:
        result = await run_db_io_cancellation_safe(
            lambda: _version_page_sync(int(user.id), agent_id, page, size)
        )
    except Exception as exc:
        logger.exception("Failed to list versions of agent %s", agent_id)
        raise V1ApiError(V1ErrorCode.INTERNAL_ERROR, 500) from exc
    if result is None:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    return result


@router.get("/{agent_id}/versions/{version_no}", response_model=AgentVersionDetail)
async def get_agent_version(
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    version_no: int = Path(gt=0, le=AGENT_VERSION_NO_MAX),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> AgentVersionDetail:
    """One version of an agent with its content; access as for the list."""
    user, _key = authed
    try:
        visible, version = await run_db_io_cancellation_safe(
            lambda: _version_sync(int(user.id), agent_id, version_no)
        )
    except Exception as exc:
        logger.exception("Failed to read version %s of agent %s", version_no, agent_id)
        raise V1ApiError(V1ErrorCode.INTERNAL_ERROR, 500) from exc
    if not visible:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404)
    if version is None:
        raise V1ApiError(V1ErrorCode.VERSION_NOT_FOUND, 404)
    return version


def _refused_error(error: agent_rollback.RollbackRefused) -> V1ApiError:
    """The connector write's ``connector_not_shared`` when only the team
    check refused connectors (ones the team cannot use, or, as on a save,
    ones it cannot resolve that the agent already selects); the other
    writes' ``invalid_input`` otherwise -- also when a connector the
    rollback adds is gone, whatever else is refused with it."""
    problems = [problem.model_dump() for problem in error.problems]
    codes = {problem.code for problem in error.problems}
    unshared = [
        item
        for problem in error.problems
        if problem.code == "connectors_not_shared"
        for item in problem.items
    ]
    if unshared and "connectors_not_visible" not in codes:
        return V1ApiError(
            V1ErrorCode.CONNECTOR_NOT_SHARED,
            400,
            str(error),
            details={"connectors": unshared, "problems": problems},
        )
    return V1ApiError(
        V1ErrorCode.INVALID_INPUT, 400, str(error), details={"problems": problems}
    )


@router.get("/{agent_id}/rollback-preview", response_model=AgentRollbackPreview)
async def preview_agent_rollback(
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    version: int = Query(gt=0, le=AGENT_VERSION_NO_MAX),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> AgentRollbackPreview:
    """What rolling the agent back to ``version`` would change; reads only.

    Allowed for the owner and team members who may save the agent, like the
    other ``/v1`` agent writes. It does not run the model slot check of
    ``POST .../rollback``, so ``can_roll_back`` can be true for a rollback
    that check refuses.
    """
    user, _key = authed
    try:
        plan = await agent_rollback.preview_rollback(
            agent_rollback.run_in_worker_session,
            user_id=int(user.id),
            is_admin=bool(user.is_admin),
            agent_id=agent_id,
            version_no=version,
        )
    except agent_rollback.RollbackAgentNotFound:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404) from None
    except agent_rollback.RollbackVersionNotFound:
        raise V1ApiError(V1ErrorCode.VERSION_NOT_FOUND, 404) from None
    except Exception as exc:
        logger.exception(
            "Failed to preview rollback of agent %s to version %s", agent_id, version
        )
        raise V1ApiError(V1ErrorCode.INTERNAL_ERROR, 500) from exc
    return plan.preview()


@router.post("/{agent_id}/rollback", response_model=AgentRollbackResult)
async def rollback_agent(
    request: AgentRollbackRequest,
    # ``agents.id`` is a 32-bit integer column.
    agent_id: int = Path(gt=0, le=2**31 - 1),
    authed: tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot] = Depends(
        get_user_from_personal_key
    ),
) -> AgentRollbackResult:
    """Restore version ``version_no`` of the agent as a new ``rollback``
    version, recorded as the key holder's.

    A model slot the rollback sets to another model is checked as
    ``PATCH /v1/agents/{agent_id}`` checks it, for the key holder and the
    agent's owner, and refused with the same ``model_not_assignable``.

    With ``base_version_no`` (the preview's ``current_version_no``), a
    rollback of an agent that changed since is refused with 409
    ``version_conflict``; ``details["current_version_no"]`` is the newest
    version number.
    """
    user, key = authed
    try:
        result = await agent_rollback.rollback_agent(
            agent_rollback.run_in_worker_session,
            user_id=int(user.id),
            is_admin=bool(user.is_admin),
            agent_id=agent_id,
            version_no=request.version_no,
            actor=ConfigActor.api_key(int(user.id), key.key_prefix),
            check_slot_models=True,
            base_version_no=request.base_version_no,
        )
    except agent_rollback.RollbackAgentNotFound:
        raise V1ApiError(V1ErrorCode.AGENT_NOT_FOUND, 404) from None
    except agent_rollback.RollbackVersionNotFound:
        raise V1ApiError(V1ErrorCode.VERSION_NOT_FOUND, 404) from None
    except agent_rollback.RollbackRefused as e:
        raise _refused_error(e) from None
    except ModelSlotsUnusableError as e:
        # The body PATCH /v1/agents/{agent_id} answers.
        raise V1ApiError(
            V1ErrorCode.MODEL_NOT_ASSIGNABLE,
            400,
            _unusable_models_message(e.rejections),
            details={"models": e.rejections},
        ) from None
    except VersionConflict as e:
        raise V1ApiError(
            V1ErrorCode.VERSION_CONFLICT,
            409,
            details={"current_version_no": e.current_version_no},
        ) from None
    except Exception as exc:
        logger.exception(
            "Failed to roll back agent %s to version %s", agent_id, request.version_no
        )
        raise V1ApiError(V1ErrorCode.INTERNAL_ERROR, 500) from exc
    return result
