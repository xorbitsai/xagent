"""Pydantic request/response models for the ``/v1/chat/tasks/*`` SDK endpoints.

Kept in one module because the shapes are small, cross-referential
(CreateTask / AppendMessage both nest the same ``MessageBody``), and
will all be regenerated as TypeScript / Python SDK types from the
OpenAPI schema together.

Design notes:

  - ``MessageBody.role`` is currently fixed to ``"user"`` (SDK callers
    only push user input on this surface). We accept it as a field
    rather than hard-coding for forward-compatibility with future
    system / function message roles, but reject anything else at
    validation time.

  - ``metadata`` is a free-form passthrough dict the SaaS caller can
    use to round-trip its own correlation IDs (trace_id, request_id,
    etc). The server does not interpret it but persists enough of the
    SDK call shape to support future debugging.

  - Timestamps are tz-aware ``datetime`` so SDK clients deserialize
    into proper datetimes (``datetime.fromisoformat`` works on both
    PG ``timestamptz`` and the ISO 8601 the FastAPI default
    serializer emits).
"""

from datetime import datetime
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StrictBool,
    StrictInt,
    StringConstraints,
    model_serializer,
)

from ..api.skill_hub import _MAX_SKILL_MD_CHARS, _NAME_RE
from .agent import PromptContextFieldDeclaration, PromptContextFieldList


class MessageBody(BaseModel):
    """One chat message in the SDK request body.

    Currently the SDK surface only accepts ``role='user'`` -- the SDK
    is for SaaS clients pushing user input, not for replaying
    transcripts. Future-proofed as a string so we don't have to break
    the wire shape when adding ``system`` / ``function`` later.
    """

    role: Literal["user"] = Field(
        default="user",
        description=(
            "Currently must be 'user'. Reserved as a field for future "
            "expansion (system / function roles) without breaking the "
            "wire shape."
        ),
    )
    content: str = Field(
        ...,
        min_length=1,
        description="The user's message text. Must be non-empty.",
    )
    files: Optional[List[str]] = Field(
        default=None,
        description=(
            "file_id values previously returned by ``POST /v1/chat/files``. "
            "For an existing task, pass its id to that endpoint as the "
            "``task_id`` query parameter so the upload uses the persisted "
            "task runtime owner. "
            "The referenced files are attached to this turn and exposed to "
            "the agent via file references."
        ),
    )


class ConnectorRuntimeRefBody(BaseModel):
    """Stable connector identity for per-invocation runtime values."""

    model_config = ConfigDict(extra="forbid")

    connector_type: Literal["mcp", "custom_api"]
    connector_id: int = Field(..., gt=0)


class ConnectorRuntimeContextBody(BaseModel):
    """Per-connector runtime values supplied by a trusted invocation."""

    model_config = ConfigDict(extra="forbid")

    connector_ref: ConnectorRuntimeRefBody
    context: Optional[Dict[str, Any]] = None
    secrets: Optional[Dict[str, Any]] = None
    auth_selector: Optional[Dict[str, Any]] = None


class CreateTaskRequest(BaseModel):
    """Body for ``POST /v1/chat/tasks``.

    ``agent_id`` is required. With an agent key it must be the agent the
    key is bound to; with a personal key it may be any agent the key
    holder can see, and the task then runs as the holder. Anything else
    returns 404 ``agent_not_found``.
    """

    agent_id: int = Field(
        ...,
        description=(
            "Target agent's primary key. With an agent key, must match the "
            "agent the key is bound to; with a personal key, any agent the "
            "key holder can see."
        ),
    )
    message: MessageBody = Field(..., description="First user message of the task.")
    prompt_context: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Reference data stored on the task and replayed on every turn "
            "until an append replaces or clears it. Keys must match "
            "``^[A-Za-z_][A-Za-z0-9_.-]{0,63}$`` and values must be strings, "
            "finite numbers, or booleans. The size limit is 4096 UTF-8 bytes "
            "of the rendered form: JSON with sorted keys, default separators "
            "(``, `` and ``: ``), non-ASCII kept as-is, and backticks escaped "
            "to ``\\u0060`` (six bytes); a client measuring compact JSON "
            "undercounts. With an agent key, values are passed through "
            "without the agent's field whitelist and stamped signed. With a "
            "personal key, every field must be declared in the agent's "
            "``prompt_context_fields`` and be no longer than its "
            "``max_length``, otherwise 422 names the rejected fields; "
            "accepted values are stamped unsigned."
        ),
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Free-form correlation data the SDK caller can pass through "
            "(trace_id, request_id, etc). Not interpreted server-side."
        ),
    )
    response_format: Optional[Any] = Field(
        default=None,
        description=(
            "Output format of the task. Omitted, null or "
            '``{"type": "text"}`` means no format; a ``json_schema`` object '
            "(``name``, ``schema`` and optionally ``strict`` set to true and "
            "``description``) sets it for this and later turns. A "
            "``json_schema`` object may also carry ``accept_partial`` (true or "
            "false, default false), a switch that keeps the values extracted "
            "from a run the agent rated partial or blocked, and from an "
            "incomplete result; it is not accepted with ``type`` ``text``. An "
            "invalid value is rejected with 422 ``invalid_input``; the message "
            "starts with the rule id and the JSON path of the offending value."
        ),
    )
    connector_runtime_context: Optional[List[ConnectorRuntimeContextBody]] = Field(
        default=None,
        description=(
            "Trusted server-to-server connector runtime values. Values are "
            "validated and applied below the LLM/tool-argument layer."
        ),
    )
    dispatch_class: Optional[Literal["interactive", "batch"]] = Field(
        default=None,
        description=(
            "Dispatch class to request for this task: 'interactive' or "
            "'batch'. Omit it or send null to let the server decide. Whether "
            "the deployment honors the request is its own setting; the "
            "response's 'dispatch_class' shows the class the start command "
            "was given."
        ),
    )
    priority: Optional[StrictInt] = Field(
        default=None,
        ge=-10,
        le=10,
        description=(
            "Priority of this task's commands, an integer from -10 to 10; "
            "higher goes first. Omit it or send null for 0. It takes effect "
            "only where the deployment dispatches fairly across accounts, and "
            "only orders commands of the same account and the same dispatch "
            "class. Messages appended to the task and manual resumes inherit "
            "it."
        ),
    )
    timezone: Optional[str] = Field(
        default=None,
        max_length=64,
        description=(
            "IANA timezone name for the end user's local clock, used to render "
            "the date the agent reasons from. Omit to keep UTC. An "
            "unresolvable name degrades to UTC rather than failing the request."
        ),
    )


class UploadedFileInfo(BaseModel):
    """One stored file returned by ``POST /v1/chat/files``."""

    file_id: str
    filename: str
    file_size: int
    mime_type: Optional[str] = None


class UploadFilesResponse(BaseModel):
    """``POST /v1/chat/files`` -> stored file handles.

    Pass the returned ``file_id`` values in a subsequent
    ``POST /v1/chat/tasks`` (or ``.../messages``) under ``message.files``
    to attach them to a turn. For an existing task, supply ``task_id`` to
    the upload endpoint so the file is stored under that task's runtime owner.
    """

    files: List[UploadedFileInfo]


TaskFileSource = Literal["output", "upload"]


class TaskFileInfo(BaseModel):
    """One file bound to a task, as listed by ``GET .../tasks/{id}/files``."""

    file_id: str
    filename: str
    file_size: int
    mime_type: Optional[str] = None
    created_at: Optional[datetime] = None
    source: TaskFileSource = Field(
        ...,
        description=(
            "``output`` for a file the agent produced in the task workspace; "
            "``upload`` for a file attached to the task. Derived from the "
            "stored workspace category, so it is ``upload`` when that "
            "category is absent or is not ``output``."
        ),
    )


class TaskFilesResponse(BaseModel):
    """``GET /v1/chat/tasks/{task_id}/files`` response body."""

    files: List[TaskFileInfo] = Field(
        default_factory=list,
        description="Files bound to the task, oldest first.",
    )


class RuntimeKeyResponse(BaseModel):
    """Runtime API key returned once after creation or rotation."""

    full_key: str
    key_prefix: str
    created_at: datetime


class AgentRuntimeKeyItem(BaseModel):
    """One runtime key of an agent, as listed by
    ``GET /v1/agents/{agent_id}/api-keys``.

    Never carries the secret: ``masked_key`` shows the public prefix followed
    by a fixed number of bullets, and the full key is only ever returned once,
    by the call that created it.
    """

    id: int
    label: Optional[str] = None
    key_prefix: str
    masked_key: str
    status: Literal["active", "paused", "revoked"]
    created_at: datetime
    last_used_at: Optional[datetime] = None
    revoked_at: Optional[datetime] = None


class AgentRuntimeKeyRevokeResponse(BaseModel):
    """Result of ``DELETE /v1/agents/{agent_id}/api-keys/{key_id}``.

    ``revoked`` is ``True`` when this call revoked the key and ``False`` when
    it had already been revoked; ``revoked_at`` is when the key was revoked
    either way. ``key_prefix`` identifies the secret that was revoked.
    """

    id: int
    key_prefix: str
    revoked: bool
    revoked_at: datetime


_CREATE_MODELS_DESCRIPTION = (
    "Each slot takes a model id from `GET /v1/models` (an id is specific to the "
    "region you call). A model of any category is accepted here; `category` in "
    "that list says which ones a slot uses at run time."
)


V1AgentExecutionMode = Literal["flash", "balanced", "think", "auto"]


class V1AgentCreateRequest(BaseModel):
    """Body for ``POST /v1/agents``."""

    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = None
    instructions: Optional[str] = None
    execution_mode: Optional[str] = Field(
        default="balanced",
        description=(
            "Use one of flash, balanced, think or auto. Other values are not supported."
        ),
    )
    models: Optional[dict[str, Any]] = Field(
        default=None,
        description=_CREATE_MODELS_DESCRIPTION,
    )
    knowledge_bases: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    tool_categories: list[str] = Field(default_factory=list)
    suggested_prompts: list[str] = Field(default_factory=list)
    prompt_context_fields: PromptContextFieldList = Field(default_factory=list)
    tool_choice: Optional[Literal["required", "auto", "default"]] = Field(
        default=None,
        description=(
            "How the model is asked to call tools. `required` makes it call a "
            "tool on every turn (the platform default); `auto` lets the model "
            "decide, so it may answer in plain text, which then appears all at "
            "once instead of streaming. Omit or send `default` to keep the "
            "platform default."
        ),
    )
    reasoning_effort: Optional[Literal["off", "low", "medium", "high", "default"]] = (
        Field(
            default=None,
            description=(
                "How much the model reasons before it answers: `off` (none), "
                "`low`, `medium` or `high`. `low`, `medium` and `high` need "
                "`tool_choice` `auto` and are refused with 422 "
                "`agent_llm_settings_conflict` otherwise. Omit or send "
                "`default` to keep the model's own behavior."
            ),
        )
    )
    generate_runtime_key: bool = True


class V1AgentTemplateCreateRequest(BaseModel):
    """Body for ``POST /v1/agents/from-template``."""

    template_id: str = Field(..., min_length=1)
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    description: Optional[str] = None
    instructions: Optional[str] = None
    execution_mode: Optional[str] = Field(
        default=None,
        description=(
            "Use one of flash, balanced, think or auto. Other values are not supported."
        ),
    )
    models: Optional[dict[str, Any]] = Field(
        default=None,
        description=_CREATE_MODELS_DESCRIPTION,
    )
    knowledge_bases: Optional[list[str]] = None
    skills: Optional[list[str]] = None
    tool_categories: Optional[list[str]] = None
    suggested_prompts: Optional[list[str]] = None
    tool_choice: Optional[Literal["required", "auto", "default"]] = Field(
        default=None,
        description=(
            "How the model is asked to call tools. `required` makes it call a "
            "tool on every turn (the platform default); `auto` lets the model "
            "decide, so it may answer in plain text, which then appears all at "
            "once instead of streaming. Omit or send `default` to keep the "
            "platform default."
        ),
    )
    reasoning_effort: Optional[Literal["off", "low", "medium", "high", "default"]] = (
        Field(
            default=None,
            description=(
                "How much the model reasons before it answers: `off` (none), "
                "`low`, `medium` or `high`. `low`, `medium` and `high` need "
                "`tool_choice` `auto` and are refused with 422 "
                "`agent_llm_settings_conflict` otherwise. Omit or send "
                "`default` to keep the model's own behavior."
            ),
        )
    )
    generate_runtime_key: bool = True


class V1AgentSummary(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    logo_url: Optional[str] = None
    status: str
    created_at: str
    updated_at: str
    widget_enabled: bool
    allowed_domains: list[str]
    share_enabled: bool
    share_updated_at: Optional[str]


class V1AgentResponse(BaseModel):
    id: int
    user_id: int
    name: str
    description: Optional[str] = None
    instructions: Optional[str] = None
    execution_mode: str = Field(
        description=(
            "An agent saved by other paths can hold another value, which is "
            "not supported. Send one of flash, balanced, think or auto to "
            "change it."
        ),
    )
    models: Optional[dict[str, Any]] = None
    knowledge_bases: list[str]
    skills: list[str]
    tool_categories: list[str]
    suggested_prompts: list[str]
    prompt_context_fields: list[PromptContextFieldDeclaration]
    tool_choice: Optional[Literal["required", "auto"]] = Field(
        default=None,
        description=(
            "`required`, `auto`, or null when the agent uses the platform "
            "default (a tool call on every turn)."
        ),
    )
    reasoning_effort: Optional[Literal["off", "low", "medium", "high"]] = Field(
        default=None,
        description=(
            "`off`, `low`, `medium`, `high`, or null when the agent keeps the "
            "model's own reasoning behavior."
        ),
    )
    logo_url: Optional[str] = None
    status: str
    published_at: Optional[str] = None
    created_at: str
    updated_at: str
    widget_enabled: bool
    allowed_domains: list[str]
    share_enabled: bool
    share_updated_at: Optional[str]


class V1AgentDetail(V1AgentResponse):
    """One agent's full configuration, as the key holder reads it."""

    team_id: Optional[int] = Field(
        description="The team the agent belongs to, or null for a personal agent."
    )
    visibility: str = Field(
        description="Only meaningful for a team agent: 'team' (every team "
        "member can manage the agent) or 'admins' (only team admins can). A "
        "team agent set to admins-only is hidden from its own creator unless "
        "they are a team admin. A personal agent (team_id null) can be managed "
        "only by its owner, whatever this value is."
    )
    unresolved_models: list[str] = Field(
        description="Computed for the key holder: a task the holder starts "
        "falls back to another model in these slots. A task started with the "
        "agent's runtime key runs as the agent's owner and can differ. A slot "
        "whose stored value is not an integer id is always listed; set it "
        "again with an integer id. This only checks whether the slot's model "
        "can be used; it does not check an Auto model's own candidates. The "
        "check does not build the model, so a slot whose model the check "
        "accepts is not listed even when building that model fails as the task "
        "starts, and the task then falls back to another model."
    )


V1_AGENT_NAME_MAX_CHARS = 200
V1_AGENT_DESCRIPTION_MAX_CHARS = 10_000
# A cheap rejection at the request body, far above any legitimate text. The
# description limit above is applied against the stored value by the service;
# instructions have no limit of their own beyond this bound.
V1_AGENT_TEXT_ABSOLUTE_MAX_CHARS = 1_000_000

# Business limits of ``suggested_prompts``. They apply only to entries a
# request adds and to the list length when it grows; the service decides that
# against the stored list.
V1_AGENT_SUGGESTED_PROMPTS_MAX_ITEMS = 20
V1_AGENT_SUGGESTED_PROMPT_MAX_CHARS = 500

# Business limits of ``allowed_domains``. They apply only to entries a request
# adds and to the list length when it grows; the service decides that against
# the stored list.
V1_AGENT_ALLOWED_DOMAINS_MAX_ITEMS = 100
V1_AGENT_ALLOWED_DOMAIN_MAX_CHARS = 253
# A cheap rejection at the request body, far above any legitimate list. It is
# not a business limit: those are applied by the service against the stored
# value, so a list the web app saved can be sent back unchanged unless it is
# over these bounds.
V1_AGENT_LIST_ABSOLUTE_MAX_ITEMS = 1000
V1_AGENT_LIST_ITEM_ABSOLUTE_MAX_CHARS = 10_000


def _reject_unstorable_text(value: str) -> str:
    """Refuse text the database cannot store.

    A NUL character parses but fails on write, which would surface as a server
    error. A lone surrogate (JSON ``"\\ud800"``) is already refused by string
    validation itself, before this runs.
    """
    if "\x00" in value:
        raise ValueError("must not contain NUL characters")
    return value


# Listed after the length constraint so an oversized value is refused for its
# length before it is scanned character by character.
StorableText = AfterValidator(_reject_unstorable_text)


_ModelPk = Annotated[StrictInt, Field(gt=0, le=2**31 - 1)]


class V1AgentModelSlots(BaseModel):
    """Model slots to change: each a model id, or null to clear the slot."""

    model_config = ConfigDict(extra="forbid")

    general: Optional[_ModelPk] = Field(
        default=None, description="The main model. Omit keeps, null clears."
    )
    small_fast: Optional[_ModelPk] = Field(
        default=None,
        description="The small, fast helper model. Omit keeps, null clears.",
    )
    visual: Optional[_ModelPk] = Field(
        default=None,
        description="The model that reads images. Omit keeps, null clears.",
    )
    compact: Optional[_ModelPk] = Field(
        default=None,
        description="The model that compacts long contexts. Omit keeps, null clears.",
    )


class V1AgentUpdateRequest(BaseModel):
    """Body for ``PATCH /v1/agents/{agent_id}``.

    Send only the fields to change (``name``, ``description``,
    ``instructions``, ``execution_mode``, ``models``, ``suggested_prompts``,
    ``prompt_context_fields``, ``tool_choice``, ``reasoning_effort``,
    ``widget_enabled``,
    ``allowed_domains`` and ``visibility``); a field that is left out keeps its stored value, and a
    field sent as null is refused. Any other field is refused.
    There is no conflict detection: of two concurrent changes to one field or
    one model slot, the later one wins.

    A new task uses the changed agent at once. A task that already runs keeps
    the previous configuration while its cached agent runtime is alive, which
    depends on the task's state.

    Changing ``instructions``, ``execution_mode``, ``models``, ``tool_choice``
    or ``reasoning_effort`` also rejects, with ``workforce_config_changed``, the next turn of an
    ongoing workforce conversation in which this agent is the manager or an
    enabled worker. A
    preview conversation in the workforce builder is not checked, and neither
    is a conversation that started before the check, or under an earlier
    version of it.

    The agent is read again for the response after the change is stored. If
    the key holder can no longer see it then, the response is 404
    ``agent_not_found``, as for an agent that does not exist, although the
    change is stored. A 500 response can also arrive after the change was
    stored. Sending the same request again is safe: it writes nothing if the
    change is already there.
    """

    model_config = ConfigDict(extra="forbid")

    name: Optional[
        Annotated[
            str,
            StringConstraints(min_length=1, max_length=V1_AGENT_NAME_MAX_CHARS),
            StorableText,
        ]
    ] = Field(
        default=None,
        description=(
            "The agent's new name, 1-200 characters. A name that is already in "
            "use returns 400 `invalid_input`. The agent's own current name is "
            "not a conflict."
        ),
    )
    description: Optional[
        Annotated[
            str,
            StringConstraints(max_length=V1_AGENT_TEXT_ABSOLUTE_MAX_CHARS),
            StorableText,
        ]
    ] = Field(
        default=None,
        description=(
            "The agent's new description. It may be at most 10000 characters "
            "unless it is no longer than the stored description, so a longer "
            "description created through `POST /v1/agents` can be sent back "
            "unchanged or shortened. A value over 1000000 characters is always "
            "refused."
        ),
    )
    instructions: Optional[
        Annotated[
            str,
            StringConstraints(max_length=V1_AGENT_TEXT_ABSOLUTE_MAX_CHARS),
            StorableText,
        ]
    ] = Field(
        default=None,
        description=(
            "The agent's new instructions. There is no length limit other "
            "than the 1000000-character bound that also applies to "
            "`description`; a longer value returns 422."
        ),
    )
    execution_mode: Optional[V1AgentExecutionMode] = Field(
        default=None,
        description=(
            "How a task of this agent works: 'flash' is a short path for "
            "simple tasks that can still call tools, 'balanced' reasons and "
            "calls tools step by step, 'think' plans the steps first and then "
            "runs them, and 'auto' lets the model choose between answering "
            "directly, working step by step and planning first. Any other "
            "value, a different case included, returns 422. A new task uses "
            "the new mode at once; a task that already runs can keep the "
            "previous mode while its cached agent runtime is alive."
        ),
    )
    models: Optional[V1AgentModelSlots] = Field(
        default=None,
        description=(
            "The model slots to change. Only the slots named are changed and "
            "the others keep their stored model; `{}` changes nothing. A slot "
            "sent with the model it already stores is left as it is and not "
            "checked. Otherwise a slot can be set only to a model that "
            "`GET /v1/agents/{agent_id}/assignable-models` lists with "
            "`owner_can_use` true; any other model returns 400 "
            "`model_not_assignable`, and `details.models` names each refused "
            "slot with its reason: `unavailable`, `not_llm` or "
            "`owner_cannot_use`. A request also refused for its name or a text "
            "length gets that refusal instead, and its slots are not checked. "
            "The `models` value `GET /v1/agents/{agent_id}` returns cannot always "
            "be sent back as is: it is null for an agent without models, which "
            "returns 400, and a value saved in the web app can hold keys other "
            "than the four slots, or slot values other than null or an integer "
            "from 1 to 2147483647, which return 422. A task resolves "
            "each slot as the user it runs as. If that user cannot use the "
            "model, a task started on this agent falls back to a default model "
            "for that slot without an error; when another agent calls this "
            "agent, such a `general` model fails the call and such a model in "
            "another slot is left unused. Prefer shared models on a team agent."
        ),
    )
    suggested_prompts: Optional[
        Annotated[
            list[
                Annotated[
                    str,
                    StringConstraints(max_length=V1_AGENT_LIST_ITEM_ABSOLUTE_MAX_CHARS),
                    StorableText,
                ]
            ],
            Field(max_length=V1_AGENT_LIST_ABSOLUTE_MAX_ITEMS),
        ]
    ] = Field(
        default=None,
        description=(
            "The questions the chat widget and the share page offer visitors "
            "to click. The A2A agent card also shows the first five entries "
            "that are not blank as examples. The list replaces the stored one: "
            "send `[]` to clear it, omit the field to keep it; null returns "
            "400. The stored list is compared as `GET /v1/agents/{agent_id}` "
            "returns it. Each time the request holds an entry more often than "
            "the stored list does, that extra entry is new, and a new entry "
            "must be 1-500 characters long and not only whitespace; the other "
            "entries are not checked. The list may have at "
            "most 20 entries unless it has no more entries than the stored "
            "list. A request that breaks either rule returns 400 "
            "`invalid_input` and changes nothing, so the list GET returns can "
            "be sent back unchanged. A list over 1000 entries, an entry over "
            "10000 characters, or an entry that contains a NUL character "
            "returns 422 `invalid_input` before these rules are checked, "
            "whatever the stored list holds."
        ),
    )
    prompt_context_fields: Optional[PromptContextFieldList] = Field(
        default=None,
        description=(
            "The context fields a caller without a signature may send with a "
            "task, each with its maximum length, and the description of each "
            "field given to the agent. A caller with a signature may send any "
            "field; the descriptions apply to it too. The list replaces the "
            "stored one: send `[]` to clear it, omit the field to keep it; "
            "null returns 400. It has at most 32 entries, and no two entries "
            "have the same `name`. Each entry is an object with `name`, 1-64 "
            "characters that start with an ASCII letter or `_` and hold only "
            "ASCII letters, digits, `_`, `.` and `-`; `max_length`, an integer "
            "from 1 to 1024; and an optional `description`. Leading and "
            "trailing whitespace is removed from `description`, and a "
            "description that is then empty is stored as null. Otherwise it "
            "may be at most 200 characters and must not contain a backtick, a "
            "control or format character, or a line or paragraph separator. "
            "Other keys of an entry are ignored and not stored. A list that "
            "breaks one of these rules returns 422 `invalid_input` and "
            "changes nothing; a list equal to the stored one after this "
            "normalization is not written. The list is read when a task "
            "starts, a new chat widget conversation included, and again when "
            "a later message to a task sends `prompt_context`. Context a task "
            "already stored is not checked again."
        ),
    )
    tool_choice: Optional[Literal["required", "auto", "default"]] = Field(
        default=None,
        description=(
            "How the model is asked to call tools: `required` (a tool call on "
            "every turn, the platform default) or `auto` (the model decides "
            "and may answer in plain text, which appears all at once instead "
            "of streaming). Send `default` to return to the platform default, "
            "which `GET /v1/agents/{agent_id}` shows as null. Omit the field "
            "to keep it; null returns 400; any other value returns 422."
        ),
    )
    reasoning_effort: Optional[Literal["off", "low", "medium", "high", "default"]] = (
        Field(
            default=None,
            description=(
                "How much the model reasons before it answers: `off` (none), "
                "`low`, `medium` or `high`. `low`, `medium` and `high` need "
                "`tool_choice` `auto`: a request that leaves the agent with "
                "`tool_choice` not `auto` (the stored value counts when "
                "`tool_choice` is not sent) returns 422 "
                "`agent_llm_settings_conflict` and changes nothing. Send "
                "`default` to return to the model's own behavior, which "
                "`GET /v1/agents/{agent_id}` shows as null. Omit the field to "
                "keep it; null returns 400; any other value returns 422."
            ),
        )
    )
    widget_enabled: Optional[StrictBool] = Field(
        default=None,
        description=(
            "Whether the chat widget accepts visitors. The widget also needs "
            "the agent to be published: while it is not, the widget refuses "
            "visitors whatever this field holds. When it is `false`, the "
            "widget refuses the next request a visitor makes; a reply that is "
            "already being generated is not interrupted. The embed key stays "
            "as it is, so after `true` is sent again the embed code already "
            "on a website works again. An agent that has no embed key gets one "
            "when `true` is sent. No `/v1` route returns the embed key; copy "
            "the embed code from the web app. Omit the field to keep it; null "
            "returns 400."
        ),
    )
    allowed_domains: Optional[
        Annotated[
            list[
                Annotated[
                    str,
                    StringConstraints(max_length=V1_AGENT_LIST_ITEM_ABSOLUTE_MAX_CHARS),
                    StorableText,
                ]
            ],
            Field(max_length=V1_AGENT_LIST_ABSOLUTE_MAX_ITEMS),
        ]
    ] = Field(
        default=None,
        description=(
            "The websites a browser may embed this chat widget from. An entry "
            "such as `example.com` also allows its subdomains, and `*` allows "
            "any website. An entry without a port only matches a page served "
            "on the default port of its scheme (443 for https, 80 for http), "
            "so `localhost` does not allow `localhost:3000`; add the port, "
            "such as `localhost:3000`, for any other one. Write an IPv6 "
            "address in brackets, such as `[::1]:8080`. Do not write "
            "`https://` or a path. The list "
            "replaces the stored one: send `[]` to clear it, omit the field to "
            "keep it; null returns 400. The stored list is compared as "
            "`GET /v1/agents/{agent_id}` returns it. Each time the request "
            "holds an entry more often than the stored list does, that extra "
            "entry is new. A new entry must be at most 253 characters as "
            "sent, whitespace included. With whitespace at both ends removed "
            "and in lower case, it must be `*`, a "
            "host name, or an IPv6 address in brackets written in hexadecimal "
            "without a zone and not IPv4-mapped, each with an optional port "
            "from 1 to 65535 written without a leading zero. A host whose "
            "last label is all digits, or `0x` and hexadecimal digits, must "
            "be an IPv4 address in canonical dotted form, such as `127.0.0.1` "
            "(not `127.1` or `01.2.3.4`). An entry that is exactly "
            "`null` is refused: it is what a browser sends for a sandboxed or "
            "local-file page, so it would let any website through. A new "
            "entry is stored in that form, an IPv6 address in its shortest "
            "form as a browser writes it (`[2001:DB8:0::1]` is stored as "
            "`[2001:db8::1]`). The "
            "other entries are kept as they are and not checked. The list may "
            "have at most 100 entries unless it has no more entries than the "
            "stored list. A request that breaks either rule returns 400 "
            "`invalid_input` and changes nothing, so the list GET returns can "
            "be sent back unchanged. A list over 1000 entries, an entry over "
            "10000 characters, or an entry that contains a NUL character "
            "returns 422 `invalid_input` before these rules are checked, "
            "whatever the stored list holds. An empty list blocks embedding "
            "from any website. It does not stop every way of opening the "
            "widget. To stop the widget completely, set `widget_enabled` to "
            "`false` or unpublish the agent. The list is checked when a "
            "visitor starts a widget session; removing a website from it does "
            "not end a session that website already started. To end those "
            "sessions, set `widget_enabled` to `false`."
        ),
    )
    visibility: Optional[Literal["team", "admins"]] = Field(
        default=None,
        description=(
            "Who in the agent's team can manage the agent: `team` (every team "
            "member) or `admins` (only team admins). Only a team admin can set "
            "it to `admins` or change it while it is `admins`; for anyone else "
            "the request returns 403 `agent_forbidden` with `details.reason` "
            "`team_admin_required` and changes nothing. It applies only to "
            "team agents: on a personal agent (`team_id` null), a value that "
            "differs from the stored one returns 400 `invalid_input` and "
            "changes nothing. A value equal to the stored one is not written. "
            "Once a team agent is `admins`, team members who are not team "
            "admins, its creator included, get 404 from "
            "`GET /v1/agents/{agent_id}` and from this route for it. Omit the "
            "field to keep it; null returns 400; any other value returns 422."
        ),
    )


class AgentRuntimeKeyCreateRequest(BaseModel):
    """Body for ``POST /v1/agents/{agent_id}/api-keys``."""

    model_config = ConfigDict(extra="forbid")

    label: Optional[
        Annotated[
            str,
            StringConstraints(min_length=1, max_length=100, pattern=r"\S"),
            StorableText,
        ]
    ] = Field(
        default=None,
        description=(
            "A name that helps you tell this key apart, for example "
            "'prod-2026-12'. Up to 100 characters, with at least one "
            "non-whitespace character. Labels do not have to be unique. Omit "
            "it for no label."
        ),
    )


class AgentRuntimeKeyCreateResponse(BaseModel):
    """Result of ``POST /v1/agents/{agent_id}/api-keys``.

    ``full_key`` is returned only by this response; store it now. ``id`` is
    the key's id for ``DELETE /v1/agents/{agent_id}/api-keys/{key_id}``.
    The agent's other keys are not changed.
    """

    id: int
    label: Optional[str] = None
    key_prefix: str
    full_key: str
    created_at: datetime


class V1Model(BaseModel):
    """One model the key holder can use. Order is not guaranteed."""

    id: int = Field(
        description="The id an agent's model slot stores. This id is specific "
        "to the region you call. The same model has a different id in another "
        "region; look it up there by `model_id`."
    )
    model_id: str = Field(
        description="A stable, readable identifier. Use it to find the same "
        "model across regions."
    )
    model_name: str = Field(description="The model's name as stored.")
    model_provider: str = Field(
        description="The model's provider as stored, for example `openai`."
    )
    category: str = Field(
        description="Only `llm` models resolve in an agent's model slots at run "
        "time. `POST /v1/agents` and `POST /v1/agents/from-template` also accept "
        "a model of another category; `GET /v1/agents/{agent_id}` then lists "
        "that slot in `unresolved_models`, and `PATCH /v1/agents/{agent_id}` "
        "refuses to change a slot to one."
    )
    abilities: list[str] = Field(
        description="The model's abilities, for example `chat` or `vision`. "
        "An ability stored as a non-string value is returned as its string "
        "form; a stored value that is not a list gives `[]`, except a stored "
        "string, which gives a list with that one string."
    )
    is_platform: bool = Field(description="True for a platform-managed model.")
    owned_by_you: bool = Field(description="True when the key holder owns the model.")


class V1ModelForAgent(V1Model):
    """An ``llm`` model the key holder can use, marked for one agent's owner."""

    owner_can_use: bool = Field(
        description="True when the agent's owner can use the model too, which "
        "a change to the agent's model slots requires. Always true when the "
        "key holder owns the agent."
    )


class V1AgentCreateResponse(BaseModel):
    agent: V1AgentResponse
    api_key: Optional[RuntimeKeyResponse] = None


class V1TemplateSummary(BaseModel):
    id: str
    name: str
    category: str = ""
    featured: bool = False
    description: str = ""
    features: list[str] = Field(default_factory=list)
    connections: list[dict[str, Any]] = Field(default_factory=list)
    setup_time: str = "5 min setup"
    tags: list[str] = Field(default_factory=list)
    author: str = ""
    version: str = ""
    type: Literal["agent", "workforce"] = Field(
        default="agent",
        description="'agent' for a single-agent template, 'workforce' for a "
        "manager + worker-agents template that this API does not yet "
        "support instantiating.",
    )


class V1TemplateDetail(V1TemplateSummary):
    agent_config: dict[str, Any] | None = Field(
        default=None,
        description="Agent configuration for an 'agent'-type template. None "
        "for a 'workforce'-type template.",
    )


class V1SkillSummary(BaseModel):
    name: str
    description: str
    when_to_use: str
    tags: list[str]
    source: str = Field(
        ...,
        description=(
            "Where the skill comes from: 'personal' (the key holder's own), "
            "'builtin', 'team' or 'external'. Other values may be added "
            "later, so clients should accept any string."
        ),
    )


class V1SkillDetail(V1SkillSummary):
    skill_md: str = Field(..., description="The complete SKILL.md text.")
    files: list[str] = Field(
        ..., description="Relative paths of the skill's files, sorted."
    )


class V1SkillCreateRequest(BaseModel):
    """Body for ``POST /v1/skills``."""

    # Same bound as the web create route; the stored column is wider.
    name: str = Field(..., min_length=1, max_length=64, pattern=_NAME_RE.pattern)
    skill_md: str = Field(..., min_length=1, max_length=_MAX_SKILL_MD_CHARS)


class V1SkillUpdateRequest(BaseModel):
    """Body for ``PUT /v1/skills/{name}``."""

    skill_md: str = Field(..., min_length=1, max_length=_MAX_SKILL_MD_CHARS)


class V1SkillDeleteResponse(BaseModel):
    name: str


class V1AgentSkillsResponse(BaseModel):
    """Response of ``GET /v1/agents/{agent_id}/skills``."""

    agent_id: int
    skills: list[str] = Field(..., description="The agent's skill names, in order.")


class V1AgentSkillsUpdateRequest(BaseModel):
    """Body for ``PUT /v1/agents/{agent_id}/skills``.

    ``skills`` replaces the agent's whole skill list, so read the current list
    with ``GET`` first and send it back with your change. There is no conflict
    detection: of two concurrent replacements the later one wins. A list holds
    at most 100 names, so an agent that already has more than 100 cannot be
    sent back with an edit through this endpoint; it can only be given a
    shorter list.

    New tasks use the new list at once. An existing task keeps using the
    previous list while its cached agent runtime is alive: the cache is
    released after 120 seconds idle, or after 1800 seconds for a task that is
    paused or waiting for the user, and each server process has its own cache.
    If the agent is the manager or an enabled worker of a workforce and its
    list now differs, other than in order, from the list it had when an
    ongoing workforce conversation started, that conversation is rejected with
    ``workforce_config_changed`` on its next turn.
    """

    skills: list[Annotated[str, StringConstraints(min_length=1, max_length=1000)]] = (
        Field(
            ...,
            max_length=100,
            description=(
                "The complete new list; a repeated name is kept once, at its "
                "first position. A name that is not on the agent yet must be "
                "the name of a skill the key holder can see, or a valid "
                "personal skill name (1-100 ASCII letters, digits, '_' or '-'). "
                "Names already on the agent are kept as they are."
            ),
        )
    )


class V1AgentSkillsUpdateResponse(V1AgentSkillsResponse):
    """Response of ``PUT /v1/agents/{agent_id}/skills``."""

    unresolved_for_caller: list[str] = Field(
        ...,
        description=(
            "Names this request added that are not among the skills the key "
            "holder can see. They are stored anyway, because a task loads the "
            "skills of the user who runs it, and that user may have a skill "
            "with this name."
        ),
    )


class V1AgentConnectorsResponse(BaseModel):
    """Response of ``GET`` and ``PUT /v1/agents/{agent_id}/connectors``."""

    agent_id: int
    connectors: list[str] = Field(
        ...,
        description=(
            "The connector names the agent selects, as stored: in stored "
            "order, a repeated name repeated. An agent that uses the default "
            "tool set selects none."
        ),
    )
    all_connectors: bool = Field(
        ...,
        description=(
            "True when the agent uses the default tool set, or its tool list "
            "has the category that selects every MCP connector."
        ),
    )
    unresolved: list[str] = Field(
        ...,
        description=(
            "Names in ``connectors`` that are not among the connectors the key "
            "holder can see through this API. This is computed for the key "
            "holder and can differ from the set a task loads when it runs."
        ),
    )


class V1AgentConnectorsUpdateRequest(BaseModel):
    """Body for ``PUT /v1/agents/{agent_id}/connectors``.

    The agent's connector selection is replaced as a whole, so read it with
    ``GET`` first and send it back with your change. Entries of the agent's
    tool list that do not select a connector keep their relative order, and
    the connector entries follow them in the order given here. Sending back
    exactly what ``GET`` returned changes nothing and writes nothing.

    Only names this request adds are checked: each must be a connector the key
    holder can see. A name already on the agent is kept even when the key
    holder cannot see it, and ``unresolved`` in the response lists it. A
    connector the key holder has disabled for themselves can be added to a
    personal agent; it is stored and listed as resolved, and tasks load it
    only once it is enabled again. A connector the key holder sees only
    because their team shares it is also accepted and listed as resolved,
    but a task takes team connectors from the team that owns the agent, so a
    task of a personal agent runs without it.

    For an agent that belongs to a team, the new list, with the category that
    selects every connector when ``all_connectors`` is true, is checked by the
    team connector validator the deployment installs. A list it refuses fails
    with ``connector_not_shared``; whether ``all_connectors=true`` is accepted
    is also its decision. With no validator installed, this check refuses
    nothing. An agent that uses the default tool set is refused with
    ``agent_tools_unconfigured``.

    New tasks use the new selection at once. An existing task keeps using the
    previous one while its cached agent runtime is alive; each server process
    has its own cache, and how long a runtime stays cached depends on the
    task's state. If the agent is the manager or an enabled worker of a
    workforce and its tool list now differs, other than in order, from the
    list it had when an ongoing workforce conversation started, that
    conversation is rejected with ``workforce_config_changed`` on its next
    turn; a preview conversation in the workforce builder is not checked.

    A selection with more than 100 names, or a name that is empty, blank or
    longer than 100 characters, cannot be sent back unchanged. There is no
    conflict detection: of two concurrent replacements the later one wins.
    """

    model_config = ConfigDict(extra="forbid")

    connectors: list[
        Annotated[str, StringConstraints(min_length=1, max_length=100, pattern=r"\S")]
    ] = Field(
        ...,
        max_length=100,
        description=(
            "The complete new list of connector names; a name repeated "
            "exactly is kept once, at its first position. Names that fold "
            "to the same identity, such as 'Foo' and 'foo', are both kept."
        ),
    )
    all_connectors: bool = Field(
        ...,
        description=(
            "False selects only the connectors listed: the category that "
            "selects every connector is removed. True keeps that category, "
            "adding it when the agent lacks it, so the list does not narrow "
            "which connectors the agent can use; it still decides which "
            "Custom APIs are selected."
        ),
    )


class V1McpTool(BaseModel):
    """One tool a connector offers."""

    name: str = Field(
        ...,
        description=(
            "Display name as the web app shows it: the prefix "
            "server_<connector id>_<connector name>_ followed by the tool name, "
            "with spaces, hyphens and every other character outside ASCII "
            "letters, digits and underscores turned into underscores. When the "
            "whole name would be longer than 64 characters the prefix is "
            "shortened, and a tool name itself longer than 64 characters is cut "
            "to 64. Not a stable identifier; use mcp_name."
        ),
    )
    mcp_name: str = Field(
        ...,
        description="The tool's name on the MCP server, unchanged.",
    )
    description: str


class V1McpToolLoadFailure(BaseModel):
    """A load that failed while others may have succeeded."""

    phase: str = Field(..., description="Where the load failed.")
    attempts: int


class V1McpServerTools(BaseModel):
    """Response of ``GET /v1/mcp-servers/{server_id}/tools``.

    The connector is started the way a task would start it. Waiting for a
    free slot takes at most five seconds; starting the connector takes at most
    one MCP initialization timeout, plus the time to read its settings.
    ``failures`` is non-empty when some loads failed but at least one tool
    came back.
    """

    id: int
    tools: list[V1McpTool]
    failures: list[V1McpToolLoadFailure]


class V1McpServerAuthorization(BaseModel):
    """Whether the key holder has authorized an OAuth connector.

    Fields with a fixed set of values are plain strings, and other values may
    be added later, so clients should accept any string.
    """

    kind: str = Field(
        ...,
        description=(
            "'mcp_oauth' for a connector with its own OAuth settings, "
            "'builtin_oauth' for a platform app connection."
        ),
    )
    status: str = Field(
        ...,
        description=(
            "'authorized', 'not_authorized', 'needs_reconnect' (an "
            "authorization is stored but has expired or expires within five "
            "minutes and cannot be refreshed, or a platform app connection "
            "needs reconnecting) or "
            "'configuration_error' (the connector's OAuth settings are "
            "unusable, or its platform app cannot be resolved)."
        ),
    )
    message: Optional[str] = Field(
        None,
        description=(
            "What the key holder can do next; null when nothing is needed. "
            "An API key cannot complete authorization."
        ),
    )


class V1McpServer(BaseModel):
    """One MCP connector the key holder can see.

    Secret values are never returned. Header values, the sensitive entries of
    ``auth`` (bearer tokens, API key values, client secrets, access tokens)
    and the values of ``env`` and ``user_env`` read ``********`` when they are
    set; the keys stay visible. Launch details of local-process connectors
    (command, arguments, working directory) are not returned.

    Fields with a fixed set of values are plain strings, and other values may
    be added later, so clients should accept any string.
    """

    id: int
    name: str
    description: Optional[str] = None
    transport: str = Field(
        ...,
        description=(
            "The stored transport. Only connectors with the 'streamable_http' or "
            "'sse' transport can have can_edit=true."
        ),
    )
    url: Optional[str] = None
    headers: Optional[dict[str, Any]] = Field(
        None, description="Request headers; values are masked."
    )
    auth: Optional[dict[str, Any]] = Field(
        None, description="Authentication settings; secret values are masked."
    )
    env: Optional[dict[str, Any]] = Field(
        None, description="Environment of the definition; values are masked."
    )
    user_env: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "The key holder's own environment overrides for this connector; "
            "values are masked. Null for a connector seen only through a team."
        ),
    )
    runtime_input_schema: Optional[dict[str, Any]] = None
    runtime_bindings: Optional[Any] = None
    signed_uploads: Optional[Any] = None
    signed_uploads_error: Optional[str] = Field(
        None, description="Why the stored signed-upload settings are unusable."
    )
    allow_delegated_authorization: bool
    access: str = Field(
        ...,
        description=(
            "'own' when the key holder has a link to the connector (enabled or "
            "not), 'team' when it is visible only because the holder's team "
            "shares it."
        ),
    )
    shared_with_team: bool = Field(
        ...,
        description=(
            "Whether the key holder's team shares this connector. True whenever "
            "access is 'team'. Always false on a deployment without teams."
        ),
    )
    kind: str = Field(
        ...,
        description=(
            "'custom' for a connector a user created from a URL, 'catalog' for "
            "a platform app connection or one that cannot be shown not to be."
        ),
    )
    enabled: Optional[bool] = Field(
        None,
        description=(
            "The key holder's own on/off switch. Null for a connector seen "
            "only through a team."
        ),
    )
    can_edit: bool
    can_delete: bool
    app_id: Optional[str] = None
    provider: Optional[str] = None
    connected_account: Optional[str] = Field(
        None, description="The key holder's own connected third-party account."
    )
    authorization: Optional[V1McpServerAuthorization] = Field(
        None,
        description=(
            "The key holder's own OAuth authorization of this connector. Null "
            "unless `auth.type` is `mcp_oauth` on an `sse`, `streamable_http` "
            "or `websocket` transport, or the transport is `oauth`. "
            "'authorized' means a "
            "stored authorization the runtime would use: valid for more than "
            "five minutes, or holding a refresh token; whether a refresh "
            "succeeds is not "
            "checked. A token supplied by an OAuth token resolver hook is not "
            "reflected. For a connector seen only through a team it reports "
            "the key holder's own authorization; the web route "
            "`/api/mcp/{server_id}/oauth/status` answers 404 for such a "
            "holder because it requires the holder's own enabled link."
        ),
    )
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


_HeaderName = Annotated[
    str,
    StringConstraints(
        min_length=1, max_length=256, pattern=r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$"
    ),
]
# Visible ASCII and tab only: the HTTP client refuses anything else at run time.
_HeaderValue = Annotated[
    str, StringConstraints(max_length=4096, pattern=r"^[\x20-\x7e\t]*$")
]


class V1McpServerCreateRequest(BaseModel):
    """Body for ``POST /v1/mcp-servers``.

    Creates a connector the key holder owns. Only remote connectors can be
    created. The auth fields ``bearer_token``, ``api_key_value``,
    ``client_secret`` and ``access_token`` must be strings or null; non-empty
    values are stored encrypted and returned masked. Header values are stored
    as sent and returned masked. Other auth values are stored and returned as
    sent. A new connector has no stored value, so ``********`` is rejected as
    a header value or as a top-level auth value.
    """

    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, StringConstraints(min_length=1, max_length=100)] = Field(
        ...,
        description=(
            "Unique across all users. Compared case-insensitively, treating "
            "spaces, hyphens and underscores as the same character."
        ),
    )
    transport: Annotated[str, StringConstraints(min_length=1, max_length=32)] = Field(
        ..., description="'streamable_http' or 'sse'."
    )
    url: Annotated[str, StringConstraints(min_length=1, max_length=500)] = Field(
        ..., description="Absolute http(s) URL without user info."
    )
    description: Optional[Annotated[str, StringConstraints(max_length=10000)]] = None
    headers: dict[_HeaderName, _HeaderValue] = Field(
        default_factory=dict,
        max_length=20,
        description="Request headers sent to the connector.",
    )
    auth: Optional[dict[str, Any]] = Field(
        None,
        max_length=30,
        description=(
            "Authentication settings. The keys 'app_id', 'provider' and "
            "'builtin_provenance' mark catalog connectors and are rejected."
        ),
    )
    runtime_input_schema: Optional[dict[str, Any]] = None
    runtime_bindings: Optional[list[dict[str, Any]]] = None
    signed_uploads: Optional[list[dict[str, Any]]] = None
    allow_delegated_authorization: bool = False
    enabled: bool = Field(
        True, description="Whether the connector starts switched on for the holder."
    )


class V1McpServerUpdateRequest(BaseModel):
    """Body for ``PATCH /v1/mcp-servers/{server_id}``.

    Only the fields present in the body change. ``name``, ``transport``,
    ``url``, ``description``, ``headers``, ``auth`` and
    ``allow_delegated_authorization`` cannot be null; omit them to keep the
    stored value. ``runtime_input_schema``, ``runtime_bindings`` and
    ``signed_uploads`` are cleared by sending null. ``headers`` and ``auth``
    replace the stored dictionary as a whole; send ``{}`` to clear one. A
    header value or a secret auth field (``bearer_token``, ``api_key_value``,
    ``client_secret``, ``access_token``) sent as ``********`` keeps its stored
    value. An empty body changes nothing.
    """

    model_config = ConfigDict(extra="forbid")

    name: Optional[Annotated[str, StringConstraints(min_length=1, max_length=100)]] = (
        None
    )
    transport: Optional[
        Annotated[str, StringConstraints(min_length=1, max_length=32)]
    ] = Field(None, description="'streamable_http' or 'sse'.")
    url: Optional[Annotated[str, StringConstraints(min_length=1, max_length=500)]] = (
        Field(None, description="Absolute http(s) URL without user info.")
    )
    description: Optional[Annotated[str, StringConstraints(max_length=10000)]] = None
    headers: Optional[dict[_HeaderName, _HeaderValue]] = Field(
        None,
        max_length=20,
        description=(
            "Replaces the stored headers as a whole; send {} to clear them. "
            "A value sent as '********' keeps the stored value of that header."
        ),
    )
    auth: Optional[dict[str, Any]] = Field(
        None,
        max_length=30,
        description=(
            "Replaces the stored authentication settings as a whole; send {} "
            "to clear them. Leaving out 'issuer' or 'resource_metadata_url' "
            "removes it. A secret field sent as '********' keeps its stored "
            "value. The keys 'app_id', 'provider' and "
            "'builtin_provenance' mark catalog connectors and are rejected."
        ),
    )
    runtime_input_schema: Optional[dict[str, Any]] = None
    runtime_bindings: Optional[list[dict[str, Any]]] = None
    signed_uploads: Optional[list[dict[str, Any]]] = None
    allow_delegated_authorization: Optional[bool] = None


class V1McpServerEnabledRequest(BaseModel):
    """Body for ``PUT /v1/mcp-servers/{server_id}/enabled``."""

    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool = Field(
        ..., description="Whether the connector is switched on for the key holder."
    )


class V1McpServerDeleteResponse(BaseModel):
    id: int


class CreateTaskResponse(BaseModel):
    """``POST /v1/chat/tasks`` -> 202 Accepted response.

    The task has been persisted, claimed as RUNNING in the same
    transaction, and queued for background execution; callers poll
    ``GET /v1/chat/tasks/{task_id}`` to observe the transition
    running -> completed/failed.
    """

    task_id: int = Field(..., description="Newly created task primary key.")
    agent_id: int = Field(..., description="Agent the task is bound to.")
    status: str = Field(
        ...,
        description=(
            "Initial status, 'running' in the 202 response (the atomic "
            "claim inside POST commits the status flip before the "
            "response is sent). Use GET /v1/chat/tasks/{task_id} to "
            "observe later transitions."
        ),
    )
    created_at: datetime = Field(..., description="UTC creation timestamp.")
    run_id: str = Field(..., description="Identity of the accepted execution run.")
    state_version: int = Field(
        ..., description="Monotonic version of the task control state."
    )
    control_state: str = Field(
        ..., description="Detailed control state, such as running or pause_requested."
    )
    dispatch_class: Optional[Literal["interactive", "batch"]] = Field(
        default=None,
        description=(
            "Dispatch class the start command was given, which is the "
            "requested class only when the deployment accepted it. Null when "
            "the server runs the task in this process rather than through the "
            "dispatch queue. Later commands on the task are not reported here."
        ),
    )
    # Both fields have defaults so that a downstream embedder that constructs
    # these responses directly keeps working; the v1 handlers always assign
    # them explicitly.
    response_format_type: str = Field(
        "text",
        description=(
            "Format in force on the task once this request was handled: "
            "'text' or 'json_schema'."
        ),
    )
    response_format_name: str = Field(
        "",
        description=(
            "Name of the format when response_format_type is 'json_schema'; "
            "an empty string otherwise."
        ),
    )


class AppendMessageRequest(BaseModel):
    """Body for ``POST /v1/chat/tasks/{task_id}/messages``.

    Same shape as :class:`CreateTaskRequest` minus the lack of a
    ``metadata`` field by default -- callers append a new user
    message to an existing task.

    Owner-scoping fields carry the presented key's owner for
    forward-compat and Python/TS SDK symmetry: agent-bound keys pass
    ``agent_id`` (required for that case; the endpoint returns 422 if
    omitted with an agent key), workforce-bound keys optionally pass
    ``workforce_id``, and personal keys optionally pass ``agent_id``,
    which must then be the task's agent. Both are optional at the schema
    level so one request model serves every key type; the endpoint
    enforces the per-owner requirement.
    """

    agent_id: Optional[int] = Field(
        None,
        description=(
            "Target agent's primary key. Required for agent-bound keys; "
            "must match the agent the key is bound to and the task's "
            "agent_id. Optional for personal keys; when provided, must "
            "match the task's agent_id. Omit for workforce-bound keys."
        ),
    )
    workforce_id: Optional[int] = Field(
        None,
        description=(
            "Target workforce's primary key. Optional for workforce-bound "
            "keys; must match the workforce the key is bound to when "
            "provided. Omit for agent-bound and personal keys."
        ),
    )
    message: MessageBody = Field(..., description="Next user message in the task.")
    prompt_context: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Reference data stored on the task. A non-empty object fully "
            "replaces the stored context for this and later turns; an empty "
            "object clears it so later turns carry none; omitted or null "
            "replays the stored value. Not accepted with a workforce key "
            "(422). Key and value rules, the personal-key field check, signing "
            "and the 4096-byte limit (measured on the rendered JSON, not "
            "compact JSON) are the same as on task create."
        ),
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Free-form correlation data passed through unchanged.",
    )
    response_format: Optional[Any] = Field(
        default=None,
        description=(
            "Output format of the task. Omitted or null leaves the stored "
            'format as it is; ``{"type": "text"}`` clears it; a '
            "``json_schema`` object (``name``, ``schema`` and optionally "
            "``strict`` set to true and ``description``) sets it for this and "
            "later turns. A new ``json_schema`` object replaces the stored one "
            "as a whole, including ``accept_partial``: send ``accept_partial`` "
            "again to keep it. ``accept_partial`` (true or false, default "
            "false) keeps the values extracted from a run the agent rated "
            "partial or blocked, and from an incomplete result; it is not "
            "accepted with ``type`` ``text``. An invalid value is rejected "
            "with 422 ``invalid_input``; the message starts with the rule id "
            "and the JSON path of the offending value. Not accepted with a "
            "workforce key (422)."
        ),
    )
    connector_runtime_context: Optional[List[ConnectorRuntimeContextBody]] = Field(
        default=None,
        description=(
            "Trusted server-to-server connector runtime values for this turn."
        ),
    )


class AppendMessageResponse(BaseModel):
    """``POST /v1/chat/tasks/{task_id}/messages`` -> 202 Accepted response.

    The new user message has been persisted and the next turn queued
    for background execution; callers poll the same way they would
    after the initial POST /v1/chat/tasks.
    """

    task_id: int = Field(..., description="Existing task primary key.")
    agent_id: int = Field(
        ...,
        description=(
            "Agent the task is bound to. For workforce runs this is the "
            "workforce's manager agent."
        ),
    )
    workforce_id: Optional[int] = Field(
        None,
        description=(
            "Workforce the task belongs to when the key is workforce-bound; "
            "null for agent-bound keys."
        ),
    )
    status: str = Field(
        ...,
        description=(
            "Initial status of the new turn: 'running' when the turn starts "
            "in this process (the atomic claim inside POST commits the "
            "status flip before the response is sent), 'pending' when it is "
            "queued for shared task execution."
        ),
    )
    accepted_at: datetime = Field(
        ...,
        description=(
            "UTC timestamp when the server accepted the message and "
            "scheduled background execution. Not the message's stored "
            "created_at (which may differ slightly due to DB clock)."
        ),
    )
    run_id: str = Field(..., description="Identity of the accepted execution run.")
    state_version: int = Field(
        ..., description="Monotonic version of the task control state."
    )
    control_state: str = Field(..., description="Detailed task control state.")
    # Both fields have defaults so that a downstream embedder that constructs
    # these responses directly keeps working; the v1 handlers always assign
    # them explicitly.
    response_format_type: str = Field(
        "text",
        description=(
            "Format in force on the task once this request was handled: "
            "'text' or 'json_schema'."
        ),
    )
    response_format_name: str = Field(
        "",
        description=(
            "Name of the format when response_format_type is 'json_schema'; "
            "an empty string otherwise."
        ),
    )


class ReplyRequest(BaseModel):
    """Body for ``POST /v1/chat/tasks/{task_id}/reply``.

    Answers the agent's pending question on a task whose
    ``status == 'waiting_for_user'``, resuming the same run rather than
    starting a new turn. Owner-scoping fields have the same shape and
    semantics as :class:`AppendMessageRequest`: agent-bound keys pass
    ``agent_id`` (required), workforce-bound keys optionally pass
    ``workforce_id``, and personal keys optionally pass ``agent_id``
    (the task's agent).

    Deliberately narrower than :class:`AppendMessageRequest`:

    - No ``files``: the resume reattaches to the paused run, which has
      no turn-file binding point (that only exists when a new turn is
      claimed).
    - No ``connector_runtime_context``: the resume reuses the connector
      context already resolved for the run in progress.
    - No ``metadata``: not passed through by this endpoint.
    In shared execution mode, repeat ``command_id`` to retrieve the original
    command outcome without injecting the answer again. If omitted, the server
    creates an ID and includes it in the response or uncertain-outcome error.
    """

    command_id: str | None = Field(
        None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._:-]+$",
        description="Stable reply command ID; reuse it when checking an uncertain outcome.",
    )
    agent_id: Optional[int] = Field(
        None,
        description=(
            "Target agent's primary key. Required for agent-bound keys; "
            "must match the agent the key is bound to and the task's "
            "agent_id. Optional for personal keys; when provided, must "
            "match the task's agent_id. Omit for workforce-bound keys."
        ),
    )
    workforce_id: Optional[int] = Field(
        None,
        description=(
            "Target workforce's primary key. Optional for workforce-bound "
            "keys; must match the workforce the key is bound to when "
            "provided. Omit for agent-bound and personal keys."
        ),
    )
    message: MessageBody = Field(
        ..., description="The user's answer to the agent's pending question."
    )


ReplyStatus = Literal["running", "queued"]
REPLY_STATUS_RUNNING: ReplyStatus = "running"
REPLY_STATUS_QUEUED: ReplyStatus = "queued"
"""``ReplyResponse.status`` while a durable reply waits for execution capacity."""


class ReplyResponse(BaseModel):
    """``POST /v1/chat/tasks/{task_id}/reply`` -> 202 Accepted response.

    Same fields and semantics as :class:`AppendMessageResponse`, except:
    ``status`` is ``'running'`` (the reply resumed execution) or
    ``'queued'`` (shared execution accepted the reply durably, but it is
    still waiting for execution capacity and has not been validated or
    resumed yet), and ``run_id`` is the *same* run the task was waiting
    on -- the reply resumes the paused execution rather than starting a
    new one. A ``'queued'`` reply keeps the task ``waiting_for_user``
    until a worker resumes it; repeat the same ``command_id`` with the
    identical body to observe its outcome without injecting the answer again.
    """

    command_id: str | None = Field(
        None, description="The accepted shared reply command ID."
    )
    task_id: int = Field(..., description="Existing task primary key.")
    agent_id: int = Field(
        ...,
        description=(
            "Agent the task is bound to. For workforce runs this is the "
            "workforce's manager agent."
        ),
    )
    workforce_id: Optional[int] = Field(
        None,
        description=(
            "Workforce the task belongs to when the key is workforce-bound; "
            "null for agent-bound keys."
        ),
    )
    status: ReplyStatus = Field(
        ...,
        description=(
            "'running' once the reply resumed execution; 'queued' while the "
            "durable reply still waits for execution capacity."
        ),
    )
    accepted_at: datetime = Field(
        ...,
        description="UTC timestamp when the server accepted the reply.",
    )
    run_id: str = Field(
        ...,
        description=(
            "Identity of the resumed execution run -- the same run_id the "
            "task was waiting on before this reply."
        ),
    )
    state_version: int = Field(
        ..., description="Monotonic version of the task control state."
    )
    control_state: str = Field(..., description="Detailed task control state.")


class DeleteTaskResponse(BaseModel):
    """``DELETE /v1/chat/tasks/{task_id}`` -> 200 response.

    The rows are gone when this is returned. The two flags say whether the
    workspace or its parsed-document cache, or any other external resource
    (runtime-extension state), is still owed to the retry driver.
    """

    task_id: int = Field(..., description="The deleted task's id.")
    workspace_cleanup_pending: bool = Field(
        ...,
        description=(
            "The task workspace or its parsed document cache cleanup has not "
            "been confirmed complete."
        ),
    )
    external_cleanup_pending: bool = Field(
        ...,
        description=(
            "The workspace, its parsed document cache, or runtime-extension "
            "state is still owed cleanup."
        ),
    )


class CancelQuestionResponse(BaseModel):
    """``POST /v1/chat/tasks/{task_id}/cancel-question`` -> 202 response.

    The pending question was abandoned (not answered, not deleted), the
    paused run was closed, and the task now accepts an append. Repeating
    the call on the same cancelled run returns this same shape.
    """

    task_id: int = Field(..., description="Existing task primary key.")
    status: str = Field(
        ...,
        description=(
            "Task status after cancellation: 'completed' (the waiting run is "
            "closed so the next turn can be appended)."
        ),
    )
    run_id: Optional[str] = Field(
        ..., description="The run whose pending question was cancelled."
    )
    state_version: int = Field(
        ..., description="Monotonic version of the task control state."
    )


class CancelTaskResponse(BaseModel):
    """``POST /v1/chat/tasks/{task_id}/cancel`` -> 200 / 202 response.

    200: the run named by ``cancelled_run_id`` is cancelled, whether this
    call did it or an earlier one already had. The other fields describe
    the task now: ``failed`` with ``error_code='task_cancelled'``, unless a
    new turn has started since, in which case ``status``, ``run_id``,
    ``state_version`` and ``error_code`` describe that turn, or a later
    turn is queued to start after a completed or failed run, in which case
    it reads ``pending`` with a null ``error_code``, as
    ``GET /v1/chat/tasks/{task_id}`` does. A turn
    withdrawn before it started leaves the task showing the turn before
    it, so ``cancelled_run_id`` differs from ``run_id``; calling again
    answers the same while the task has not moved since.
    202: the cancel was recorded but not applied yet; ``status`` is still
    the task's current one, as ``GET`` reads it, and ``cancelled_run_id``
    is null. Calling again reaches the same request, including after a
    queued turn was withdrawn and before the cancel is marked done. A
    paused task whose automatic resume gave up while the cancel waited,
    and has not moved since, reads ``failed`` here and is still cancelled
    by it; calling again reaches the same cancel and answers 200 once it
    is applied.
    """

    task_id: int = Field(..., description="Existing task primary key.")
    status: str = Field(
        ...,
        description=(
            "Task status as stored: 'failed' once cancelled, the previous "
            "turn's status when a queued turn was withdrawn before it started, "
            "the status of a turn that started after the cancel, or, on 202, "
            "the status the cancel is still being applied to. While a turn is "
            "queued after a completed or failed run it reads 'pending', and a "
            "task paused by an interruption that automatic resume will no "
            "longer pick up (for example, after its appended turn was "
            "withdrawn) reads 'failed', as GET /v1/chat/tasks/{task_id} does."
        ),
    )
    run_id: Optional[str] = Field(..., description="Current execution run identity.")
    state_version: int = Field(
        ..., description="Monotonic version of the task control state."
    )
    cancelled_run_id: Optional[str] = Field(
        ...,
        description=(
            "The run that was cancelled. Differs from run_id when a queued "
            "turn was withdrawn before it started: the task then still shows "
            "the turn before it. Null while the cancel has not been applied."
        ),
    )
    error_code: Optional[str] = Field(
        ...,
        description=(
            "'task_cancelled' while the task reads as cancelled, otherwise "
            "null (before the cancel is applied, while a later turn is "
            "queued, or once a later turn has started); the same value "
            "GET /v1/chat/tasks/{task_id} reports."
        ),
    )


class CreateWorkforceRunRequest(BaseModel):
    """Body for ``POST /v1/workforces/{workforce_id}/runs``.

    Creates a workforce run (manager-agent task + WorkforceRun binding)
    and kicks off its first turn. The subsequent multi-turn / polling /
    steps flow reuses the ``/v1/chat/tasks/{task_id}`` family via the
    run's 1:1 ``WorkforceRun.task_id`` binding.

    ``idempotency_key`` is optional; when provided, a retry with the same
    key returns the original run instead of creating a duplicate (the
    server dedups on ``(workforce_id, idempotency_key)``).
    """

    message: MessageBody = Field(
        ..., description="First user message driving the workforce run."
    )
    execution_mode: Optional[str] = Field(
        default=None,
        description=(
            "Optional manager execution mode override (flash / balanced / "
            "think / auto). Defaults to the manager agent's configured mode."
        ),
    )
    idempotency_key: Optional[str] = Field(
        default=None,
        max_length=128,
        description=(
            "Caller-supplied dedup token. A retry with the same key returns "
            "the original run rather than creating a new one."
        ),
    )
    timezone: Optional[str] = Field(
        default=None,
        description=(
            "IANA timezone name for the end user's local clock, used to render "
            "the date the workforce reasons from. Omit to keep UTC. An "
            "unresolvable name degrades to UTC rather than failing the request."
        ),
    )


class CreateWorkforceRunResponse(BaseModel):
    """``POST /v1/workforces/{workforce_id}/runs`` -> 202 Accepted response.

    Carries both the workforce-run identity and the bound ``task_id`` so
    SDK clients switch to the ``/v1/chat/tasks/{task_id}`` polling / append
    / steps surface for the rest of the conversation.
    """

    workforce_run_id: int = Field(..., description="New workforce run primary key.")
    workforce_id: int = Field(..., description="Workforce the run belongs to.")
    task_id: int = Field(
        ...,
        description=(
            "Manager-agent task bound 1:1 to this run. Use it with the "
            "/v1/chat/tasks/{task_id} endpoints for polling / append / steps."
        ),
    )
    agent_id: int = Field(
        ..., description="Manager agent executing the run (the task's agent_id)."
    )
    status: str = Field(..., description="Run status, e.g. 'pending' / 'running'.")
    created: bool = Field(
        ...,
        description=(
            "True for a newly-created run; False when an idempotency_key "
            "replay returned an existing run (the call was a safe no-op)."
        ),
    )
    created_at: datetime = Field(..., description="UTC creation timestamp.")
    run_id: Optional[str] = Field(
        None, description="Identity of the accepted execution run, if started."
    )
    state_version: int = Field(
        0, description="Monotonic version of the task control state."
    )
    control_state: str = Field("idle", description="Detailed task control state.")


class PendingInteraction(BaseModel):
    """The agent's most recent question on a waiting task.

    ``interactions`` is an opaque list of structured-control descriptors
    (the agent tool's own JSON shape, e.g. ``{"type": "text_input",
    "field": ..., "label": ...}``) passed through as-is rather than typed
    against a fixed schema, because the seven-value ``type`` enum lives
    with the agent tool and duplicating it here would be a second source
    of truth to keep in sync. ``[]`` and ``null`` both mean "no
    structured control, answer with plain text" and are intentionally
    not normalized to one value server-side -- callers should treat them
    the same way.
    """

    question: str = Field(..., description="The agent's pending question text.")
    interactions: Optional[List[Dict[str, Any]]] = Field(
        None,
        description=(
            "Opaque structured-control descriptors for this question, or "
            "null. May also be an empty list; treat [] and null the same "
            "way (both mean plain-text answer)."
        ),
    )


class TaskInfoResponse(BaseModel):
    """``GET /v1/chat/tasks/{task_id}`` response.

    Returns a snapshot of the task's current state from the ``tasks``
    row. ``input`` / ``output`` / ``error`` reflect the **latest** turn
    only -- full transcript history is queryable via the ``/steps``
    endpoint's ``message`` type steps. The ``completion_outcome`` key is
    present only when the task's response format sets accept_partial.
    """

    task_id: int
    agent_id: int
    workforce_id: Optional[int] = Field(
        None,
        description=(
            "Workforce the task belongs to when read through a "
            "workforce-bound key; null for agent-bound keys."
        ),
    )
    status: str = Field(
        ...,
        description=(
            "One of: pending / running / paused / waiting_for_user / "
            "completed / failed. A task whose automatic resume gave up is "
            "reported as failed even though it is stored as paused; that "
            "failed can change later if the task is resumed by hand or a "
            "message is appended. A completed or failed task whose appended "
            "message is queued to start is reported as pending, with output, "
            "error and completed_at null, until the new run starts; input, "
            "run_id, state_version and control_state stay those of the "
            "previous run until then."
        ),
    )
    run_id: Optional[str] = Field(None, description="Current execution run identity.")
    state_version: int = Field(
        0,
        description=(
            "Monotonic version of the task's stored control state. A derived "
            "failed (see status) does not change it: status and control_state "
            "can go from paused to failed and back at the same run_id and "
            "state_version, so do not detect status changes by this field "
            "alone."
        ),
    )
    control_state: str = Field(
        "idle",
        description=(
            "Detailed task control state. Reported as failed together with "
            "status when the failure is derived (see status)."
        ),
    )
    input: Optional[str] = Field(
        None,
        description="Latest-turn user input. Null if no message yet recorded.",
    )
    output: Optional[str] = Field(
        None,
        description=(
            "Latest-turn assistant output. Populated when status reaches "
            "'completed'; null while running or pending."
        ),
    )
    error: Optional[str] = Field(
        None,
        description=(
            "Last failure reason when status='failed'. For a derived failed, "
            "a fixed text saying why automatic resume stopped."
        ),
    )
    error_code: Optional[str] = Field(
        None,
        description=(
            "Machine-readable reason for status='failed', when one is "
            "defined: 'task_cancelled' for a task stopped through "
            "POST /v1/chat/tasks/{task_id}/cancel. Null for every other "
            "failure, for a derived failed, and whenever status is not "
            "'failed'."
        ),
    )
    created_at: datetime
    completed_at: Optional[datetime] = Field(
        None,
        description=(
            "UTC timestamp when the task reached a terminal state "
            "(completed or failed). Null while still running. For a "
            "derived failed, when automatic resume stopped."
        ),
    )
    pending_interaction: Optional[PendingInteraction] = Field(
        None,
        description=(
            "Convenience projection of the current pending question on a "
            "waiting task. Always present in the response body, but null "
            "unless status='waiting_for_user'. Even while waiting, this "
            "field is only null when: no question has ever been recorded "
            "for the task; the task's persisted interaction row's payload "
            "cannot be parsed; or the row's protocol version is not one "
            "this reader recognizes. When the row's resume anchor is "
            "missing or its checkpoint is unavailable instead, this field "
            "is NOT null -- it carries the question text with an empty "
            "interactions list, since the text is still readable even "
            "though the structured controls are not. In all cases the "
            "task itself stays in waiting_for_user -- a null field here "
            "reflects an unreadable or absent question, not a resolved "
            "one. Whichever of those tiers this task falls into, when the "
            "answer comes from the legacy transcript rather than a native "
            "interaction row, the read is by row id, not by wait: it "
            "returns this task's most recently persisted question row "
            "with no check on which turn wrote it or whether it was "
            "already answered. So a task that re-entered "
            "waiting_for_user without persisting a new question of its "
            "own surfaces the last question an earlier turn asked and "
            "already got answered, instead of null. This is a "
            "convenience read, not the historical interaction record; "
            "see #1079 for the full typed interaction surface."
        ),
    )
    structured_output: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "The structured result of the run shown in this response. When "
            "structured_output_status is 'ready', the complete result. When "
            "it is 'incomplete' and the format sets accept_partial, the "
            "values that were extracted, with null where a value is missing "
            "or cannot be written (structured_output_reason lists up to 20 "
            "such positions of each kind); null when nothing could be kept. "
            "Null otherwise."
        ),
    )
    structured_output_status: Optional[str] = Field(
        None,
        description=(
            "One of: ready / incomplete / failed. Null unless the task is "
            "completed and either produced a structured result or has a "
            "response format configured."
        ),
    )
    structured_output_reason: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "Why the structured result is missing or partial when "
            "structured_output_status is 'incomplete' or 'failed': an object "
            "with code and message, and missing_fields or "
            "unexpressible_fields (at most 20 paths each) when the result "
            "lacks or cannot express values. With accept_partial, "
            "agent_partial and agent_blocked may also carry missing_fields "
            "and unexpressible_fields. A key with no value is absent. code "
            "is one of: agent_partial / "
            "agent_blocked / information_missing / value_not_expressible / "
            "not_produced (status incomplete); schema_mismatch / "
            "result_too_large / model_error / invalid_stored_format / "
            "extraction_timeout / internal_error (status failed). Null "
            "otherwise."
        ),
    )
    completion_outcome: Optional[str] = Field(
        None,
        description=(
            "How the agent rated the run shown in this response: completed, "
            "partial or blocked. Present only when the task's response format "
            "sets accept_partial; the key is absent otherwise. When present, "
            "null unless the task is completed and the run recorded a rating. "
            "Whether a structured result is complete is told by "
            "structured_output_status, not by this field."
        ),
    )

    # Responses for a task without accept_partial must stay byte-identical to
    # those of servers that predate this field, so the key is dropped unless
    # the response was built or updated with it. No return annotation: any
    # annotation, Any included, replaces this model's serialization schema in
    # the OpenAPI document.
    @model_serializer(mode="wrap")
    def _omit_unreported_completion_outcome(  # type: ignore[no-untyped-def]
        self, handler: SerializerFunctionWrapHandler
    ):
        data = handler(self)
        if "completion_outcome" not in self.model_fields_set:
            data.pop("completion_outcome", None)
        return data


# ``PublicStep.type`` is the public surface for what was internally one
# of ~32 trace event types. Restricted to four stable values so SDK
# clients can switch on the type without keeping up with internal
# trace-event churn. See ``web/api/v1/_step_mapping.py`` for the full
# internal->public mapping table.
PublicStepType = Literal["thinking", "tool_call", "agent_delegation", "message"]

# ``running`` means a start event was seen with no matching end; a
# terminal task can still contain running steps (interrupted/cancelled
# steps never get an end event). ``completed`` / ``failed`` are read
# off the end event, but the field that carries the outcome differs by
# family: tool events use ``success`` (or a dedicated ``*_failed``
# event), step events use their own ``data['status']``. See the
# ``PublicStep.status`` field description below for the full rule.
PublicStepStatus = Literal["running", "completed", "failed"]


class PublicStep(BaseModel):
    """One step on the public SDK timeline.

    Type-specific shape of the ``data`` dict:

      - ``thinking``: ``{"phase": "planning" | "step" | "action"}``
      - ``tool_call``: ``{"name": str, "args": Any,
                          "result"?: Any, "error"?: str}``
      - ``agent_delegation``: ``{"sub_agent_name": str,
                                  "input"?: Any, "output"?: Any}``
      - ``message``: ``{"role": "user" | "assistant", "content": str}``

    The exact keys are documented but the values are intentionally
    typed as ``Any`` because tools and agents can return arbitrary
    JSON. SDK clients should treat unknown keys as forward-compat
    extensions and ignore them.
    """

    id: str = Field(
        ...,
        description=(
            "Stable identifier for this step within the task. Includes "
            "a type prefix (e.g. 'tool_call:abc123') so SDK clients "
            "can dedupe across re-polls."
        ),
    )
    type: PublicStepType = Field(
        ...,
        description=(
            "One of: thinking, tool_call, agent_delegation, message. "
            "Other internal event types are not surfaced on this "
            "endpoint."
        ),
    )
    status: PublicStepStatus = Field(
        ...,
        description=(
            "running while the corresponding end event has not yet "
            "fired, completed on a normal end event, failed when the "
            "end event reports failure (success=false or a dedicated "
            "*_failed event for tool events, status='failed' for step "
            "events). A task in a terminal "
            "state can still contain running steps: interrupted or "
            "cancelled steps never get an end event, so terminal "
            "state is judged from the task's own status, not from "
            "the absence of running steps. A planning ('thinking' with "
            "data.phase='planning') step follows the same terminal-"
            "event rule only while plan generation is still in "
            "flight: it is marked failed when the DAG pattern's own "
            "run reports a literal status='failed' during that "
            "window, and it is left running if plan generation is "
            "itself interrupted, reports waiting_for_user, or raises "
            "an error that never reaches a terminal event, before "
            "that window closes. Once plan generation finishes, the "
            "executing-phase signal closes this step as completed "
            "immediately, so an interrupted run or a wait for user "
            "input that happens afterward, during step execution, "
            "can no longer affect it."
        ),
    )
    started_at: datetime = Field(
        ...,
        description="UTC timestamp of the start event for this step.",
    )
    completed_at: Optional[datetime] = Field(
        None,
        description=("UTC timestamp of the end event. Null while status is 'running'."),
    )
    data: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Type-specific payload. See class docstring for the keys "
            "expected per step type."
        ),
    )


class StepsResponse(BaseModel):
    """``GET /v1/chat/tasks/{task_id}/steps`` response body.

    Steps are returned in monotonic ``started_at`` order. The endpoint
    is a polling primitive: each call returns the full known history
    so far (including any still-running steps as ``status='running'``)
    so SDK clients can resume after a network blip without state.

    "Full known history" stops at the retention policy: once it removes a
    task's execution trace, ``steps_expired`` is true and the steps from
    before ``steps_expired_at`` are gone for good. The task itself
    survives and can take new turns, so the flag coexists with steps
    those later turns produced -- it means "this list may be incomplete",
    not "this list is empty".
    """

    task_id: int = Field(..., description="The task these steps belong to.")
    agent_id: int = Field(..., description="The task's agent.")
    steps: List[PublicStep] = Field(
        default_factory=list,
        description="Public-timeline steps in started_at ascending order.",
    )
    steps_expired: bool = Field(
        False,
        description=(
            "True when the retention policy removed this task's historical "
            "steps, so this response may be incomplete. Steps from turns "
            "after the removal can still be present."
        ),
    )
    steps_expired_at: Optional[datetime] = Field(
        None,
        description=(
            "When the retention policy last removed this task's steps. "
            "Null when steps_expired is false."
        ),
    )
