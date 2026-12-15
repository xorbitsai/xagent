"""Shared agent request/response schema pieces."""

import unicodedata
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import AfterValidator, BaseModel, Field, StrictInt

PROMPT_CONTEXT_FIELD_NAME_PATTERN = r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$"
PROMPT_CONTEXT_MAX_FIELDS = 32
PROMPT_CONTEXT_MIN_LENGTH = 1
PROMPT_CONTEXT_MAX_LENGTH = 1024
PROMPT_CONTEXT_MAX_DESCRIPTION_LENGTH = 200
PROMPT_CONTEXT_PRIMITIVES = (str, int, float, bool)
_UNSAFE_DESCRIPTION_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})


def is_valid_prompt_context_description(value: str) -> bool:
    """True when a description renders on one line of the meanings block."""
    return (
        0 < len(value) <= PROMPT_CONTEXT_MAX_DESCRIPTION_LENGTH
        and "`" not in value
        and not any(
            unicodedata.category(char) in _UNSAFE_DESCRIPTION_CATEGORIES
            for char in value
        )
    )


def _normalize_description(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    if len(value) > PROMPT_CONTEXT_MAX_DESCRIPTION_LENGTH:
        raise ValueError(
            "description must be at most "
            f"{PROMPT_CONTEXT_MAX_DESCRIPTION_LENGTH} characters"
        )
    # Backticks and control/line-break/bidi characters break the block format.
    if not is_valid_prompt_context_description(value):
        raise ValueError(
            "description cannot contain backticks, control, line-break or bidi "
            "characters"
        )
    return value


PromptContextFieldDescription = Annotated[
    Optional[str], AfterValidator(_normalize_description)
]


class PromptContextFieldDeclaration(BaseModel):
    """One field unsigned callers (widget entry, personal keys) may pass."""

    name: str = Field(..., pattern=PROMPT_CONTEXT_FIELD_NAME_PATTERN)
    max_length: StrictInt = Field(
        ...,
        ge=PROMPT_CONTEXT_MIN_LENGTH,
        le=PROMPT_CONTEXT_MAX_LENGTH,
    )
    description: PromptContextFieldDescription = None


def _unique_field_names(
    declarations: List[PromptContextFieldDeclaration],
) -> List[PromptContextFieldDeclaration]:
    names = [declaration.name for declaration in declarations]
    if len(names) != len(set(names)):
        raise ValueError("prompt_context_fields names must be unique")
    return declarations


PromptContextFieldList = Annotated[
    List[PromptContextFieldDeclaration],
    Field(max_length=PROMPT_CONTEXT_MAX_FIELDS),
    AfterValidator(_unique_field_names),
]


def _assume_utc(value: datetime) -> datetime:
    # SQLite returns ``DateTime(timezone=True)`` columns without an offset;
    # the stored value is UTC (``func.now()``).
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


# A recorded time, always sent in UTC.
UtcDatetime = Annotated[datetime, AfterValidator(_assume_utc)]


class AgentVersionSummary(BaseModel):
    """One version of an agent's versioned fields, without its content.

    ``changed_fields`` names the versioned fields that differ from the next
    older version; the agent's oldest version lists none. The actor's key
    prefix is stored but not returned: read-only readers of an agent's detail
    do not see its owner's key prefixes there either.
    """

    version_no: int
    kind: str
    created_at: UtcDatetime
    actor_kind: str
    actor_user_id: Optional[int]
    actor_source: Optional[str]
    # The version a ``rollback`` version restored; ``None`` for other kinds.
    restored_from_version_no: Optional[int] = None
    changed_fields: List[str]


class AgentVersionList(BaseModel):
    """A page of an agent's versions, newest first."""

    # Largest version number of the agent; 0 when it has no versions.
    current_version_no: int
    items: List[AgentVersionSummary]


class AgentVersionDetail(AgentVersionSummary):
    """One version with the eight versioned fields as stored (``content``)
    and, for each of them, the JSON text of its canonical form
    (``canonical``, ``agent_versions.canonical_text``). Two versions have
    the same value for a field exactly when their ``canonical`` texts are
    equal: the comparison a write uses to decide whether it records a
    version."""

    content: Dict[str, Any]
    canonical: Dict[str, str]


# ``agent_versions.version_no`` is a 32-bit integer column.
AGENT_VERSION_NO_MAX = 2**31 - 1


class AgentRollbackRequest(BaseModel):
    """Roll the agent back to version ``version_no``.

    ``base_version_no``, when given, is the newest version number the caller
    saw (the preview's ``current_version_no``). The rollback is refused with
    409 ``version_conflict`` when the agent has a newer version, other than
    an ``initial`` one, or when it is larger than the newest. Omitted or
    ``null``: no check.
    """

    version_no: StrictInt = Field(gt=0, le=AGENT_VERSION_NO_MAX)
    base_version_no: Optional[StrictInt] = Field(None, ge=0, le=AGENT_VERSION_NO_MAX)


class AgentRollbackResult(BaseModel):
    """``applied``: version ``version_no`` was recorded, restored from
    ``restored_from_version_no``. ``no_change``: that version equals the
    current content, nothing was recorded, and ``version_no`` is the current
    version."""

    status: Literal["applied", "no_change"]
    version_no: int
    restored_from_version_no: int


class AgentRollbackProblem(BaseModel):
    """A check version N fails; the rollback is refused while any remains.

    ``code`` is ``knowledge_tool_disabled``, ``knowledge_bases_not_visible``,
    ``connectors_not_visible``, ``connectors_not_shared`` or
    ``knowledge_bases_not_shared``; ``items`` lists the offending names, and
    for ``connectors_not_shared`` one ``{"name", "reason"}`` entry per
    connector, as the ``/v1`` connector write reports them.
    """

    code: str
    message: str
    items: List[Any]


class AgentRollbackKeptModel(BaseModel):
    """A model slot that keeps its current model: version N's model is gone
    (``missing``) or disabled (``inactive``). ``current_model_id`` is ``None``
    when the slot is empty now; it stays empty. A slot that already holds
    version N's value is not listed."""

    slot: str
    reason: Literal["missing", "inactive"]
    version_model_id: Any
    version_model_name: Optional[str]
    current_model_id: Any
    current_model_name: Optional[str]


class AgentRollbackPreview(BaseModel):
    """What rolling back to ``version_no`` would change now.

    ``changed_fields`` are the versioned fields whose canonical form would
    change, in version-content order; empty when the rollback would change
    nothing.
    """

    version_no: int
    current_version_no: int
    changed_fields: List[str]
    kept_models: List[AgentRollbackKeptModel]
    problems: List[AgentRollbackProblem]
    can_roll_back: bool
