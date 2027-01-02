from __future__ import annotations

import json
import math
import re
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

VISUALIZATION_MESSAGE_TYPE = "visualization"
VISUALIZATION_DISPLAY = "visualization"
VISUALIZATION_TOOL_NAME = "show_visualization"

MAX_VISUALIZATION_JSON_BYTES = 32 * 1024
MAX_SAFE_INTEGER = 2**53 - 1
MAX_STRING_LENGTH = 256
MAX_COLUMNS = 10
MAX_ROWS = 100
MAX_FALLBACK_ROWS = 10

_ISO_DATE_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_DATE_IN_TEXT_PATTERN = re.compile(r"(?<![0-9])([0-9]{4}-[0-9]{2}-[0-9]{2})(?![0-9])")
_ASCII_PUNCTUATION = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
_FULLWIDTH_TRANSLATION: dict[int, int] = str.maketrans(
    {ord(char): ord(char) + 0xFEE0 for char in _ASCII_PUNCTUATION}
)

ColumnType = Literal["string", "integer", "number", "date"]


def _validate_safe_text(
    value: str,
    *,
    require_nonblank: bool = False,
) -> None:
    if "\x00" in value:
        raise ValueError("text must not contain NUL characters")
    if any(
        (ord(char) < 0x20 and char not in "\t\n\r") or ord(char) == 0x7F
        for char in value
    ):
        raise ValueError("text must not contain control characters")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("text must contain valid Unicode") from exc
    if require_nonblank and not value.strip():
        raise ValueError("text must not be blank")


def _validate_date_string(value: str) -> None:
    _validate_safe_text(value)
    if _ISO_DATE_PATTERN.fullmatch(value) is None:
        raise ValueError("date values must use YYYY-MM-DD format")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("date values must be valid calendar dates") from exc


def _validate_cell(column_type: ColumnType, value: Any) -> None:
    if column_type == "string":
        if type(value) is not str:
            raise ValueError("string columns require string values")
        _validate_safe_text(value)
        return

    if column_type == "date":
        if type(value) is not str:
            raise ValueError("date columns require date strings")
        _validate_date_string(value)
        return

    if column_type == "integer":
        if type(value) is not int:
            raise ValueError("integer columns require integer values")
        if abs(value) > MAX_SAFE_INTEGER:
            raise ValueError("integer values must be safe integers")
        return

    if type(value) is int:
        if abs(value) > MAX_SAFE_INTEGER:
            raise ValueError("integer values must be safe integers")
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("number values must be finite")
        if value.is_integer() and abs(value) > MAX_SAFE_INTEGER:
            raise ValueError("integer-valued floats must be safe integers")
        return
    raise ValueError("number columns require finite numeric values")


def _ensure_compact_json_size(payload: dict[str, Any]) -> None:
    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ValueError("visualization must be valid compact JSON") from exc
    if len(encoded) > MAX_VISUALIZATION_JSON_BYTES:
        raise ValueError(
            "Wrapped VisualizationV1 compact UTF-8 JSON including id and version "
            "must not exceed 32 KiB"
        )


class VisualizationColumn(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    key: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=64)
    type: ColumnType

    @field_validator("key", "label")
    @classmethod
    def _validate_text_fields(cls, value: str) -> str:
        _validate_safe_text(value, require_nonblank=True)
        return value


class TableView(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    type: Literal["table"]


class BarView(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    type: Literal["bar"]
    x: str = Field(min_length=1, max_length=64)
    y: str = Field(min_length=1, max_length=64)

    @field_validator("x", "y")
    @classmethod
    def _validate_axis_fields(cls, value: str) -> str:
        _validate_safe_text(value)
        return value


VisualizationView = Annotated[Union[TableView, BarView], Field(discriminator="type")]

CellValue = Annotated[
    Union[
        Annotated[str, Field(strict=True, max_length=MAX_STRING_LENGTH)],
        Annotated[int, Field(strict=True)],
        Annotated[float, Field(strict=True)],
    ],
    Field(union_mode="left_to_right"),
]
RowValues = Annotated[list[CellValue], Field(min_length=1, max_length=MAX_COLUMNS)]


class VisualizationSpec(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    title: str = Field(min_length=1, max_length=120)
    columns: list[VisualizationColumn] = Field(min_length=1, max_length=MAX_COLUMNS)
    rows: list[RowValues] = Field(min_length=1, max_length=MAX_ROWS)
    views: list[VisualizationView] = Field(min_length=1, max_length=2)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        _validate_safe_text(value, require_nonblank=True)
        return value

    @model_validator(mode="after")
    def _validate_spec(self) -> "VisualizationSpec":
        keys = [column.key for column in self.columns]
        if len(set(keys)) != len(keys):
            raise ValueError("column keys must be unique")
        column_by_key = {column.key: column for column in self.columns}

        width = len(self.columns)
        for row in self.rows:
            if len(row) != width:
                raise ValueError("each row must match the column width")
            for index, (column, value) in enumerate(zip(self.columns, row)):
                _validate_cell(column.type, value)
                if column.type == "number" and type(value) is float and value == 0.0:
                    row[index] = 0.0

        view_types = [view.type for view in self.views]
        if len(set(view_types)) != len(view_types):
            raise ValueError("view types must be unique")
        for view in self.views:
            if isinstance(view, BarView):
                x_column = column_by_key.get(view.x)
                y_column = column_by_key.get(view.y)
                if x_column is None or x_column.type not in ("string", "date"):
                    raise ValueError("bar x must name a string or date column")
                if y_column is None or y_column.type not in ("integer", "number"):
                    raise ValueError("bar y must name a numeric column")

        return self


class VisualizationV1(VisualizationSpec):
    version: Literal[1]
    id: str = Field(min_length=1)

    @field_validator("version", mode="before")
    @classmethod
    def _validate_version(cls, value: Any) -> int:
        if type(value) is not int or value != 1:
            raise ValueError("version must be the integer 1")
        return 1

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        _validate_safe_text(value)
        if not value.strip():
            raise ValueError("id must be nonblank")
        return value

    @model_validator(mode="after")
    def _validate_wrapped_payload_size(self) -> "VisualizationV1":
        _ensure_compact_json_size(self.model_dump(mode="json"))
        return self


def _safe_user_text(value: str) -> str:
    collapsed = " ".join(value.split())
    parts: list[str] = []
    cursor = 0
    for match in _DATE_IN_TEXT_PATTERN.finditer(collapsed):
        candidate = match.group(1)
        try:
            date.fromisoformat(candidate)
        except ValueError:
            continue
        parts.append(
            collapsed[cursor : match.start()].translate(_FULLWIDTH_TRANSLATION)
        )
        parts.append(candidate)
        cursor = match.end()
    parts.append(collapsed[cursor:].translate(_FULLWIDTH_TRANSLATION))
    return "".join(parts)


def _format_cell(column_type: ColumnType, value: Any) -> str:
    if column_type in ("string", "date"):
        return _safe_user_text(value) or "—"
    if column_type == "integer":
        return str(value)
    if type(value) is int:
        return str(value)
    return str(0.0 if value == 0.0 else value)


def visualization_fallback(spec: VisualizationSpec) -> str:
    title = _safe_user_text(spec.title)
    header = " | ".join(_safe_user_text(column.label) for column in spec.columns)
    rows = [
        " | ".join(
            _format_cell(column.type, value) for column, value in zip(spec.columns, row)
        )
        for row in spec.rows[:MAX_FALLBACK_ROWS]
    ]

    lines = [title, header, *rows]
    if len(spec.rows) > MAX_FALLBACK_ROWS:
        lines.append(f"Showing the first {MAX_FALLBACK_ROWS} of {len(spec.rows)} rows.")
    return "\n".join(lines)


def visualization_metadata(data: Any) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None

    if data.get("message_type") != VISUALIZATION_MESSAGE_TYPE:
        return None

    if data.get("expect_response", False) is not False:
        return None

    if data.get("visible", True) is not True:
        return None

    metadata = data.get("metadata")
    if not isinstance(metadata, dict):
        return None

    if metadata.get("display") != VISUALIZATION_DISPLAY:
        return None

    raw_visualization = metadata.get("visualization")
    if not isinstance(raw_visualization, dict):
        return None

    try:
        visualization = VisualizationV1.model_validate(raw_visualization)
    except ValidationError:
        return None

    message = data.get("message")
    if type(message) is not str or message != visualization_fallback(visualization):
        return None

    return {
        "display": VISUALIZATION_DISPLAY,
        "visualization": visualization.model_dump(mode="json"),
    }


VisualizationSender = Callable[..., Awaitable[Any]]


@dataclass(frozen=True)
class VisualizationContext:
    """Host delivery hook and stable attribution bound to one tool call."""

    send_visualization: VisualizationSender | None
    message_source: Mapping[str, Any]


_current_visualization_context: ContextVar[VisualizationContext | None] = ContextVar(
    "visualization_context", default=None
)


@contextmanager
def bind_visualization_context(
    *,
    send_visualization: VisualizationSender | None,
    message_source: Mapping[str, Any],
) -> Iterator[None]:
    """Bind the visualization sender and a stable attribution snapshot."""

    source = (
        MappingProxyType(dict(message_source))
        if isinstance(message_source, Mapping)
        else MappingProxyType({})
    )
    token = _current_visualization_context.set(
        VisualizationContext(
            send_visualization=send_visualization,
            message_source=source,
        )
    )
    try:
        yield
    finally:
        _current_visualization_context.reset(token)


def current_visualization_context() -> VisualizationContext | None:
    return _current_visualization_context.get()
