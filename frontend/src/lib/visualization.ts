export type VisualizationColumnType = "string" | "date" | "integer" | "number";

export interface VisualizationColumn {
  key: string;
  label: string;
  type: VisualizationColumnType;
}

export type VisualizationCell = string | number;

export interface VisualizationBarView {
  type: "bar";
  x: string;
  y: string;
}

export interface VisualizationTableView {
  type: "table";
}

export type VisualizationView = VisualizationBarView | VisualizationTableView;

export interface VisualizationV1 {
  id: string;
  version: 1;
  title: string;
  columns: VisualizationColumn[];
  rows: VisualizationCell[][];
  views: VisualizationView[];
}

type PlainRecord = Record<string, unknown>;

const MAX_SERIALIZED_BYTES = 32_768;
const MAX_TITLE_CODE_POINTS = 120;
const MAX_COLUMN_TEXT_CODE_POINTS = 64;
const MAX_STRING_CELL_CODE_POINTS = 256;
const MIN_COLUMNS = 1;
const MAX_COLUMNS = 10;
const MIN_ROWS = 1;
const MAX_ROWS = 100;
const MIN_VIEWS = 1;
const MAX_VIEWS = 2;

const ROOT_KEYS = ["id", "version", "title", "columns", "rows", "views"] as const;
const COLUMN_KEYS = ["key", "label", "type"] as const;
const BAR_VIEW_KEYS = ["type", "x", "y"] as const;
const TABLE_VIEW_KEYS = ["type"] as const;

const ISO_DATE_PATTERN = /^([0-9]{4})-([0-9]{2})-([0-9]{2})$/;
const PYTHON_WHITESPACE_PATTERN =
  /^[\t\n\r\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*$/;
const DAYS_IN_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] as const;

function readPlainObject(value: unknown): PlainRecord | undefined {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return undefined;
  }

  const prototype = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) {
    return undefined;
  }

  const record = Object.create(null) as PlainRecord;
  for (const key of Reflect.ownKeys(value)) {
    if (typeof key !== "string") {
      return undefined;
    }
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    if (!descriptor || !descriptor.enumerable || !("value" in descriptor)) {
      return undefined;
    }
    record[key] = descriptor.value;
  }

  return record;
}

function hasExactKeys(record: PlainRecord, expectedKeys: readonly string[]): boolean {
  const keys = Object.keys(record);
  return (
    keys.length === expectedKeys.length &&
    expectedKeys.every((key) => Object.prototype.hasOwnProperty.call(record, key))
  );
}

function readExactObject(value: unknown, expectedKeys: readonly string[]): PlainRecord | undefined {
  const record = readPlainObject(value);
  if (!record || !hasExactKeys(record, expectedKeys)) {
    return undefined;
  }
  return record;
}

function readStrictArray(
  value: unknown,
  minLength: number,
  maxLength: number,
): unknown[] | undefined {
  if (!Array.isArray(value)) {
    return undefined;
  }

  const { length } = value;
  if (!Number.isSafeInteger(length) || length < minLength || length > maxLength) {
    return undefined;
  }

  for (const key of Reflect.ownKeys(value)) {
    if (key === "length") {
      continue;
    }
    if (typeof key !== "string") {
      return undefined;
    }
    const index = Number(key);
    if (
      !Number.isInteger(index) ||
      index < 0 ||
      index >= length ||
      String(index) !== key
    ) {
      return undefined;
    }
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    if (!descriptor || !descriptor.enumerable || !("value" in descriptor)) {
      return undefined;
    }
  }

  for (let index = 0; index < length; index += 1) {
    if (!Object.prototype.hasOwnProperty.call(value, index)) {
      return undefined;
    }
  }

  return value;
}

function isWellFormedString(value: unknown): value is string {
  if (typeof value !== "string") {
    return false;
  }

  for (let index = 0; index < value.length; index += 1) {
    const codeUnit = value.charCodeAt(index);
    if (
      codeUnit === 0x7f ||
      (codeUnit <= 0x1f && codeUnit !== 0x09 && codeUnit !== 0x0a && codeUnit !== 0x0d)
    ) {
      return false;
    }
    if (codeUnit >= 0xd800 && codeUnit <= 0xdbff) {
      const next = value.charCodeAt(index + 1);
      if (!(next >= 0xdc00 && next <= 0xdfff)) {
        return false;
      }
      index += 1;
    } else if (codeUnit >= 0xdc00 && codeUnit <= 0xdfff) {
      return false;
    }
  }

  return true;
}

function countCodePoints(value: string): number {
  let count = 0;
  for (let index = 0; index < value.length; index += 1) {
    const codeUnit = value.charCodeAt(index);
    if (codeUnit >= 0xd800 && codeUnit <= 0xdbff) {
      index += 1;
    }
    count += 1;
  }
  return count;
}

function isNonBlankString(value: unknown, maxCodePoints?: number): value is string {
  if (!isWellFormedString(value) || PYTHON_WHITESPACE_PATTERN.test(value)) {
    return false;
  }
  return maxCodePoints === undefined || countCodePoints(value) <= maxCodePoints;
}

function isColumnType(value: unknown): value is VisualizationColumnType {
  return value === "string" || value === "date" || value === "integer" || value === "number";
}

function isValidIsoDate(value: unknown): value is string {
  if (!isWellFormedString(value)) {
    return false;
  }

  const match = ISO_DATE_PATTERN.exec(value);
  if (!match) {
    return false;
  }

  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  if (year < 1 || year > 9999 || month < 1 || month > 12 || day < 1) {
    return false;
  }

  const isLeapYear = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  const maxDay = month === 2 && isLeapYear ? 29 : DAYS_IN_MONTH[month - 1];
  return day <= maxDay;
}

function parseCell(value: unknown, columnType: VisualizationColumnType): VisualizationCell | undefined {
  switch (columnType) {
    case "string":
      return isWellFormedString(value) && countCodePoints(value) <= MAX_STRING_CELL_CODE_POINTS
        ? value
        : undefined;
    case "date":
      return isValidIsoDate(value) ? value : undefined;
    case "integer":
      return Number.isSafeInteger(value) ? (value as number) : undefined;
    case "number":
      return typeof value === "number" &&
        Number.isFinite(value) &&
        (!Number.isInteger(value) || Number.isSafeInteger(value))
        ? value
        : undefined;
  }
}

function parseColumns(value: unknown): VisualizationColumn[] | undefined {
  const rawColumns = readStrictArray(value, MIN_COLUMNS, MAX_COLUMNS);
  if (!rawColumns) {
    return undefined;
  }

  const columns: VisualizationColumn[] = [];
  const keys = new Set<string>();
  for (const rawColumn of rawColumns) {
    const column = readExactObject(rawColumn, COLUMN_KEYS);
    if (!column) {
      return undefined;
    }

    const { key, label, type } = column;
    if (
      !isNonBlankString(key, MAX_COLUMN_TEXT_CODE_POINTS) ||
      !isNonBlankString(label, MAX_COLUMN_TEXT_CODE_POINTS) ||
      !isColumnType(type) ||
      keys.has(key)
    ) {
      return undefined;
    }

    keys.add(key);
    columns.push({ key, label, type });
  }

  return columns;
}

function parseRows(value: unknown, columns: VisualizationColumn[]): VisualizationCell[][] | undefined {
  const rawRows = readStrictArray(value, MIN_ROWS, MAX_ROWS);
  if (!rawRows) {
    return undefined;
  }

  const rows: VisualizationCell[][] = [];
  for (const rawRow of rawRows) {
    const parsedRow = readStrictArray(rawRow, columns.length, columns.length);
    if (!parsedRow) {
      return undefined;
    }

    const row: VisualizationCell[] = [];
    for (let index = 0; index < columns.length; index += 1) {
      const cell = parseCell(parsedRow[index], columns[index].type);
      if (cell === undefined) {
        return undefined;
      }
      row.push(cell);
    }
    rows.push(row);
  }

  return rows;
}

function parseViews(
  value: unknown,
  columns: VisualizationColumn[],
): VisualizationView[] | undefined {
  const rawViews = readStrictArray(value, MIN_VIEWS, MAX_VIEWS);
  if (!rawViews) {
    return undefined;
  }

  const columnTypes = new Map(columns.map((column) => [column.key, column.type]));
  const views: VisualizationView[] = [];
  const seen = new Set<string>();

  for (const rawView of rawViews) {
    const view = readPlainObject(rawView);
    if (!view) {
      return undefined;
    }

    let parsedView: VisualizationView;
    if (view.type === "table") {
      if (!hasExactKeys(view, TABLE_VIEW_KEYS)) {
        return undefined;
      }
      parsedView = { type: "table" };
    } else if (view.type === "bar") {
      if (!hasExactKeys(view, BAR_VIEW_KEYS)) {
        return undefined;
      }
      const { x, y } = view;
      if (typeof x !== "string" || typeof y !== "string") {
        return undefined;
      }
      const xType = columnTypes.get(x);
      const yType = columnTypes.get(y);
      if (
        (xType !== "string" && xType !== "date") ||
        (yType !== "number" && yType !== "integer")
      ) {
        return undefined;
      }
      parsedView = { type: "bar", x, y };
    } else {
      return undefined;
    }

    if (seen.has(parsedView.type)) {
      return undefined;
    }
    seen.add(parsedView.type);
    views.push(parsedView);
  }

  return views;
}

function getPythonSerializedByteLength(visualization: VisualizationV1, serialized: string): number {
  let byteLength = new TextEncoder().encode(serialized).length;
  for (const row of visualization.rows) {
    for (const cell of row) {
      if (typeof cell !== "number") {
        continue;
      }
      const absoluteValue = Math.abs(cell);
      if (absoluteValue === 0 || absoluteValue >= 1e-4) {
        continue;
      }
      const [mantissa, exponent] = cell.toExponential().split("e");
      const pythonExponent = `${exponent[0]}${exponent.slice(1).padStart(2, "0")}`;
      byteLength += `${mantissa}e${pythonExponent}`.length - String(cell).length;
    }
  }
  return byteLength;
}

export function parseVisualization(raw: unknown): VisualizationV1 | undefined {
  try {
    const root = readExactObject(raw, ROOT_KEYS);
    if (!root) {
      return undefined;
    }

    const { id, version, title, columns: rawColumns, rows: rawRows, views: rawViews } = root;
    if (
      !isNonBlankString(id) ||
      version !== 1 ||
      !isNonBlankString(title, MAX_TITLE_CODE_POINTS)
    ) {
      return undefined;
    }

    const columns = parseColumns(rawColumns);
    if (!columns) {
      return undefined;
    }

    const rows = parseRows(rawRows, columns);
    if (!rows) {
      return undefined;
    }

    const views = parseViews(rawViews, columns);
    if (!views) {
      return undefined;
    }

    const visualization: VisualizationV1 = { id, version: 1, title, columns, rows, views };
    const serialized = JSON.stringify(visualization);
    if (
      serialized === undefined ||
      getPythonSerializedByteLength(visualization, serialized) > MAX_SERIALIZED_BYTES
    ) {
      return undefined;
    }

    return visualization;
  } catch {
    return undefined;
  }
}
