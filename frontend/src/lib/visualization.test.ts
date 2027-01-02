import { describe, expect, it } from "vitest";

import { parseVisualization, type VisualizationV1 } from "@/lib/visualization";

const WEEKLY_DATES = [
  "2026-12-15",
  "2026-12-16",
  "2026-12-17",
  "2026-12-18",
  "2026-12-19",
  "2026-12-20",
  "2026-12-21",
];
const WEEKLY_COUNTS = [5, 8, 0, 7, 6, 3, 9];

function createWeeklyVisualization(overrides: Partial<VisualizationV1> = {}): VisualizationV1 {
  return {
    id: "weekly-counts",
    version: 1,
    title: "Weekly counts",
    columns: [
      { key: "day", label: "Day", type: "date" },
      { key: "count", label: "Count", type: "integer" },
    ],
    rows: WEEKLY_DATES.map((day, index) => [day, WEEKLY_COUNTS[index]]),
    views: [{ type: "bar", x: "day", y: "count" }, { type: "table" }],
    ...overrides,
  };
}

function createStringVisualization(cell: string) {
  return {
    id: "string-test",
    version: 1,
    title: "String test",
    columns: [{ key: "value", label: "Value", type: "string" }],
    rows: [[cell]],
    views: [{ type: "table" }],
  };
}

function serializedBytes(value: unknown): number {
  return new TextEncoder().encode(JSON.stringify(value)).length;
}

function createSmallNumberVisualization(value: number, id: string): VisualizationV1 {
  return {
    id,
    version: 1,
    title: "T".repeat(20),
    columns: [
      { key: "x", label: "X", type: "string" },
      { key: "y", label: "Y", type: "number" },
    ],
    rows: Array.from({ length: 100 }, () => ["中".repeat(104), value]),
    views: [{ type: "table" }],
  };
}

describe("parseVisualization", () => {
  it("parses the inline weekly visualization with date, integer, bar, and table views", () => {
    const input = createWeeklyVisualization();

    expect(parseVisualization(input)).toEqual(input);
  });

  it("parses all column types and a bar view over string and number columns", () => {
    const input = {
      id: "all-types",
      version: 1,
      title: "All types",
      columns: [
        { key: "label", label: "Label", type: "string" },
        { key: "day", label: "Day", type: "date" },
        { key: "whole", label: "Whole", type: "integer" },
        { key: "ratio", label: "Ratio", type: "number" },
      ],
      rows: [["alpha", "2024-02-29", Number.MAX_SAFE_INTEGER, 1.5]],
      views: [{ type: "bar", x: "label", y: "ratio" }],
    };

    expect(parseVisualization(input)).toEqual(input);
  });

  it("rejects non-plain roots, missing or extra keys, and throwing inputs without throwing", () => {
    const valid = createWeeklyVisualization();
    class VisualizationRoot {
      id = valid.id;
      version = valid.version;
      title = valid.title;
      columns = valid.columns;
      rows = valid.rows;
      views = valid.views;
    }
    const symbolKey = { ...valid, [Symbol("extra")]: true };
    const nonEnumerableExtra = { ...valid };
    Object.defineProperty(nonEnumerableExtra, "extra", { value: true });
    const throwingGetter = { ...valid };
    Object.defineProperty(throwingGetter, "title", {
      enumerable: true,
      get() {
        throw new Error("must not be read");
      },
    });
    const throwingProxy = new Proxy(
      {},
      {
        ownKeys() {
          throw new Error("boom");
        },
      },
    );

    const roots: unknown[] = [
      null,
      undefined,
      [],
      "visualization",
      1,
      new Date(),
      new VisualizationRoot(),
      { ...valid, extra: true },
      symbolKey,
      nonEnumerableExtra,
      throwingGetter,
      throwingProxy,
    ];

    for (const root of roots) {
      expect(() => parseVisualization(root)).not.toThrow();
      expect(parseVisualization(root)).toBeUndefined();
    }

    const missingTitle: Record<string, unknown> = { ...valid };
    delete missingTitle.title;
    expect(parseVisualization(missingTitle)).toBeUndefined();
  });

  it("requires version 1 and a nonblank title of at most 120 Unicode code points", () => {
    const valid = createWeeklyVisualization();

    expect(parseVisualization({ ...valid, version: 2 })).toBeUndefined();
    expect(parseVisualization({ ...valid, version: "1" })).toBeUndefined();
    expect(parseVisualization({ ...valid, id: "" })).toBeUndefined();
    expect(parseVisualization({ ...valid, id: " \t\r\n " })).toBeUndefined();
    expect(parseVisualization({ ...valid, title: " " })).toBeUndefined();
    expect(parseVisualization({ ...valid, title: "a".repeat(120) })).not.toBeUndefined();
    expect(parseVisualization({ ...valid, title: "a".repeat(121) })).toBeUndefined();
    expect(parseVisualization({ ...valid, title: "😀".repeat(120) })).not.toBeUndefined();
    expect(parseVisualization({ ...valid, title: "😀".repeat(121) })).toBeUndefined();
  });

  it("validates column count, exact keys, unique keys, and 64-code-point nonblank text", () => {
    const valid = createWeeklyVisualization();
    const column = { key: "day", label: "Day", type: "date" };

    expect(parseVisualization({ ...valid, columns: [] })).toBeUndefined();
    expect(
      parseVisualization({
        ...valid,
        columns: Array.from({ length: 11 }, (_, index) => ({
          key: `c${index}`,
          label: `C${index}`,
          type: "integer",
        })),
      }),
    ).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: [column, { ...column, label: "Other" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: [{ ...column, key: " " }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: [{ ...column, label: "" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: [{ ...column, key: "k".repeat(65) }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: [{ ...column, label: "l".repeat(65) }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: [{ ...column, type: "boolean" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: [{ ...column, extra: true }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: [{ key: "day", label: "Day" }] })).toBeUndefined();

    const boundaryColumn = { key: "k".repeat(64), label: "😀".repeat(64), type: "string" };
    expect(
      parseVisualization({
        ...valid,
        columns: [boundaryColumn],
        rows: [["value"]],
        views: [{ type: "table" }],
      }),
    ).not.toBeUndefined();
  });

  it("matches Python str.strip() blank detection for U+0085 and U+FEFF", () => {
    const valid = createWeeklyVisualization();
    const withColumn = (overrides: { key?: string; label?: string }) => ({
      ...valid,
      columns: [{ key: "value", label: "Value", type: "string", ...overrides }],
      rows: [["cell"]],
      views: [{ type: "table" }],
    });

    expect(parseVisualization({ ...valid, id: "\u0085" })).toBeUndefined();
    expect(parseVisualization({ ...valid, title: "\u0085" })).toBeUndefined();
    expect(parseVisualization(withColumn({ key: "\u0085" }))).toBeUndefined();
    expect(parseVisualization(withColumn({ label: "\u0085" }))).toBeUndefined();

    expect(parseVisualization({ ...valid, id: "\uFEFF" })).not.toBeUndefined();
    expect(parseVisualization({ ...valid, title: "\uFEFF" })).not.toBeUndefined();
    expect(parseVisualization(withColumn({ key: "\uFEFF" }))).not.toBeUndefined();
    expect(parseVisualization(withColumn({ label: "\uFEFF" }))).not.toBeUndefined();
  });

  it("validates rectangular row bounds, cell unions, and typed cell values", () => {
    const valid = createWeeklyVisualization();

    expect(parseVisualization({ ...valid, rows: [] })).toBeUndefined();
    expect(
      parseVisualization({
        ...valid,
        rows: Array.from({ length: 101 }, () => ["2026-12-15", 1]),
      }),
    ).toBeUndefined();
    expect(parseVisualization({ ...valid, rows: [["2026-12-15"]] })).toBeUndefined();
    expect(parseVisualization({ ...valid, rows: [["2026-12-15", 1, 2]] })).toBeUndefined();
    expect(parseVisualization({ ...valid, rows: [[null, 1]] })).toBeUndefined();
    expect(parseVisualization({ ...valid, rows: [[true, 1]] })).toBeUndefined();
    expect(parseVisualization({ ...valid, rows: [[{ day: "2026-12-15" }, 1]] })).toBeUndefined();
    expect(parseVisualization({ ...valid, rows: [["2026-12-15", "1"]] })).toBeUndefined();
    expect(parseVisualization({ ...valid, rows: [["2026-12-15", null]] })).toBeUndefined();

    const stringColumns = [{ key: "value", label: "Value", type: "string" }];
    expect(parseVisualization({ ...valid, columns: stringColumns, rows: [[1]], views: [{ type: "table" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: stringColumns, rows: [[true]], views: [{ type: "table" }] })).toBeUndefined();

    const numberColumns = [{ key: "value", label: "Value", type: "number" }];
    expect(parseVisualization({ ...valid, columns: numberColumns, rows: [[1.5]], views: [{ type: "table" }] })).not.toBeUndefined();
    expect(parseVisualization({ ...valid, columns: numberColumns, rows: [[Number.MAX_SAFE_INTEGER]], views: [{ type: "table" }] })).not.toBeUndefined();
    expect(parseVisualization({ ...valid, columns: numberColumns, rows: [[Number.MAX_SAFE_INTEGER + 1]], views: [{ type: "table" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: numberColumns, rows: [[1e20]], views: [{ type: "table" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: numberColumns, rows: [[Number.NaN]], views: [{ type: "table" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: numberColumns, rows: [[Infinity]], views: [{ type: "table" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: numberColumns, rows: [[-Infinity]], views: [{ type: "table" }] })).toBeUndefined();

    const integerColumns = [{ key: "value", label: "Value", type: "integer" }];
    expect(parseVisualization({ ...valid, columns: integerColumns, rows: [[Number.MIN_SAFE_INTEGER]], views: [{ type: "table" }] })).not.toBeUndefined();
    expect(parseVisualization({ ...valid, columns: integerColumns, rows: [[Number.MIN_SAFE_INTEGER - 1]], views: [{ type: "table" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: integerColumns, rows: [[1.5]], views: [{ type: "table" }] })).toBeUndefined();
  });

  it("validates real ISO calendar dates in date columns", () => {
    const valid = createWeeklyVisualization();
    const withDate = (value: unknown) => ({
      ...valid,
      rows: [[value, 1]],
    });

    for (const date of [
      "2024-02-29",
      "2000-02-29",
      "0001-01-01",
      "9999-12-31",
      "2026-04-30",
    ]) {
      expect(parseVisualization(withDate(date))).not.toBeUndefined();
    }

    for (const date of [
      "0000-01-01",
      "10000-01-01",
      "2026-2-03",
      "2026-13-01",
      "2026-00-10",
      "2026-04-31",
      "2026-02-29",
      "1900-02-29",
      "2026-12-15T00:00:00Z",
      "2026/12/15",
      20261215,
    ]) {
      expect(parseVisualization(withDate(date))).toBeUndefined();
    }
  });

  it("enforces the 256-code-point string cell limit and permits empty strings", () => {
    expect(parseVisualization(createStringVisualization(""))).not.toBeUndefined();
    expect(parseVisualization(createStringVisualization("a".repeat(256)))).not.toBeUndefined();
    expect(parseVisualization(createStringVisualization("a".repeat(257)))).toBeUndefined();
    expect(parseVisualization(createStringVisualization("😀".repeat(256)))).not.toBeUndefined();
    expect(parseVisualization(createStringVisualization("😀".repeat(257)))).toBeUndefined();
  });

  it("validates view count, exact variants, uniqueness, and column references", () => {
    const valid = createWeeklyVisualization();

    expect(parseVisualization({ ...valid, views: [] })).toBeUndefined();
    expect(
      parseVisualization({
        ...valid,
        views: [{ type: "table" }, { type: "table" }],
      }),
    ).toBeUndefined();
    expect(
      parseVisualization({
        ...valid,
        views: [
          { type: "bar", x: "day", y: "count" },
          { type: "bar", x: "day", y: "count" },
        ],
      }),
    ).toBeUndefined();
    expect(
      parseVisualization({
        ...valid,
        views: [
          { type: "bar", x: "day", y: "count" },
          { type: "bar", x: "day", y: "count" },
          { type: "table" },
        ],
      }),
    ).toBeUndefined();
    expect(
      parseVisualization({
        ...valid,
        columns: [
          { key: "day", label: "Day", type: "date" },
          { key: "count", label: "Count", type: "integer" },
          { key: "total", label: "Total", type: "number" },
        ],
        rows: valid.rows.map(([day, count]) => [day, count, 0]),
        views: [
          { type: "bar", x: "day", y: "count" },
          { type: "bar", x: "day", y: "total" },
        ],
      }),
    ).toBeUndefined();
    expect(parseVisualization({ ...valid, views: [{ type: "line" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, views: [{ type: "table", extra: true }] })).toBeUndefined();
    expect(
      parseVisualization({
        ...valid,
        views: [{ type: "bar", x: "day", y: "count", extra: true }],
      }),
    ).toBeUndefined();
    expect(parseVisualization({ ...valid, views: [{ type: "bar", x: "count", y: "count" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, views: [{ type: "bar", x: "day", y: "day" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, views: [{ type: "bar", x: "missing", y: "count" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, views: [{ type: "bar", x: "day", y: "missing" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, views: [{ type: "bar", x: "day" }] })).toBeUndefined();
  });

  it("rejects forbidden controls and unpaired surrogates across strings", () => {
    const valid = createWeeklyVisualization();

    expect(parseVisualization({ ...valid, id: "bad\u0000id" })).toBeUndefined();
    expect(parseVisualization({ ...valid, title: "bad\u001ftitle" })).toBeUndefined();
    expect(parseVisualization(createStringVisualization("bad\u0008cell"))).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: [{ key: "bad\u0007key", label: "Day", type: "date" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: [{ key: "day", label: "bad\u000b", type: "date" }] })).toBeUndefined();
    expect(parseVisualization({ ...valid, id: "bad\u007fid" })).toBeUndefined();
    expect(parseVisualization({ ...valid, title: "bad\u007ftitle" })).toBeUndefined();
    for (const field of ["key", "label"] as const) {
      const table = createStringVisualization("alpha");
      expect(parseVisualization(table)).toBeDefined();
      table.columns[0][field] = "bad\u007ftext";

      expect(parseVisualization(table)).toBeUndefined();
    }
    expect(parseVisualization(createStringVisualization("bad\u007fcell"))).toBeUndefined();

    expect(parseVisualization({ ...valid, id: "bad\ud800id" })).toBeUndefined();
    expect(parseVisualization({ ...valid, title: "bad\udffftitle" })).toBeUndefined();
    expect(parseVisualization(createStringVisualization("bad\ud800cell"))).toBeUndefined();

    expect(parseVisualization({ ...valid, id: "opaque\t\r\n id" })).not.toBeUndefined();
    expect(parseVisualization(createStringVisualization("tab\tcr\r\nline\nok"))).not.toBeUndefined();
  });

  it("enforces the 32768-byte UTF-8 serialized JSON budget at the exact boundary", () => {
    const base = { ...createWeeklyVisualization(), id: "" };
    const contentBudget = 32768 - serializedBytes(base);
    const atLimitId = "a".repeat(contentBudget % 4) + "😀".repeat(Math.floor(contentBudget / 4));
    const atLimit = { ...base, id: atLimitId };
    const overLimit = { ...base, id: `${atLimitId}a` };

    expect(serializedBytes(atLimit)).toBe(32768);
    expect(serializedBytes(overLimit)).toBe(32769);
    expect(parseVisualization(atLimit)).toEqual(atLimit);
    expect(parseVisualization(overLimit)).toBeUndefined();
  });

  it("parses the backend-valid 32516-byte payload with small numeric cells", () => {
    const input = createSmallNumberVisualization(0.000001, "v".repeat(36));

    expect(serializedBytes(input)).toBe(32816);
    expect(parseVisualization(input)).toEqual(input);
  });

  it.each([0.000001, 1e-7])(
    "enforces the exact Python-serialized byte boundary for %s",
    (smallNumber) => {
      const base = createSmallNumberVisualization(smallNumber, "v".repeat(36));
      const atLimit = { ...base, id: `${base.id}${"v".repeat(32768 - 32516)}` };
      const overLimit = { ...atLimit, id: `${atLimit.id}a` };

      expect(parseVisualization(atLimit)).toEqual(atLimit);
      expect(parseVisualization(overLimit)).toBeUndefined();
    },
  );

  it("rejects sparse arrays and arrays with extra own properties", () => {
    const valid = createWeeklyVisualization();
    const sparseRows = new Array(1);
    const rowsWithExtra = [["2026-12-15", 1]];
    Object.assign(rowsWithExtra, { extra: true });
    const columnsWithExtra = [{ key: "day", label: "Day", type: "date" }];
    Object.assign(columnsWithExtra, { extra: true });

    expect(parseVisualization({ ...valid, rows: sparseRows })).toBeUndefined();
    expect(parseVisualization({ ...valid, rows: rowsWithExtra })).toBeUndefined();
    expect(parseVisualization({ ...valid, columns: columnsWithExtra })).toBeUndefined();
  });
});
