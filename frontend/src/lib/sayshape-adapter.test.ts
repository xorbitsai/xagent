import type { Value } from "sayshape";
import { render, type Rendered } from "sayshape/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { parseVisualization, type VisualizationV1 } from "@/lib/visualization";
import { buildSayShapeViews } from "./sayshape-adapter";
import weeklyFixture from "../../../tests/fixtures/visualization/weekly.json";

type SayShapeView = ReturnType<typeof buildSayShapeViews>[number];
type Row = Record<string, unknown>;

const WEEKLY_DATES = ["2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-19", "2026-12-20", "2026-12-21"];
const WEEKLY_COUNTS = [5, 8, 0, 7, 6, 3, 9];
const NARROW_WIDTHS = [320, 375, 400] as const;
const DESKTOP_WIDTHS = [480, 640] as const;
const MATRIX_ROW_COUNTS = [13, 41, 42, 65, 77, 90, 100] as const;

function mustParse(raw: unknown): VisualizationV1 {
  const parsed = parseVisualization(raw);
  if (!parsed) throw new Error("Invalid visualization fixture");
  return parsed;
}

function isoDateForOffset(offset: number): string {
  return new Date(Date.UTC(2026, 0, 1 + offset)).toISOString().slice(0, 10);
}

function chartLabel(isoDate: string, locale = "en-US"): string {
  return new Intl.DateTimeFormat(locale, {
    timeZone: "UTC",
    month: "short",
    day: "numeric",
  }).format(new Date(`${isoDate}T00:00:00Z`));
}

function barVisualization(rowCount: number, id: string): { visualization: VisualizationV1; dates: string[] } {
  const dates = Array.from({ length: rowCount }, (_, index) => isoDateForOffset(index));
  const visualization = mustParse({
    id,
    version: 1,
    title: `Bar matrix ${rowCount}`,
    columns: [
      { key: "date", label: "Date", type: "date" },
      { key: "count", label: "Count", type: "integer" },
    ],
    rows: dates.map((date, index) => [date, index]),
    views: [{ type: "bar", x: "date", y: "count" }],
  });
  return { visualization, dates };
}

const build = (visualization: VisualizationV1) => buildSayShapeViews(visualization, 640, "en-US");
const rowsOf = (view: SayShapeView) => view.data.rows as Row[];
const matchMediaPolyfill = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
const renderedViews: Rendered[] = [];

beforeEach(() => {
  vi.stubGlobal("matchMedia", matchMediaPolyfill);
});

afterEach(() => {
  renderedViews.splice(0).forEach((ui) => ui.destroy?.());
  vi.unstubAllGlobals();
});

function renderView(view: SayShapeView, width = 640): Rendered {
  const ui = render(view.spec, { width: Math.max(width, view.minWidth ?? 0) });
  renderedViews.push(ui);
  Object.entries(view.data).forEach(([key, value]) => ui.set(key, value as Value));
  ui.setSpec(view.spec);
  return ui;
}

const weekly = mustParse(weeklyFixture);

describe("buildSayShapeViews", () => {
  it("builds ordered bar and table views from the weekly fixture, keeping zero and the total", () => {
    const views = build(weekly);
    expect(views.map((view) => view.type)).toEqual(["bar", "table"]);
    const [bar, table] = views;
    expect(rowsOf(bar).map((row) => row.c0)).toEqual(["Dec 15", "Dec 16", "Dec 17", "Dec 18", "Dec 19", "Dec 20", "Dec 21"]);
    expect(rowsOf(bar).map((row) => row.c1)).toEqual(WEEKLY_COUNTS);
    const tableRows = rowsOf(table);
    expect(tableRows).toEqual(WEEKLY_DATES.map((c0, index) => ({ c0, c1: WEEKLY_COUNTS[index] })));
    expect(tableRows).toContainEqual({ c0: "2026-12-17", c1: 0 });
    expect(tableRows.reduce((total, row) => total + Number(row.c1), 0)).toBe(38);
  });

  it("emits only requested view types and preserves their order", () => {
    expect(build({ ...weekly, views: [{ type: "bar", x: "date", y: "filled" }] }).map((view) => view.type)).toEqual(["bar"]);
    expect(build({ ...weekly, views: [{ type: "table" }] }).map((view) => view.type)).toEqual(["table"]);
    expect(build({ ...weekly, views: [{ type: "table" }, { type: "bar", x: "date", y: "filled" }] }).map((view) => view.type)).toEqual(["table", "bar"]);
  });

  it("uses horizontal bars only below the narrow breakpoint with at most forty-one rows", () => {
    const narrow = buildSayShapeViews(weekly, 479, "en-US");
    expect(narrow[0].spec).toContain("chart kind=hbar");
    expect(narrow[0].minWidth).toBeUndefined();
    const desktop = buildSayShapeViews(weekly, 480, "en-US");
    expect(desktop[0].spec).toContain("chart kind=bar");
    expect(buildSayShapeViews(weekly, 0, "en-US")[0].spec).toContain("chart kind=bar");
    const narrowUi = renderView(narrow[0], 479);
    expect(narrowUi.diagnostics).toEqual([]);
    expect(narrowUi.text().join("\n")).not.toContain("Too narrow");
    expect(narrowUi.text()).toEqual(expect.arrayContaining(["Dec 15", "Dec 21"]));
    expect(narrowUi.copyText()).toContain("Dec 15\t5");
    expect(narrowUi.copyText()).toContain("Dec 21\t9");
    const desktopUi = renderView(desktop[0], 480);
    expect(desktopUi.diagnostics).toEqual([]);
    expect(desktopUi.text().join("\n")).not.toContain("Too narrow");
    expect(desktopUi.copyText()).toContain("Dec 15\t5");
    expect(desktopUi.copyText()).toContain("Dec 21\t9");
  });

  it("keeps vertical bars when more than forty-one rows exceed the narrow layout", () => {
    const { visualization, dates } = barVisualization(42, "busy-narrow");
    const [bar] = buildSayShapeViews(visualization, 400, "en-US");
    expect(bar.spec).toContain("chart kind=bar");
    expect(bar.spec).not.toContain("chart kind=hbar");
    expect(bar.minWidth).toBeGreaterThanOrEqual(240);
    const ui = renderView(bar, 400);
    expect(ui.diagnostics).toEqual([]);
    expect(ui.text().join("\n")).not.toContain("Too narrow");
    const copied = ui.copyText();
    expect(copied).toContain("42 items.");
    expect(copied).toContain(`${chartLabel(dates[0])}\t0`);
    expect(copied).toContain(`${chartLabel(dates[21])}\t21`);
    expect(copied).toContain(`${chartLabel(dates[41])}\t41`);
  });

  it("renders every narrow and desktop bar matrix cell with full content through the real engine", () => {
    for (const rowCount of MATRIX_ROW_COUNTS) {
      const { visualization, dates } = barVisualization(rowCount, `bar-matrix-${rowCount}`);
      const middleIndex = Math.floor(rowCount / 2);
      for (const width of [...NARROW_WIDTHS, ...DESKTOP_WIDTHS]) {
        const [bar] = buildSayShapeViews(visualization, width, "en-US");
        const narrowHbar = width < 480 && rowCount <= 41;
        if (narrowHbar) {
          expect(bar.spec).toContain("chart kind=hbar");
          expect(bar.minWidth).toBeUndefined();
        } else {
          expect(bar.spec).toContain("chart kind=bar");
          expect(bar.spec).not.toContain("chart kind=hbar");
          expect(typeof bar.minWidth).toBe("number");
          expect(bar.minWidth).toBeGreaterThanOrEqual(240);
        }
        const ui = renderView(bar, width);
        expect(ui.diagnostics).toEqual([]);
        const drawnText = ui.text().join("\n");
        expect(drawnText).not.toContain("Too narrow");
        expect(drawnText).not.toContain("No data");
        expect(ui.text()).toContain(chartLabel(dates[0]));
        const copied = ui.copyText();
        expect(copied).toContain(`${rowCount} items.`);
        expect(copied).toContain(`Lowest: ${chartLabel(dates[0])}, 0.`);
        expect(copied).toContain(`Highest: ${chartLabel(dates[rowCount - 1])}, ${rowCount - 1}.`);
        expect(copied).toContain(`${chartLabel(dates[0])}\t0`);
        expect(copied).toContain(`${chartLabel(dates[middleIndex])}\t${middleIndex}`);
        expect(copied).toContain(`${chartLabel(dates[rowCount - 1])}\t${rowCount - 1}`);
      }
    }
  });

  it("formats multi-year date labels with UTC years", () => {
    const visualization = mustParse({
      id: "year-rollover", version: 1, title: "Year rollover",
      columns: [
        { key: "date", label: "Date", type: "date" },
        { key: "count", label: "Count", type: "integer" },
      ],
      rows: [["2025-12-31", 4], ["2026-01-01", 6]],
      views: [{ type: "bar", x: "date", y: "count" }, { type: "table" }],
    });
    const [bar, table] = build(visualization);
    expect(rowsOf(bar).map((row) => row.c0)).toEqual(["Dec 31, 2025", "Jan 1, 2026"]);
    expect(rowsOf(table)).toEqual([
      { c0: "2025-12-31", c1: 4 },
      { c0: "2026-01-01", c1: 6 },
    ]);
    const ui = renderView(bar);
    expect(ui.diagnostics).toEqual([]);
    expect(ui.text()).toEqual(expect.arrayContaining(["Dec 31, 2025", "Jan 1, 2026"]));
  });

  it("maps reordered arbitrary keys to positional records with decimals and negatives", () => {
    const visualization = mustParse({
      id: "reordered-metrics", version: 1, title: "Reordered metrics",
      columns: [
        { key: "unit", label: "Unit", type: "string" },
        { key: "delta", label: "Delta", type: "number" },
        { key: "region", label: "Region", type: "string" },
      ],
      rows: [["North", -3.75, "A"], ["South", 12.5, "B"], ["West", 0, "C"]],
      views: [{ type: "bar", x: "region", y: "delta" }, { type: "table" }],
    });
    const [bar, table] = build(visualization);
    const expected = [{ c0: "North", c1: -3.75, c2: "A" }, { c0: "South", c1: 12.5, c2: "B" }, { c0: "West", c1: 0, c2: "C" }];
    expect(rowsOf(bar)).toEqual(expected);
    expect(rowsOf(table)).toEqual(expected);
    const chart = renderView(bar);
    expect(chart.diagnostics).toEqual([]);
    expect(chart.copyText()).toContain("Highest: B, 12.5. Lowest: A, -3.75.");
    const grid = renderView(table);
    expect(grid.diagnostics).toEqual([]);
    expect(grid.text()).toEqual(expect.arrayContaining(["Unit", "Delta", "Region", "-3.75", "12.5", "0"]));
  });

  it("renders weekly text and sorts through the real SayShape engine", () => {
    const table = build(weekly).find((view) => view.type === "table");
    if (!table) throw new Error("Missing table view");
    const ui = renderView(table);
    expect(ui.diagnostics).toEqual([]);
    expect(ui.text()).toEqual(expect.arrayContaining(["Date", "Filled shifts", "Dec 17, 2026", "0"]));
    expect(ui.copyText()).toContain("Date\tFilled shifts\nDec 15, 2026\t5");
    const sortHit = ui.hits.find((hit) => hit.detail === "sort:c1");
    if (!sortHit) throw new Error("Missing sort control");
    ui.click(sortHit.box.x + sortHit.box.w / 2, sortHit.box.y + sortHit.box.h / 2);
    const lines = ui.copyText().split("\n");
    expect(lines.slice(1).map((line) => Number(line.split("\t")[1]))).toEqual([9, 8, 7, 6, 5, 3, 0]);
    expect(lines[1]).toBe("Dec 21, 2026\t9");
  });

  it("keeps ISO-shaped strings literal in tables while preserving English dates and localized charts", () => {
    const visualization = mustParse({
      id: "iso-string-table", version: 1, title: "ISO strings",
      columns: [
        { key: "date", label: "Date", type: "date" },
        { key: "code", label: "Code", type: "string" },
        { key: "count", label: "Count", type: "integer" },
      ],
      rows: [
        ["2026-12-15", "2026-12-15", 5],
        ["2026-12-16", "2026-12-16", 8],
        ["2026-12-17", "2026-12-17", 0],
      ],
      views: [{ type: "table" }, { type: "bar", x: "date", y: "count" }],
    });
    const [table, bar] = build(visualization);
    const tableLines = table.spec.split("\n");
    expect(tableLines[0]).toBe("table items=rows sortable=true");
    expect(tableLines[1]).toContain("field=c0");
    expect(tableLines[1]).not.toContain("format=text");
    expect(tableLines[2]).toContain("field=c1 format=text");
    expect(tableLines[3]).toContain("field=c2");
    expect(tableLines[3]).not.toContain("format=number");
    expect(table.spec).not.toMatch(/Date|Code|Count|2026-12-15/);
    const grid = renderView(table);
    expect(grid.diagnostics).toEqual([]);
    expect(grid.text()).toEqual(expect.arrayContaining(["Dec 15, 2026", "2026-12-15", "5"]));
    expect(grid.copyText()).toContain("Date\tCode\tCount\nDec 15, 2026\t2026-12-15\t5");
    expect(rowsOf(bar).map((row) => row.c0)).toEqual(["Dec 15", "Dec 16", "Dec 17"]);
    const chart = renderView(bar);
    expect(chart.diagnostics).toEqual([]);
    expect(chart.text()).toEqual(expect.arrayContaining(["Dec 15", "Dec 17"]));
  });

  it("renders zh tables over ten rows with raw ISO dates, literal strings, numeric sorting, and no English chrome", () => {
    const counts = [5.5, 12.25, 3.75, 9.5, 1.25, 11.5, 7.75, 2.5, 10.25, 4.5, 8.75, 6.25];
    const dates = counts.map((_, index) => isoDateForOffset(index));
    const visualization = mustParse({
      id: "zh-table-rows", version: 1, title: "中文表格",
      columns: [
        { key: "date", label: "日期", type: "date" },
        { key: "code", label: "编号", type: "string" },
        { key: "count", label: "数量", type: "number" },
      ],
      rows: dates.map((date, index) => [date, date, counts[index]]),
      views: [{ type: "table" }, { type: "bar", x: "date", y: "count" }],
    });
    const [table, bar] = buildSayShapeViews(visualization, 640, "zh");
    const tableLines = table.spec.split("\n");
    expect(tableLines[0]).toBe("table items=rows sortable=true dress=false");
    expect(tableLines[1]).toContain("field=c0 format=text");
    expect(tableLines[2]).toContain("field=c1 format=text");
    expect(tableLines[3]).toContain("field=c2");
    expect(tableLines[3]).not.toContain("format=number");
    expect(table.spec).not.toMatch(/日期|编号|数量|2026-01-01/);
    expect(rowsOf(bar).map((row) => row.c0)).toEqual(dates.map((date) => chartLabel(date, "zh")));
    const grid = renderView(table);
    expect(grid.diagnostics).toEqual([]);
    const drawn = grid.text().join("\n");
    expect(drawn).not.toMatch(/[A-Za-z]/);
    expect(grid.text()).toEqual(expect.arrayContaining(["日期", "编号", "数量", "2026-01-01", "2026-01-12", "5.5", "6.25"]));
    const copied = grid.copyText();
    expect(copied).toContain("日期\t编号\t数量\n2026-01-01\t2026-01-01\t5.5");
    expect(copied).toContain("2026-01-12\t2026-01-12\t6.25");
    const sortHit = grid.hits.find((hit) => hit.detail === "sort:c2");
    if (!sortHit) throw new Error("Missing sort control");
    grid.click(sortHit.box.x + sortHit.box.w / 2, sortHit.box.y + sortHit.box.h / 2);
    const lines = grid.copyText().split("\n");
    expect(lines[0]).toBe("日期\t编号\t数量");
    expect(lines[1]).toBe("2026-01-02\t2026-01-02\t12.25");
    expect(lines[2]).toBe("2026-01-06\t2026-01-06\t11.5");
    expect(lines[lines.length - 1]).toBe("2026-01-05\t2026-01-05\t1.25");
    expect(lines.slice(1).map((line) => line.split("\t")[2])).toEqual([
      "12.25", "11.5", "10.25", "9.5", "8.75", "7.75", "6.25", "5.5", "4.5", "3.75", "2.5", "1.25",
    ]);
    expect(grid.text().join("\n")).not.toMatch(/[A-Za-z]/);
  });

  it("keeps injection-looking labels and values out of specs and adds no components", () => {
    const label = 'INJECT_LABEL"}{1+1}\nchart kind=bar';
    const value = 'INJECT_VALUE"}{1+1}\nbutton "PWNED';
    const visualization = mustParse({
      id: "injection-check", version: 1, title: "Injection check",
      columns: [
        { key: "name", label, type: "string" },
        { key: "amount", label: "INJECT_HEADER", type: "integer" },
      ],
      rows: [[value, 1]],
      views: [{ type: "bar", x: "name", y: "amount" }, { type: "table" }],
    });
    const [bar, table] = build(visualization);
    for (const view of [bar, table]) expect(view.spec).not.toMatch(/INJECT_LABEL|INJECT_HEADER|INJECT_VALUE|PWNED/);
    const chart = renderView(bar);
    expect(chart.diagnostics).toEqual([]);
    expect([chart.findAll("chart").length, chart.findAll("table").length, chart.findAll("button").length]).toEqual([1, 0, 0]);
    const grid = renderView(table);
    expect(grid.diagnostics).toEqual([]);
    expect([grid.findAll("table").length, grid.findAll("chart").length, grid.findAll("button").length]).toEqual([1, 0, 0]);
    expect(grid.text().join("\n")).toMatch(/INJECT_LABEL[\s\S]*INJECT_VALUE[\s\S]*PWNED/);
  });
});
