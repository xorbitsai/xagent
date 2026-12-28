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

function mustParse(raw: unknown): VisualizationV1 {
  const parsed = parseVisualization(raw);
  if (!parsed) throw new Error("Invalid visualization fixture");
  return parsed;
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

function renderView(view: SayShapeView): Rendered {
  const ui = render(view.spec, { width: 640 });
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

  it("uses horizontal bars only below the narrow breakpoint with at most twelve rows", () => {
    const narrow = buildSayShapeViews(weekly, 479, "en-US");
    expect(narrow[0].spec).toContain("chart kind=hbar");
    expect(buildSayShapeViews(weekly, 480, "en-US")[0].spec).toContain("chart kind=bar");
    expect(buildSayShapeViews(weekly, 0, "en-US")[0].spec).toContain("chart kind=bar");
    const ui = renderView(narrow[0]);
    expect(ui.diagnostics).toEqual([]);
  });

  it("keeps vertical bars when thirteen rows exceed the narrow layout", () => {
    const rows = Array.from({ length: 13 }, (_, index) => [
      `2026-01-${String(index + 1).padStart(2, "0")}`,
      index,
    ]);
    const visualization = mustParse({
      id: "busy-narrow", version: 1, title: "Busy narrow",
      columns: [
        { key: "date", label: "Date", type: "date" },
        { key: "count", label: "Count", type: "integer" },
      ],
      rows,
      views: [{ type: "bar", x: "date", y: "count" }],
    });
    const [bar] = buildSayShapeViews(visualization, 400, "en-US");
    expect(bar.spec).toContain("chart kind=bar");
    expect(bar.spec).not.toContain("chart kind=hbar");
    const ui = renderView(bar);
    expect(ui.diagnostics).toEqual([]);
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
