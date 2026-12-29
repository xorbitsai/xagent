import type { AccessibleNode, Value } from "sayshape";
import { render, type Rendered } from "sayshape/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { SAYSHAPE_COMPONENTS, SAYSHAPE_OPTIONS } from "@/lib/sayshape-engine";
import { parseVisualization, type VisualizationV1 } from "@/lib/visualization";
import { buildSayShapeViews } from "./sayshape-adapter";
import weeklyFixture from "../../../tests/fixtures/visualization/weekly.json";

type SayShapeView = ReturnType<typeof buildSayShapeViews>[number];
type Row = Record<string, unknown>;
type ChartBarGeometry = { w: number; h: number };
type ChartSlotGeometry = { bar?: ChartBarGeometry };
type ChartLayout = { kind: string; slots: ChartSlotGeometry[] };
type TableColumnGeometry = { align: string; bar?: unknown };
type TableRowGeometry = { cells: Array<{ bar?: number }> };
type TableLayout = { columns: TableColumnGeometry[]; rows: TableRowGeometry[] };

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

function expectNoProblems(ui: Rendered): void {
  expect(ui.diagnostics).toEqual([]);
  expect(ui.warnings).toEqual([]);
}

function chartLayout(ui: Rendered): ChartLayout {
  const data = ui.find("chart").box?.data;
  const kind = data?.kind;
  if (!data || typeof kind !== "string" || !Array.isArray(data.slots)) {
    throw new Error("Chart geometry was not rendered");
  }
  return { kind, slots: data.slots as ChartSlotGeometry[] };
}

function accessibleNodes<T extends { children?: readonly T[] }>(root: T): T[] {
  const nodes: T[] = [];
  const visit = (node: T) => {
    nodes.push(node);
    node.children?.forEach(visit);
  };
  visit(root);
  return nodes;
}

function accessibleText(root: AccessibleNode): string {
  return accessibleNodes(root)
    .flatMap((node) => [node.roleDescription, node.name, node.description])
    .filter((value): value is string => typeof value === "string")
    .join("\n");
}

function tableLayout(ui: Rendered): TableLayout {
  const data = ui.find("table").box?.data;
  if (!data || !Array.isArray(data.columns) || !Array.isArray(data.rows)) {
    throw new Error("Table geometry was not rendered");
  }
  return {
    columns: data.columns as TableColumnGeometry[],
    rows: data.rows as TableRowGeometry[],
  };
}

beforeEach(() => {
  vi.stubGlobal("matchMedia", matchMediaPolyfill);
});

afterEach(() => {
  renderedViews.splice(0).forEach((ui) => ui.destroy?.());
  vi.unstubAllGlobals();
});

function renderView(view: SayShapeView, width = 640): Rendered {
  const effectiveWidth = Math.max(width, view.minWidth ?? 0);
  const ui = render("", {
    ...SAYSHAPE_OPTIONS,
    components: SAYSHAPE_COMPONENTS,
    width: effectiveWidth,
  });
  renderedViews.push(ui);
  Object.entries(view.data).forEach(([key, value]) => ui.set(key, value as Value));
  ui.setSpec(view.spec);
  return ui;
}

const weekly = mustParse(weeklyFixture);
const zhWeekly = mustParse({
  id: "weekly-zh",
  version: 1,
  title: "每日班次",
  columns: [
    { key: "date", label: "日期", type: "date" },
    { key: "filled", label: "已填班次", type: "integer" },
  ],
  rows: WEEKLY_DATES.map((date, index) => [date, WEEKLY_COUNTS[index]]),
  views: [{ type: "bar", x: "date", y: "filled" }],
});

describe("buildSayShapeViews", () => {
  it("builds ordered bar and table views from the weekly fixture, keeping zero and the total", () => {
    const views = build(weekly);
    expect(views.map((view) => view.type)).toEqual(["bar", "table"]);
    const [bar, table] = views;
    expect(Object.keys(bar.data).sort()).toEqual(["chartLocale", "chartTitle", "rows", "xLabel", "yLabel"]);
    expect(bar.data.chartTitle).toBe(weekly.title);
    expect(bar.data.xLabel).toBe("Date");
    expect(bar.data.yLabel).toBe("Filled shifts");
    expect(bar.data.chartLocale).toBe("en-US");
    expect(Object.keys(table.data).sort()).toEqual(["h0", "h1", "rows"]);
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
    expectNoProblems(narrowUi);
    expect(narrowUi.text().join("\n")).not.toContain("Too narrow");
    expect(narrowUi.text()).toEqual(expect.arrayContaining(["Dec 15", "Dec 21"]));
    expect(narrowUi.copyText()).toContain("Dec 15\t5");
    expect(narrowUi.copyText()).toContain("Dec 21\t9");
    const desktopUi = renderView(desktop[0], 480);
    expectNoProblems(desktopUi);
    expect(desktopUi.text().join("\n")).not.toContain("Too narrow");
    expect(desktopUi.copyText()).toContain("Dec 15\t5");
    expect(desktopUi.copyText()).toContain("Dec 21\t9");
  });

  it("keeps en and zh weekly time-series charts upright at 480px and 640px with labelled accessibility", () => {
    const cases: Array<{
      locale: string;
      visualization: VisualizationV1;
      expectedLabels: string[];
      expectedTitle: string;
      expectedHeaders: string[];
    }> = [
      {
        locale: "en-US",
        visualization: weekly,
        expectedLabels: ["Dec 15", "Dec 16", "Dec 17", "Dec 18", "Dec 19", "Dec 20", "Dec 21"],
        expectedTitle: "Shifts filled per day",
        expectedHeaders: ["Date", "Filled shifts"],
      },
      {
        locale: "zh",
        visualization: zhWeekly,
        expectedLabels: WEEKLY_DATES,
        expectedTitle: "每日班次",
        expectedHeaders: ["日期", "已填班次"],
      },
    ];

    for (const { locale, visualization, expectedLabels, expectedTitle, expectedHeaders } of cases) {
      for (const width of DESKTOP_WIDTHS) {
        const [bar] = buildSayShapeViews(visualization, width, locale);
        expect(rowsOf(bar).map((row) => row.c0)).toEqual(expectedLabels);
        const ui = renderView(bar, width);
        expectNoProblems(ui);
        const layout = chartLayout(ui);
        expect(layout.kind).toBe("bar");
        const verticalBars = layout.slots
          .map((slot) => slot.bar)
          .filter((barGeometry): barGeometry is ChartBarGeometry =>
            barGeometry !== undefined && barGeometry.w > 0 && barGeometry.h > 0,
          );
        expect(verticalBars.length).toBeGreaterThan(0);
        for (const barGeometry of verticalBars) {
          expect(barGeometry.h).toBeGreaterThan(barGeometry.w);
        }
        const summary = ui.accessibility();
        const nodes = accessibleNodes(summary);
        const figure = nodes.find((node) => node.role === "figure");
        if (!figure) throw new Error("Missing chart figure in accessibility tree");
        expect(figure.name).toBe(expectedTitle);
        expect(nodes.filter((node) => node.role === "columnheader").map((node) => node.name)).toEqual(expectedHeaders);
        expect(JSON.stringify(summary)).not.toMatch(/\b(?:c0|c1)\b/);
        const fullTree = ui.accessibility({ full: true });
        const fullNodes = accessibleNodes(fullTree);
        const fullFigure = fullNodes.find((node) => node.role === "figure");
        if (!fullFigure) throw new Error("Missing chart figure in full accessibility tree");
        expect(fullFigure.roleDescription).toBe(locale === "zh" ? "柱状图" : "bar chart");
        if (locale === "zh") {
          const chartSummary = bar.data.chartSummary;
          expect(typeof chartSummary).toBe("string");
          expect(fullFigure.description).toBe(chartSummary);
          expect(fullFigure.description).toContain("7 项");
          expect(fullFigure.description).toContain("最高：2026-12-21，9。");
          expect(fullFigure.description).toContain("最低：2026-12-17，0。");
          const summaryJson = JSON.stringify(summary);
          for (const label of expectedLabels) {
            expect(summaryJson).toContain(String(label));
          }
          const chrome = accessibleText(fullTree);
          expect(chrome).toContain(expectedHeaders[0]);
          expect(chrome).toContain(expectedHeaders[1]);
          expect(chrome).not.toMatch(/bar chart|items|Highest|Lowest|Date|Filled shifts/i);
        } else {
          expect(fullFigure.description).toBe("7 items. Highest: Dec 21, 9. Lowest: Dec 17, 0.");
        }
      }
    }
  });

  it("localizes zh narrow chart statuses without replacing them with summaries", () => {
    const [hbar] = buildSayShapeViews(zhWeekly, 400, "zh");
    expect(hbar.spec).toContain("chart kind=hbar");
    const hbarUi = renderView(hbar, 75);
    expect(hbarUi.diagnostics).toEqual([]);
    expect(hbarUi.warnings.some((warning) => warning.includes("leave no room"))).toBe(true);
    const hbarNodes = accessibleNodes(hbarUi.accessibility({ full: true }));
    const hbarFigure = hbarNodes.find((node) => node.role === "figure");
    if (!hbarFigure) throw new Error("Missing narrow hbar figure");
    expect(hbarFigure.roleDescription).toBe("柱状图");
    expect(hbarFigure.description).toContain("宽度");
    expect(hbarFigure.description).not.toContain("7 项");
    expect(hbarFigure.description).not.toMatch(/Too narrow|Highest|Lowest/i);
    expect(hbarNodes.some((node) => node.role === "table")).toBe(false);

    const [verticalBar] = buildSayShapeViews(zhWeekly, 640, "zh");
    const barUi = renderView({ ...verticalBar, minWidth: undefined }, 30);
    expect(barUi.warnings.some((warning) => warning.includes("don't fit"))).toBe(true);
    const barFigure = accessibleNodes(barUi.accessibility({ full: true })).find((node) => node.role === "figure");
    if (!barFigure) throw new Error("Missing narrow bar figure");
    expect(barFigure.description).toContain("宽度");
    expect(barFigure.description).not.toContain("7 项");
    expect(barFigure.description).not.toMatch(/Too narrow|Highest|Lowest/i);
  });

  it("preserves non-narrow zh chart statuses instead of masking them with summaries", () => {
    const [bar] = buildSayShapeViews(zhWeekly, 640, "zh");
    const ui = renderView({ ...bar, data: { ...bar.data, rows: [] } });
    const nodes = accessibleNodes(ui.accessibility({ full: true }));
    const figure = nodes.find((node) => node.role === "figure");
    if (!figure) throw new Error("Missing status figure");
    expect(figure.description).toBe("No data to chart");
    expect(figure.description).not.toContain("最高");
    expect(nodes.some((node) => node.role === "table")).toBe(false);
  });

  it("keeps zh reordered bar labels literal in summaries and headers", () => {
    const visualization = mustParse({
      id: "zh-reordered", version: 1, title: "重排柱状图",
      columns: [
        { key: "note", label: "备注", type: "string" },
        { key: "region", label: "Highest", type: "string" },
        { key: "ignored", label: "无关数值", type: "integer" },
        { key: "score", label: "数值", type: "integer" },
      ],
      rows: [
        ["一", "甲", 99, 4],
        ["二", "乙", 88, 9],
        ["三", "丙", 77, 0],
        ["四", "丁", 66, 7],
      ],
      views: [{ type: "bar", x: "region", y: "score" }],
    });
    const [bar] = buildSayShapeViews(visualization, 640, "zh");
    expect(bar.spec).toContain("x=c1 y=c3");
    const chartSummary = bar.data.chartSummary;
    expect(typeof chartSummary).toBe("string");
    if (typeof chartSummary !== "string") throw new Error("Missing zh chart summary");
    expect(chartSummary).toContain("Highest");
    expect(chartSummary).toContain("数值");
    expect(chartSummary).toContain("4 项");
    expect(chartSummary).toContain("最高：乙，9。");
    expect(chartSummary).toContain("最低：丙，0。");
    expect(chartSummary).not.toContain("无关数值");
    const ui = renderView(bar);
    expectNoProblems(ui);
    const nodes = accessibleNodes(ui.accessibility({ full: true }));
    const figure = nodes.find((node) => node.role === "figure");
    if (!figure) throw new Error("Missing reordered figure");
    expect(figure.description).toBe(chartSummary);
    expect(figure.description).toContain("Highest");
    expect(nodes.filter((node) => node.role === "columnheader").map((node) => node.name)).toEqual(["Highest", "数值"]);
  });

  it("keeps vertical bars when more than forty-one rows exceed the narrow layout", () => {
    const { visualization, dates } = barVisualization(42, "busy-narrow");
    const [bar] = buildSayShapeViews(visualization, 400, "en-US");
    expect(bar.spec).toContain("chart kind=bar");
    expect(bar.spec).not.toContain("chart kind=hbar");
    expect(bar.minWidth).toBeGreaterThanOrEqual(240);
    const ui = renderView(bar, 400);
    expectNoProblems(ui);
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
        expectNoProblems(ui);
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
    expectNoProblems(ui);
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
    expect(bar.data.chartTitle).toBe("Reordered metrics");
    expect(bar.data.xLabel).toBe("Region");
    expect(bar.data.yLabel).toBe("Delta");
    expect(bar.data.chartLocale).toBe("en-US");
    const expected = [{ c0: "North", c1: -3.75, c2: "A" }, { c0: "South", c1: 12.5, c2: "B" }, { c0: "West", c1: 0, c2: "C" }];
    expect(rowsOf(bar)).toEqual(expected);
    expect(rowsOf(table)).toEqual(expected);
    const chart = renderView(bar);
    expectNoProblems(chart);
    expect(chart.copyText()).toContain("Highest: B, 12.5. Lowest: A, -3.75.");
    const grid = renderView(table);
    expectNoProblems(grid);
    expect(grid.text()).toEqual(expect.arrayContaining(["Unit", "Delta", "Region", "-3.75", "12.5", "0"]));
  });

  it("renders weekly text and sorts through the real SayShape engine", () => {
    const table = build(weekly).find((view) => view.type === "table");
    if (!table) throw new Error("Missing table view");
    const ui = renderView(table);
    expectNoProblems(ui);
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
    expect(tableLines[3]).toContain("format=number");
    expect(table.spec).not.toMatch(/Date|Code|Count|2026-12-15/);
    const grid = renderView(table);
    expectNoProblems(grid);
    expect(grid.text()).toEqual(expect.arrayContaining(["Dec 15, 2026", "2026-12-15", "5"]));
    expect(grid.copyText()).toContain("Date\tCode\tCount\nDec 15, 2026\t2026-12-15\t5");
    expect(rowsOf(bar).map((row) => row.c0)).toEqual(["Dec 15", "Dec 16", "Dec 17"]);
    const chart = renderView(bar);
    expectNoProblems(chart);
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
    expect(tableLines[3]).toContain("format=number");
    expect(table.spec).not.toMatch(/日期|编号|数量|2026-01-01/);
    expect(bar.data.chartTitle).toBe("中文表格");
    expect(bar.data.xLabel).toBe("日期");
    expect(bar.data.yLabel).toBe("数量");
    expect(bar.data.chartLocale).toBe("zh");
    expect(rowsOf(bar).map((row) => row.c0)).toEqual(dates);
    const chartUi = renderView(bar);
    expectNoProblems(chartUi);
    expect(chartLayout(chartUi).kind).toBe("bar");
    const chartNodes = accessibleNodes(chartUi.accessibility());
    expect(chartNodes.filter((node) => node.role === "columnheader").map((node) => node.name)).toEqual(["日期", "数量"]);
    const grid = renderView(table);
    expectNoProblems(grid);
    const gridLayout = tableLayout(grid);
    expect(gridLayout.columns[2].align).toBe("right");
    expect(gridLayout.columns[2].bar).toBeDefined();
    expect(gridLayout.rows.some((row) => (row.cells[2].bar ?? 0) > 0)).toBe(true);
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

  it("keeps en numeric columns unchanged with currency-looking labels", () => {
    const visualization = mustParse({
      id: "currency-labels", version: 1, title: "Currency labels",
      columns: [
        { key: "item", label: "Item", type: "string" },
        { key: "amount", label: "Amount ($)", type: "number" },
        { key: "price", label: "Price (USD)", type: "number" },
      ],
      rows: [["A", 12.5, 10], ["B", 10, 0], ["C", 0, 12.5], ["D", 4, 7]],
      views: [{ type: "table" }],
    });
    const [table] = build(visualization);
    expect(table.spec).toContain("field=c1 format=number");
    expect(table.spec).toContain("field=c2 format=number");
    expect(table.spec).not.toContain("format=money");
    const ui = renderView(table);
    expectNoProblems(ui);
    expect(ui.text()).toEqual(expect.arrayContaining(["Amount ($)", "Price (USD)", "12.5", "10", "0"]));
    const copied = ui.copyText();
    expect(copied).toContain("Item\tAmount ($)\tPrice (USD)\nA\t12.5\t10");
    expect(copied).toContain("B\t10\t0");
    expect(copied).not.toMatch(/\$\d/);
  });

  it("adds zh table bars only for one nonnegative numeric column with at least four rows", () => {
    const enTable = build(weekly).find((view) => view.type === "table");
    if (!enTable) throw new Error("Missing en table view");
    expect(enTable.spec).not.toContain("bar=true");
    const ineligible = [
      mustParse({
        id: "zh-negative", version: 1, title: "负数",
        columns: [{ key: "name", label: "名称", type: "string" }, { key: "value", label: "数值", type: "number" }],
        rows: [["甲", 1], ["乙", -2], ["丙", 3], ["丁", 4]],
        views: [{ type: "table" }],
      }),
      mustParse({
        id: "zh-multi", version: 1, title: "多列",
        columns: [
          { key: "name", label: "名称", type: "string" },
          { key: "a", label: "甲列", type: "number" },
          { key: "b", label: "乙列", type: "number" },
        ],
        rows: [["甲", 1, 2], ["乙", 3, 4], ["丙", 5, 6], ["丁", 7, 8]],
        views: [{ type: "table" }],
      }),
      mustParse({
        id: "zh-short", version: 1, title: "短表",
        columns: [{ key: "name", label: "名称", type: "string" }, { key: "value", label: "数值", type: "number" }],
        rows: [["甲", 1], ["乙", 2], ["丙", 3]],
        views: [{ type: "table" }],
      }),
      mustParse({
        id: "zh-zero", version: 1, title: "全零",
        columns: [{ key: "name", label: "名称", type: "string" }, { key: "value", label: "数值", type: "number" }],
        rows: [["甲", 0], ["乙", 0], ["丙", 0], ["丁", 0]],
        views: [{ type: "table" }],
      }),
    ];
    for (const visualization of ineligible) {
      const [table] = buildSayShapeViews(visualization, 640, "zh");
      const ui = renderView(table);
      expectNoProblems(ui);
      const layout = tableLayout(ui);
      layout.columns.forEach((column, index) => {
        expect(column.align).toBe(index === 0 ? "left" : "right");
        expect(column.bar).toBeUndefined();
      });
      expect(layout.rows.every((row) => row.cells.every((cell) => cell.bar === undefined))).toBe(true);
    }
  });

  it("preserves the SDK default figure name when adapter chart metadata is missing", () => {
    const bar = build(weekly)[0];
    const withoutMetadata: SayShapeView = { ...bar, data: { rows: bar.data.rows } };
    const ui = renderView(withoutMetadata);
    expectNoProblems(ui);
    const figure = accessibleNodes(ui.accessibility()).find((node) => node.role === "figure");
    if (!figure) throw new Error("Missing chart figure in accessibility tree");
    expect(figure.name).toBe("Bar chart");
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
    expect(bar.data.chartTitle).toBe("Injection check");
    expect(bar.data.xLabel).toBe(label);
    expect(bar.data.yLabel).toBe("INJECT_HEADER");
    expect(table.data).not.toHaveProperty("chartTitle");
    const chart = renderView(bar);
    expectNoProblems(chart);
    expect([chart.findAll("chart").length, chart.findAll("table").length, chart.findAll("button").length]).toEqual([1, 0, 0]);
    const grid = renderView(table);
    expectNoProblems(grid);
    expect([grid.findAll("table").length, grid.findAll("chart").length, grid.findAll("button").length]).toEqual([1, 0, 0]);
    expect(grid.text().join("\n")).toMatch(/INJECT_LABEL[\s\S]*INJECT_VALUE[\s\S]*PWNED/);
  });
});
