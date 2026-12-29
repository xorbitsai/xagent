import type { VisualizationCell, VisualizationV1 } from "./visualization";

type SayShapeView = {
  type: "bar" | "table";
  spec: string;
  data: Record<string, unknown>;
  minWidth?: number;
};
type PositionalRow = Record<string, VisualizationCell>;

const TABLE_SPEC_HEADER = "table items=rows sortable=true";
const NARROW_WIDTH = 480;
const NARROW_HBAR_MAX_ROWS = 41;
const MAX_ROWS_FOR_MIN_WIDTH = 100;
const MIN_BAR_WIDTH = 240;
const BAR_ROW_WIDTH = 4;
const BAR_CHROME_WIDTH = 144;

function isChineseLocale(locale: string): boolean {
  return locale.toLowerCase().startsWith("zh");
}

function verticalBarMinWidth(rowCount: number): number {
  const countedRows = Math.min(rowCount, MAX_ROWS_FOR_MIN_WIDTH);
  return Math.max(MIN_BAR_WIDTH, countedRows * BAR_ROW_WIDTH + BAR_CHROME_WIDTH);
}

function buildChartRows(
  visualization: VisualizationV1,
  locale: string,
): PositionalRow[] {
  const formatters = new Map<number, Intl.DateTimeFormat>();
  visualization.columns.forEach((column, index) => {
    if (column.type !== "date") return;
    const years = new Set(visualization.rows.map((row) => String(row[index]).slice(0, 4)));
    formatters.set(
      index,
      new Intl.DateTimeFormat(locale, {
        timeZone: "UTC",
        month: "short",
        day: "numeric",
        ...(years.size > 1 ? { year: "numeric" } : {}),
      }),
    );
  });
  return visualization.rows.map((row) =>
    Object.fromEntries(
      row.map((value, index) => [
        `c${index}`,
        formatters.get(index)?.format(new Date(`${value}T00:00:00Z`)) ?? value,
      ] as const),
    ),
  );
}

function buildTableRows(visualization: VisualizationV1): PositionalRow[] {
  return visualization.rows.map((row) =>
    Object.fromEntries(row.map((value, index) => [`c${index}`, value] as const)),
  );
}

function isInCellBarEligible(visualization: VisualizationV1): boolean {
  const numericColumns = visualization.columns.filter(
    (column) => column.type === "integer" || column.type === "number",
  );
  if (numericColumns.length !== 1 || visualization.rows.length < 4) {
    return false;
  }
  const numericColumnIndex = visualization.columns.indexOf(numericColumns[0]);
  const values = visualization.rows.map((row) => Number(row[numericColumnIndex]));
  return values.every((value) => value >= 0) && values.some((value) => value > 0);
}

function buildTableSpec(visualization: VisualizationV1, isChinese: boolean): string {
  const showBar = isChinese && isInCellBarEligible(visualization);
  return [
    isChinese ? `${TABLE_SPEC_HEADER} dress=false` : TABLE_SPEC_HEADER,
    ...visualization.columns.map((column, index) => {
      let format = "";
      if (column.type === "integer" || column.type === "number") {
        format = " format=number";
      } else if (column.type === "string" || (isChinese && column.type === "date")) {
        format = " format=text";
      }
      const bar =
        showBar && (column.type === "integer" || column.type === "number")
          ? " bar=true"
          : "";
      return `  table-column "{h${index}}" field=c${index}${format}${bar}`;
    }),
  ].join("\n");
}

function buildChineseChartSummary(
  visualization: VisualizationV1,
  xIndex: number,
  yIndex: number,
): string {
  const rows = visualization.rows;
  let highestRow = rows[0];
  let lowestRow = rows[0];
  for (const row of rows) {
    const value = row[yIndex] as number;
    if (value > (highestRow[yIndex] as number)) {
      highestRow = row;
    }
    if (value < (lowestRow[yIndex] as number)) {
      lowestRow = row;
    }
  }

  const xLabel = visualization.columns[xIndex].label;
  const yLabel = visualization.columns[yIndex].label;
  return `${xLabel}与${yLabel}，共 ${rows.length} 项。最高：${highestRow[xIndex]}，${highestRow[yIndex]}。最低：${lowestRow[xIndex]}，${lowestRow[yIndex]}。`;
}

function buildTableData(visualization: VisualizationV1): Record<string, unknown> {
  const data: Record<string, unknown> = { rows: buildTableRows(visualization) };
  visualization.columns.forEach((column, index) => {
    data[`h${index}`] = column.label;
  });
  return data;
}

export function buildSayShapeViews(
  visualization: VisualizationV1,
  width: number,
  locale: string,
): SayShapeView[] {
  const isChinese = isChineseLocale(locale);
  return visualization.views.map((view): SayShapeView => {
    if (view.type === "table") {
      return {
        type: "table",
        spec: buildTableSpec(visualization, isChinese),
        data: buildTableData(visualization),
      };
    }
    const xIndex = visualization.columns.findIndex((column) => column.key === view.x);
    const yIndex = visualization.columns.findIndex((column) => column.key === view.y);
    const rowCount = visualization.rows.length;
    const chartKind =
      width > 0 && width < NARROW_WIDTH && rowCount <= NARROW_HBAR_MAX_ROWS ? "hbar" : "bar";
    const chartRows = isChinese
      ? buildTableRows(visualization)
      : buildChartRows(visualization, locale);
    return {
      type: "bar",
      spec: `chart kind=${chartKind} items=rows x=c${xIndex} y=c${yIndex} format=number values=true`,
      data: {
        rows: chartRows,
        chartTitle: visualization.title,
        xLabel: visualization.columns[xIndex].label,
        yLabel: visualization.columns[yIndex].label,
        chartLocale: locale,
        ...(isChinese
          ? { chartSummary: buildChineseChartSummary(visualization, xIndex, yIndex) }
          : {}),
      },
      ...(chartKind === "bar" ? { minWidth: verticalBarMinWidth(rowCount) } : {}),
    };
  });
}
