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
  neutralDates: boolean,
): PositionalRow[] {
  if (neutralDates) {
    return buildTableRows(visualization);
  }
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

function buildTableSpec(visualization: VisualizationV1, neutralDates: boolean): string {
  return [
    neutralDates ? `${TABLE_SPEC_HEADER} dress=false` : TABLE_SPEC_HEADER,
    ...visualization.columns.map((column, index) => {
      const format =
        column.type === "string" || (column.type === "date" && neutralDates)
          ? " format=text"
          : "";
      return `  table-column "{h${index}}" field=c${index}${format}`;
    }),
  ].join("\n");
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
  const neutralDates = isChineseLocale(locale);
  return visualization.views.map((view): SayShapeView => {
    if (view.type === "table") {
      return {
        type: "table",
        spec: buildTableSpec(visualization, neutralDates),
        data: buildTableData(visualization),
      };
    }
    const xIndex = visualization.columns.findIndex((column) => column.key === view.x);
    const yIndex = visualization.columns.findIndex((column) => column.key === view.y);
    const rowCount = visualization.rows.length;
    const chartKind =
      width > 0 && width < NARROW_WIDTH && rowCount <= NARROW_HBAR_MAX_ROWS ? "hbar" : "bar";
    return {
      type: "bar",
      spec: `chart kind=${chartKind} items=rows x=c${xIndex} y=c${yIndex} format=number values=true`,
      data: {
        rows: buildChartRows(visualization, locale, neutralDates),
        chartTitle: visualization.title,
        xLabel: visualization.columns[xIndex].label,
        yLabel: visualization.columns[yIndex].label,
        chartLocale: locale,
      },
      ...(chartKind === "bar" ? { minWidth: verticalBarMinWidth(rowCount) } : {}),
    };
  });
}
