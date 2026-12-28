import type { VisualizationCell, VisualizationV1 } from "./visualization";

type SayShapeView = {
  type: "bar" | "table";
  spec: string;
  data: Record<string, unknown>;
};
type PositionalRow = Record<string, VisualizationCell>;

const TABLE_SPEC_HEADER = "table items=rows sortable=true";

function buildChartRows(visualization: VisualizationV1, locale: string): PositionalRow[] {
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

function buildTableSpec(visualization: VisualizationV1): string {
  return [
    TABLE_SPEC_HEADER,
    ...visualization.columns.map(
      (_column, index) => `  table-column "{h${index}}" field=c${index}`,
    ),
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
  return visualization.views.map((view): SayShapeView => {
    if (view.type === "table") {
      return {
        type: "table",
        spec: buildTableSpec(visualization),
        data: buildTableData(visualization),
      };
    }
    const xIndex = visualization.columns.findIndex((column) => column.key === view.x);
    const yIndex = visualization.columns.findIndex((column) => column.key === view.y);
    const chartKind = width > 0 && width < 480 && visualization.rows.length <= 12 ? "hbar" : "bar";
    return {
      type: "bar",
      spec: `chart kind=${chartKind} items=rows x=c${xIndex} y=c${yIndex} format=number values=true`,
      data: { rows: buildChartRows(visualization, locale) },
    };
  });
}
