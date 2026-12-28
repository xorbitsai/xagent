import React from "react"
import { cleanup, render, screen } from "@testing-library/react"
import { darkTheme, lightTheme } from "sayshape"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import weeklyFixture from "../../../../tests/fixtures/visualization/weekly.json"
import { parseVisualization, type VisualizationV1 } from "@/lib/visualization"

type CapturedView = {
  spec: string
  data?: Readonly<Record<string, unknown>>
  theme?: unknown
  style?: React.CSSProperties
}

const mock = vi.hoisted(() => ({
  themeName: "dark",
  views: [] as CapturedView[],
}))

vi.mock("sayshape/react", () => ({
  SayShape: function SayShape(props: CapturedView) {
    mock.views.push(props)
    return null
  },
}))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    locale: "en",
    setLocale: vi.fn(),
    t: (key: string) => key,
    tDynamic: (_key: string, fallback: string) => fallback,
  }),
}))

vi.mock("@/contexts/theme-context", () => ({
  useTheme: () => ({ themeName: mock.themeName }),
}))

import { SayShapeProvider } from "./SayShapeProvider"
import { VisualizationBlock } from "./VisualizationBlock"

const weekly = parseVisualization(weeklyFixture)
if (!weekly) throw new Error("Invalid weekly fixture")

const denseRows = Array.from({ length: 90 }, (_, index) => [
  new Date(Date.UTC(2026, 0, index + 1)).toISOString().slice(0, 10),
  (index % 9) + 1,
])
const denseNinety = parseVisualization({
  id: "viz_dense_90",
  version: 1,
  title: "Ninety days",
  columns: [
    { key: "date", type: "date", label: "Date" },
    { key: "filled", type: "integer", label: "Filled shifts" },
  ],
  rows: denseRows,
  views: [
    { type: "bar", x: "date", y: "filled" },
    { type: "table" },
  ],
})
if (!denseNinety) throw new Error("Invalid dense visualization")

function blockTree(visualization: VisualizationV1) {
  return (
    <SayShapeProvider>
      <VisualizationBlock visualization={visualization} content="fallback text" />
    </SayShapeProvider>
  )
}

function chartView(): CapturedView {
  const view = mock.views.findLast((item) => item.spec.startsWith("chart "))
  if (!view) throw new Error("Chart view was not rendered")
  return view
}

function tableView(): CapturedView {
  const view = mock.views.find((item) => item.spec.startsWith("table "))
  if (!view) throw new Error("Table view was not rendered")
  return view
}

describe("SayShapeProvider", () => {
  beforeEach(() => {
    mock.themeName = "dark"
    mock.views = []
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  it("lazily renders weekly and dense views across width breakpoints", async () => {
    const rect = vi.spyOn(Element.prototype, "getBoundingClientRect")
    rect.mockReturnValue({ width: 375 } as DOMRect)
    const { container, rerender } = render(
      <SayShapeProvider>
        <span>shell</span>
      </SayShapeProvider>,
    )

    expect(screen.getByText("shell")).toBeInTheDocument()
    expect(screen.queryByTestId("sayshape-renderer")).toBeNull()
    expect(mock.views).toHaveLength(0)

    rerender(blockTree(weekly))
    expect(container.querySelector("[data-visualization-fallback]")).toBeInTheDocument()
    await screen.findByTestId("sayshape-renderer")
    expect(mock.views).toHaveLength(2)
    expect(chartView().spec).toContain("kind=hbar")
    const rows = chartView().data?.rows as Array<{ c0: string; c1: number }>
    expect(rows.map((row) => row.c0)).toEqual([
      "Dec 15", "Dec 16", "Dec 17", "Dec 18", "Dec 19", "Dec 20", "Dec 21",
    ])
    expect(rows[2].c1).toBe(0)
    expect(chartView().theme).toBe(darkTheme)

    cleanup()
    rect.mockReturnValue({ width: 480 } as DOMRect)
    mock.themeName = "light"
    mock.views = []
    render(blockTree(weekly))
    await screen.findByTestId("sayshape-renderer")
    expect(chartView().spec).toContain("kind=bar")
    expect(chartView().theme).toBe(lightTheme)

    cleanup()
    rect.mockReturnValue({ width: 320 } as DOMRect)
    mock.themeName = "dark"
    mock.views = []
    const dense = render(blockTree(denseNinety))
    await screen.findByTestId("sayshape-renderer")
    expect(chartView().spec).toContain("kind=bar")
    expect(chartView().style?.minWidth).toBe(504)
    expect(tableView().style?.minWidth).toBeUndefined()
    const scrollWrappers = dense.container.querySelectorAll(".overflow-x-auto")
    expect(scrollWrappers).toHaveLength(1)
    expect(scrollWrappers[0]).toHaveClass("w-full", "min-w-0", "max-w-full", "overflow-x-auto")
  })

  it("keeps the fallback for unsupported visualization versions", () => {
    const unsupported = { ...weekly, version: 2 } as unknown as VisualizationV1
    const { container } = render(blockTree(unsupported))

    expect(container.querySelector("[data-visualization-fallback]")).toHaveTextContent("fallback text")
    expect(screen.queryByTestId("sayshape-renderer")).toBeNull()
    expect(mock.views).toHaveLength(0)
  })
})
