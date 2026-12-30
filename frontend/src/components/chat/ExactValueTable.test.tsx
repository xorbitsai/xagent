import React from "react"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, describe, expect, it } from "vitest"
import weeklyFixture from "../../../../tests/fixtures/visualization/weekly.json"
import {
  parseVisualization,
  type VisualizationCell,
  type VisualizationColumn,
  type VisualizationV1,
} from "@/lib/visualization"
import ExactValueTable, { needsExactTable } from "./ExactValueTable"

const weekly = parseVisualization(weeklyFixture)
if (!weekly) throw new Error("Invalid weekly fixture")

const COLUMNS: VisualizationColumn[] = [
  { key: "date", label: "Date", type: "date" },
  { key: "code", label: "Code", type: "string" },
  { key: "amount", label: "Amount", type: "number" },
  { key: "units", label: "Units", type: "integer" },
]
const DATES = [
  "2024-03-05",
  "2023-12-31",
  "2024-01-02",
  "2022-07-04",
  "2025-02-28",
  "2024-06-15",
  "2021-11-11",
  "2020-01-01",
  "2019-05-20",
]
const EN_DATES = [
  "Mar 5, 2024",
  "Dec 31, 2023",
  "Jan 2, 2024",
  "Jul 4, 2022",
  "Feb 28, 2025",
  "Jun 15, 2024",
  "Nov 11, 2021",
  "Jan 1, 2020",
  "May 20, 2019",
]
const CODES = ["2024-03-05", "00123", "literal", "1,000.00", "alpha", "beta", "gamma", "delta", "epsilon"]
const AMOUNTS = [0.123456, 1.0001, 99.999, 0.001, 0.000123456, -0.0000001, -12.5, -1500.75, 0.001]
const UNITS = [2024, -12, 7, -2024, 0, 42, 3, 0, 1]
const ROWS: VisualizationCell[][] = DATES.map((date, index) => [
  date,
  CODES[index],
  AMOUNTS[index],
  UNITS[index],
])

function createVisualization(overrides: Partial<VisualizationV1> = {}): VisualizationV1 {
  return {
    id: "exact-values",
    version: 1,
    title: "Exact values",
    columns: COLUMNS,
    rows: ROWS,
    views: [{ type: "table" }],
    ...overrides,
  }
}

function numericVisualization(
  values: number[],
  views: VisualizationV1["views"] = [{ type: "table" }],
): VisualizationV1 {
  return createVisualization({
    columns: [{ key: "value", label: "Value", type: "number" }],
    rows: values.map((value) => [value]),
    views,
  })
}

function tableRows(): HTMLElement[] {
  return within(screen.getByRole("table")).getAllByRole("row").slice(1)
}

function columnTexts(index: number): string[] {
  return tableRows().map((row) => within(row).getAllByRole("cell")[index].textContent ?? "")
}

function selectText(node: Node): string {
  const range = document.createRange()
  range.selectNodeContents(node)
  const selection = window.getSelection()
  if (!selection) throw new Error("Selection unavailable")
  selection.removeAllRanges()
  selection.addRange(range)
  return selection.toString()
}

afterEach(() => {
  window.getSelection()?.removeAllRanges()
  cleanup()
})

describe("needsExactTable", () => {
  it("keeps SayShape for safe weekly values", () => {
    expect(needsExactTable(weekly)).toBe(false)
  })

  it.each([1000, -1000, 2024, 0.009, -0.009, 0.001, -0.0000001, 0.123456, 1.0001, 99.999, 1.005])(
    "selects exact rendering for %s",
    (value) => {
      expect(needsExactTable(numericVisualization([value]))).toBe(true)
    },
  )

  it.each([0, 0.01, -0.01, 0.1, 1.23, -12.5, 999, -999.99])(
    "keeps SayShape for safe value %s",
    (value) => {
      expect(needsExactTable(numericVisualization([value]))).toBe(false)
    },
  )

  it("handles mixed columns and ignores charts, strings, and dates", () => {
    expect(
      needsExactTable(
        createVisualization({
          columns: COLUMNS,
          rows: [["2024-03-05", "1,000.00", 0.123456, 7]],
        }),
      ),
    ).toBe(true)
    expect(
      needsExactTable(
        createVisualization({
          columns: COLUMNS,
          rows: [["2024-03-05", "1,000.00", 12.34, 7]],
        }),
      ),
    ).toBe(false)
    expect(
      needsExactTable(
        createVisualization({
          views: [{ type: "bar", x: "date", y: "amount" }, { type: "table" }],
        }),
      ),
    ).toBe(true)
    expect(
      needsExactTable(numericVisualization([2024], [{ type: "bar", x: "value", y: "value" }])),
    ).toBe(false)
    expect(
      needsExactTable(
        createVisualization({
          columns: [{ key: "value", label: "Value", type: "string" }],
          rows: [["1,000.00"], ["0.123456"]],
        }),
      ),
    ).toBe(false)
  })
})

describe("ExactValueTable", () => {
  it.each(["en", "zh"] as const)("renders and selects exact values in %s", (locale) => {
    const visualization = createVisualization()
    const { container } = render(<ExactValueTable visualization={visualization} locale={locale} />)
    const table = screen.getByRole("table")

    expect(table.tagName).toBe("TABLE")
    expect(table).toHaveAccessibleName(visualization.title)
    expect(screen.queryByRole("heading")).toBeNull()
    expect(screen.queryByText(visualization.title)).toBeNull()
    expect(screen.getAllByRole("button")).toHaveLength(COLUMNS.length)
    expect(within(table).getAllByRole("columnheader")).toHaveLength(COLUMNS.length)
    expect(container.firstElementChild).toHaveClass(
      "w-full",
      "min-w-0",
      "max-w-full",
      "overflow-x-auto",
      "border-border",
      "bg-card",
    )

    const bodyRows = within(table).getAllByRole("row").slice(1)
    expect(bodyRows).toHaveLength(ROWS.length)
    bodyRows.forEach((row, rowIndex) => {
      const cells = within(row).getAllByRole("cell")
      const [date, code, amount, units] = ROWS[rowIndex]
      expect(cells[0].textContent).toBe(locale === "zh" ? date : EN_DATES[rowIndex])
      expect(cells[1].textContent).toBe(code)
      expect(cells[2].textContent).toBe(String(amount))
      expect(cells[3].textContent).toBe(String(units))
      expect(selectText(cells[2])).toBe(String(amount))
      expect(selectText(cells[3])).toBe(String(units))
      const copyEvent = new Event("copy", { bubbles: true, cancelable: true })
      cells[2].dispatchEvent(copyEvent)
      expect(copyEvent.defaultPrevented).toBe(false)
    })
  })

  it.each(["en", "zh"] as const)("cycles raw numeric sort in %s", (locale) => {
    const visualization = createVisualization()
    const originalRows = visualization.rows.map((row) => [...row])
    render(<ExactValueTable visualization={visualization} locale={locale} />)
    const header = screen.getByRole("columnheader", { name: "Amount" })
    const button = screen.getByRole("button", { name: "Amount" })

    expect(header).toHaveAttribute("aria-sort", "none")
    fireEvent.click(button)
    expect(header).toHaveAttribute("aria-sort", "descending")
    expect(screen.getByRole("columnheader", { name: "Date" })).toHaveAttribute("aria-sort", "none")
    expect(columnTexts(2)).toEqual([...AMOUNTS].sort((left, right) => right - left).map(String))
    expect(columnTexts(1).slice(3, 5)).toEqual(["1,000.00", "epsilon"])

    fireEvent.click(button)
    expect(header).toHaveAttribute("aria-sort", "ascending")
    expect(columnTexts(2)).toEqual([...AMOUNTS].sort((left, right) => left - right).map(String))
    expect(columnTexts(1).slice(4, 6)).toEqual(["1,000.00", "epsilon"])

    fireEvent.click(button)
    expect(header).toHaveAttribute("aria-sort", "none")
    expect(columnTexts(2)).toEqual(AMOUNTS.map(String))
    expect(columnTexts(1)).toEqual(CODES)
    expect(visualization.rows).toEqual(originalRows)
  })

  it("sorts dates chronologically instead of by localized display text", () => {
    render(<ExactValueTable visualization={createVisualization()} locale="en" />)
    const header = screen.getByRole("columnheader", { name: "Date" })
    const button = screen.getByRole("button", { name: "Date" })
    const ascending = [...DATES].sort()
    const enDateByIso = new Map(DATES.map((date, index) => [date, EN_DATES[index]]))

    fireEvent.click(button)
    expect(header).toHaveAttribute("aria-sort", "descending")
    expect(columnTexts(0)).toEqual([...ascending].reverse().map((date) => enDateByIso.get(date) ?? ""))

    fireEvent.click(button)
    expect(header).toHaveAttribute("aria-sort", "ascending")
    expect(columnTexts(0)).toEqual(ascending.map((date) => enDateByIso.get(date) ?? ""))

    fireEvent.click(button)
    expect(columnTexts(0)).toEqual(EN_DATES)
  })

  it("sorts strings via the Code header", () => {
    const visualization = createVisualization({
      columns: [{ key: "code", label: "Code", type: "string" }],
      rows: [["b"], ["a"]],
    })
    render(<ExactValueTable visualization={visualization} locale="en" />)
    const header = screen.getByRole("columnheader", { name: "Code" })
    const button = screen.getByRole("button", { name: "Code" })

    fireEvent.click(button)
    expect(header).toHaveAttribute("aria-sort", "descending")
    expect(columnTexts(0)).toEqual(["b", "a"])

    fireEvent.click(button)
    expect(header).toHaveAttribute("aria-sort", "ascending")
    expect(columnTexts(0)).toEqual(["a", "b"])
  })

  it("sorts strings by locale and re-sorts when the locale changes while sorted", () => {
    const visualization = createVisualization({
      columns: [{ key: "code", label: "Code", type: "string" }],
      rows: [["李"], ["陈"], ["张"]],
    })
    const { rerender } = render(<ExactValueTable visualization={visualization} locale="en" />)
    const header = screen.getByRole("columnheader", { name: "Code" })
    const button = screen.getByRole("button", { name: "Code" })

    fireEvent.click(button)
    expect(header).toHaveAttribute("aria-sort", "descending")
    expect(columnTexts(0)).toEqual(["陈", "李", "张"])

    rerender(<ExactValueTable visualization={visualization} locale="zh" />)
    expect(header).toHaveAttribute("aria-sort", "descending")
    expect(columnTexts(0)).toEqual(["张", "李", "陈"])

    fireEvent.click(button)
    expect(header).toHaveAttribute("aria-sort", "ascending")
    expect(columnTexts(0)).toEqual(["陈", "李", "张"])
  })
})
