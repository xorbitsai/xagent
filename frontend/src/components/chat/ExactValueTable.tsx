"use client"

import React, { useMemo, useState } from "react"
import { ArrowDown, ArrowUp, ArrowUpDown } from "lucide-react"
import type { VisualizationCell, VisualizationColumnType, VisualizationV1 } from "@/lib/visualization"

type SortState = { key: string; direction: "asc" | "desc" } | null

const DATE_FORMAT: Intl.DateTimeFormatOptions = { timeZone: "UTC", year: "numeric", month: "short", day: "numeric" }

// SayShape 1.4.0 groups thousands, rounds decimals, and uses scientific notation even for format=text.
function changesInSayShape(value: number): boolean {
  return Math.abs(value) >= 1000 || Number(value.toFixed(2)) !== value
}

export function needsExactTable(visualization: VisualizationV1): boolean {
  if (!visualization.views.some((view) => view.type === "table")) return false
  return visualization.columns.some(
    (column, columnIndex) =>
      (column.type === "integer" || column.type === "number") &&
      visualization.rows.some((row) => {
        const value = row[columnIndex]
        return typeof value === "number" && changesInSayShape(value)
      }),
  )
}

function compareCells(
  left: VisualizationCell,
  right: VisualizationCell,
  type: VisualizationColumnType,
  locale: string,
): number {
  if (type === "date") {
    const leftDate = String(left)
    const rightDate = String(right)
    return leftDate < rightDate ? -1 : leftDate > rightDate ? 1 : 0
  }
  if (type === "string") return String(left).localeCompare(String(right), locale)
  const leftNumber = Number(left)
  const rightNumber = Number(right)
  return leftNumber < rightNumber ? -1 : leftNumber > rightNumber ? 1 : 0
}

function displayCell(value: VisualizationCell, type: VisualizationColumnType, dateFormatter: Intl.DateTimeFormat | null): string {
  return type === "date" && dateFormatter
    ? dateFormatter.format(new Date(`${String(value)}T00:00:00Z`))
    : String(value)
}

function nextSort(current: SortState, key: string): SortState {
  if (current?.key !== key) return { key, direction: "desc" }
  return current.direction === "desc" ? { key, direction: "asc" } : null
}

export default function ExactValueTable({ visualization, locale }: { visualization: VisualizationV1; locale: string }) {
  const [sort, setSort] = useState<SortState>(null)
  const dateFormatter = useMemo(() => (locale.toLowerCase().startsWith("zh") ? null : new Intl.DateTimeFormat(locale, DATE_FORMAT)), [locale])
  const orderedRows = useMemo(() => {
    const columnIndex = sort ? visualization.columns.findIndex((column) => column.key === sort.key) : -1
    if (!sort || columnIndex < 0) return visualization.rows
    const type = visualization.columns[columnIndex].type
    return [...visualization.rows].sort((left, right) => {
      const compared = compareCells(left[columnIndex], right[columnIndex], type, locale)
      return sort.direction === "desc" ? -compared : compared
    })
  }, [locale, visualization, sort])

  return (
    <div className="w-full min-w-0 max-w-full overflow-x-auto overscroll-x-contain rounded-md border border-border bg-card">
      <table
        aria-label={visualization.title}
        className="w-max min-w-full border-collapse text-left text-sm text-card-foreground"
      >
        <thead className="bg-muted text-muted-foreground">
          <tr className="border-b border-border">
            {visualization.columns.map((column) => {
              const active = sort?.key === column.key ? sort.direction : null
              return (
                <th
                  key={column.key}
                  scope="col"
                  aria-sort={active === "desc" ? "descending" : active === "asc" ? "ascending" : "none"}
                  className="p-0 font-medium"
                >
                  <button
                    type="button"
                    onClick={() => setSort((current) => nextSort(current, column.key))}
                    className="inline-flex w-full items-center gap-1.5 whitespace-nowrap px-3 py-2 text-left hover:bg-accent hover:text-accent-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
                  >
                    {column.label}
                    {active === "desc" ? (
                      <ArrowDown aria-hidden="true" size={14} />
                    ) : active === "asc" ? (
                      <ArrowUp aria-hidden="true" size={14} />
                    ) : (
                      <ArrowUpDown aria-hidden="true" size={14} />
                    )}
                  </button>
                </th>
              )
            })}
          </tr>
        </thead>
        <tbody>
          {orderedRows.map((row, index) => (
            <tr key={index} className="border-b border-border last:border-0">
              {visualization.columns.map((column, columnIndex) => (
                <td key={column.key} className="whitespace-nowrap px-3 py-1.5 tabular-nums">
                  {displayCell(row[columnIndex], column.type, dateFormatter)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
