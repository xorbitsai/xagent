"use client"

import React, { useMemo } from "react"
import { darkTheme, lightTheme } from "sayshape"
import { SayShape } from "sayshape/react"
import { buildSayShapeViews } from "@/lib/sayshape-adapter"
import { SAYSHAPE_OPTIONS, SAYSHAPE_COMPONENTS } from "@/lib/sayshape-engine"
import { themes } from "@/lib/theme"
import ExactValueTable, { needsExactTable } from "./ExactValueTable"
import type { VisualizationRendererProps } from "./VisualizationBlock"

export default function SayShapeRenderer({
  visualization,
  width,
  locale,
  theme,
}: VisualizationRendererProps) {
  const views = useMemo(
    () => buildSayShapeViews(visualization, width, locale),
    [visualization, width, locale],
  )
  const sayShapeTheme = (themes[theme] ?? themes.dark).mode === "dark" ? darkTheme : lightTheme

  return (
    <div data-testid="sayshape-renderer" className="w-full min-w-0 max-w-full">
      <h2 className="mb-2 break-words text-sm font-semibold text-foreground">{visualization.title}</h2>
      <div className="flex w-full min-w-0 flex-col gap-3">
        {views.map((view, index) => {
          const key = `${view.type}-${index}`
          if (view.type === "table" && needsExactTable(visualization)) {
            return <ExactValueTable key={key} visualization={visualization} locale={locale} />
          }
          const minWidth = view.type === "bar" ? view.minWidth : undefined
          const chart = (
            <SayShape
              spec={view.spec}
              data={view.data}
              theme={sayShapeTheme}
              options={SAYSHAPE_OPTIONS}
              components={SAYSHAPE_COMPONENTS}
              className="relative w-full min-w-0 overflow-hidden"
              style={minWidth === undefined ? undefined : { minWidth }}
            />
          )
          if (minWidth === undefined) {
            return <React.Fragment key={key}>{chart}</React.Fragment>
          }
          return (
            <div key={key} className="w-full min-w-0 max-w-full overflow-x-auto">
              {chart}
            </div>
          )
        })}
      </div>
    </div>
  )
}
