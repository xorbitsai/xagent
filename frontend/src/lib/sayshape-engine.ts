import {
  coreComponents,
  type Box,
  type ComponentDef,
  type SemanticsContext,
  type SemanticsResult,
} from "sayshape"
import type { SayShapeEngineOptions } from "sayshape/react"

export const SAYSHAPE_OPTIONS = {
  context: "chat",
  animate: false,
  changeChartShape: false,
  imageHosts: [],
  padding: 4,
} satisfies SayShapeEngineOptions

export const SAYSHAPE_COMPONENTS: ComponentDef[] = coreComponents.map((component) => {
  const original = component.semantics
  if (component.type !== "chart" || !original) return component
  return {
    ...component,
    semantics(box: Box, ctx: SemanticsContext): SemanticsResult {
      const result = original(box, ctx)
      if (!result || result.role !== "figure") return result
      const scope = ctx.props(box.node).scope
      const chartTitle = scope("chartTitle")
      const xLabel = scope("xLabel")
      const yLabel = scope("yLabel")
      const chartLocale = scope("chartLocale")
      if (
        typeof chartTitle !== "string" ||
        typeof xLabel !== "string" ||
        typeof yLabel !== "string" ||
        typeof chartLocale !== "string"
      ) {
        return result
      }
      const zh = chartLocale.toLowerCase().startsWith("zh")
      const headers = [xLabel, yLabel]
      let headerIndex = 0
      const parts = result.parts?.map((part) => {
        if (part.role === "table") return { ...part, name: chartTitle }
        if (part.role === "columnheader") {
          const name = headers[headerIndex]
          headerIndex += 1
          return { ...part, name }
        }
        return part
      })
      return {
        ...result,
        name: chartTitle,
        ...(zh
          ? { roleDescription: "柱状图", description: `${xLabel}和${yLabel}的柱状图` }
          : {}),
        ...(parts ? { parts } : {}),
      }
    },
  }
})
