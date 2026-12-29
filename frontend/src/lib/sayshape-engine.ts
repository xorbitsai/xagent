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

const ZH_CHART_ROLE_DESCRIPTION = "柱状图"
const NARROW_CHART_DESCRIPTION = "宽度不足，无法绘制图表"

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
      const chartSummary = scope("chartSummary")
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
      const hasTableParts = result.parts?.some((part) => part.role === "table") ?? false
      const narrow = result.description?.startsWith("Too narrow to chart") ?? false
      let description = result.description
      if (zh) {
        if (narrow) {
          description = NARROW_CHART_DESCRIPTION
        } else if (hasTableParts && typeof chartSummary === "string" && chartSummary.length > 0) {
          description = chartSummary
        }
      }
      let headerIndex = 0
      const parts = hasTableParts
        ? result.parts?.map((part) => {
            if (part.role === "table") return { ...part, name: chartTitle }
            if (part.role === "columnheader") {
              const name = headers[headerIndex]
              headerIndex += 1
              return { ...part, name }
            }
            return part
          })
        : result.parts
      return {
        ...result,
        name: chartTitle,
        ...(description !== result.description ? { description } : {}),
        ...(zh ? { roleDescription: ZH_CHART_ROLE_DESCRIPTION } : {}),
        ...(parts ? { parts } : {}),
      }
    },
  }
})
