import React from "react"
import { render, screen } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import weeklyFixture from "../../../../tests/fixtures/visualization/weekly.json"
import { parseVisualization, type VisualizationV1 } from "@/lib/visualization"

const sayshapeReactFactory = vi.hoisted(() =>
  vi.fn(() => ({ SayShape: function SayShape() { return null } })),
)
vi.mock("sayshape/react", sayshapeReactFactory)

import { SayShapeProvider } from "./SayShapeProvider"
import { VisualizationRendererContext } from "./VisualizationBlock"

const weekly = parseVisualization(weeklyFixture)
if (!weekly) throw new Error("Invalid weekly fixture")

function RendererProbe({ visualization }: { visualization: VisualizationV1 }) {
  const Renderer = React.useContext(VisualizationRendererContext)
  if (!Renderer) throw new Error("Missing visualization renderer")
  return (
    <React.Suspense fallback={null}>
      <Renderer visualization={visualization} width={480} locale="en" theme="light" />
    </React.Suspense>
  )
}

it("imports sayshape/react only when the lazy renderer first renders", async () => {
  const { rerender } = render(
    <SayShapeProvider>
      <span>shell</span>
    </SayShapeProvider>,
  )

  expect(screen.getByText("shell")).toBeInTheDocument()
  expect(sayshapeReactFactory).not.toHaveBeenCalled()

  rerender(
    <SayShapeProvider>
      <RendererProbe visualization={weekly} />
    </SayShapeProvider>,
  )

  expect(await screen.findByTestId("sayshape-renderer")).toBeInTheDocument()
  expect(sayshapeReactFactory).toHaveBeenCalledTimes(1)
})
