"use client"

import React, { type ReactNode } from "react"
import { VisualizationRendererContext } from "./VisualizationBlock"

const SayShapeRenderer = React.lazy(() => import("./SayShapeRenderer"))

export function SayShapeProvider({ children }: { children: ReactNode }) {
  return (
    <VisualizationRendererContext.Provider value={SayShapeRenderer}>
      {children}
    </VisualizationRendererContext.Provider>
  )
}
