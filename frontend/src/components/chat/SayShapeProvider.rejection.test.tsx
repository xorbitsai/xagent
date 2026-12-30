import React from "react"
import { cleanup, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import weeklyFixture from "../../../../tests/fixtures/visualization/weekly.json"
import { parseVisualization } from "@/lib/visualization"

vi.mock("./SayShapeRenderer", () => {
  throw new Error("SayShapeRenderer import rejected")
})

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    locale: "en",
    setLocale: vi.fn(),
    t: (key: string) => key,
    tDynamic: (_key: string, fallback: string) => fallback,
  }),
}))

vi.mock("@/contexts/theme-context", () => ({
  useTheme: () => ({ themeName: "dark" }),
}))

import { SayShapeProvider } from "./SayShapeProvider"
import { VisualizationBlock } from "./VisualizationBlock"

const weekly = parseVisualization(weeklyFixture)
if (!weekly) throw new Error("Invalid weekly fixture")

describe("SayShapeProvider with rejected lazy renderer", () => {
  const preventUncaughtError = (event: ErrorEvent) => event.preventDefault()

  beforeEach(() => {
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockReturnValue({ width: 375 } as DOMRect)
    window.addEventListener("error", preventUncaughtError)
  })

  afterEach(() => {
    window.removeEventListener("error", preventUncaughtError)
    cleanup()
    vi.restoreAllMocks()
  })

  it("falls back after the lazy module rejects and never renders the renderer", async () => {
    const { container } = render(
      <SayShapeProvider>
        <VisualizationBlock visualization={weekly} content="fallback text" />
      </SayShapeProvider>,
    )

    const suspenseFallback = container.querySelector("[data-visualization-fallback]")
    expect(suspenseFallback).toHaveTextContent("fallback text")

    await vi.waitFor(() => {
      expect(suspenseFallback).not.toBeInTheDocument()
      expect(container.querySelector("[data-visualization-fallback]")).toHaveTextContent("fallback text")
    })

    expect(container.querySelector("[data-visualization-fallback]")).toHaveTextContent("fallback text")
    expect(screen.queryByTestId("sayshape-renderer")).toBeNull()
  })
})
