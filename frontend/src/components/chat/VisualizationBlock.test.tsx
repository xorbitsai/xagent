import React from "react"
import { act, cleanup, render, screen } from "@testing-library/react"
import { renderToStaticMarkup } from "react-dom/server"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { VisualizationV1 } from "@/lib/visualization"

const i18nMock = vi.hoisted(() => ({ locale: "en" as "en" | "zh" }))
const themeMock = vi.hoisted(() => ({ available: true, themeName: "dark" }))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    locale: i18nMock.locale,
    setLocale: vi.fn(),
    t: (key: string) => key,
    tDynamic: (_key: string, fallback: string) => fallback,
  }),
}))

vi.mock("@/contexts/theme-context", () => ({
  useTheme: () => {
    if (!themeMock.available) {
      throw new Error("useTheme must be used within a ThemeProvider")
    }
    return { themeName: themeMock.themeName }
  },
}))

import {
  VisualizationBlock,
  VisualizationRendererContext,
  type VisualizationRendererComponent,
  type VisualizationRendererProps,
} from "./VisualizationBlock"

const baseVisualization: VisualizationV1 = {
  version: 1,
  id: "v",
  title: "T",
  columns: [{ key: "k", label: "K", type: "integer" }],
  rows: [[0]],
  views: [{ type: "table" }],
}

const rendererProps = vi.fn()

function FakeRenderer(props: VisualizationRendererProps) {
  rendererProps(props)
  return <div data-testid="visualization-renderer">visualization {props.width}</div>
}

class FakeResizeObserver implements ResizeObserver {
  static instances: FakeResizeObserver[] = []
  readonly targets = new Set<Element>()
  private readonly callback: ResizeObserverCallback

  constructor(callback: ResizeObserverCallback) {
    this.callback = callback
    FakeResizeObserver.instances.push(this)
  }

  observe(target: Element) {
    this.targets.add(target)
  }

  unobserve(target: Element) {
    this.targets.delete(target)
  }

  disconnect() {
    this.targets.clear()
  }

  emit(width: number) {
    this.callback(
      [{ contentRect: { width } } as unknown as ResizeObserverEntry],
      this,
    )
  }
}

function latestObserver(): FakeResizeObserver {
  const observer = FakeResizeObserver.instances.at(-1)
  if (!observer) throw new Error("ResizeObserver was not created")
  return observer
}

function emitResize(width: number) {
  const observer = latestObserver()
  act(() => observer.emit(width))
}

function lastRendererProps(): VisualizationRendererProps {
  const call = rendererProps.mock.calls.at(-1)
  if (!call) throw new Error("Renderer was not called")
  return call[0] as VisualizationRendererProps
}

function renderBlock({
  visualization = baseVisualization,
  content = "raw **fallback**",
  renderer = FakeRenderer,
}: {
  visualization?: VisualizationV1 | null
  content?: string
  renderer?: VisualizationRendererComponent | null
} = {}) {
  return render(
    <VisualizationRendererContext.Provider value={renderer}>
      <VisualizationBlock visualization={visualization} content={content} />
    </VisualizationRendererContext.Provider>,
  )
}

describe("VisualizationBlock", () => {
  beforeEach(() => {
    FakeResizeObserver.instances = []
    i18nMock.locale = "en"
    themeMock.available = true
    themeMock.themeName = "dark"
    rendererProps.mockReset()
    vi.stubGlobal("ResizeObserver", FakeResizeObserver)
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it("falls back to literal pre-wrapped content without observing when no renderer is registered", () => {
    const content = "## Heading\n\n**bold** and <em>raw</em>"
    const { container } = render(
      <VisualizationBlock visualization={baseVisualization} content={content} />,
    )

    const fallback = container.querySelector("[data-visualization-fallback]")
    expect(fallback).toBeInTheDocument()
    expect(fallback?.tagName).toBe("PRE")
    expect(fallback?.textContent).toBe(content)
    expect(fallback).toHaveClass(
      "whitespace-pre-wrap",
      "break-words",
      "max-w-full",
      "overflow-x-auto",
    )
    expect(fallback?.querySelector("h2, strong, em")).toBeNull()
    expect(rendererProps).not.toHaveBeenCalled()
    expect(FakeResizeObserver.instances).toHaveLength(0)
  })

  it("observes the actual container and updates renderer width for mobile and desktop sizes", () => {
    const { container } = renderBlock()

    const observer = latestObserver()
    const root = container.firstElementChild
    expect([...observer.targets]).toEqual([root])
    expect(root).toHaveClass("w-full", "min-w-0", "max-w-full", "overflow-hidden")
    expect(rendererProps).not.toHaveBeenCalled()

    emitResize(320)
    expect(lastRendererProps().width).toBe(320)

    emitResize(375)
    expect(lastRendererProps().width).toBe(375)

    emitResize(1280)
    expect(lastRendererProps().width).toBe(1280)
  })

  it("passes only the validated visualization, width, locale, and theme to the renderer", () => {
    i18nMock.locale = "zh"
    themeMock.themeName = "dark"
    renderBlock({ content: "raw **fallback**" })

    emitResize(375)

    const props = lastRendererProps()
    expect(Object.keys(props).sort()).toEqual(["locale", "theme", "visualization", "width"])
    expect(props).toEqual({
      visualization: baseVisualization,
      width: 375,
      locale: "zh",
      theme: "dark",
    })
  })

  it("reuses the validated visualization across width updates", () => {
    renderBlock()

    emitResize(320)
    const firstVisualization = lastRendererProps().visualization

    emitResize(480)
    expect(lastRendererProps().visualization).toBe(firstVisualization)
  })

  it("hides the visible fallback on success while retaining screen-reader text", () => {
    const content = "**chart summary**"
    const { container } = renderBlock({ content })

    emitResize(375)

    expect(screen.getByTestId("visualization-renderer")).toBeInTheDocument()
    expect(container.querySelector("[data-visualization-fallback]")).toBeNull()
    const screenReaderText = screen.getByText(content)
    expect(screenReaderText.tagName).toBe("PRE")
    expect(screenReaderText).toHaveClass("sr-only")
    expect(screen.getAllByText(content)).toHaveLength(1)
  })

  it("stays on the fallback until the container has a positive width", () => {
    const { container } = renderBlock()

    expect(container.querySelector("[data-visualization-fallback]")).toBeInTheDocument()
    expect(rendererProps).not.toHaveBeenCalled()

    emitResize(0)

    expect(container.querySelector("[data-visualization-fallback]")).toBeInTheDocument()
    expect(rendererProps).not.toHaveBeenCalled()

    emitResize(320)

    expect(screen.getByTestId("visualization-renderer")).toBeInTheDocument()
    expect(container.querySelector("[data-visualization-fallback]")).toBeNull()
    expect(rendererProps).toHaveBeenCalledTimes(1)
  })

  it("falls back when ResizeObserver is unavailable", () => {
    vi.stubGlobal("ResizeObserver", undefined)
    const { container } = renderBlock()

    expect(container.querySelector("[data-visualization-fallback]")).toBeInTheDocument()
    expect(rendererProps).not.toHaveBeenCalled()
    expect(FakeResizeObserver.instances).toHaveLength(0)
  })

  it("falls back when ResizeObserver throws while observing", () => {
    vi.spyOn(FakeResizeObserver.prototype, "observe").mockImplementation(() => {
      throw new Error("observe failed")
    })
    const { container } = renderBlock()

    expect(container.querySelector("[data-visualization-fallback]")).toBeInTheDocument()
    expect(rendererProps).not.toHaveBeenCalled()
  })

  it("falls back during server rendering", () => {
    vi.stubGlobal("window", undefined)
    try {
      const html = renderToStaticMarkup(
        <VisualizationRendererContext.Provider value={FakeRenderer}>
          <VisualizationBlock visualization={baseVisualization} content="server fallback" />
        </VisualizationRendererContext.Provider>,
      )

      expect(html).toContain("data-visualization-fallback")
      expect(html).not.toContain("visualization-renderer")
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it("falls back without observing for a null visualization", () => {
    const { container } = renderBlock({ visualization: null })

    expect(container.querySelector("[data-visualization-fallback]")).toBeInTheDocument()
    expect(rendererProps).not.toHaveBeenCalled()
    expect(FakeResizeObserver.instances).toHaveLength(0)
  })

  it("falls back without observing for an unsupported visualization version", () => {
    const unsupported = { ...baseVisualization, version: 2 } as unknown as VisualizationV1
    const { container } = renderBlock({ visualization: unsupported })

    expect(container.querySelector("[data-visualization-fallback]")).toBeInTheDocument()
    expect(rendererProps).not.toHaveBeenCalled()
    expect(FakeResizeObserver.instances).toHaveLength(0)
  })

  it("reconnects the observer and clears stale width when the renderer changes", () => {
    function SecondRenderer(props: VisualizationRendererProps) {
      rendererProps(props)
      return <div data-testid="second-visualization-renderer">visualization {props.width}</div>
    }

    const { container, rerender } = renderBlock()
    emitResize(375)
    const firstObserver = latestObserver()

    rerender(
      <VisualizationRendererContext.Provider value={SecondRenderer}>
        <VisualizationBlock visualization={baseVisualization} content="raw **fallback**" />
      </VisualizationRendererContext.Provider>,
    )

    expect(firstObserver.targets.size).toBe(0)
    expect(FakeResizeObserver.instances).toHaveLength(2)
    expect(container.querySelector("[data-visualization-fallback]")).toBeInTheDocument()
    expect(screen.queryByTestId("second-visualization-renderer")).toBeNull()

    emitResize(320)
    expect(screen.getByTestId("second-visualization-renderer")).toBeInTheDocument()
    expect(lastRendererProps().width).toBe(320)
  })

  it("shows the fallback while a lazy renderer is loading", async () => {
    let resolveLazy!: () => void
    const lazyPromise = new Promise<{ default: VisualizationRendererComponent }>((resolve) => {
      resolveLazy = () => resolve({ default: FakeRenderer })
    })
    const LazyRenderer = React.lazy(() => lazyPromise)
    const { container } = renderBlock({ renderer: LazyRenderer })

    emitResize(375)

    expect(container.querySelector("[data-visualization-fallback]")).toBeInTheDocument()
    expect(screen.queryByTestId("visualization-renderer")).toBeNull()
    expect(rendererProps).not.toHaveBeenCalled()

    await act(async () => {
      resolveLazy()
    })

    expect(await screen.findByTestId("visualization-renderer")).toBeInTheDocument()
    expect(container.querySelector("[data-visualization-fallback]")).toBeNull()
  })

  it("falls back when the renderer throws and resets for a new visualization id", async () => {
    vi.spyOn(console, "error").mockImplementation(() => undefined)
    const preventUncaughtError = (event: ErrorEvent) => event.preventDefault()
    window.addEventListener("error", preventUncaughtError)

    function ErroringRenderer(props: VisualizationRendererProps) {
      if (props.visualization.id === "broken") {
        throw new Error("renderer failed")
      }
      return <FakeRenderer {...props} />
    }

    const { container, rerender } = renderBlock({
      visualization: { ...baseVisualization, id: "broken" },
      content: "broken fallback",
      renderer: ErroringRenderer,
    })

    emitResize(375)

    expect(container.querySelector("[data-visualization-fallback]")).toHaveTextContent("broken fallback")
    expect(screen.queryByTestId("visualization-renderer")).toBeNull()
    window.removeEventListener("error", preventUncaughtError)

    rerender(
      <VisualizationRendererContext.Provider value={ErroringRenderer}>
        <VisualizationBlock
          visualization={{ ...baseVisualization, id: "fixed" }}
          content="fixed fallback"
        />
      </VisualizationRendererContext.Provider>,
    )

    expect(await screen.findByTestId("visualization-renderer")).toBeInTheDocument()
    expect(lastRendererProps().visualization.id).toBe("fixed")
    expect(container.querySelector("[data-visualization-fallback]")).toBeNull()
  })

  it("resets the error fallback when the renderer changes with the same visualization id", async () => {
    vi.spyOn(console, "error").mockImplementation(() => undefined)
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockReturnValue({ width: 375 } as DOMRect)
    const preventUncaughtError = (event: ErrorEvent) => event.preventDefault()
    window.addEventListener("error", preventUncaughtError)

    function ErroringRenderer(): never {
      throw new Error("renderer failed")
    }

    const { container, rerender } = renderBlock({ renderer: ErroringRenderer })

    expect(container.querySelector("[data-visualization-fallback]")).toBeInTheDocument()
    expect(screen.queryByTestId("visualization-renderer")).toBeNull()

    rerender(
      <VisualizationRendererContext.Provider value={FakeRenderer}>
        <VisualizationBlock visualization={baseVisualization} content="raw **fallback**" />
      </VisualizationRendererContext.Provider>,
    )

    window.removeEventListener("error", preventUncaughtError)
    expect(await screen.findByTestId("visualization-renderer")).toBeInTheDocument()
    expect(lastRendererProps().visualization.id).toBe(baseVisualization.id)
    expect(lastRendererProps().width).toBe(375)
    expect(container.querySelector("[data-visualization-fallback]")).toBeNull()
  })

  it("resets the error fallback when the validated visualization changes with the same id", async () => {
    vi.spyOn(console, "error").mockImplementation(() => undefined)
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockReturnValue({ width: 375 } as DOMRect)
    const preventUncaughtError = (event: ErrorEvent) => event.preventDefault()
    window.addEventListener("error", preventUncaughtError)

    function TitleSensitiveRenderer(props: VisualizationRendererProps) {
      if (props.visualization.title === "Broken") {
        throw new Error("renderer failed")
      }
      return <FakeRenderer {...props} />
    }

    const { container, rerender } = renderBlock({
      visualization: { ...baseVisualization, title: "Broken" },
      renderer: TitleSensitiveRenderer,
    })

    expect(container.querySelector("[data-visualization-fallback]")).toBeInTheDocument()
    expect(screen.queryByTestId("visualization-renderer")).toBeNull()

    rerender(
      <VisualizationRendererContext.Provider value={TitleSensitiveRenderer}>
        <VisualizationBlock
          visualization={{ ...baseVisualization, title: "Fixed" }}
          content="raw **fallback**"
        />
      </VisualizationRendererContext.Provider>,
    )

    window.removeEventListener("error", preventUncaughtError)
    expect(await screen.findByTestId("visualization-renderer")).toBeInTheDocument()
    expect(lastRendererProps().visualization).toMatchObject({
      id: baseVisualization.id,
      title: "Fixed",
    })
    expect(container.querySelector("[data-visualization-fallback]")).toBeNull()
  })

  it("renders with the default theme when the host has no theme provider", () => {
    themeMock.available = false
    renderBlock()

    emitResize(375)

    expect(screen.getByTestId("visualization-renderer")).toBeInTheDocument()
    expect(lastRendererProps().theme).toBe("light")
  })
})
