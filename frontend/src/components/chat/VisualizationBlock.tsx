"use client"

import React, { Suspense, createContext, useContext, useEffect, useRef, useState } from "react"
import { useI18n, type Locale } from "@/contexts/i18n-context"
import { useTheme } from "@/contexts/theme-context"
import { parseVisualization, type VisualizationV1 } from "@/lib/visualization"

export interface VisualizationRendererProps {
  visualization: VisualizationV1
  width: number
  locale: Locale
  theme: string
}

export type VisualizationRendererComponent = React.ComponentType<VisualizationRendererProps>

export const VisualizationRendererContext =
  createContext<VisualizationRendererComponent | null>(null)

export interface VisualizationBlockProps {
  visualization: VisualizationV1 | null
  content: string
}

interface VisualizationErrorBoundaryProps {
  fallback: React.ReactNode
  children: React.ReactNode
  resetIdentity: unknown
}

interface VisualizationErrorBoundaryState {
  hasError: boolean
  resetIdentity: unknown
}

class VisualizationErrorBoundary extends React.Component<
  VisualizationErrorBoundaryProps,
  VisualizationErrorBoundaryState
> {
  constructor(props: VisualizationErrorBoundaryProps) {
    super(props)
    this.state = { hasError: false, resetIdentity: props.resetIdentity }
  }

  static getDerivedStateFromProps(
    props: VisualizationErrorBoundaryProps,
    state: VisualizationErrorBoundaryState,
  ): Partial<VisualizationErrorBoundaryState> | null {
    if (props.resetIdentity !== state.resetIdentity) {
      return { hasError: false, resetIdentity: props.resetIdentity }
    }
    return null
  }

  static getDerivedStateFromError(): Partial<VisualizationErrorBoundaryState> {
    return { hasError: true }
  }

  render() {
    return this.state.hasError ? this.props.fallback : this.props.children
  }
}

function VisualizationFallback({ content }: { content: string }) {
  return (
    <pre
      className="m-0 w-full min-w-0 max-w-full overflow-x-auto whitespace-pre-wrap break-words font-mono text-sm"
      data-visualization-fallback=""
    >
      {content}
    </pre>
  )
}

function useRendererTheme(): string {
  try {
    return useTheme().themeName
  } catch {
    return "light"
  }
}

function ValidatedVisualizationRenderer({
  renderer: Renderer,
  visualization,
  width,
}: {
  renderer: VisualizationRendererComponent
  visualization: VisualizationV1
  width: number
}) {
  const { locale } = useI18n()
  const theme = useRendererTheme()

  return <Renderer visualization={visualization} width={width} locale={locale} theme={theme} />
}

export function VisualizationBlock({ visualization, content }: VisualizationBlockProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const renderer = useContext(VisualizationRendererContext)
  const [width, setWidth] = useState(0)
  const validatedVisualization = React.useMemo(
    () => (renderer === null ? undefined : parseVisualization(visualization)),
    [renderer, visualization],
  )
  const hasValidatedVisualization = validatedVisualization !== undefined

  useEffect(() => {
    setWidth(0)
    if (
      renderer === null ||
      !hasValidatedVisualization ||
      typeof window === "undefined" ||
      typeof ResizeObserver === "undefined"
    ) {
      return
    }
    const element = containerRef.current
    if (!element) return

    const updateWidth = (reportedWidth?: number) => {
      const rectWidth = element.getBoundingClientRect().width
      const measuredWidth = reportedWidth ?? (rectWidth > 0 ? rectWidth : element.clientWidth)
      setWidth(Number.isFinite(measuredWidth) ? Math.max(0, Math.round(measuredWidth)) : 0)
    }

    updateWidth()

    let observer: ResizeObserver
    try {
      observer = new ResizeObserver((entries) => {
        const entry = entries[entries.length - 1]
        updateWidth(entry?.contentRect.width)
      })
      observer.observe(element)
    } catch {
      setWidth(0)
      return
    }

    return () => observer.disconnect()
  }, [renderer, hasValidatedVisualization])

  const fallback = <VisualizationFallback content={content} />
  let body: React.ReactNode = fallback

  if (
    renderer !== null &&
    validatedVisualization !== undefined &&
    validatedVisualization.version === 1 &&
    typeof window !== "undefined" &&
    typeof ResizeObserver !== "undefined" &&
    width > 0
  ) {
    body = (
      <VisualizationErrorBoundary
        key={validatedVisualization.id}
        resetIdentity={validatedVisualization}
        fallback={fallback}
      >
        <Suspense fallback={fallback}>
          <>
            <ValidatedVisualizationRenderer
              renderer={renderer}
              visualization={validatedVisualization}
              width={width}
            />
            <pre className="sr-only">{content}</pre>
          </>
        </Suspense>
      </VisualizationErrorBoundary>
    )
  }

  return (
    <div ref={containerRef} className="w-full min-w-0 max-w-full overflow-hidden">
      {body}
    </div>
  )
}
