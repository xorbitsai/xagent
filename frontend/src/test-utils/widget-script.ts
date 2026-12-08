import { readFileSync } from "node:fs"
import { resolve } from "node:path"
import { pathToFileURL } from "node:url"
import { createInstrumenter } from "istanbul-lib-instrument"
import { inject } from "vitest"

const widgetScriptPath = resolve(process.cwd(), "public/widget.js")
export const widgetScript = readFileSync(widgetScriptPath, "utf8")
const scriptUrl = pathToFileURL(widgetScriptPath).href

// This static IIFE bypasses Vite transforms. Only coverage runs need standard
// Istanbul counters; normal tests evaluate the exact browser asset. The
// standalone instrumenter is not the provider's bundled implementation (e.g.
// line-ignore hints differ). Revalidate if this asset gains such hints.
// __VITEST_COVERAGE__ is private to the pinned provider: re-check this key
// whenever @vitest/coverage-istanbul is upgraded. Widget floors fail closed
// if it changes. Vitest's jsdom env aliases window to the worker global, so
// no cross-realm collector bridge is needed.
const script = inject("widgetCoverageEnabled") ? createInstrumenter({
  esModules: true,
  compact: false,
  coverageVariable: "__VITEST_COVERAGE__",
  coverageGlobalScope: "globalThis",
  coverageGlobalScopeFunc: false,
}).instrumentSync(widgetScript, widgetScriptPath) : widgetScript

export function evaluateWidgetScript() {
  window.eval(`${script}\n//# sourceURL=${scriptUrl}`)
}

// The chat iframe is only loaded by the first open, so tests that expect it
// to navigate must open the panel first.
export function openWidget(root: ParentNode = document) {
  const fab = root.querySelector<HTMLElement>(".xagent-widget-fab")
  if (!fab) throw new Error("widget button not mounted")
  fab.click()
}

type FetchLike = (url: string, init?: RequestInit) => unknown

export function isWidgetAppearanceRequest(url: unknown) {
  return String(url).includes("/api/widget/appearance")
}

// A widget-key embed asks for its launcher appearance as soon as it loads.
// Tests stub fetch with this so that request goes to `appearanceFetch`
// (by default: no saved appearance) and never takes a value queued on
// `fetchMock` for a later request such as the embed ticket.
export function stubWidgetFetch(
  stubGlobal: (name: string, value: unknown) => unknown,
  fetchMock: FetchLike,
  appearanceFetch: FetchLike = () => Promise.resolve(new Response(null, { status: 404 })),
) {
  stubGlobal("fetch", (url: string, init?: RequestInit) =>
    isWidgetAppearanceRequest(url) ? appearanceFetch(url, init) : fetchMock(url, init))
}
