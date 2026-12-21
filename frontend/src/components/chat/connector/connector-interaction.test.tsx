/// <reference types="@testing-library/jest-dom/vitest" />
import React from "react"
import { cleanup, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { resolveTranslation } from "@/i18n/translations"
import { cosmosConnector, googleConnector, zendeskConnector } from "./fixtures"
import { parseConnectorInfo, parseResultCard } from "./types"

const appMock = vi.hoisted(() => ({ state: { currentTask: null as unknown, isHistoryLoading: false } }))
vi.mock("@/contexts/app-context-chat", () => ({ useApp: () => appMock }))
vi.mock("@/lib/connector-connect", () => ({
  saveConnector: vi.fn(), skipConnector: vi.fn(), completeConnector: vi.fn(), resumeConnector: vi.fn(), getConnectorState: vi.fn().mockResolvedValue({ state: "pending", tools: [] }),
}))
vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    t: (key: string, vars?: Record<string, string | number>) =>
      resolveTranslation("en", key as Parameters<typeof resolveTranslation>[1], vars),
  }),
}))

import { ConnectorInteraction } from "./ConnectorInteraction"


describe("ConnectorInteraction probe replay", () => {
  const waiting = { status: "waiting_for_user", waitingInteractions: [{ type: "connect_connector", interaction_id: cosmosConnector.interaction_id }] }
  beforeEach(() => { window.sessionStorage.clear(); appMock.state.currentTask = waiting; appMock.state.isHistoryLoading = false })
  afterEach(() => { cleanup(); vi.restoreAllMocks() })

  it("animates the first time a pending card is seen, even under StrictMode, and not after a reload", () => {
    const view = render(<React.StrictMode><ConnectorInteraction connector={cosmosConnector} active /></React.StrictMode>)
    expect(screen.getByText("Checking for a native connector…")).toBeInTheDocument()
    view.unmount()
    // A reload: the same interaction again in the same tab.
    render(<React.StrictMode><ConnectorInteraction connector={cosmosConnector} active /></React.StrictMode>)
    expect(screen.getByText("Found a way · MCP server")).toBeInTheDocument()
  })

  it("still renders, animating, when sessionStorage throws", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new Error("denied") })
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("denied") })
    render(<ConnectorInteraction connector={cosmosConnector} active />)
    expect(screen.getByText("Checking for a native connector…")).toBeInTheDocument()
  })

  it("does not treat a card as pending, or animate its probe, while history replays", async () => {
    appMock.state.isHistoryLoading = true
    render(<ConnectorInteraction connector={cosmosConnector} active />)
    expect(screen.getByText("Found a way · MCP server")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Save securely" })).toBeNull()
    expect(screen.getByText("No longer needed")).toBeInTheDocument()
    expect(window.sessionStorage.getItem("connector-probe-seen")).toBeNull()
  })

  it("does not animate a card the task is no longer waiting on", () => {
    render(<ConnectorInteraction connector={cosmosConnector} active={false} />)
    expect(screen.getByText("Found a way · MCP server")).toBeInTheDocument()
  })
})

describe("logo data from a host payload", () => {
  const logoOf = (logo: unknown) => parseResultCard({ title: "T", source: { name: "S", logo }, items: [] })!.source.logo

  it.each([
    ["#0078D4"], ["#fff"], ["#0078D480"], ["rgb(0, 120, 212)"], ["rgba(0,120,212,.5)"], ["hsl(210 100% 40%)"], ["navy"],
  ])("accepts the colour %s", (color) => {
    expect(logoOf({ mark: "S", bg: color, fg: color }).bg).toBe(color)
  })

  it.each([
    ["url(https://evil.example/x.png)"], ["red; background: url(x)"], ["expression(alert(1))"], ["#12"], ["var(--x)"], [""], [42],
  ])("replaces the colour %j with the default", (color) => {
    const logo = logoOf({ mark: "S", bg: color, fg: color })
    expect(logo.bg).toBe("#3D3D46")
    expect(logo.fg).toBe("#fff")
  })

  it.each([
    ["https://cdn.example/logo.png", "https://cdn.example/logo.png"],
    ["data:image/png;base64,AAAA", "data:image/png;base64,AAAA"],
    ["http://cdn.example/logo.png", null],
    ["javascript:alert(1)", null],
    ["data:text/html,<script>1</script>", null],
    ["//cdn.example/logo.png", null],
    ["not a url", null],
    [7, null],
  ])("handles the icon url %j", (url, expected) => {
    expect(logoOf({ mark: "S", icon_url: url }).icon_url).toBe(expected)
  })

  it("falls back to the letter mark when the icon url is rejected", () => {
    render(<ConnectorInteraction connector={{ ...cosmosConnector, logo: logoOf({ mark: "◎", icon_url: "javascript:alert(1)" }) }} active />)
    expect(document.querySelector("img")).toBeNull()
    expect(screen.getAllByText("◎").length).toBeGreaterThan(0)
  })
})

describe("wire parsers", () => {
  it("reads the id only from the interaction item and requires one", () => {
    expect(parseConnectorInfo(cosmosConnector, "from-interaction")?.interaction_id).toBe("from-interaction")
    expect(parseConnectorInfo({ ...cosmosConnector, interaction_id: "in-payload" }, undefined)).toBeNull()
    expect(parseConnectorInfo(cosmosConnector, "")).toBeNull()
  })
  it("rejects a payload without usable fields or a name", () => {
    expect(parseConnectorInfo({ ...cosmosConnector, fields: [] }, "i")).toBeNull()
    // A native card has no fields but needs a provider and an app to sign in to.
    expect(parseConnectorInfo(googleConnector, "i")).toMatchObject({ route: "native", fields: [], provider: "google", sign_in_label: "Sign in with Google" })
    expect(parseConnectorInfo({ ...googleConnector, provider: "" }, "i")).toBeNull()
    expect(parseConnectorInfo({ ...googleConnector, app_id: "" }, "i")).toBeNull()
    expect(parseConnectorInfo(zendeskConnector, "i")?.oauth_account_input).toEqual(zendeskConnector.oauth_account_input)
    expect(parseConnectorInfo({ ...zendeskConnector, oauth_account_input: { label: "x" } }, "i")?.oauth_account_input).toBeUndefined()
    // Sign-in data on a key card is dropped.
    expect(parseConnectorInfo({ ...cosmosConnector, provider: "google" }, "i")?.provider).toBeUndefined()
    expect(parseConnectorInfo({ ...cosmosConnector, fields: [{ label: "no key" }] }, "i")).toBeNull()
    expect(parseConnectorInfo({ ...cosmosConnector, name: "" }, "i")).toBeNull()
    expect(parseConnectorInfo("nope", "i")).toBeNull()
  })
  it("parses a result card and drops malformed parts", () => {
    expect(parseResultCard({ title: "T", source: { name: "S" }, items: ["a", 1], footnote: "" })).toMatchObject({
      title: "T", items: ["a"], footnote: null, source: { name: "S" },
    })
    expect(parseResultCard({ items: [] })).toBeNull()
  })
})
