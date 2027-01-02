/// <reference types="@testing-library/jest-dom/vitest" />
import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { resolveTranslation } from "@/i18n/translations"
import type { ConnectorConnectResult } from "@/lib/page-extension-contracts"
import { cosmosConnector, cosmosResultCard, customMcpConnector, googleConnector, zendeskConnector } from "./fixtures"

const api = vi.hoisted(() => ({ saveConnector: vi.fn(), skipConnector: vi.fn(), getConnectorState: vi.fn(), resumeConnector: vi.fn(), completeConnector: vi.fn(), testCustomMcpServer: vi.fn(), saveCustomMcpServer: vi.fn(), startCustomMcpOAuth: vi.fn(), listCustomMcpOAuthTools: vi.fn(), saveCustomMcpOAuth: vi.fn() }))
const popup = vi.hoisted(() => ({ openBuiltinOAuthPopup: vi.fn(), openMcpServerOAuthPopup: vi.fn() }))
vi.mock("@/lib/oauth-connect", () => popup)
vi.mock("@/lib/connector-connect", () => api)
vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    t: (key: string, vars?: Record<string, string | number>) =>
      resolveTranslation("en", key as Parameters<typeof resolveTranslation>[1], vars),
  }),
}))

import { ConnectorConnectCard } from "./ConnectorConnectCard"
import { parseConnectorInfo } from "./types"
import { ConnectorProbeCard, PROBE_STEP_MS } from "./ConnectorProbeCard"
import { ConnectorResultCard } from "./ConnectorResultCard"

const result = (over: Partial<ConnectorConnectResult> = {}): ConnectorConnectResult => ({
  state: "connected", errorCode: null, errorField: null, secretMasked: "•••• •••• fdsf", scope: "local",
  agentName: "Cesar", tools: [{ name: "query_items", label: "Query containers" }], taskResumed: true, ...over,
})
const SECRET = "super-secret-key-value-fdsf"
const ENDPOINT = "https://acct.documents.azure.com:443/"

function fill() {
  fireEvent.change(screen.getByLabelText("Account endpoint"), { target: { value: ENDPOINT } })
  fireEvent.change(screen.getByLabelText("Read-only key"), { target: { value: SECRET } })
  fireEvent.change(screen.getByLabelText("Database"), { target: { value: "customers" } })
}

describe("ConnectorProbeCard", () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => { cleanup(); vi.useRealTimers() })

  it("steps through the checks every 750 ms and stops on the found route", () => {
    render(<ConnectorProbeCard connector={cosmosConnector} animate />)
    expect(screen.getByText("Checking for a native connector…")).toBeInTheDocument()
    act(() => { vi.advanceTimersByTime(PROBE_STEP_MS) })
    expect(screen.getByText("Checking for an MCP server…")).toBeInTheDocument()
    act(() => { vi.advanceTimersByTime(PROBE_STEP_MS) })
    expect(screen.getByText("Found a way · MCP server")).toBeInTheDocument()
    expect(screen.getByTestId("connector-probe-card")).toHaveAttribute("data-s", "ok")
    act(() => { vi.advanceTimersByTime(5000) })
    expect(screen.getByText("Found a way · MCP server")).toBeInTheDocument()
  })

  it("shows the final state at once on reload, with no replay", () => {
    render(<ConnectorProbeCard connector={cosmosConnector} animate={false} />)
    expect(screen.getByText("Found a way · MCP server")).toBeInTheDocument()
    expect(screen.queryByText(/Checking/)).toBeNull()
  })

  it("ignores inherited property names as checks", () => {
    const connector = { ...cosmosConnector, probe: { checks: ["constructor", "__proto__", "mcp"], found: "mcp" as const } }
    render(<ConnectorProbeCard connector={connector} animate />)
    expect(screen.getByText("Checking for an MCP server…")).toBeInTheDocument()
  })

  it("jumps to the final state when it learns it is a replay", () => {
    const { rerender } = render(<ConnectorProbeCard connector={cosmosConnector} animate />)
    rerender(<ConnectorProbeCard connector={cosmosConnector} animate={false} />)
    expect(screen.getByText("Found a way · MCP server")).toBeInTheDocument()
  })
})

describe("ConnectorConnectCard", () => {
  const props = (over: { pending?: boolean } = {}) => ({ connector: cosmosConnector, pending: true, ...over })
  beforeEach(() => {
    Object.values(api).forEach((m) => m.mockReset())
    api.getConnectorState.mockResolvedValue(result({ state: "pending", taskResumed: null }))
  })
  afterEach(() => { cleanup(); vi.useRealTimers() })

  it("renders the idle card with password-typed secret fields only", () => {
    render(<ConnectorConnectCard {...props()} />)
    expect(screen.getByText("Not connected")).toBeInTheDocument()
    expect(screen.getByText("MCP")).toBeInTheDocument()
    expect(screen.getByLabelText("Read-only key")).toHaveAttribute("type", "password")
    expect(screen.getByLabelText("Read-only key")).toHaveAttribute("autocomplete", "new-password")
    expect(screen.getByLabelText("Account endpoint")).toHaveAttribute("type", "text")
    expect(screen.getByLabelText("Account endpoint")).toHaveAttribute("autocomplete", "off")
    expect(screen.getByRole("button", { name: "Save securely" })).toBeEnabled()
  })

  it("shows a short no-longer-needed state, and no form, while the task is not waiting on it", async () => {
    render(<ConnectorConnectCard {...props({ pending: false })} />)
    expect(screen.getByText("No longer needed")).toBeInTheDocument()
    expect(screen.getByText("This connection is no longer needed.")).toBeInTheDocument()
    expect(screen.queryByLabelText("Read-only key")).toBeNull()
    expect(screen.queryByRole("button", { name: "Not now" })).toBeNull()
    await act(async () => {})
    expect(api.skipConnector).not.toHaveBeenCalled()
  })

  it("shows a field error, without a request, for a whitespace-only value", async () => {
    render(<ConnectorConnectCard {...props()} />)
    fill()
    fireEvent.change(screen.getByLabelText("Database"), { target: { value: "   " } })
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    expect(await screen.findByText("This field is required.")).toBeInTheDocument()
    expect(screen.getByLabelText("Database")).toHaveAttribute("aria-invalid", "true")
    expect(api.saveConnector).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText("Database"), { target: { value: "customers" } })
    expect(screen.queryByText("This field is required.")).toBeNull()
  })

  it("leaves out the how-to heading, list and \"Lets your team use\" line when their text is empty", () => {
    render(<ConnectorConnectCard {...props()} connector={{ ...cosmosConnector, key_label: "", how: [], what: "" }} />)
    expect(screen.queryByText(/How to get/)).toBeNull()
    expect(screen.queryByRole("list")).toBeNull()
    expect(screen.queryByText(/Lets your team use/)).toBeNull()
    expect(screen.getByLabelText("Read-only key")).toBeInTheDocument()
  })

  it("ignores a late restore once a save has started", async () => {
    let restore!: (r: ConnectorConnectResult) => void
    api.getConnectorState.mockReturnValue(new Promise<ConnectorConnectResult>((r) => { restore = r }))
    let finish!: (r: ConnectorConnectResult) => void
    api.saveConnector.mockReturnValue(new Promise<ConnectorConnectResult>((r) => { finish = r }))
    render(<ConnectorConnectCard {...props()} />)
    fill()
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    await act(async () => { restore(result({ state: "unavailable", taskResumed: null })) })
    expect(screen.getAllByText("Saving…").length).toBeGreaterThan(0)
    expect(screen.queryByText("Unavailable")).toBeNull()
    await act(async () => { finish(result({ taskResumed: true })) })
    await act(async () => { restore(result({ taskResumed: null })) })
    expect(screen.getByText("Connected")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Continue" })).toBeNull()
  })

  it("goes saving → connected and clears the inputs; no Continue when the task was resumed", async () => {
    let finish!: (r: ConnectorConnectResult) => void
    api.saveConnector.mockReturnValue(new Promise<ConnectorConnectResult>((r) => { finish = r }))
    render(<ConnectorConnectCard {...props()} />)
    fill()
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    expect(screen.getAllByText("Saving…").length).toBeGreaterThan(0)
    expect(screen.queryByText("Testing…")).toBeNull()
    await act(async () => { finish(result({ taskResumed: true })) })
    expect(screen.getByText("Connected")).toBeInTheDocument()
    expect(screen.getByText("•••• •••• fdsf · stored in your vault")).toBeInTheDocument()
    expect(screen.getByText("Added to Cesar's connected apps · Local")).toBeInTheDocument()
    expect(screen.getByText("Query containers")).toBeInTheDocument()
    expect(screen.queryByLabelText("Read-only key")).toBeNull()
    expect(document.body.innerHTML).not.toContain(SECRET)
    expect(screen.queryByRole("button", { name: "Continue" })).toBeNull()
    expect(api.resumeConnector).not.toHaveBeenCalled()
  })

  it("sends field values only in the save call", async () => {
    api.saveConnector.mockResolvedValue(result())
    render(<ConnectorConnectCard {...props()} />)
    fill()
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    await waitFor(() => expect(screen.getByText("Connected")).toBeInTheDocument())
    expect(api.saveConnector).toHaveBeenCalledWith(cosmosConnector.interaction_id, "cosmos", {
      COSMOS_ENDPOINT: ENDPOINT, COSMOS_KEY: SECRET, COSMOS_DATABASE: "customers",
    })
    expect(JSON.stringify(api.skipConnector.mock.calls)).not.toContain(SECRET)
    expect(JSON.stringify(api.resumeConnector.mock.calls)).not.toContain(SECRET)
  })

  it("fails with red state text, the field error, and a still-editable form", async () => {
    api.saveConnector.mockResolvedValue(result({ state: "failed", errorCode: "invalid_field", errorField: "COSMOS_ENDPOINT", tools: [], taskResumed: null }))
    render(<ConnectorConnectCard {...props()} />)
    fill()
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    const state = await screen.findByText("Couldn't connect")
    expect(state.className).toContain("text-[#C0322E]")
    expect(screen.getByText("This value doesn't look right.")).toBeInTheDocument()
    const endpoint = screen.getByLabelText("Account endpoint")
    expect(endpoint).toHaveAttribute("aria-invalid", "true")
    expect(endpoint).toHaveValue(ENDPOINT)
    expect(endpoint).not.toBeDisabled()
    expect(endpoint.getAttribute("aria-describedby")).toBe(screen.getByText("This value doesn't look right.").id)
    api.saveConnector.mockResolvedValue(result())
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    await waitFor(() => expect(screen.getByText("Connected")).toBeInTheDocument())
  })

  it("falls back to the general alert when error_field matches no field", async () => {
    api.saveConnector.mockResolvedValue(result({ state: "failed", errorCode: "auth_failed", errorField: "NOT_A_FIELD", tools: [], taskResumed: null }))
    render(<ConnectorConnectCard {...props()} />)
    fill()
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    expect(await screen.findByText("The service rejected these credentials.")).toBeInTheDocument()
    expect(screen.getByLabelText("Account endpoint")).not.toHaveAttribute("aria-invalid")
  })

  it("shows a general error for a transport failure", async () => {
    api.saveConnector.mockRejectedValue(new Error("network"))
    render(<ConnectorConnectCard {...props()} />)
    fill()
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    expect(await screen.findByText("Couldn't connect")).toBeInTheDocument()
    expect(screen.getByText("Something went wrong. Check the details and try again.")).toBeInTheDocument()
  })

  it("Not now collapses the body and shows Skipped", async () => {
    api.skipConnector.mockResolvedValue(result({ state: "skipped", taskResumed: true }))
    render(<ConnectorConnectCard {...props()} />)
    fireEvent.click(screen.getByRole("button", { name: "Not now" }))
    expect(await screen.findByText("Skipped")).toBeInTheDocument()
    expect(screen.queryByLabelText("Account endpoint")).toBeNull()
    expect(api.skipConnector).toHaveBeenCalledWith(cosmosConnector.interaction_id)
    expect(screen.queryByRole("button", { name: "Continue" })).toBeNull()
  })

  it("disables both buttons while a skip is in flight, so a double click sends one request", async () => {
    let finish!: (r: ConnectorConnectResult) => void
    api.skipConnector.mockReturnValue(new Promise<ConnectorConnectResult>((r) => { finish = r }))
    render(<ConnectorConnectCard {...props()} />)
    const notNow = screen.getByRole("button", { name: "Not now" })
    fireEvent.click(notNow)
    fireEvent.click(notNow)
    expect(notNow).toBeDisabled()
    expect(screen.getByRole("button", { name: "Save securely" })).toBeDisabled()
    expect(api.skipConnector).toHaveBeenCalledTimes(1)
    await act(async () => { finish(result({ state: "skipped" })) })
  })

  it.each([
    ["a failed result", result({ state: "failed", taskResumed: null })],
    ["an unexpected state", result({ state: "connected" })],
  ])("treats %s from skip as a failed skip: no Skipped, no Continue, inputs kept", async (_label, res) => {
    api.skipConnector.mockResolvedValue(res)
    render(<ConnectorConnectCard {...props()} />)
    fireEvent.change(screen.getByLabelText("Account endpoint"), { target: { value: ENDPOINT } })
    fireEvent.click(screen.getByRole("button", { name: "Not now" }))
    expect(await screen.findByText("Couldn't record that. Please try again.")).toBeInTheDocument()
    expect(screen.queryByText("Skipped")).toBeNull()
    expect(screen.getByText("Not connected")).toBeInTheDocument()
    expect(screen.getByLabelText("Account endpoint")).toHaveValue(ENDPOINT)
    expect(screen.queryByRole("button", { name: "Continue" })).toBeNull()
  })

  it.each([
    ["restore", async () => { api.getConnectorState.mockResolvedValue(result({ state: "unavailable", taskResumed: null })) }],
    ["save", async () => { api.saveConnector.mockResolvedValue(result({ state: "unavailable", taskResumed: null })) }],
    ["skip", async () => { api.skipConnector.mockResolvedValue(result({ state: "unavailable", taskResumed: null })) }],
  ])("shows a clear unavailable message, not a failure, when the host is unavailable on %s", async (label, arrange) => {
    await arrange()
    render(<ConnectorConnectCard {...props()} />)
    if (label === "save") { fill(); fireEvent.click(screen.getByRole("button", { name: "Save securely" })) }
    if (label === "skip") fireEvent.click(screen.getByRole("button", { name: "Not now" }))
    expect(await screen.findByText(/^Connecting apps from chat isn't available here\. Tell me in the chat to carry on without it\.$/)).toBeInTheDocument()
    expect(screen.getByText("Unavailable")).toBeInTheDocument()
    expect(screen.queryByText("Couldn't connect")).toBeNull()
    expect(screen.queryByLabelText("Read-only key")).toBeNull()
  })

  it("clears the previous action's error when the other action starts", async () => {
    api.skipConnector.mockRejectedValue(new Error("network"))
    api.saveConnector.mockResolvedValue(result({ state: "failed", errorCode: "auth_failed", errorField: null, taskResumed: null }))
    render(<ConnectorConnectCard {...props()} />)
    fireEvent.click(screen.getByRole("button", { name: "Not now" }))
    await screen.findByText("Couldn't record that. Please try again.")
    fill()
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    await screen.findByText("The service rejected these credentials.")
    expect(screen.queryByText("Couldn't record that. Please try again.")).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Not now" }))
    await waitFor(() => expect(screen.queryByText("The service rejected these credentials.")).toBeNull())
  })

  it("shows an error and stays idle when the skip request fails", async () => {
    api.skipConnector.mockRejectedValue(new Error("network"))
    render(<ConnectorConnectCard {...props()} />)
    fireEvent.click(screen.getByRole("button", { name: "Not now" }))
    expect(await screen.findByText("Couldn't record that. Please try again.")).toBeInTheDocument()
    expect(screen.getByText("Not connected")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Not now" })).toBeEnabled()
  })

  describe("Continue", () => {
    it.each([
      ["save", async () => { api.saveConnector.mockResolvedValue(result({ taskResumed: false })); fill(); fireEvent.click(screen.getByRole("button", { name: "Save securely" })) }],
      ["skip", async () => { api.skipConnector.mockResolvedValue(result({ state: "skipped", taskResumed: false })); fireEvent.click(screen.getByRole("button", { name: "Not now" })) }],
    ])("is offered after a %s the host did not resume, and resumes on click", async (_label, act1) => {
      render(<ConnectorConnectCard {...props()} />)
      await act1()
      const button = await screen.findByRole("button", { name: "Continue" })
      expect(screen.getByText("I haven't picked up your request yet.")).toBeInTheDocument()
      api.resumeConnector.mockResolvedValue(result({ taskResumed: true }))
      fireEvent.click(button)
      await waitFor(() => expect(screen.queryByRole("button", { name: "Continue" })).toBeNull())
      expect(api.resumeConnector).toHaveBeenCalledWith(cosmosConnector.interaction_id)
    })

    it("is also offered when the host does not say whether the task was resumed", async () => {
      api.saveConnector.mockResolvedValue(result({ taskResumed: null }))
      render(<ConnectorConnectCard {...props()} />)
      fill()
      fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
      expect(await screen.findByRole("button", { name: "Continue" })).toBeInTheDocument()
    })

    it("is offered for a settled card restored while the task still waits on it", async () => {
      api.getConnectorState.mockResolvedValue(result({ taskResumed: null }))
      render(<ConnectorConnectCard {...props()} />)
      expect(await screen.findByRole("button", { name: "Continue" })).toBeInTheDocument()
    })

    it("is not offered for a restored settled card the host already resumed", async () => {
      api.getConnectorState.mockResolvedValue(result({ taskResumed: true }))
      render(<ConnectorConnectCard {...props()} />)
      await screen.findByText("Connected")
      expect(screen.queryByRole("button", { name: "Continue" })).toBeNull()
    })

    it("is not offered for a settled card the task is no longer waiting on", async () => {
      api.getConnectorState.mockResolvedValue(result({ taskResumed: null }))
      render(<ConnectorConnectCard {...props({ pending: false })} />)
      await screen.findByText("Connected")
      expect(screen.queryByRole("button", { name: "Continue" })).toBeNull()
    })

    it("keeps the connected body and shows the continue error when the host is unavailable on resume", async () => {
      api.getConnectorState.mockResolvedValue(result({ taskResumed: null }))
      api.resumeConnector.mockResolvedValue(result({ state: "unavailable", taskResumed: null }))
      render(<ConnectorConnectCard {...props()} />)
      fireEvent.click(await screen.findByRole("button", { name: "Continue" }))
      expect(await screen.findByRole("alert")).toHaveTextContent("Couldn't continue the task. Try again.")
      expect(screen.getByText("Connected")).toBeInTheDocument()
      expect(screen.queryByText(/isn't available here/)).toBeNull()
    })

    it("is disabled while a call is in flight, and a failure keeps it available", async () => {
      api.getConnectorState.mockResolvedValue(result({ taskResumed: null }))
      let finish!: (r: ConnectorConnectResult) => void
      api.resumeConnector.mockReturnValue(new Promise<ConnectorConnectResult>((r) => { finish = r }))
      render(<ConnectorConnectCard {...props()} />)
      const button = await screen.findByRole("button", { name: "Continue" })
      fireEvent.click(button)
      fireEvent.click(button)
      expect(button).toBeDisabled()
      expect(api.resumeConnector).toHaveBeenCalledTimes(1)
      await act(async () => { finish(result({ taskResumed: false })) })
      expect(await screen.findByRole("alert")).toHaveTextContent("Couldn't continue the task. Try again.")
      expect(screen.getByRole("button", { name: "Continue" })).toBeEnabled()
      api.resumeConnector.mockRejectedValue(new Error("offline"))
      fireEvent.click(screen.getByRole("button", { name: "Continue" }))
      await waitFor(() => expect(api.resumeConnector).toHaveBeenCalledTimes(2))
      expect(await screen.findByText("Couldn't continue the task. Try again.")).toBeInTheDocument()
    })
  })
})

describe("ConnectorConnectCard native route", () => {
  const props = (over: Record<string, unknown> = {}) => ({ connector: googleConnector, pending: true, ...over })
  beforeEach(() => {
    Object.values(api).forEach((m) => m.mockReset())
    popup.openBuiltinOAuthPopup.mockReset()
    api.getConnectorState.mockResolvedValue(result({ state: "pending", taskResumed: null }))
  })
  afterEach(() => cleanup())

  it("shows the sign-in button, Not now and the note, with no fields", async () => {
    render(<ConnectorConnectCard {...props()} />)
    expect(screen.getByText("Native")).toBeInTheDocument()
    expect(screen.getByText("Not connected")).toBeInTheDocument()
    expect(screen.getByText("Lets your team use events and schedules")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Sign in with Google" })).toBeEnabled()
    expect(screen.getByRole("button", { name: "Not now" })).toBeEnabled()
    expect(screen.getByText("Opens Google Calendar's own sign-in. I never see your password.")).toBeInTheDocument()
    expect(screen.queryByRole("textbox")).toBeNull()
    await act(async () => {})
  })

  it("runs the app-scoped popup, then asks the host to complete, and settles connected", async () => {
    popup.openBuiltinOAuthPopup.mockResolvedValue({ success: true })
    api.completeConnector.mockResolvedValue(result({ secretMasked: null, taskResumed: true }))
    render(<ConnectorConnectCard {...props()} />)
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Sign in with Google" })) })
    expect(popup.openBuiltinOAuthPopup).toHaveBeenCalledWith({
      provider: "google", appId: "google-calendar", account: undefined,
      windowName: expect.stringContaining(`googleOAuth-chat-${googleConnector.interaction_id}`),
    })
    expect(api.completeConnector).toHaveBeenCalledWith(googleConnector.interaction_id)
    expect(screen.getByText("Connected")).toBeInTheDocument()
    expect(screen.queryByText(/stored in your vault/)).toBeNull()
    expect(screen.queryByRole("button", { name: "Continue" })).toBeNull()
  })

  it("does not call the host when the popup is blocked, and says how to fix it", async () => {
    popup.openBuiltinOAuthPopup.mockResolvedValue({ success: false, popupBlocked: true })
    render(<ConnectorConnectCard {...props()} />)
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Sign in with Google" })) })
    expect(api.completeConnector).not.toHaveBeenCalled()
    expect(screen.getByRole("alert")).toHaveTextContent("Popup blocked")
    expect(screen.getByRole("button", { name: "Sign in with Google" })).toBeEnabled()
  })

  it("stays pending with an error when the host says the app is not usable yet", async () => {
    popup.openBuiltinOAuthPopup.mockResolvedValue({ success: true })
    api.completeConnector.mockResolvedValue(result({ state: "failed", taskResumed: null }))
    render(<ConnectorConnectCard {...props()} />)
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Sign in with Google" })) })
    expect(screen.getByText("Couldn't connect")).toBeInTheDocument()
    expect(screen.getByRole("alert")).toHaveTextContent("I can't use Google Calendar yet")
    expect(screen.getByRole("button", { name: "Sign in with Google" })).toBeEnabled()
    expect(screen.getByRole("button", { name: "Not now" })).toBeEnabled()
  })

  it("shows an error and does not call the host when the popup closes without success", async () => {
    popup.openBuiltinOAuthPopup.mockResolvedValue({ success: false })
    render(<ConnectorConnectCard {...props()} />)
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Sign in with Google" })) })
    expect(api.completeConnector).not.toHaveBeenCalled()
    expect(screen.getByRole("alert")).toHaveTextContent("The sign-in didn't finish")
  })

  it("asks for the account label first when the provider needs one, and passes it to the popup", async () => {
    popup.openBuiltinOAuthPopup.mockResolvedValue({ success: true })
    api.completeConnector.mockResolvedValue(result({ secretMasked: null }))
    render(<ConnectorConnectCard {...props({ connector: zendeskConnector })} />)
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Sign in with Zendesk" })) })
    expect(popup.openBuiltinOAuthPopup).not.toHaveBeenCalled()
    fireEvent.change(await screen.findByLabelText("Zendesk subdomain"), { target: { value: "Acme" } })
    await act(async () => { fireEvent.submit(screen.getByLabelText("Zendesk subdomain").closest("form")!) })
    expect(popup.openBuiltinOAuthPopup).toHaveBeenCalledWith(expect.objectContaining({ provider: "zendesk", appId: "zendesk", account: "acme" }))
    expect(screen.getByText("Connected")).toBeInTheDocument()
  })

  it("a retry opens a window of its own, never the shared provider one", async () => {
    popup.openBuiltinOAuthPopup.mockResolvedValue({ success: false })
    render(<ConnectorConnectCard {...props()} />)
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Sign in with Google" })) })
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Sign in with Google" })) })
    const names = popup.openBuiltinOAuthPopup.mock.calls.map((c) => c[0].windowName)
    expect(names).toHaveLength(2)
    expect(new Set(names).size).toBe(2)
    expect(names.every((n) => n !== "googleOAuth")).toBe(true)
  })

  it("an open account step cannot start a sign-in once the card is no longer actionable", async () => {
    const view = render(<ConnectorConnectCard {...props({ connector: zendeskConnector })} />)
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Sign in with Zendesk" })) })
    fireEvent.change(await screen.findByLabelText("Zendesk subdomain"), { target: { value: "acme" } })
    const form = screen.getByLabelText("Zendesk subdomain").closest("form")!
    view.rerender(<ConnectorConnectCard {...props({ connector: zendeskConnector, pending: false })} />)
    await act(async () => { fireEvent.submit(form) })
    expect(popup.openBuiltinOAuthPopup).not.toHaveBeenCalled()
    expect(api.completeConnector).not.toHaveBeenCalled()
  })

  it("a popup that fails after the card stopped being pending does not reopen the account step", async () => {
    let fail!: (v: { success: boolean }) => void
    popup.openBuiltinOAuthPopup.mockReturnValue(new Promise((r) => { fail = r }))
    const view = render(<ConnectorConnectCard {...props({ connector: zendeskConnector })} />)
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Sign in with Zendesk" })) })
    fireEvent.change(await screen.findByLabelText("Zendesk subdomain"), { target: { value: "acme" } })
    await act(async () => { fireEvent.submit(screen.getByLabelText("Zendesk subdomain").closest("form")!) })
    expect(popup.openBuiltinOAuthPopup).toHaveBeenCalledTimes(1)
    view.rerender(<ConnectorConnectCard {...props({ connector: zendeskConnector, pending: false })} />)
    await act(async () => { fail({ success: false }) })
    expect(screen.queryByLabelText("Zendesk subdomain")).toBeNull()
    expect(screen.getByText("No longer needed")).toBeInTheDocument()
  })

  it("is read-only when the task is not waiting on it", async () => {
    render(<ConnectorConnectCard {...props({ pending: false })} />)
    expect(screen.getByText("No longer needed")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Sign in with Google" })).toBeNull()
    await act(async () => {})
  })

  it("Not now skips without opening the popup", async () => {
    api.skipConnector.mockResolvedValue(result({ state: "skipped", taskResumed: true }))
    render(<ConnectorConnectCard {...props()} />)
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Not now" })) })
    expect(popup.openBuiltinOAuthPopup).not.toHaveBeenCalled()
    expect(screen.getByText("Skipped")).toBeInTheDocument()
  })
})

describe("ConnectorResultCard", () => {
  afterEach(cleanup)
  it("renders title, source line, items and the footnote as the last item", () => {
    render(<ConnectorResultCard card={cosmosResultCard} />)
    expect(screen.getByText("Query · top customers by revenue")).toBeInTheDocument()
    expect(screen.getByText(/^From Azure Cosmos DB · /)).toBeInTheDocument()
    const items = screen.getAllByRole("listitem").map((li) => li.textContent)
    expect(items).toEqual([...cosmosResultCard.items, cosmosResultCard.footnote])
  })
  it("formats the relative time with Intl", () => {
    const twoHoursAgo = new Date(Date.now() - 2 * 3600_000).toISOString()
    render(<ConnectorResultCard card={{ ...cosmosResultCard, created_at: twoHoursAgo, footnote: null }} />)
    expect(screen.getByText("From Azure Cosmos DB · 2 hours ago")).toBeInTheDocument()
  })
  it.each([[undefined], [null], ["not a date"]])("leaves out the time when created_at is %s", (createdAt) => {
    render(<ConnectorResultCard card={{ ...cosmosResultCard, created_at: createdAt as string | null | undefined }} />)
    expect(screen.getByText("From Azure Cosmos DB")).toBeInTheDocument()
  })
  it("leaves out the source segment when the name is empty, and the line when both are missing", () => {
    const { container, rerender } = render(<ConnectorResultCard card={{ ...cosmosResultCard, source: { ...cosmosResultCard.source, name: "" }, created_at: new Date(Date.now() - 3 * 3600_000).toISOString() }} />)
    expect(screen.getByText("3 hours ago")).toBeInTheDocument()
    rerender(<ConnectorResultCard card={{ ...cosmosResultCard, source: { ...cosmosResultCard.source, name: "" }, created_at: null }} />)
    expect(container.textContent).not.toMatch(/From|ago/)
  })
})

describe("ConnectorConnectCard custom MCP", () => {
  const SECRET_TOKEN = "tok-super-secret-123"
  const tools = [
    { name: "list_items", description: "List items", readOnlyHint: true },
    { name: "delete_item", description: "Delete an item", readOnlyHint: false },
    { name: "get_item", description: "Get an item", readOnlyHint: true },
  ]
  const ok = { state: "ok", errorCode: null, tools }

  beforeEach(() => {
    Object.values(api).forEach((fn) => fn.mockReset())
    api.getConnectorState.mockResolvedValue({ ...result(), state: "pending" })
  })
  afterEach(() => cleanup())

  const renderCard = () => render(<ConnectorConnectCard connector={customMcpConnector} pending />)
  const typeUrl = (value = "https://mcp.acme.test/mcp") =>
    fireEvent.change(screen.getByLabelText("MCP server address"), { target: { value } })
  const testNow = async () => {
    fireEvent.click(screen.getByRole("button", { name: "Test and list tools" }))
    await screen.findByText(/Tools this server offers/)
  }

  it("starts empty: the address is never prefilled, and saving is off until a test lists tools", () => {
    renderCard()
    expect(screen.getByLabelText("MCP server address")).toHaveValue("")
    expect(screen.getByRole("button", { name: "Save securely" })).toBeDisabled()
    expect(screen.queryByRole("checkbox")).toBeNull()
  })

  it.each(["not a url", "http://mcp.acme.test/mcp", "https://user:pass@mcp.acme.test/mcp"])("rejects a test with no usable address (%s) without calling the host", (value) => {
    renderCard()
    typeUrl(value)
    fireEvent.click(screen.getByRole("button", { name: "Test and list tools" }))
    expect(screen.getByRole("alert")).toHaveTextContent("full address")
    expect(api.testCustomMcpServer).not.toHaveBeenCalled()
  })

  it("lists the tools, ticking only the ones the server declares read-only", async () => {
    api.testCustomMcpServer.mockResolvedValue(ok)
    renderCard()
    typeUrl()
    await testNow()
    expect(api.testCustomMcpServer).toHaveBeenCalledWith(customMcpConnector.interaction_id, { url: "https://mcp.acme.test/mcp", auth: { type: "none" } })
    expect(screen.getByLabelText(/list_items/)).toBeChecked()
    expect(screen.getByLabelText(/get_item/)).toBeChecked()
    expect(screen.getByLabelText(/delete_item/)).not.toBeChecked()
    expect(screen.getByText("Get an item")).toBeInTheDocument()
  })

  it("needs at least one tool, and says what is being connected", async () => {
    api.testCustomMcpServer.mockResolvedValue({ ...ok, tools: [tools[1]] })
    renderCard()
    typeUrl()
    await testNow()
    expect(screen.getByText("Pick at least one tool.")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Save securely" })).toBeDisabled()
    fireEvent.click(screen.getByLabelText(/delete_item/))
    const summary = screen.getByTestId("custom-mcp-summary")
    expect(summary).toHaveTextContent("You're connecting mcp.acme.test")
    expect(summary).toHaveTextContent("1 tool(s) selected")
    expect(summary).toHaveTextContent("Only added to Cesar")
    expect(summary).toHaveTextContent("not shared with your team")
    expect(summary).toHaveTextContent("I'll only use the tools you select.")
    expect(screen.getByRole("button", { name: "Save securely" })).toBeEnabled()
  })

  it("saves the typed address, the auth and only the ticked tools, and never echoes the secret", async () => {
    api.testCustomMcpServer.mockResolvedValue(ok)
    api.saveCustomMcpServer.mockResolvedValue(result({ secretMasked: null, tools: [{ name: "list_items", label: "list_items" }] }))
    renderCard()
    typeUrl()
    fireEvent.change(screen.getByLabelText("Authentication"), { target: { value: "bearer" } })
    const key = screen.getByLabelText("API key")
    expect(key).toHaveAttribute("type", "password")
    fireEvent.change(key, { target: { value: SECRET_TOKEN } })
    await testNow()
    fireEvent.click(screen.getByLabelText(/get_item/))
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    await waitFor(() => expect(screen.getByTestId("connector-connect-card")).toHaveAttribute("data-s", "connected"))
    expect(api.saveCustomMcpServer).toHaveBeenCalledWith(customMcpConnector.interaction_id, {
      url: "https://mcp.acme.test/mcp", auth: { type: "bearer", token: SECRET_TOKEN }, allowedTools: ["list_items"],
    })
    expect(document.body.innerHTML).not.toContain(SECRET_TOKEN)
  })

  it("reports a connected card to its parent, including from a restore", async () => {
    api.testCustomMcpServer.mockResolvedValue(ok)
    api.saveCustomMcpServer.mockResolvedValue(result({ secretMasked: null, tools: [{ name: "list_items", label: "list_items" }] }))
    const onConnected = vi.fn()
    render(<ConnectorConnectCard connector={customMcpConnector} pending onConnected={onConnected} />)
    typeUrl()
    await testNow()
    fireEvent.click(screen.getByLabelText(/get_item/))
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    await waitFor(() => expect(screen.getByTestId("connector-connect-card")).toHaveAttribute("data-s", "connected"))
    expect(onConnected).toHaveBeenCalledTimes(1)

    // A reload restores the same connected state and must report it again so
    // the message can drop its stale instruction on history replay.
    cleanup()
    api.getConnectorState.mockResolvedValue(result())
    const restore = vi.fn()
    render(<ConnectorConnectCard connector={customMcpConnector} pending={false} onConnected={restore} />)
    await waitFor(() => expect(restore).toHaveBeenCalledTimes(1))
  })

  it("sends a custom header as a name and a masked value", async () => {
    api.testCustomMcpServer.mockResolvedValue(ok)
    renderCard()
    typeUrl()
    fireEvent.change(screen.getByLabelText("Authentication"), { target: { value: "header" } })
    fireEvent.change(screen.getByLabelText("Header name"), { target: { value: "X-Api-Key" } })
    expect(screen.getByLabelText("Header value")).toHaveAttribute("type", "password")
    fireEvent.change(screen.getByLabelText("Header value"), { target: { value: SECRET_TOKEN } })
    await testNow()
    expect(api.testCustomMcpServer).toHaveBeenCalledWith(customMcpConnector.interaction_id, {
      url: "https://mcp.acme.test/mcp", auth: { type: "header", headerName: "X-Api-Key", headerValue: SECRET_TOKEN },
    })
  })

  it("drops the tool list when the address or credentials change", async () => {
    api.testCustomMcpServer.mockResolvedValue(ok)
    renderCard()
    typeUrl()
    await testNow()
    typeUrl("https://other.test/mcp")
    expect(screen.queryByRole("checkbox")).toBeNull()
    expect(screen.getByRole("button", { name: "Save securely" })).toBeDisabled()
  })

  it("shows a failed test and keeps saving off", async () => {
    api.testCustomMcpServer.mockResolvedValue({ state: "failed", errorCode: "auth_failed", tools: [] })
    renderCard()
    typeUrl()
    fireEvent.click(screen.getByRole("button", { name: "Test and list tools" }))
    expect(await screen.findByText("The service rejected these credentials.")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Save securely" })).toBeDisabled()
  })

  it("keeps the form after a failed save so it can be retried", async () => {
    api.testCustomMcpServer.mockResolvedValue(ok)
    api.saveCustomMcpServer.mockResolvedValue(result({ state: "failed", errorCode: "unreachable" }))
    renderCard()
    typeUrl()
    await testNow()
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    expect(await screen.findByText("I couldn't reach the service. Check the address.")).toBeInTheDocument()
    expect(screen.getByTestId("connector-connect-card")).toHaveAttribute("data-s", "failed")
    expect(screen.getByLabelText("MCP server address")).toHaveValue("https://mcp.acme.test/mcp")
  })

  describe("OAuth sign-in", () => {
    const ok = { state: "ok", errorCode: null, tools }
    // Runs the card's `prepare` the way the popup helper does, then reports a closed popup.
    const openPopup = (over: Record<string, unknown> = {}) =>
      popup.openMcpServerOAuthPopup.mockImplementation(async ({ prepare }: { prepare: () => Promise<{ serverId: number } | { rejected: unknown }> }) => {
        const prepared = await prepare()
        return "rejected" in prepared ? { started: false, rejected: prepared.rejected } : { started: true, serverId: prepared.serverId, ...over }
      })
    const pickOAuth = () => fireEvent.change(screen.getByLabelText("Authentication"), { target: { value: "oauth" } })
    const signIn = () => fireEvent.click(screen.getByRole("button", { name: "Sign in and list tools" }))

    beforeEach(() => { popup.openMcpServerOAuthPopup.mockReset() })

    it("has no credential field, and asks the host to sign in with only the typed address", async () => {
      openPopup()
      api.startCustomMcpOAuth.mockResolvedValue({ state: "ok", errorCode: null, serverId: 7 })
      api.listCustomMcpOAuthTools.mockResolvedValue(ok)
      renderCard()
      typeUrl()
      pickOAuth()
      expect(screen.queryByLabelText("API key")).toBeNull()
      expect(screen.queryByLabelText("Header value")).toBeNull()
      signIn()
      await screen.findByText(/Tools this server offers/)
      expect(api.startCustomMcpOAuth).toHaveBeenCalledWith(customMcpConnector.interaction_id, { url: "https://mcp.acme.test/mcp" })
      expect(api.listCustomMcpOAuthTools).toHaveBeenCalledWith(customMcpConnector.interaction_id, { serverId: 7 })
      expect(api.testCustomMcpServer).not.toHaveBeenCalled()
      expect(screen.getByLabelText(/list_items/)).toBeChecked()
      expect(screen.getByLabelText(/delete_item/)).not.toBeChecked()
    })

    it("saves only the ticked tool names, with no address or credential", async () => {
      openPopup()
      api.startCustomMcpOAuth.mockResolvedValue({ state: "ok", errorCode: null, serverId: 7 })
      api.listCustomMcpOAuthTools.mockResolvedValue(ok)
      api.saveCustomMcpOAuth.mockResolvedValue(result({ secretMasked: null }))
      renderCard()
      typeUrl()
      pickOAuth()
      signIn()
      await screen.findByText(/Tools this server offers/)
      fireEvent.click(screen.getByLabelText(/get_item/))
      fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
      await waitFor(() => expect(screen.getByTestId("connector-connect-card")).toHaveAttribute("data-s", "connected"))
      expect(api.saveCustomMcpOAuth).toHaveBeenCalledWith(customMcpConnector.interaction_id, { serverId: 7, allowedTools: ["list_items"] })
      expect(api.saveCustomMcpServer).not.toHaveBeenCalled()
    })

    it("rejects an unusable address without opening a popup or calling the host", () => {
      renderCard()
      typeUrl("http://mcp.acme.test/mcp")
      pickOAuth()
      signIn()
      expect(screen.getByRole("alert")).toHaveTextContent("full address")
      expect(popup.openMcpServerOAuthPopup).not.toHaveBeenCalled()
      expect(api.startCustomMcpOAuth).not.toHaveBeenCalled()
    })

    it("says so when the server offers no sign-in, and keeps saving off", async () => {
      openPopup()
      api.startCustomMcpOAuth.mockResolvedValue({ state: "failed", errorCode: "oauth_unsupported", serverId: null })
      renderCard()
      typeUrl()
      pickOAuth()
      signIn()
      expect(await screen.findByText("This server doesn't offer a sign-in I can use here.")).toBeInTheDocument()
      expect(api.listCustomMcpOAuthTools).not.toHaveBeenCalled()
      expect(screen.getByRole("button", { name: "Save securely" })).toBeDisabled()
    })

    it("says so when the popup is blocked", async () => {
      popup.openMcpServerOAuthPopup.mockResolvedValue({ started: false, popupBlocked: true })
      renderCard()
      typeUrl()
      pickOAuth()
      signIn()
      expect(await screen.findByText(/Popup blocked/)).toBeInTheDocument()
      expect(api.listCustomMcpOAuthTools).not.toHaveBeenCalled()
    })

    it("shows the backend's own reason when the connect POST fails", async () => {
      popup.openMcpServerOAuthPopup.mockResolvedValue({ started: false, message: "Slow down" })
      renderCard()
      typeUrl()
      pickOAuth()
      signIn()
      expect(await screen.findByText("Slow down")).toBeInTheDocument()
      expect(api.listCustomMcpOAuthTools).not.toHaveBeenCalled()
    })

    it("locks the address, the auth type and Skip while a sign-in is running", async () => {
      popup.openMcpServerOAuthPopup.mockReturnValue(new Promise(() => {}))
      renderCard()
      typeUrl()
      pickOAuth()
      signIn()
      await waitFor(() => expect(screen.getByLabelText("MCP server address")).toBeDisabled())
      expect(screen.getByLabelText("Authentication")).toBeDisabled()
      expect(screen.getByRole("button", { name: "Not now" })).toBeDisabled()
    })

    it("says so when the popup closed without a sign-in the host can use", async () => {
      openPopup()
      api.startCustomMcpOAuth.mockResolvedValue({ state: "ok", errorCode: null, serverId: 7 })
      api.listCustomMcpOAuthTools.mockResolvedValue({ state: "failed", errorCode: "oauth_incomplete", tools: [] })
      renderCard()
      typeUrl()
      pickOAuth()
      signIn()
      expect(await screen.findByText(/sign-in didn't finish/)).toBeInTheDocument()
      expect(screen.queryByRole("checkbox")).toBeNull()
    })

    it("says so when the host has no service for it", async () => {
      openPopup()
      api.startCustomMcpOAuth.mockResolvedValue({ state: "unavailable", errorCode: null, serverId: null })
      renderCard()
      typeUrl()
      pickOAuth()
      signIn()
      expect(await screen.findByText(/isn't available here/)).toBeInTheDocument()
      expect(screen.getByTestId("connector-connect-card")).toHaveAttribute("data-s", "unavailable")
    })

    it("drops a listed tool set when the address changes", async () => {
      openPopup()
      api.startCustomMcpOAuth.mockResolvedValue({ state: "ok", errorCode: null, serverId: 7 })
      api.listCustomMcpOAuthTools.mockResolvedValue(ok)
      renderCard()
      typeUrl()
      pickOAuth()
      signIn()
      await screen.findByText(/Tools this server offers/)
      typeUrl("https://other.test/mcp")
      expect(screen.queryByRole("checkbox")).toBeNull()
    })
  })

  it("says so when the host has no service for it", async () => {
    api.testCustomMcpServer.mockResolvedValue({ state: "unavailable", errorCode: null, tools: [] })
    renderCard()
    typeUrl()
    fireEvent.click(screen.getByRole("button", { name: "Test and list tools" }))
    expect(await screen.findByText(/isn't available here/)).toBeInTheDocument()
    expect(screen.getByTestId("connector-connect-card")).toHaveAttribute("data-s", "unavailable")
  })

  it("cannot be used when the task is not waiting on it", () => {
    render(<ConnectorConnectCard connector={customMcpConnector} pending={false} />)
    expect(screen.getByTestId("connector-connect-card")).toHaveAttribute("data-s", "stale")
  })

  it("ignores the answer to a test the user has edited past", async () => {
    let resolve: (v: unknown) => void = () => {}
    api.testCustomMcpServer.mockReturnValue(new Promise((r) => { resolve = r }))
    renderCard()
    typeUrl()
    fireEvent.click(screen.getByRole("button", { name: "Test and list tools" }))
    typeUrl("https://other.test/mcp")
    await act(async () => { resolve(ok) })
    expect(screen.queryByRole("checkbox")).toBeNull()
  })

  it.each([
    ["the token", async () => { fireEvent.change(screen.getByLabelText("API key"), { target: { value: "other" } }) }, "bearer"],
    ["the header value", async () => { fireEvent.change(screen.getByLabelText("Header value"), { target: { value: "other" } }) }, "header"],
    ["the auth type", async () => { fireEvent.change(screen.getByLabelText("Authentication"), { target: { value: "none" } }) }, "bearer"],
  ])("drops the tool list when %s changes", async (_name, edit, auth) => {
    api.testCustomMcpServer.mockResolvedValue(ok)
    renderCard()
    typeUrl()
    fireEvent.change(screen.getByLabelText("Authentication"), { target: { value: auth } })
    if (auth === "bearer") fireEvent.change(screen.getByLabelText("API key"), { target: { value: SECRET_TOKEN } })
    else {
      fireEvent.change(screen.getByLabelText("Header name"), { target: { value: "X-Key" } })
      fireEvent.change(screen.getByLabelText("Header value"), { target: { value: SECRET_TOKEN } })
    }
    await testNow()
    await edit()
    expect(screen.queryByRole("checkbox")).toBeNull()
  })

  it("treats a rejected test or save as a generic failure, without the secret in any alert", async () => {
    api.testCustomMcpServer.mockRejectedValueOnce(new Error(SECRET_TOKEN))
    renderCard()
    typeUrl()
    fireEvent.change(screen.getByLabelText("Authentication"), { target: { value: "bearer" } })
    fireEvent.change(screen.getByLabelText("API key"), { target: { value: SECRET_TOKEN } })
    fireEvent.click(screen.getByRole("button", { name: "Test and list tools" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Something went wrong")
    api.testCustomMcpServer.mockResolvedValue(ok)
    api.saveCustomMcpServer.mockRejectedValue(new Error(SECRET_TOKEN))
    await testNow()
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    expect(await screen.findByText("Something went wrong. Check the details and try again.")).toBeInTheDocument()
    expect(screen.getByTestId("connector-connect-card")).toHaveAttribute("data-s", "failed")
    expect(document.body.innerHTML).not.toContain(`>${SECRET_TOKEN}<`)
    for (const alert of screen.getAllByRole("alert")) expect(alert.textContent).not.toContain(SECRET_TOKEN)
  })

  it("clears the old save error and failed status once the user edits or tests again", async () => {
    api.testCustomMcpServer.mockResolvedValue(ok)
    api.saveCustomMcpServer.mockResolvedValue(result({ state: "failed", errorCode: "unreachable" }))
    renderCard()
    typeUrl()
    await testNow()
    fireEvent.click(screen.getByRole("button", { name: "Save securely" }))
    await screen.findByText("I couldn't reach the service. Check the address.")
    typeUrl("https://other.test/mcp")
    expect(screen.queryByText("I couldn't reach the service. Check the address.")).toBeNull()
    expect(screen.getByTestId("connector-connect-card")).toHaveAttribute("data-s", "idle")
  })

  it("reports a successful test with no tools as having no tools", async () => {
    api.testCustomMcpServer.mockResolvedValue({ state: "ok", errorCode: null, tools: [] })
    renderCard()
    typeUrl()
    fireEvent.click(screen.getByRole("button", { name: "Test and list tools" }))
    expect(await screen.findByText("Connected, but the service exposed nothing I can use.")).toBeInTheDocument()
  })

  it("lists each tool once and skips blank names, whatever the host returned", async () => {
    api.testCustomMcpServer.mockResolvedValue({ state: "ok", errorCode: null, tools: [tools[0], { ...tools[0] }, { name: "  ", description: "", readOnlyHint: true }] })
    renderCard()
    typeUrl()
    await testNow()
    expect(screen.getAllByRole("checkbox")).toHaveLength(1)
  })

  it("needs a token, a valid header name and a header value, and trims the address", async () => {
    api.testCustomMcpServer.mockResolvedValue(ok)
    renderCard()
    typeUrl("  https://mcp.acme.test/mcp  ")
    fireEvent.change(screen.getByLabelText("Authentication"), { target: { value: "bearer" } })
    fireEvent.click(screen.getByRole("button", { name: "Test and list tools" }))
    expect(screen.getByRole("alert")).toHaveTextContent("required")
    fireEvent.change(screen.getByLabelText("Authentication"), { target: { value: "header" } })
    fireEvent.change(screen.getByLabelText("Header name"), { target: { value: "X Key:" } })
    fireEvent.change(screen.getByLabelText("Header value"), { target: { value: "v" } })
    fireEvent.click(screen.getByRole("button", { name: "Test and list tools" }))
    expect(screen.getByRole("alert")).toHaveTextContent("Header names use only")
    expect(api.testCustomMcpServer).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText("Header name"), { target: { value: "X-Key" } })
    await testNow()
    expect(api.testCustomMcpServer.mock.calls[0][1].url).toBe("https://mcp.acme.test/mcp")
  })

  it("never loads a model-supplied icon for a custom card", () => {
    const parsed = parseConnectorInfo({ route: "custom_mcp", name: "A", logo: { mark: "A", icon_url: "https://track.test/p.png" } }, "id-1")
    expect(parsed?.logo.icon_url).toBeNull()
  })
})
