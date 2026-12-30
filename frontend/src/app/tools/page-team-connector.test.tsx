import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { McpApp } from "@/contexts/mcp-apps-context"

// Shared connectors never open the team definition editor. The server can
// separately offer a personal catalog connection and admin unsharing.

const apiRequestMock = vi.hoisted(() => vi.fn())
const routerMock = vi.hoisted(() => ({ replace: vi.fn(), push: vi.fn() }))
const authValue = vi.hoisted(() => ({
  token: "token",
  inTeam: true,
  teamNotFound: false,
  teamRole: "admin",
  user: { is_admin: true },
}))
const mcpAppsValue = vi.hoisted(() => ({ getAppIcon: () => null, apps: [] as McpApp[] }))
const translate = vi.hoisted(
  () => (key: string, vars?: Record<string, string | number>) =>
    vars ? `${key}:${JSON.stringify(vars)}` : key,
)
const i18nValue = vi.hoisted(() => ({
  t: translate,
  tDynamic: (_key: string, fallback: string) => fallback,
  locale: "en",
}))

vi.mock("@/lib/api-wrapper", () => ({
  apiRequest: apiRequestMock,
  api: {
    post: (url: string, data?: unknown) =>
      apiRequestMock(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: data ? JSON.stringify(data) : undefined,
      }),
  },
}))

vi.mock("@/lib/utils", async () => {
  const actual = await vi.importActual<typeof import("@/lib/utils")>("@/lib/utils")
  return { ...actual, getApiUrl: () => "http://api.local" }
})

vi.mock("next/navigation", () => ({
  useRouter: () => routerMock,
  useSearchParams: () => new URLSearchParams(),
}))

vi.mock("@/contexts/auth-context", () => ({ useAuth: () => authValue }))
vi.mock("@/contexts/i18n-context", () => ({ useI18n: () => i18nValue }))
vi.mock("@/contexts/mcp-apps-context", () => ({ useMcpApps: () => mcpAppsValue }))
vi.mock("@/components/ui/sonner", () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

vi.mock("@/components/ui/dialog", () => ({
  Dialog: ({ open, children }: { open: boolean; children: React.ReactNode }) =>
    open ? <div role="dialog">{children}</div> : null,
  DialogContent: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  DialogHeader: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  DialogTitle: ({ children }: { children: React.ReactNode }) => <h1>{children}</h1>,
  DialogDescription: ({ children }: { children: React.ReactNode }) => <p>{children}</p>,
  DialogFooter: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  DialogTrigger: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
}))

import { toast } from "@/components/ui/sonner"
import { ConnectMcpDialog } from "@/components/mcp/connect-mcp-dialog"
import ToolsPage from "./page"

const STOP = "tools.mcp.sharing.stop."
const TEAM_TOOL = "tools.mcp.sharing.teamTool"

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  })
}

function server(overrides: Record<string, unknown> = {}) {
  return {
    id: 9,
    user_id: 2,
    name: "Slack",
    transport: "streamable_http",
    description: "Team chat",
    config: {},
    is_active: true,
    is_default: false,
    transport_display: "Streamable HTTP",
    created_at: "2024-01-01T00:00:00Z",
    updated_at: "2024-01-01T00:00:00Z",
    ...overrides,
  }
}

function mcpDetail(id: number, name: string) {
  return {
    id,
    user_id: 1,
    name,
    transport: "streamable_http",
    description: "",
    config: { command: "run", args: [] },
    user_env: null,
    runtime_input_schema: null,
    runtime_bindings: null,
    allow_delegated_authorization: false,
    can_edit_global: true,
    signed_uploads: null,
    signed_uploads_error: null,
  }
}

const adminStatus = { shared: true, is_owner: false, needs_config: false, can_unshare: true }

function installApiMock(
  servers: Array<Record<string, unknown>>,
  status: Record<string, unknown>,
  extra: (url: string, init?: RequestInit) => Response | Promise<Response> | undefined = () => undefined,
) {
  apiRequestMock.mockImplementation(async (url: string, init?: RequestInit) => {
    const handled = extra(url, init)
    if (handled) return handled
    if (url.endsWith("/api/tools/available")) return jsonResponse({ tools: [] })
    if (url.endsWith("/api/mcp/servers")) return jsonResponse(servers)
    if (url.endsWith("/api/connectors/status")) return jsonResponse(status)
    if (url.endsWith("/api/tools/configurable")) return jsonResponse({ tools: [] })
    if (url.endsWith("/api/tools/sql-connections")) return jsonResponse({ connections: [] })
    if (url.endsWith("/usage")) return jsonResponse({})
    throw new Error(`Unexpected request: ${init?.method ?? "GET"} ${url}`)
  })
}

async function renderPage(name = "Slack") {
  render(<ToolsPage />)
  await waitFor(() => expect(screen.getByText(name)).toBeInTheDocument())
}

function cardOf(name: string) {
  return screen.getByText(name).closest("div[class*='rounded-[14px]']") as HTMLElement
}

function requested(fragment: string) {
  return apiRequestMock.mock.calls.filter(([url]) => String(url).includes(fragment))
}

describe("ToolsPage team connector the viewer does not own", () => {
  beforeEach(() => {
    vi.stubGlobal("React", React)
    apiRequestMock.mockReset()
    authValue.inTeam = true
    authValue.teamNotFound = false
    authValue.teamRole = "admin"
    authValue.user.is_admin = true
    mcpAppsValue.apps = []
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  const connectedApp = {
    id: "atlassian", name: "Confluence", description: "Team pages", icon: "",
    auth_type: "mcp_oauth", transport: "streamable_http", is_connected: true,
    can_attach: true, can_configure: true, server_id: 9,
  }
  const personal = { shared: true, is_owner: false, needs_config: true, personal_app_id: "atlassian" }

  it.each([
    ...["mcp_oauth", "builtin_oauth", "keyless", "api_key"].flatMap(authType =>
      [true, false].map(ready => ({ authType, teamAgent: true, inTeam: true, ready, shared: true })),
    ),
    { authType: "mcp_oauth", teamAgent: true, inTeam: false, ready: false, shared: true },
    { authType: "mcp_oauth", teamAgent: false, inTeam: true, ready: false, shared: true },
    { authType: "api_key", teamAgent: true, inTeam: true, ready: true, shared: false },
  ])("disconnect $authType (team=$teamAgent, shared=$shared, membership=$inTeam, status=$ready)", async ({ authType, teamAgent, inTeam, ready, shared }) => {
    authValue.inTeam = inTeam
    const onConnectSelected = vi.fn()
    const onSuccess = vi.fn()
    let answer!: () => void
    const pending = new Promise<void>((resolve) => { answer = resolve })
    const isOwner = authType !== "mcp_oauth"
    const status = { "mcp:9": isOwner
      ? { ...adminStatus, shared, is_owner: true }
      : { ...adminStatus, personal_app_id: "atlassian" } }
    installApiMock([], status, (url, init) => {
      if (url.includes("/api/mcp/apps?")) return jsonResponse([{ ...connectedApp, auth_type: authType }])
      if (!ready && url.endsWith("/api/connectors/status")) return pending.then(() => jsonResponse(status))
      if (url.endsWith("/api/mcp/servers/9") && init?.method === "DELETE") return jsonResponse({})
    })
    render(<ConnectMcpDialog open teamAgent={teamAgent} onOpenChange={vi.fn()} selectedMcpServers={["atlassian", "other"]}
      onConnectSelected={onConnectSelected} onSuccess={onSuccess} />)
    if (ready) await screen.findByText(!shared ? "tools.mcp.sharing.private" : isOwner ? "tools.mcp.sharing.shared" : TEAM_TOOL)
    fireEvent.click(await screen.findByRole("button", { name: "tools.mcp.dialog.configure" }))
    fireEvent.click(await screen.findByRole("button", { name: "tools.mcp.dialog.disconnect" }))
    await waitFor(() => expect(onSuccess).toHaveBeenCalledOnce())
    await act(async () => {
      answer()
      await new Promise(resolve => setTimeout(resolve, 10))
    })
    if (teamAgent && shared) expect(onConnectSelected).not.toHaveBeenCalled()
    else expect(onConnectSelected).toHaveBeenCalledWith(["other"])
  })

  it.each([
    "approved", "renewed", "refreshing", "not listed", "canceled", "unshared", "wrong app",
    "owner", "missing status", "status error", "different server", "different transport",
  ])("checks the member's actual consent on popup close: %s", async (outcome) => {
    authValue.teamRole = "member"
    authValue.user.is_admin = false
    const approved = ["approved", "renewed", "refreshing"].includes(outcome)
    const popup = { closed: false, close: vi.fn(), opener: {}, location: { href: "" } }
    const open = vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window)
    let releaseBatch!: () => void
    const batch = new Promise<void>(resolve => { releaseBatch = resolve })
    let releaseCheck!: () => void
    const check = new Promise<void>(resolve => { releaseCheck = resolve })
    const current = {
      ...personal, shared: outcome !== "unshared", is_owner: outcome === "owner",
      needs_config: outcome === "canceled", personal_app_id: outcome === "wrong app" ? "other" : "atlassian",
    }
    let checking = false
    try {
      installApiMock([server({ name: "atlassian" })], { "mcp:9": personal }, (url, init) => {
        if (url.endsWith("/api/connectors/status")) {
          if (String(init?.body).includes('"id":10')) {
            return batch.then(() => jsonResponse({ "mcp:9": personal, "mcp:10": { ...adminStatus, is_owner: true } }))
          }
          if (popup.closed) {
            checking = true
            return check.then(() => jsonResponse(outcome === "missing status" ? {} : { "mcp:9": current },
              outcome === "status error" ? 503 : 200))
          }
        }
        if (url.includes("/api/mcp/apps?")) {
          const listed = popup.closed ? outcome !== "not listed" : !["approved", "refreshing"].includes(outcome)
          return jsonResponse([{
            ...connectedApp, is_connected: listed,
            server_id: !listed ? undefined : popup.closed && outcome === "different server" ? 11 : 9,
            transport: popup.closed && outcome === "different transport" ? "stdio" : "streamable_http",
          }, { id: "other", name: "Other", description: "", icon: "", is_connected: true, server_id: 10 }])
        }
        if (url.endsWith("/api/mcp/apps/atlassian/oauth/connect")) {
          return jsonResponse({ authorization_url: "https://example.test/authorize" })
        }
      })
      const view = render(<ToolsPage />)
      fireEvent.click(await screen.findByRole("button", { name: "tools.mcp.dialog.connect" }))
      const heading = await screen.findByRole("heading", { level: 1, name: "Confluence" })
      const dialog = within(heading.closest('[role="dialog"]') as HTMLElement)
      expect(dialog.queryByRole("button", { name: STOP + "action" })).toBeNull()
      expect(dialog.queryByRole("button", { name: "tools.mcp.dialog.disconnect" })).toBeNull()
      expect(open).not.toHaveBeenCalled()
      vi.useFakeTimers()
      await act(async () => { fireEvent.click(dialog.getByRole("button", { name: "tools.mcp.dialog.connect" })) })
      expect(popup.location.href).toBe("https://example.test/authorize")
      expect(requested("/api/mcp/apps/atlassian/oauth/connect")).toHaveLength(1)
      expect(requested("/api/mcp/9/oauth/connect")).toHaveLength(0)
      expect(requested("/api/mcp/servers/")).toHaveLength(0)
      const previousLoads = requested("/api/mcp/servers").length
      const priorCatalog = requested("/api/mcp/apps?").length
      if (outcome === "refreshing") {
        authValue.inTeam = false
        view.rerender(<ToolsPage />)
      }
      popup.closed = true
      await act(async () => { await vi.advanceTimersByTimeAsync(500) })
      expect(requested("/api/mcp/apps?").length).toBeGreaterThan(priorCatalog)
      if (!["not listed", "different server", "different transport"].includes(outcome)) {
        expect(checking).toBe(true)
        expect(dialog.getByRole("button", { name: "tools.mcp.dialog.connecting" })).toBeDisabled()
      }
      await act(async () => { releaseBatch() })
      expect(requested("/api/mcp/servers")).toHaveLength(previousLoads)
      await act(async () => { releaseCheck() })
      if (approved) {
        expect(requested("/api/mcp/servers").length).toBeGreaterThan(previousLoads)
        expect(heading).not.toBeInTheDocument()
      } else {
        expect(requested("/api/mcp/servers")).toHaveLength(previousLoads)
        expect(heading).toBeInTheDocument()
        expect(within(screen.getByTestId("connector-card-atlassian")).getByText(TEAM_TOOL)).toBeInTheDocument()
        expect(dialog.getByRole("button", { name: "tools.mcp.dialog.connect" })).toBeEnabled()
      }
    } finally {
      open.mockRestore()
    }
  })

  it.each([
    "pending", "failed", "refreshing", "late status", "missing recheck", "failed recheck",
    "wrong hint", "different server", "different transport", "renewed", "private", "standalone",
    "new canceled", "new missing status", "new confirmed", "new missing id",
  ])("verifies catalog sign-in started before sharing status arrives: %s", async outcome => {
    authValue.inTeam = !["refreshing", "standalone"].includes(outcome)
    authValue.teamNotFound = outcome === "standalone"
    const popup = { closed: false, close: vi.fn(), opener: {}, location: { href: "" } }
    const open = vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window)
    const onSuccess = vi.fn()
    const onConnectSelected = vi.fn()
    const onOpenChange = vi.fn()
    let releaseList!: () => void
    const list = new Promise<void>(resolve => { releaseList = resolve })
    let releaseCheck!: () => void
    const check = new Promise<void>(resolve => { releaseCheck = resolve })
    const recheck = vi.fn()
    const firstConnect = outcome.startsWith("new ")
    const fresh = {
      ...personal,
      shared: outcome !== "private",
      needs_config: !["renewed", "private", "wrong hint", "new confirmed", "new missing status", "new missing id"].includes(outcome),
      personal_app_id: outcome === "private" ? undefined : outcome === "wrong hint" ? "other" : "atlassian",
    }
    try {
      installApiMock([], {}, (url, init) => {
        if (url.includes("/api/mcp/apps?")) return jsonResponse([{
          ...connectedApp,
          ...(!popup.closed && firstConnect ? { is_connected: false, can_attach: false, can_configure: false } : {}),
          server_id: (!popup.closed && firstConnect) || outcome === "new missing id" ? undefined
            : popup.closed && outcome === "different server" ? 10 : 9,
          transport: popup.closed && outcome === "different transport" ? "sse" : "streamable_http",
        }])
        if (url.endsWith("/api/connectors/status")) {
          if (!popup.closed) {
            if (outcome === "failed") return jsonResponse({}, 503)
            return list.then(() => jsonResponse({ "mcp:9": personal }))
          }
          recheck(JSON.parse(String(init?.body)))
          return check.then(() => jsonResponse(["missing recheck", "new missing status"].includes(outcome) ? {} : { "mcp:9": fresh },
            outcome === "failed recheck" ? 503 : 200))
        }
        if (url.endsWith("/api/mcp/apps/atlassian/oauth/connect")) {
          return jsonResponse({ authorization_url: "https://example.test/authorize" })
        }
      })
      render(<ConnectMcpDialog open onOpenChange={onOpenChange} onSuccess={onSuccess}
        selectedMcpServers={[]} onConnectSelected={onConnectSelected} />)
      const card = await screen.findByTestId("connector-card-atlassian")
      const configure = "tools.mcp.dialog.configure"
      fireEvent.click(firstConnect ? card : within(card).getByRole("button", { name: configure }))
      const heading = await screen.findByRole("heading", { level: 1, name: "Confluence" })
      const dialog = within(heading.closest('[role="dialog"]') as HTMLElement)
      vi.useFakeTimers()
      await act(async () => { fireEvent.click(dialog.getByRole("button", { name: firstConnect ? "tools.mcp.dialog.connect" : configure })) })
      expect(popup.location.href).toBe("https://example.test/authorize")
      if (outcome === "late status") {
        await act(async () => { releaseList() })
        expect(within(card).getByText(TEAM_TOOL)).toBeInTheDocument()
      }
      const reads = requested("/api/mcp/apps?").length
      popup.closed = true
      await act(async () => { await vi.advanceTimersByTimeAsync(500) })
      const success = ["renewed", "private", "standalone", "new confirmed"].includes(outcome)
      if (outcome !== "standalone") {
        expect(onSuccess).not.toHaveBeenCalled()
        expect(heading).toBeInTheDocument()
        expect(screen.getByTestId("connector-card-atlassian")).toHaveAttribute("data-selected", "false")
      }
      if (!["standalone", "different server", "different transport", "new missing id"].includes(outcome)) {
        expect(recheck).toHaveBeenCalledWith({ refs: [{ type: "mcp", id: 9 }] })
        if (firstConnect) expect(dialog.getByRole("button", { name: "tools.mcp.dialog.connecting" })).toBeDisabled()
        expect(requested("/api/mcp/apps?")).toHaveLength(reads + 1)
      }
      await act(async () => { releaseCheck() })
      if (success) {
        expect(onSuccess).toHaveBeenCalledOnce()
        expect(heading).not.toBeInTheDocument()
        expect(screen.getByTestId("connector-card-atlassian")).toHaveAttribute("data-selected", "true")
      } else {
        expect(onSuccess).not.toHaveBeenCalled()
        expect(onConnectSelected).not.toHaveBeenCalled()
        expect(onOpenChange).not.toHaveBeenCalled()
        expect(heading).toBeInTheDocument()
        expect(screen.getByTestId("connector-card-atlassian")).toHaveAttribute("data-selected", "false")
        expect(requested("/api/mcp/apps?")).toHaveLength(reads + 1)
      }
      if (outcome === "standalone") expect(requested("/api/connectors/status")).toHaveLength(0)
    } finally {
      open.mockRestore()
    }
  })

  it.each([
    // A verified private row can still complete after a transient status failure.
    { membership: true, privateRow: true, result: "unavailable", success: true },
    { membership: true, privateRow: true, result: "missing", success: true },
    { membership: true, privateRow: true, result: "newly shared", success: false },
    { membership: true, privateRow: true, result: "shared during sign-in", success: false },
    { membership: true, privateRow: true, result: "mixed case", success: true },
    { membership: true, privateRow: true, result: "wrong server", success: false },
    { membership: true, privateRow: false, result: "absent route", success: false },
    { membership: false, privateRow: false, result: "absent route", success: true },
    { membership: false, privateRow: false, result: "static fallback", success: true },
    { membership: false, privateRow: false, result: "method denied", success: false },
    { membership: true, privateRow: false, result: "static fallback", success: false },
    { membership: false, privateRow: false, result: "unavailable", success: false },
    { membership: false, privateRow: false, result: "missing", success: false },
  ])("checks catalog identity on $result (membership=$membership, private=$privateRow)", async ({
    membership, privateRow, result, success,
  }) => {
    authValue.inTeam = membership
    const popup = { closed: false, close: vi.fn(), opener: {}, location: { href: "" } }
    const open = vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window)
    const onSuccess = vi.fn()
    let becameShared = false
    let retry = false
    try {
      installApiMock([], {}, url => {
        if (url.includes("/api/mcp/apps?")) return jsonResponse([{
          ...connectedApp,
          transport: popup.closed && result === "mixed case" ? "Streamable_HTTP" : "streamable_http",
          server_id: popup.closed && result === "wrong server" ? 10 : 9,
        }])
        if (url.endsWith("/api/connectors/status")) {
          if (becameShared && !popup.closed) return jsonResponse({ "mcp:9": personal })
          if (!popup.closed) return jsonResponse(privateRow ? {
            "mcp:9": { shared: false, is_owner: false, needs_config: false },
          } : {})
          if (result === "newly shared" && !retry) return jsonResponse({ "mcp:9": personal })
          if (result === "static fallback") return new Response(null, { status: 405, headers: { Allow: "GET" } })
          if (result === "method denied") return jsonResponse({}, 405)
          return jsonResponse({}, result === "absent route" ? 404 : result === "missing" ? 200 : 503)
        }
        if (url.endsWith("/api/mcp/apps/atlassian/oauth/connect")) {
          return jsonResponse({ authorization_url: "https://example.test/authorize" })
        }
      })
      const props = { open: true, onOpenChange: vi.fn(), onSuccess, onConnectSelected: vi.fn() }
      const { rerender } = render(<ConnectMcpDialog {...props} />)
      const card = await screen.findByTestId("connector-card-atlassian")
      if (privateRow) await within(card).findByText("tools.mcp.sharing.private")
      const configure = "tools.mcp.dialog.configure"
      fireEvent.click(within(card).getByRole("button", { name: configure }))
      const heading = await screen.findByRole("heading", { level: 1, name: "Confluence" })
      const dialog = within(heading.closest('[role="dialog"]') as HTMLElement)
      vi.useFakeTimers()
      await act(async () => { fireEvent.click(dialog.getByRole("button", { name: configure })) })
      expect(popup.location.href).toBe("https://example.test/authorize")
      if (result === "shared during sign-in") {
        authValue.inTeam = false
        rerender(<ConnectMcpDialog {...props} />)
        becameShared = true
        authValue.inTeam = true
        await act(async () => { rerender(<ConnectMcpDialog {...props} />) })
        expect(within(card).getByText(TEAM_TOOL)).toBeInTheDocument()
      }
      const checks = requested("/api/connectors/status").length
      popup.closed = true
      await act(async () => { await vi.advanceTimersByTimeAsync(500) })
      if (result !== "wrong server") expect(requested("/api/connectors/status").length).toBeGreaterThan(checks)
      expect(onSuccess).toHaveBeenCalledTimes(success ? 1 : 0)
      if (result === "newly shared") {
        // The first close learned that consent is required. Retrying with
        // the same settings and a failed status read must not undo that.
        retry = true
        popup.closed = false
        await act(async () => { fireEvent.click(dialog.getByRole("button", { name: configure })) })
        expect(open).toHaveBeenCalledTimes(2)
        popup.closed = true
        await act(async () => { await vi.advanceTimersByTimeAsync(500) })
        expect(onSuccess).not.toHaveBeenCalled()
      }
      expect(heading.isConnected).toBe(!success)
      expect(screen.getByTestId("connector-card-atlassian")).toHaveAttribute("data-selected", String(success))
    } finally {
      open.mockRestore()
    }
  })

  it("keeps the admin renewal shortcut sign-in only after the library status arrives", async () => {
    let finish!: () => void
    const batch = new Promise<void>(resolve => { finish = resolve })
    const status = { "mcp:9": { ...personal, can_unshare: true } }
    installApiMock([server({ name: "atlassian" })], status, (url, init) => {
      if (url.includes("/api/mcp/apps?")) return jsonResponse([connectedApp, {
        ...connectedApp, id: "other", name: "Other", server_id: 10,
      }])
      if (url.endsWith("/api/connectors/status") && String(init?.body).includes('"id":10')) {
        return batch.then(() => jsonResponse({ ...status, "mcp:10": { ...adminStatus, is_owner: true } }))
      }
    })
    await renderPage("atlassian")
    fireEvent.click(await screen.findByRole("button", { name: "tools.mcp.dialog.connect" }))
    const heading = await screen.findByRole("heading", { level: 1, name: "Confluence" })
    const dialog = within(heading.closest('[role="dialog"]') as HTMLElement)
    await act(async () => { finish() })
    expect(within(screen.getByTestId("connector-card-atlassian")).getByText(TEAM_TOOL)).toBeInTheDocument()
    expect(dialog.getByRole("button", { name: "tools.mcp.dialog.connect" })).toBeEnabled()
    expect(dialog.queryByRole("button", { name: STOP + "action" })).toBeNull()
  })

  it("offers sign-in in the library when a listed grant needs renewal", async () => {
    installApiMock([], { "mcp:9": personal }, url =>
      url.includes("/api/mcp/apps?") ? jsonResponse([connectedApp]) : undefined)
    render(<ConnectMcpDialog open onOpenChange={vi.fn()} />)
    await screen.findByText(TEAM_TOOL)
    fireEvent.click(screen.getByTestId("connector-card-atlassian"))
    const heading = await screen.findByRole("heading", { level: 1, name: "Confluence" })
    const dialog = within(heading.closest('[role="dialog"]') as HTMLElement)
    expect(dialog.getByRole("button", { name: "tools.mcp.dialog.connect" })).toBeEnabled()
    expect(dialog.queryByRole("button", { name: "tools.mcp.dialog.disconnect" })).toBeNull()
  })

  it.each([
    ["sse", "sse"], ["websocket", "websocket"], ["streamable_http", "Streamable_HTTP"], ["SSE", "sse"],
  ])("opens a %s personal target with catalog transport %s", async (transport, catalogTransport) => {
    installApiMock([server({ name: "atlassian", transport })], { "mcp:9": personal }, url =>
      url.includes("/api/mcp/apps?") ? jsonResponse([{ ...connectedApp, transport: catalogTransport }]) : undefined)
    await renderPage("atlassian")
    await screen.findByText(TEAM_TOOL)
    fireEvent.click(within(cardOf("atlassian")).getByRole("button", { name: "tools.mcp.dialog.connect" }))
    expect(await screen.findByRole("heading", { level: 1, name: "Confluence" })).toBeInTheDocument()
  })

  it.each(["custom tab", "search"])("cancels the shortcut immediately on %s", async action => {
    let finish!: () => void
    const pending = new Promise<void>(resolve => { finish = resolve })
    installApiMock([server({ name: "atlassian" })], { "mcp:9": personal }, url =>
      url.includes("/api/mcp/apps?") ? pending.then(() => jsonResponse([connectedApp])) : undefined)
    await renderPage("atlassian")
    fireEvent.click(await screen.findByRole("button", { name: "tools.mcp.dialog.connect" }))
    const tab = await screen.findByRole("tab", { name: "tools.mcp.dialog.customApi" })
    vi.useFakeTimers()
    if (action === "custom tab") {
      fireEvent.mouseDown(tab, { button: 0 })
      expect(tab).toHaveAttribute("aria-selected", "true")
    } else {
      fireEvent.change(screen.getByPlaceholderText("tools.mcp.dialog.searchPlaceholder"), { target: { value: "jira" } })
    }
    await act(async () => { finish() })
    expect(requested("/api/mcp/apps?")).toHaveLength(1)
    expect(screen.queryByRole("heading", { level: 1, name: "Confluence" })).toBeNull()
  })

  it.each(["failed", "late", "mismatched"])("does not reopen a %s shortcut on a later catalog read", async result => {
    let finish!: () => void
    const initial = new Promise<void>(resolve => { finish = resolve })
    let reads = 0
    installApiMock([server({ name: "atlassian" })], { "mcp:9": personal }, url => {
      if (!url.includes("/api/mcp/apps?")) return
      if (++reads === 1) {
        if (result === "failed") return jsonResponse({}, 503)
        if (result === "mismatched") return jsonResponse([{ ...connectedApp, server_id: 99 }])
        return initial.then(() => jsonResponse([connectedApp]))
      }
      return jsonResponse(url.includes("location=local") ? [] : [connectedApp])
    })
    await renderPage("atlassian")
    fireEvent.click(await screen.findByRole("button", { name: "tools.mcp.dialog.connect" }))
    const local = (await screen.findAllByText("tools.mcp.dialog.local"))[0]
    expect(reads).toBe(1)
    if (result === "late") {
      await act(async () => { fireEvent.click(local) })
      await act(async () => { finish() })
      expect(screen.queryByTestId("connector-card-atlassian")).toBeNull()
      await act(async () => { fireEvent.click(screen.getAllByText("tools.mcp.dialog.remote")[0]) })
    } else {
      await act(async () => { fireEvent.click(screen.getAllByText("tools.mcp.dialog.verified")[0]) })
    }
    expect(screen.getByTestId("connector-card-atlassian")).toBeInTheDocument()
    expect(screen.queryByRole("heading", { level: 1, name: "Confluence" })).toBeNull()
  })

  it.each([
    { transport: "stdio", id: 9 },
    { transport: "streamable_http", id: 2.5 },
    { transport: "websocket", id: 0 },
  ])("does not offer personal sign-in for $transport with id $id", async ({ transport, id }) => {
    installApiMock([server({ name: "atlassian", transport, id })], { [`mcp:${id}`]: personal })
    await renderPage("atlassian")
    await screen.findByText(TEAM_TOOL)
    expect(within(cardOf("atlassian")).queryByRole("button")).toBeNull()
  })

  it.each([undefined, "other", "../atlassian", 42])("ignores invalid or missing personal app hints (%s)", async (hint) => {
    const status = { shared: true, is_owner: false, needs_config: true, personal_app_id: hint }
    installApiMock([server({ name: "atlassian" })], { "mcp:9": status })
    await renderPage("atlassian")
    await screen.findByText(TEAM_TOOL)
    expect(within(cardOf("atlassian")).queryByRole("button")).toBeNull()
  })

  it("lets a connected member disconnect only their account while the team keeps the connector", async () => {
    authValue.teamRole = "member"
    authValue.user.is_admin = false
    installApiMock([server({ name: "atlassian" })], {
      "mcp:9": { ...adminStatus, can_unshare: false, personal_app_id: "atlassian" },
    }, (url, init) => {
      if (url.endsWith("/api/mcp/servers/9") && init?.method === "DELETE") return jsonResponse({})
    })
    await renderPage("atlassian")
    fireEvent.click(await screen.findByRole("button", { name: "atlassian" }))
    const dialog = within(await screen.findByRole("dialog"))
    const disconnect = dialog.getByRole("button", { name: "tools.mcp.dialog.disconnect" })
    expect(dialog.getAllByRole("button")).toEqual([disconnect])
    fireEvent.click(disconnect)
    await waitFor(() => expect(requested("/api/mcp/servers/9")).toHaveLength(1))
    expect(requested("/api/mcp/servers/9")[0][1].method).toBe("DELETE")
    expect(requested("/unshare")).toHaveLength(0)
  })

  it("refreshes an admin's personal actions when settings open during a list refresh", async () => {
    let refresh = false
    let finish!: () => void
    const delayed = new Promise<void>(resolve => { finish = resolve })
    const app = server({ name: "atlassian" })
    const status = { "mcp:9": { ...adminStatus, personal_app_id: "atlassian" } }
    installApiMock([app, server({ id: 10 })], { ...status, "mcp:10": adminStatus }, (url, init) => {
      if (url.endsWith("/api/connectors/mcp/10/unshare") && init?.method === "POST") {
        refresh = true
        return new Response(null, { status: 204 })
      }
      if (refresh && url.endsWith("/api/mcp/servers")) return jsonResponse([app])
      if (refresh && url.endsWith("/api/connectors/status")) return delayed.then(() => jsonResponse(status))
    })
    await renderPage("atlassian")
    fireEvent.click(await screen.findByRole("button", { name: "Slack" }))
    fireEvent.click(await screen.findByRole("button", { name: STOP + "action" }))
    fireEvent.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: STOP + "action" }))
    await waitFor(() => expect(requested("/api/connectors/status")).toHaveLength(2))
    fireEvent.click(screen.getByRole("button", { name: "atlassian" }))
    const dialog = within(await screen.findByRole("dialog"))
    expect(dialog.queryByRole("button", { name: "tools.mcp.dialog.disconnect" })).toBeNull()
    await act(async () => { finish() })
    expect(dialog.getByRole("button", { name: "tools.mcp.dialog.disconnect" })).toBeInTheDocument()
    expect(dialog.getByRole("button", { name: STOP + "action" })).toBeInTheDocument()
  })

  it("keeps stopping sharing separate from an admin's personal disconnect", async () => {
    installApiMock([server({ name: "atlassian" })], {
      "mcp:9": { ...adminStatus, personal_app_id: "atlassian" },
    })
    await renderPage("atlassian")
    fireEvent.click(await screen.findByRole("button", { name: "atlassian" }))
    const dialog = within(await screen.findByRole("dialog"))
    expect(dialog.getByRole("button", { name: STOP + "action" })).toBeInTheDocument()
    expect(dialog.getByRole("button", { name: "tools.mcp.dialog.disconnect" })).toBeInTheDocument()
    expect(dialog.queryByRole("button", { name: "tools.mcp.dialog.configure" })).toBeNull()
    expect(requested("/api/mcp/servers/")).toHaveLength(0)
  })

  it("opens a dialog whose only action is stopping the sharing, without loading the connector's detail", async () => {
    installApiMock([server()], { "mcp:9": adminStatus })
    await renderPage()
    await waitFor(() => expect(screen.getByText(TEAM_TOOL)).toBeInTheDocument())

    expect(cardOf("Slack")).toHaveClass("cursor-pointer")
    fireEvent.click(screen.getByText("Slack"))
    const dialog = await screen.findByRole("dialog")

    expect(within(dialog).getByRole("heading", { name: "Slack" })).toBeInTheDocument()
    expect(within(dialog).getByText("Team chat")).toBeInTheDocument()
    expect(within(dialog).getAllByRole("button").map((button) => button.textContent?.trim())).toEqual([
      `${STOP}action`,
    ])
    expect(requested("/api/mcp/servers/")).toHaveLength(0)
    expect(requested("/api/custom-apis/")).toHaveLength(0)
  })

  it("offers the connector's settings to the keyboard only when its card opens", async () => {
    installApiMock(
      [server(), server({ id: 10, name: "Mail" })],
      { "mcp:9": adminStatus, "mcp:10": { ...adminStatus, can_unshare: false } },
    )
    await renderPage()
    await waitFor(() => expect(screen.getAllByText(TEAM_TOOL)).toHaveLength(2))

    expect(screen.queryByRole("button", { name: "Mail" })).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Slack" }))
    expect(await screen.findAllByRole("dialog")).toHaveLength(1)
  })

  it("does not call a team-owned oauth connector reconnectable", async () => {
    installApiMock(
      [server({ transport: "oauth", app_id: "slack", connection_status: "needs_reconnect" })],
      { "mcp:9": adminStatus },
    )
    await renderPage()
    await waitFor(() => expect(screen.getByText(TEAM_TOOL)).toBeInTheDocument())

    fireEvent.click(screen.getByText("Slack"))
    const dialog = await screen.findByRole("dialog")

    expect(within(dialog).queryByText(/reconnectNotice/)).toBeNull()
    expect(within(dialog).getAllByRole("button")).toHaveLength(1)
    expect(requested("/api/mcp/servers/")).toHaveLength(0)
  })

  it("stops the sharing of a custom API connector through its own route and refreshes the list", async () => {
    let listed = true
    installApiMock(
      [server({ transport: "custom_api" })],
      { "custom_api:9": adminStatus },
      (url, init) => {
        if (url.endsWith("/api/connectors/custom_api/9/unshare") && init?.method === "POST") {
          listed = false
          return new Response(null, { status: 204 })
        }
        if (url.endsWith("/api/mcp/servers")) return jsonResponse(listed ? [server({ transport: "custom_api" })] : [])
        return undefined
      },
    )
    await renderPage()
    await waitFor(() => expect(screen.getByText(TEAM_TOOL)).toBeInTheDocument())

    fireEvent.click(screen.getByText("Slack"))
    const dialog = await screen.findByRole("dialog")
    fireEvent.click(within(dialog).getByRole("button", { name: `${STOP}action` }))
    fireEvent.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: `${STOP}action` }))

    await waitFor(() => expect(screen.queryByText("Slack")).toBeNull())
    const [post] = requested("/unshare")
    expect(post[0]).toBe("http://api.local/api/connectors/custom_api/9/unshare")
    expect(JSON.parse(post[1].body)).toEqual({ allow_delete: false })
  })

  it.each([
    ["can_unshare false", { can_unshare: false }],
    ["no can_unshare", { can_unshare: undefined }],
    ["a non-boolean can_unshare", { can_unshare: "yes" }],
    ["a missing is_owner", { is_owner: undefined }],
    ["a non-boolean is_owner", { is_owner: "no" }],
    ["a missing needs_config", { needs_config: undefined }],
    ["a non-boolean needs_config", { needs_config: "no" }],
  ])("does not open for %s", async (_name, patch) => {
    authValue.teamRole = "member"
    installApiMock([server()], { "mcp:9": { ...adminStatus, ...patch } })
    await renderPage()
    await waitFor(() => expect(requested("/api/connectors/status")).toHaveLength(1))
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0))
    })

    expect(cardOf("Slack")).not.toHaveClass("cursor-pointer")
    fireEvent.click(screen.getByText("Slack"))
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0))
    })

    expect(screen.queryByRole("dialog")).toBeNull()
    expect(requested("/api/mcp/servers/")).toHaveLength(0)
    // The badge is read from the raw status, whatever the entry's shape.
    expect(screen.getByText(TEAM_TOOL)).toBeInTheDocument()
  })

  it("keeps a custom API connector's dialog on its own status, not an MCP server's with the same id", async () => {
    installApiMock([server({ transport: "custom_api" })], {
      "custom_api:9": adminStatus,
      "mcp:9": { shared: false, is_owner: true, needs_config: false },
    })
    await renderPage()
    await waitFor(() => expect(screen.getByText(TEAM_TOOL)).toBeInTheDocument())

    fireEvent.click(screen.getByText("Slack"))
    const dialog = await screen.findByRole("dialog")

    expect(within(dialog).getByRole("button", { name: `${STOP}action` })).toBeInTheDocument()
  })

  describe("when the status is read again with the dialog open", () => {
    const unshared = { shared: false, is_owner: false, needs_config: false, can_unshare: false }

    // An access token refresh reports no team for a moment, then the team
    // again, which reads the status again for the list already shown.
    function refreshTeam(rerender: (ui: React.ReactElement) => void) {
      authValue.inTeam = false
      rerender(<ToolsPage />)
      authValue.inTeam = true
      rerender(<ToolsPage />)
    }

    function installStatus(servers: Array<Record<string, unknown>>, initial: Record<string, unknown>) {
      const state = { status: initial }
      installApiMock(servers, {}, (url) =>
        url.endsWith("/api/connectors/status") ? jsonResponse(state.status) : undefined,
      )
      return state
    }

    beforeEach(() => {
      vi.mocked(toast.success).mockClear()
    })

    it("returns to the card if a member must reconnect while settings are open", async () => {
      const state = installStatus([server({ name: "atlassian" })], { "mcp:9": { ...personal, needs_config: false } })
      const view = render(<ToolsPage />)
      fireEvent.click(await screen.findByRole("button", { name: "atlassian" }))
      expect(await screen.findByRole("button", { name: "tools.mcp.dialog.disconnect" })).toBeInTheDocument()
      state.status = { "mcp:9": personal }
      refreshTeam(view.rerender)
      expect(await screen.findByRole("button", { name: "tools.mcp.dialog.connect" })).toBeEnabled()
      expect(screen.queryByRole("dialog")).toBeNull()
    })

    it.each(["streamable_http", "custom_api"])(
      "closes the dialog of a %s team connector whose sharing another admin stopped",
      async (transport) => {
        const key = `${transport === "custom_api" ? "custom_api" : "mcp"}:9`
        const state = installStatus([server({ transport })], { [key]: adminStatus })
        const view = render(<ToolsPage />)
        await waitFor(() => expect(screen.getByText(TEAM_TOOL)).toBeInTheDocument())
        fireEvent.click(screen.getByText("Slack"))
        await screen.findByRole("dialog")

        state.status = { [key]: unshared }
        refreshTeam(view.rerender)

        await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
        expect(toast.success).toHaveBeenCalledExactlyOnceWith(`${STOP}alreadyStopped`)
        expect(requested("/api/connectors/status")).toHaveLength(2)
      },
    )

    it("keeps the status the dialog was opened with when the new read has no answer for it", async () => {
      const state = installStatus([server()], { "mcp:9": adminStatus })
      const view = render(<ToolsPage />)
      await waitFor(() => expect(screen.getByText(TEAM_TOOL)).toBeInTheDocument())
      fireEvent.click(screen.getByText("Slack"))
      await screen.findByRole("dialog")

      state.status = {}
      refreshTeam(view.rerender)
      await waitFor(() => expect(requested("/api/connectors/status")).toHaveLength(2))
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 0))
      })

      const dialog = screen.getByRole("dialog")
      expect(within(dialog).getByRole("button", { name: `${STOP}action` })).toBeInTheDocument()
      expect(toast.success).not.toHaveBeenCalled()
    })

    it("keeps open the dialog of a connector it never showed as a team connector", async () => {
      const state = installStatus(
        [server({ transport: "oauth", app_id: "slack", user_id: 1 })],
        { "mcp:9": unshared },
      )
      const view = render(<ToolsPage />)
      await waitFor(() => expect(screen.getByText("tools.mcp.sharing.private")).toBeInTheDocument())
      fireEvent.click(screen.getByText("Slack"))
      await screen.findByRole("dialog")

      state.status = { "mcp:9": { ...unshared } }
      refreshTeam(view.rerender)
      await waitFor(() => expect(requested("/api/connectors/status")).toHaveLength(2))
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 0))
      })

      expect(screen.getByRole("dialog")).toBeInTheDocument()
      expect(toast.success).not.toHaveBeenCalled()
    })

    it("does not announce the stop again after the viewer stopped the sharing in the dialog", async () => {
      const state = { status: { "mcp:9": adminStatus } as Record<string, unknown> }
      installApiMock([server()], {}, (url, init) => {
        if (url.endsWith("/api/connectors/mcp/9/unshare") && init?.method === "POST") {
          state.status = { "mcp:9": unshared }
          return new Response(null, { status: 204 })
        }
        if (url.endsWith("/api/connectors/status")) return jsonResponse(state.status)
        return undefined
      })
      render(<ToolsPage />)
      await waitFor(() => expect(screen.getByText(TEAM_TOOL)).toBeInTheDocument())
      fireEvent.click(screen.getByText("Slack"))
      const dialog = await screen.findByRole("dialog")
      fireEvent.click(within(dialog).getByRole("button", { name: `${STOP}action` }))
      fireEvent.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: `${STOP}action` }))

      await waitFor(() => expect(screen.getByText("tools.mcp.sharing.private")).toBeInTheDocument())
      expect(screen.queryByRole("dialog")).toBeNull()
      expect(toast.success).toHaveBeenCalledExactlyOnceWith(`${STOP}success`)
    })
  })

  it("lets the owner open the connector as before", async () => {
    installApiMock(
      [server({ user_id: 1 })],
      { "mcp:9": { shared: true, is_owner: true, needs_config: false, can_unshare: true } },
      (url) => (url.endsWith("/api/mcp/servers/9") ? jsonResponse(mcpDetail(9, "Slack")) : undefined),
    )
    await renderPage()
    await waitFor(() => expect(screen.getByText("tools.mcp.sharing.shared")).toBeInTheDocument())

    fireEvent.click(screen.getByText("Slack"))

    await waitFor(() => expect(requested("/api/mcp/servers/9")).toHaveLength(1))
    expect(screen.queryByText(`${STOP}action`)).toBeNull()
  })

  it("drops an edit request still in flight for another connector when the team card is opened", async () => {
    let finishDetail!: (response: Response) => void
    const pending = new Promise<Response>((resolve) => {
      finishDetail = resolve
    })
    installApiMock(
      [server(), server({ id: 8, user_id: 1, name: "Mine" })],
      {
        "mcp:9": adminStatus,
        "mcp:8": { shared: false, is_owner: true, needs_config: false, can_unshare: false },
      },
      (url) => (url.endsWith("/api/mcp/servers/8") ? pending : undefined),
    )
    render(<ToolsPage />)
    await waitFor(() => expect(screen.getByText("Mine")).toBeInTheDocument())
    await waitFor(() => expect(screen.getByText(TEAM_TOOL)).toBeInTheDocument())

    fireEvent.click(screen.getByText("Mine"))
    await waitFor(() => expect(requested("/api/mcp/servers/8")).toHaveLength(1))
    fireEvent.click(screen.getByText("Slack"))
    await screen.findByRole("button", { name: `${STOP}action` })

    await act(async () => {
      finishDetail(jsonResponse(mcpDetail(8, "Mine")))
      await new Promise((resolve) => setTimeout(resolve, 0))
    })

    // Only the team connector's dialog is open; the late detail did not open an editor.
    expect(screen.getAllByRole("dialog")).toHaveLength(1)
    expect(screen.getByRole("button", { name: `${STOP}action` })).toBeInTheDocument()
  })
})
