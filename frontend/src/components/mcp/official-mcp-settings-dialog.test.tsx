import React from "react"
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { toast } from "@/components/ui/sonner"

import { OfficialMcpSettingsDialog } from "./official-mcp-settings-dialog"
import type { AppIntegration } from "./types"

const apiRequestMock = vi.hoisted(() => vi.fn())
const translateMock = vi.hoisted(() => (key: string) => key)

// `api.post` is the JSON-body wrapper over `apiRequest`; the mock routes it
// through the same spy so every request is observed in one place.
vi.mock("@/lib/api-wrapper", () => ({
  apiRequest: apiRequestMock,
  api: {
    post: (url: string, data?: unknown, options?: RequestInit) =>
      apiRequestMock(url, {
        ...options,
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

const authState = vi.hoisted(() => ({
  inTeam: false,
  teamRole: null as "admin" | "member" | null,
}))
vi.mock("@/contexts/auth-context", () => ({
  useAuth: () => ({ token: "token", inTeam: authState.inTeam, teamRole: authState.teamRole }),
}))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({ t: translateMock }),
}))

vi.mock("@/components/ui/sonner", () => ({
  toast: { error: vi.fn(), success: vi.fn() },
}))

// Every render of the reference list that carries a conflict, including one
// replaced before the test can look at the document.
const referenceListRenders = vi.hoisted(
  () => [] as Array<{ resourceName: string; agents: string[] }>,
)
vi.mock("@/components/team/team-reference-conflict-dialog", async () => {
  const actual = await vi.importActual<
    typeof import("@/components/team/team-reference-conflict-dialog")
  >("@/components/team/team-reference-conflict-dialog")
  return {
    TeamReferenceConflictDialog: (
      props: React.ComponentProps<typeof actual.TeamReferenceConflictDialog>,
    ) => {
      if (props.conflict) {
        referenceListRenders.push({
          resourceName: props.resourceName,
          agents: props.conflict.references.map((reference) => reference.name),
        })
      }
      return <actual.TeamReferenceConflictDialog {...props} />
    },
  }
})

vi.mock("@/components/ui/dialog", () => ({
  Dialog: ({ open, children }: { open: boolean; children: React.ReactNode }) =>
    open ? <div role="dialog">{children}</div> : null,
  DialogContent: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  DialogTitle: ({ children }: { children: React.ReactNode }) => <h1>{children}</h1>,
}))

function app(overrides: Partial<AppIntegration> = {}): AppIntegration {
  return {
    id: "chrome",
    name: "Chrome",
    description: "Automate a Chrome browser.",
    icon: "",
    is_connected: true,
    transport: "stdio",
    auth_type: "keyless",
    ...overrides,
  } as AppIntegration
}

function renderDialog(props: Partial<React.ComponentProps<typeof OfficialMcpSettingsDialog>> = {}) {
  return render(
    <OfficialMcpSettingsDialog
      open
      onOpenChange={vi.fn()}
      app={app()}
      isGloballyConnected
      {...props}
    />,
  )
}

describe("OfficialMcpSettingsDialog connected-state actions", () => {
  beforeEach(() => {
    apiRequestMock.mockReset()
  })

  afterEach(() => {
    cleanup()
    authState.inTeam = false
  })

  it("offers only disconnect for a connected keyless app", () => {
    // canConfigure: true and it must still not show -- proving the keyless
    // gate is independent of configurability, not a side effect of the
    // connected-entry default being false somewhere.
    renderDialog({ canConfigure: true })

    // No key to manage and no editable config — the configure/manage-key
    // button must be suppressed for keyless apps.
    expect(
      screen.queryByRole("button", { name: /manageKey|configure/ }),
    ).not.toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: /disconnect/ }),
    ).toBeInTheDocument()
  })

  it("still offers manage-key for a connected api_key app", () => {
    const onManageKey = vi.fn()
    renderDialog({
      app: app({ id: "google-maps", name: "Google Maps", auth_type: "api_key" }),
      onManageKey,
    })

    const manageButton = screen.getByRole("button", { name: /manageKey/ })
    fireEvent.click(manageButton)
    expect(onManageKey).toHaveBeenCalledTimes(1)
  })

  it("offers Google Picker authorization for a connected Google Drive app", () => {
    renderDialog({
      app: app({
        id: "google-drive",
        name: "Google Drive",
        auth_type: "builtin_oauth",
        connected_account: "user@example.com",
      }),
    })

    expect(
      screen.getByRole("button", { name: "kb.dialog.cloudConnect.picker.open" }),
    ).toBeInTheDocument()
  })

  it("offers Configure for an unconnected entry the viewer may still configure", () => {
    // This is the bug's shape in the settings dialog: is_connected is false
    // (no grant was ever written for a hook-resolved connector), yet the
    // owner's personal association means the edit route would resolve.
    const onConfigure = vi.fn()
    renderDialog({
      app: app({
        is_connected: false,
        is_custom: true,
        auth_type: "mcp_oauth",
        transport: "streamable_http",
        server_id: 9,
      }),
      isGloballyConnected: false,
      canConfigure: true,
      onConfigure,
    })

    const configureButton = screen.getByRole("button", { name: "tools.mcp.dialog.configure" })
    fireEvent.click(configureButton)
    expect(onConfigure).toHaveBeenCalledTimes(1)
    // Neither element gated on isGloballyConnected renders in this shape:
    // Configure is the only door this population gets.
    expect(
      screen.queryByRole("button", { name: /disconnect|deleteService/ }),
    ).toBeNull()
    expect(screen.queryByRole("button", { name: /share|unshare/ })).toBeNull()
  })

  it("keeps sharing and disconnect on the connection gate when only Configure is unlocked", () => {
    authState.inTeam = true
    const onConfigure = vi.fn()
    renderDialog({
      app: app({
        server_id: 9,
        transport: "streamable_http",
        auth_type: "mcp_oauth",
        is_custom: true,
      }),
      isGloballyConnected: false, // the precondition this test proves against
      canConfigure: true,
      onConfigure,
    })

    // Configure appears (the new gate).
    screen.getByRole("button", { name: "tools.mcp.dialog.configure" })
    // Share does not: inTeam is true and server_id is an integer, so the only
    // thing still withholding it is isGloballyConnected being false — exactly
    // what this test exists to pin.
    expect(screen.queryByRole("button", { name: /share|unshare/ })).toBeNull()
    // Disconnect does not either -- its gate does not read inTeam at all, so
    // this holds under either harness default.
    expect(screen.queryByRole("button", { name: /disconnect|deleteService/ })).toBeNull()
  })

  it("withholds Configure for a connected entry the viewer may not configure", () => {
    renderDialog({
      app: app({ auth_type: "mcp_oauth", is_custom: true, server_id: 9 }),
      isGloballyConnected: true,
      canConfigure: false,
    })

    expect(screen.queryByRole("button", { name: "tools.mcp.dialog.configure" })).toBeNull()
    // Disconnect is unaffected -- only Configure was withheld.
    screen.getByRole("button", { name: /disconnect|deleteService/ })
  })

  it("falls back to the connection gate when no canConfigure is provided", () => {
    // The Tools page's call site: it always passes isGloballyConnected={true}
    // and never passes canConfigure at all.
    renderDialog({
      app: app({ auth_type: "api_key" }),
      isGloballyConnected: true,
    })

    screen.getByRole("button", { name: "tools.mcp.dialog.manageKey" })
  })

  it("withholds Configure when no canConfigure is provided and the connection gate is closed", () => {
    // Mirrors the fallback case above with isGloballyConnected flipped to
    // false: the omitted-prop shape must read the connection gate rather
    // than defaulting Configure on regardless of it.
    renderDialog({
      app: app({ auth_type: "mcp_oauth" }),
      isGloballyConnected: false,
    })

    expect(screen.queryByRole("button", { name: "tools.mcp.dialog.configure" })).toBeNull()
  })

  it("withholds Configure for a non-owned team tool even when configurable", () => {
    renderDialog({
      app: app({
        auth_type: "mcp_oauth",
        is_custom: true,
        server_id: 9,
        shared: true,
        is_owner: false,
      }),
      isGloballyConnected: true,
      canConfigure: true,
    })

    expect(screen.queryByRole("button", { name: "tools.mcp.dialog.configure" })).toBeNull()
  })

  it("shows the ownership badge for an unconnected entry that carries a sharing status (#1623)", () => {
    authState.inTeam = true
    renderDialog({
      app: app({
        auth_type: "mcp_oauth",
        is_custom: true,
        server_id: 9,
        shared: true,
        is_owner: false,
        needs_config: false,
      }),
      isGloballyConnected: false,
    })

    expect(screen.getByText("tools.mcp.sharing.teamTool")).toBeInTheDocument()
  })

  it("withholds the ownership badge for an entry with no sharing status (#1623)", () => {
    authState.inTeam = true
    // The Tools page's hand-built shape: a server_id, isGloballyConnected
    // true, and no shared/is_owner/needs_config at all.
    renderDialog({
      app: app({ auth_type: "builtin_oauth", server_id: 9 }),
      isGloballyConnected: true,
    })

    // Anchor: proves the dialog actually rendered its content, so the three
    // negatives below aren't trivially satisfied by an empty document (the
    // component's own `if (!app) return null` is the failure mode this
    // guards against).
    expect(screen.getByText("Chrome")).toBeInTheDocument()
    expect(screen.queryByText("tools.mcp.sharing.private")).toBeNull()
    expect(screen.queryByText("tools.mcp.sharing.shared")).toBeNull()
    expect(screen.queryByText("tools.mcp.sharing.teamTool")).toBeNull()
  })

  it("withholds the ownership badge for a team entry with no connector id (#1623)", () => {
    authState.inTeam = true
    // A well-formed sharing triple, but no server_id at all -- the factory
    // default carries none -- so the badge must stay withheld regardless of
    // shared/is_owner/needs_config.
    renderDialog({
      app: app({ auth_type: "mcp_oauth", shared: true, is_owner: false, needs_config: false }),
      isGloballyConnected: true,
    })

    // Anchor: proves the dialog actually rendered its content before the
    // three negatives below are checked.
    expect(screen.getByText("Chrome")).toBeInTheDocument()
    expect(screen.queryByText("tools.mcp.sharing.private")).toBeNull()
    expect(screen.queryByText("tools.mcp.sharing.shared")).toBeNull()
    expect(screen.queryByText("tools.mcp.sharing.teamTool")).toBeNull()
  })
})

describe("OfficialMcpSettingsDialog connect trigger", () => {
  beforeEach(() => {
    apiRequestMock.mockReset()
  })

  afterEach(() => {
    cleanup()
  })

  it("fires onConnectStart once and shows a pending state while connecting", () => {
    const onConnectStart = vi.fn()
    const { rerender } = renderDialog({
      app: app({ is_connected: false }),
      isGloballyConnected: false,
      onConnectStart,
    })

    const connectButton = screen.getByRole("button", { name: /dialog\.connect$/ })
    fireEvent.click(connectButton)
    expect(onConnectStart).toHaveBeenCalledTimes(1)

    // Parent flips isConnecting while its POST is in flight: the trigger
    // must disable (rapid double-clicks fired overlapping requests before)
    // and show the pending label — the catalog card spinner is hidden
    // behind this dialog, so this is the flow's only visible feedback.
    rerender(
      <OfficialMcpSettingsDialog
        open
        onOpenChange={vi.fn()}
        app={app({ is_connected: false })}
        isGloballyConnected={false}
        onConnectStart={onConnectStart}
        isConnecting
      />,
    )

    const pendingButton = screen.getByRole("button", { name: /connecting/ })
    expect(pendingButton).toBeDisabled()
    fireEvent.click(pendingButton)
    expect(onConnectStart).toHaveBeenCalledTimes(1)
  })
})

describe("OfficialMcpSettingsDialog team sharing toggle", () => {
  // A connected, custom MCP connector the viewer owns, the shape the sharing
  // buttons are rendered for.
  function ownedConnector(shared: boolean) {
    return app({
      server_id: 9,
      transport: "streamable_http",
      auth_type: "mcp_oauth",
      is_custom: true,
      shared,
      is_owner: true,
    })
  }

  beforeEach(() => {
    apiRequestMock.mockReset()
    vi.mocked(toast.error).mockReset()
    authState.inTeam = true
  })

  afterEach(() => {
    cleanup()
    authState.inTeam = false
    authState.teamRole = null
  })

  it("does not offer Make personal to a team member who owns a team connector", () => {
    authState.teamRole = "member"
    renderDialog({ app: ownedConnector(true) })

    expect(screen.queryByRole("button", { name: "tools.mcp.sharing.unshare" })).toBeNull()
  })

  it("still offers Make team to a team member who owns a personal connector", () => {
    authState.teamRole = "member"
    renderDialog({ app: ownedConnector(false) })

    expect(screen.getByRole("button", { name: "tools.mcp.sharing.share" })).toBeInTheDocument()
  })

  it("offers Make personal to a team admin and posts the unshare without a body", async () => {
    authState.teamRole = "admin"
    apiRequestMock.mockResolvedValue(new Response(null, { status: 403 }))
    renderDialog({ app: ownedConnector(true) })

    fireEvent.click(screen.getByRole("button", { name: "tools.mcp.sharing.unshare" }))

    await vi.waitFor(() => expect(apiRequestMock).toHaveBeenCalled())
    expect(apiRequestMock).toHaveBeenCalledWith(
      "http://api.local/api/connectors/mcp/9/unshare",
      { method: "POST" },
    )
  })

  describe.each([
    {
      name: "409 with a reference list opens the list",
      status: 409,
      body: {
        detail: {
          code: "team_agents_still_reference",
          message: "connector still used by a team agent",
          references: [
            { id: 12, name: "Support Helper", status: "published", visibility: "team", origin: null },
          ],
          has_hidden_references: false,
        },
      },
      toastKey: null,
      listOpen: true,
    },
    {
      name: "403 with the legacy reference string keeps the in-use message",
      status: 403,
      body: { detail: "connector still used by a team agent" },
      toastKey: "tools.mcp.sharing.stillUsedByAgent",
      listOpen: false,
    },
    {
      name: "any other 403 explains the admin-only rule",
      status: 403,
      body: { detail: "Team admin required" },
      toastKey: "tools.mcp.sharing.onlyAdminMakePersonal",
      listOpen: false,
    },
    {
      name: "a 403 without a readable body explains the admin-only rule",
      status: 403,
      body: undefined,
      toastKey: "tools.mcp.sharing.onlyAdminMakePersonal",
      listOpen: false,
    },
    {
      name: "a 500 keeps the generic failure message",
      status: 500,
      body: { detail: "boom" },
      toastKey: "tools.mcp.alerts.saveFailed",
      listOpen: false,
    },
    {
      name: "a 409 with a string detail keeps the generic failure message",
      status: 409,
      body: { detail: "busy" },
      toastKey: "tools.mcp.alerts.saveFailed",
      listOpen: false,
    },
  ])("when unshare is refused", ({ name, status, body, toastKey, listOpen }) => {
    it(name, async () => {
      authState.teamRole = "admin"
      // Only the unshare POST gets the refusal; the usage list the dialog
      // requests on open is answered separately.
      apiRequestMock.mockImplementation((_url: string, init?: RequestInit) =>
        Promise.resolve(
          init?.method === "POST"
            ? new Response(body === undefined ? null : JSON.stringify(body), { status })
            : new Response(null, { status: 500 }),
        ),
      )
      renderDialog({ app: ownedConnector(true) })

      fireEvent.click(screen.getByRole("button", { name: "tools.mcp.sharing.unshare" }))

      if (listOpen) {
        expect(await screen.findByRole("link", { name: "Support Helper" })).toHaveAttribute(
          "href",
          "/build/12",
        )
        expect(toast.error).not.toHaveBeenCalled()
      } else {
        await vi.waitFor(() => expect(toast.error).toHaveBeenCalledWith(toastKey))
        expect(screen.queryByRole("alertdialog")).toBeNull()
      }
    })
  })

  describe("a reference refusal that arrives after the dialog moved on", () => {
    // Two team connectors the viewer owns. Each test renders the dialog the
    // way the connector picker does (open={!!selected} app={selected}) or the
    // way the Tools page does (open toggled, app kept), and rerenders the
    // same instance to close it or switch it to another connector.
    function teamConnector(id: string, name: string, serverId: number) {
      return app({
        id,
        name,
        server_id: serverId,
        transport: "streamable_http",
        auth_type: "mcp_oauth",
        is_custom: true,
        shared: true,
        is_owner: true,
      })
    }
    const connectorA = teamConnector("conn-a", "ConnA", 9)

    const refusalForA = {
      detail: {
        code: "team_agents_still_reference",
        message: "connector still used by a team agent",
        references: [
          { id: 21, name: "Agent of A", status: "published", visibility: "team", origin: null },
        ],
        has_hidden_references: false,
      },
    }

    // The dialog also asks who uses a shared connector when it opens; that
    // request gets an empty list, and any other request is rejected.
    function answerUsageOrReject(url: string) {
      return url.endsWith("/usage")
        ? Promise.resolve(
            new Response(JSON.stringify({ references: [], has_hidden_references: false }), {
              status: 200,
            }),
          )
        : Promise.reject(new Error(`Unexpected request: ${url}`))
    }

    function unshareCalls() {
      return apiRequestMock.mock.calls.filter(([url]) => String(url).endsWith("/unshare"))
    }

    // Holds the unshare POST open until the returned function answers it with
    // the refusal for connector A.
    function holdUnshare() {
      let answer!: (response: Response) => void
      const pending = new Promise<Response>((resolve) => {
        answer = resolve
      })
      apiRequestMock.mockImplementation((url: string) =>
        url.endsWith("/unshare") ? pending : answerUsageOrReject(url),
      )
      return async () => {
        await act(async () => {
          answer(new Response(JSON.stringify(refusalForA), { status: 409 }))
          // A macrotask runs only after every queued microtask, so the
          // handler's body read and classification have finished here.
          await new Promise((resolve) => setTimeout(resolve, 0))
        })
      }
    }

    // A refusal for connector A naming the given agents, ids from 31 upward.
    function refusalNaming(...agents: string[]) {
      return {
        detail: {
          ...refusalForA.detail,
          references: agents.map((name, index) => ({
            id: 31 + index,
            name,
            status: "published",
            visibility: "team",
            origin: null,
          })),
        },
      }
    }

    // Holds every unshare POST open. answer(n, refusal) answers the n-th POST
    // (counting from 0) with that refusal, in whatever order the test picks.
    function holdEachUnshare() {
      const answers: Array<(response: Response) => void> = []
      apiRequestMock.mockImplementation((url: string) =>
        url.endsWith("/unshare")
          ? new Promise<Response>((resolve) => {
              answers.push(resolve)
            })
          : answerUsageOrReject(url),
      )
      return async (index: number, refusal: object) => {
        await act(async () => {
          answers[index](new Response(JSON.stringify(refusal), { status: 409 }))
          await new Promise((resolve) => setTimeout(resolve, 0))
        })
      }
    }

    function show(target: AppIntegration | null, open = target !== null) {
      return (
        <OfficialMcpSettingsDialog
          open={open}
          onOpenChange={vi.fn()}
          app={target}
          isGloballyConnected
        />
      )
    }

    async function clickUnshare() {
      fireEvent.click(screen.getByRole("button", { name: "tools.mcp.sharing.unshare" }))
      await vi.waitFor(() =>
        expect(apiRequestMock).toHaveBeenCalledWith(
          "http://api.local/api/connectors/mcp/9/unshare",
          { method: "POST" },
        ),
      )
    }

    beforeEach(() => {
      authState.teamRole = "admin"
      referenceListRenders.length = 0
    })

    it.each([
      ["another connector", teamConnector("conn-b", "ConnB", 10)],
      ["another connection of the same app", teamConnector("conn-a", "ConnB", 10)],
      // Same server as A, different connector id: only the id tells them apart.
      ["a connector that shares A's server", teamConnector("conn-x", "ConnX", 9)],
    ])(
      "drops it when the picker closed A and opened %s before the answer",
      async (_label, connectorB) => {
        const answerA = holdUnshare()
        const { rerender } = render(show(connectorA))
        await clickUnshare()

        rerender(show(null))
        rerender(show(connectorB))
        await answerA()

        expect(screen.getByRole("heading", { name: connectorB.name })).toBeInTheDocument()
        expect(screen.queryByRole("alertdialog")).toBeNull()
        expect(screen.queryByText("Agent of A")).toBeNull()
        expect(toast.error).not.toHaveBeenCalled()
      },
    )

    it("drops it when the picker had closed A, so opening B later shows nothing", async () => {
      const answerA = holdUnshare()
      const { rerender } = render(show(connectorA))
      await clickUnshare()

      rerender(show(null))
      await answerA()
      rerender(show(teamConnector("conn-b", "ConnB", 10)))

      expect(screen.getByRole("heading", { name: "ConnB" })).toBeInTheDocument()
      expect(screen.queryByRole("alertdialog")).toBeNull()
      // Not even for one render: a stored refusal would be drawn when B opens.
      expect(referenceListRenders).toEqual([])
    })

    it("drops it when the Tools page closed the dialog but kept A", async () => {
      const answerA = holdUnshare()
      const { rerender } = render(show(connectorA))
      await clickUnshare()

      rerender(show(connectorA, false))
      await answerA()

      expect(screen.queryByRole("dialog")).toBeNull()
      expect(screen.queryByRole("alertdialog")).toBeNull()
      expect(screen.queryByText("Agent of A")).toBeNull()
    })

    it("keeps the newer list when A was closed and reopened and the older answer comes last", async () => {
      const answer = holdEachUnshare()
      const { rerender } = render(show(connectorA))
      await clickUnshare()
      rerender(show(null))
      rerender(show(connectorA))
      await clickUnshare()
      expect(unshareCalls()).toHaveLength(2)

      await answer(1, refusalNaming("Agent X"))
      expect(await screen.findByRole("link", { name: "Agent X" })).toBeInTheDocument()
      await answer(0, refusalNaming("Agent X", "Agent Y"))

      expect(screen.getByRole("link", { name: "Agent X" })).toBeInTheDocument()
      expect(screen.queryByText("Agent Y")).toBeNull()
      // Not even for one render: the older list never replaced the newer one.
      expect(referenceListRenders.length).toBeGreaterThan(0)
      expect(
        referenceListRenders.every(
          (render) => render.resourceName === "ConnA" && render.agents.join() === "Agent X",
        ),
      ).toBe(true)
      expect(toast.error).not.toHaveBeenCalled()
    })

    it("keeps the newer list when one dialog sent two requests and the older answer comes last", async () => {
      const answer = holdEachUnshare()
      render(show(connectorA))
      await clickUnshare()
      await clickUnshare()
      expect(unshareCalls()).toHaveLength(2)

      await answer(1, refusalNaming("Agent X"))
      expect(await screen.findByRole("link", { name: "Agent X" })).toBeInTheDocument()
      await answer(0, refusalNaming("Agent X", "Agent Y"))

      expect(screen.getByRole("link", { name: "Agent X" })).toBeInTheDocument()
      expect(screen.queryByText("Agent Y")).toBeNull()
      expect(referenceListRenders.length).toBeGreaterThan(0)
      expect(
        referenceListRenders.every(
          (render) => render.resourceName === "ConnA" && render.agents.join() === "Agent X",
        ),
      ).toBe(true)
      expect(toast.error).not.toHaveBeenCalled()
    })

    it("drops it when A was closed and reopened before the only answer", async () => {
      const answerA = holdUnshare()
      const { rerender } = render(show(connectorA))
      await clickUnshare()

      rerender(show(null))
      rerender(show(connectorA))
      await answerA()

      expect(screen.getByRole("heading", { name: "ConnA" })).toBeInTheDocument()
      expect(screen.queryByRole("alertdialog")).toBeNull()
      expect(referenceListRenders).toEqual([])
      expect(toast.error).not.toHaveBeenCalled()
    })

    it.each([
      [
        "the picker closes A and opens B",
        (rerender: (ui: React.ReactElement) => void) => {
          rerender(show(null))
          rerender(show(teamConnector("conn-b", "ConnB", 10)))
        },
        "ConnB",
      ],
      [
        "the Tools page closes the dialog but keeps A",
        (rerender: (ui: React.ReactElement) => void) => {
          rerender(show(connectorA, false))
        },
        null,
      ],
      [
        "the dialog switches straight to another connection of the same app",
        (rerender: (ui: React.ReactElement) => void) => {
          rerender(show(teamConnector("conn-a", "ConnA2", 10)))
        },
        "ConnA2",
      ],
    ])("clears a list it showed once %s", async (_label, moveOn, heading) => {
      const answerA = holdUnshare()
      const { rerender } = render(show(connectorA))
      await clickUnshare()
      await answerA()

      expect(await screen.findByRole("link", { name: "Agent of A" })).toBeInTheDocument()
      expect(referenceListRenders.at(-1)).toEqual({
        resourceName: "ConnA",
        agents: ["Agent of A"],
      })

      moveOn(rerender)

      if (heading) {
        expect(screen.getByRole("heading", { name: heading })).toBeInTheDocument()
      } else {
        expect(screen.queryByRole("dialog")).toBeNull()
      }
      expect(screen.queryByRole("alertdialog")).toBeNull()
      expect(screen.queryByText("Agent of A")).toBeNull()
      // No frame of the list was titled after anything but the connector
      // that sent the request.
      expect(referenceListRenders.every((render) => render.resourceName === "ConnA")).toBe(true)
    })

    const DETACH_BUTTON = "teamReferences.detachAndMakePersonal"

    async function clickDetach(expectedCalls: number) {
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      await vi.waitFor(() => expect(unshareCalls()).toHaveLength(expectedCalls))
    }

    it("sends the confirmation for the connector the list was refused for", async () => {
      const answer = holdEachUnshare()
      const { rerender } = render(show(connectorA))
      await clickUnshare()
      await answer(0, refusalNaming("Agent X"))
      // The page passes a new object for the same connector while the list is
      // open; the confirmation still goes to the connector that was refused.
      rerender(show({ ...connectorA, transport: "custom_api" }))
      expect(screen.getByRole("link", { name: "Agent X" })).toBeInTheDocument()

      await clickDetach(2)
      expect(unshareCalls()[1][0]).toBe("http://api.local/api/connectors/mcp/9/unshare")
      expect(JSON.parse(unshareCalls()[1][1].body)).toEqual({ detach_agent_ids: [31] })
    })

    it("does not keep the button disabled after A was closed during a removal", async () => {
      const answer = holdEachUnshare()
      const { rerender } = render(show(connectorA))
      await clickUnshare()
      await answer(0, refusalNaming("Agent X"))
      await clickDetach(2)
      expect(screen.getByRole("button", { name: DETACH_BUTTON })).toBeDisabled()

      rerender(show(null))
      rerender(show(connectorA))
      await clickUnshare()
      await answer(2, refusalNaming("Agent X"))

      expect(screen.getByRole("button", { name: DETACH_BUTTON })).toBeEnabled()
    })

    it("keeps the button disabled when an older removal answers during a newer one", async () => {
      const answer = holdEachUnshare()
      const { rerender } = render(show(connectorA))
      await clickUnshare()
      await answer(0, refusalNaming("Agent X"))
      await clickDetach(2)

      rerender(show(null))
      rerender(show(connectorA))
      await clickUnshare()
      await answer(2, refusalNaming("Agent X"))
      await clickDetach(4)

      await answer(1, refusalNaming("Agent X", "Agent Y"))

      expect(screen.getByRole("button", { name: DETACH_BUTTON })).toBeDisabled()
      expect(screen.queryByText("Agent Y")).toBeNull()
    })

    it("does not request the usage list again for a superseded answer", async () => {
      const usageCalls = () =>
        apiRequestMock.mock.calls.filter(([url]) => String(url).endsWith("/usage"))
      const answer = holdEachUnshare()
      const { rerender } = render(show(connectorA))
      await clickUnshare()
      await answer(0, refusalNaming("Agent X"))
      await clickDetach(2)
      rerender(show(null))
      rerender(show(teamConnector("conn-b", "ConnB", 10)))
      const before = usageCalls().length

      await answer(1, refusalNaming("Agent X"))

      expect(usageCalls()).toHaveLength(before)
      expect(usageCalls().at(-1)![0]).toBe("http://api.local/api/connectors/mcp/10/usage")
    })
  })

  describe("remove from agents and make personal", () => {
    const UNSHARE_URL = "http://api.local/api/connectors/mcp/9/unshare"
    const DETACH_BUTTON = "teamReferences.detachAndMakePersonal"

    function ref(id: number, name: string) {
      return { id, name, status: "draft", visibility: "team", origin: null }
    }

    function conflictResponse(
      references: ReturnType<typeof ref>[],
      extra: Record<string, unknown> = {},
    ) {
      return new Response(
        JSON.stringify({
          detail: {
            code: "team_agents_still_reference",
            message: "connector still used by a team agent",
            references,
            has_hidden_references: false,
            ...extra,
          },
        }),
        { status: 409 },
      )
    }

    // Answers each POST to the unshare route from `posts`, in order, and every
    // other request with an unrelated empty answer, so the replies do not depend
    // on what else the dialog requests.
    function routeRequests(posts: Array<Response | Promise<Response>>) {
      const queue = [...posts]
      apiRequestMock.mockImplementation((url: string, init?: { method?: string }) => {
        if (url === UNSHARE_URL && init?.method === "POST") {
          const next = queue.shift()
          if (!next) throw new Error("Unexpected extra unshare request")
          return Promise.resolve(next)
        }
        const method = init?.method ?? "GET"
        if (method === "GET" && url.endsWith("/usage")) {
          return Promise.resolve(new Response("{}", { status: 200 }))
        }
        throw new Error("Unhandled apiRequest: " + method + " " + url)
      })
    }

    function unshareCalls() {
      return apiRequestMock.mock.calls.filter(
        ([url, init]) => url === UNSHARE_URL && init?.method === "POST",
      )
    }

    async function openList(next: Array<Response | Promise<Response>> = []) {
      authState.teamRole = "admin"
      const onSuccess = vi.fn()
      const onOpenChange = vi.fn()
      routeRequests([conflictResponse([ref(12, "A"), ref(15, "B")]), ...next])
      renderDialog({ app: ownedConnector(true), onSuccess, onOpenChange })
      fireEvent.click(screen.getByRole("button", { name: "tools.mcp.sharing.unshare" }))
      await screen.findByRole("link", { name: "A" })
      return { onSuccess, onOpenChange }
    }

    it("sends the listed agent ids as the request body", async () => {
      await openList([new Response(null, { status: 204 })])
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      await vi.waitFor(() => expect(unshareCalls()).toHaveLength(2))
      const [first, second] = unshareCalls()
      expect(first[1]).toEqual({ method: "POST" })
      expect(second[1].method).toBe("POST")
      expect(JSON.parse(second[1].body)).toEqual({ detach_agent_ids: [12, 15] })
    })

    it("closes the list and reports success when the server answers 204", async () => {
      const { onSuccess, onOpenChange } = await openList([new Response(null, { status: 204 })])
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      await vi.waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())
      expect(toast.success).toHaveBeenCalledWith("tools.mcp.sharing.private")
      expect(onSuccess).toHaveBeenCalledTimes(1)
      expect(onOpenChange).toHaveBeenCalledWith(false)
    })

    it("swaps in the new list on a changed conflict without re-sending, then sends the new ids", async () => {
      await openList([
        new Response(
          JSON.stringify({
            detail: {
              code: "team_agent_references_changed",
              message: "changed",
              references: [ref(12, "A"), ref(15, "B"), ref(40, "C")],
              has_hidden_references: false,
            },
          }),
          { status: 409 },
        ),
        new Response(null, { status: 204 }),
      ])
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      expect(await screen.findByRole("link", { name: "C" })).toBeInTheDocument()
      expect(screen.getByText("teamReferences.changedNotice")).toBeInTheDocument()
      expect(unshareCalls()).toHaveLength(2)
      expect(screen.getByRole("button", { name: DETACH_BUTTON })).toBeEnabled()

      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      await vi.waitFor(() => expect(unshareCalls()).toHaveLength(3))
      expect(JSON.parse(unshareCalls()[2][1].body)).toEqual({
        detach_agent_ids: [12, 15, 40],
      })
    })

    it("removes the button when a same-named connector appears", async () => {
      await openList([
        conflictResponse([ref(12, "A")], {
          same_name_connectors: [{ type: "mcp", id: 7, name: "records_mcp" }],
        }),
      ])
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      expect(await screen.findByText(/teamReferences.sameNameNotice/)).toBeInTheDocument()
      expect(screen.queryByRole("button", { name: DETACH_BUTTON })).toBeNull()
      expect(unshareCalls()).toHaveLength(2)
    })

    it("disables the button while the request is in flight and sends it only once", async () => {
      await openList([new Promise<Response>(() => {})])
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      await vi.waitFor(() => expect(unshareCalls()).toHaveLength(2))
      await vi.waitFor(() => expect(screen.getByRole("button", { name: DETACH_BUTTON })).toBeDisabled())

      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      expect(unshareCalls()).toHaveLength(2)
    })

    it.each([
      ["legacy 403 string", 403, { detail: "connector still used by a team agent" }, "tools.mcp.sharing.stillUsedByAgent"],
      ["other 403", 403, { detail: "Team admin required" }, "tools.mcp.sharing.onlyAdminMakePersonal"],
      ["500", 500, { detail: "boom" }, "tools.mcp.alerts.saveFailed"],
      ["409 with a string detail", 409, { detail: "busy" }, "tools.mcp.alerts.saveFailed"],
    ])("keeps the list open and shows the page error for a %s", async (_name, status, body, toastKey) => {
      const { onSuccess } = await openList([new Response(JSON.stringify(body), { status })])
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      await vi.waitFor(() => expect(toast.error).toHaveBeenCalledWith(toastKey))
      expect(screen.getByRole("alertdialog")).toBeInTheDocument()
      expect(screen.getByRole("button", { name: DETACH_BUTTON })).toBeEnabled()
      expect(onSuccess).not.toHaveBeenCalled()
    })

    // One usage request when the dialog opens and one for the refusal that
    // opens the list; `added` is what the removal's own answer adds.
    it.each([
      ["a changed list", () => conflictResponse([ref(12, "A")], { code: "team_agent_references_changed" }), 1],
      ["a failed removal", () => new Response(JSON.stringify({ detail: "boom" }), { status: 500 }), 1],
      ["a request that never reached the server", () => Promise.reject(new Error("offline")), 1],
      ["a success", () => new Response(null, { status: 204 }), 0],
    ])("requests the usage list again as needed after %s", async (_name, reply, added) => {
      const usageUrls = () =>
        apiRequestMock.mock.calls.map(([url]) => String(url)).filter((url) => url.endsWith("/usage"))
      let answer!: (response: Response | Promise<Response>) => void
      const { onSuccess } = await openList([
        new Promise<Response>((resolve) => {
          answer = resolve
        }),
      ])
      await vi.waitFor(() => expect(usageUrls()).toHaveLength(2))
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      await vi.waitFor(() => expect(unshareCalls()).toHaveLength(2))

      await act(async () => {
        answer(reply())
        await new Promise((resolve) => setTimeout(resolve, 0))
      })

      expect(usageUrls()).toEqual(
        Array(2 + added).fill("http://api.local/api/connectors/mcp/9/usage"),
      )
      expect(onSuccess).toHaveBeenCalledTimes(added === 0 ? 1 : 0)
    })
  })

  it("shows the share-consequence note beside Make team only for a personal connector", () => {
    authState.teamRole = "admin"
    const { unmount } = renderDialog({ app: ownedConnector(false) })
    expect(screen.getByText("teamReferences.shareHint")).toBeInTheDocument()
    unmount()

    renderDialog({ app: ownedConnector(true) })
    expect(screen.queryByText("teamReferences.shareHint")).toBeNull()
  })

  describe("team usage section", () => {
    function usageCalls() {
      return apiRequestMock.mock.calls.filter(([url]) => String(url).endsWith("/usage"))
    }

    beforeEach(() => {
      apiRequestMock.mockResolvedValue({
        status: 200,
        json: () => Promise.resolve({ references: [], has_hidden_references: false }),
      })
    })

    it("requests and renders for a connector shared with the viewer's team", async () => {
      authState.inTeam = true
      renderDialog({
        app: app({ auth_type: "mcp_oauth", is_custom: true, server_id: 9, shared: true, is_owner: false }),
      })
      expect(await screen.findByTestId("team-resource-usage")).toBeInTheDocument()
      expect(await screen.findByText("teamReferences.usage.none")).toBeInTheDocument()
      expect(usageCalls().map(([url]) => url)).toEqual([
        "http://api.local/api/connectors/mcp/9/usage",
      ])
    })

    it("uses the custom_api type for a custom API connector", async () => {
      authState.inTeam = true
      renderDialog({
        app: app({ transport: "custom_api", server_id: 4, shared: true, is_owner: true }),
      })
      await screen.findByTestId("team-resource-usage")
      expect(await screen.findByText("teamReferences.usage.none")).toBeInTheDocument()
      expect(usageCalls().map(([url]) => url)).toEqual([
        "http://api.local/api/connectors/custom_api/4/usage",
      ])
    })

    it("neither requests nor renders for a personal connector", () => {
      authState.inTeam = true
      renderDialog({ app: app({ server_id: 9, shared: false, is_owner: true }) })
      expect(screen.queryByTestId("team-resource-usage")).toBeNull()
      expect(usageCalls()).toHaveLength(0)
    })

    it("neither requests nor renders outside a team", () => {
      authState.inTeam = false
      renderDialog({ app: app({ server_id: 9, shared: true, is_owner: true }) })
      expect(screen.queryByTestId("team-resource-usage")).toBeNull()
      expect(usageCalls()).toHaveLength(0)
    })

    it("neither requests nor renders without a connector id", () => {
      authState.inTeam = true
      renderDialog({ app: app({ shared: true, is_owner: true }) })
      expect(screen.queryByTestId("team-resource-usage")).toBeNull()
      expect(usageCalls()).toHaveLength(0)
    })
  })
})

describe("OfficialMcpSettingsDialog stop sharing", () => {
  const UNSHARE_URL = "http://api.local/api/connectors/mcp/9/unshare"
  const USAGE_URL = "http://api.local/api/connectors/mcp/9/usage"
  const STOP = "tools.mcp.sharing.stop."
  const UNSHARE = "tools.mcp.sharing.unshare"
  const DETACH = `${STOP}detachAction`
  const DETACH_PERSONAL = "teamReferences.detachAndMakePersonal"
  const DELETE = `${STOP}deleteAction`

  function teamConnector(overrides: Partial<AppIntegration> = {}) {
    return app({
      id: "slack",
      name: "Slack",
      server_id: 9,
      transport: "streamable_http",
      auth_type: "mcp_oauth",
      is_custom: true,
      shared: true,
      is_owner: false,
      can_unshare: true,
      ...overrides,
    })
  }

  function ref(id: number, name: string) {
    return { id, name, status: "draft", visibility: "team", origin: null }
  }

  function refusal(code: string, references = [ref(12, "Agent A")]) {
    return new Response(
      JSON.stringify({
        detail: { code, message: "refused", references, has_hidden_references: false },
      }),
      { status: 409 },
    )
  }

  function wouldBeDeleted() {
    return new Response(
      JSON.stringify({ detail: { code: "connector_would_be_deleted", message: "refused" } }),
      { status: 409 },
    )
  }

  // Answers each POST to the unshare route from `posts` in order, the usage
  // list with an empty answer, and rejects everything else.
  function routeRequests(posts: Array<Response | Promise<Response> | Error>) {
    const queue = [...posts]
    apiRequestMock.mockImplementation((url: string, init?: { method?: string }) => {
      if (url === UNSHARE_URL && init?.method === "POST") {
        const next = queue.shift()
        if (!next) throw new Error("Unexpected extra unshare request")
        return next instanceof Error ? Promise.reject(next) : Promise.resolve(next)
      }
      if (url.endsWith("/usage")) return Promise.resolve(new Response("{}", { status: 200 }))
      throw new Error(`Unhandled apiRequest: ${init?.method ?? "GET"} ${url}`)
    })
  }

  function unshareCalls() {
    return apiRequestMock.mock.calls.filter(
      ([url, init]) => url === UNSHARE_URL && init?.method === "POST",
    )
  }

  function usageCalls() {
    return apiRequestMock.mock.calls.filter(([url]) => url === USAGE_URL)
  }

  function bodies() {
    return unshareCalls().map(([, init]) => (init.body ? JSON.parse(init.body) : undefined))
  }

  function sub() {
    return screen.getByRole("alertdialog")
  }

  beforeEach(() => {
    apiRequestMock.mockReset()
    vi.mocked(toast.error).mockReset()
    vi.mocked(toast.success).mockReset()
    authState.inTeam = true
    authState.teamRole = "admin"
  })

  afterEach(() => {
    cleanup()
    authState.inTeam = false
    authState.teamRole = null
  })

  describe("which button is offered", () => {
    const roles = ["admin", "member", null] as const
    const flags = [true, false, undefined, "yes"] as const
    const owners = [true, false, undefined] as const

    const cases = roles.flatMap((role) =>
      flags.flatMap((flag) => owners.map((isOwner) => ({ role, flag, isOwner }))),
    )

    it.each(cases)(
      "role $role, can_unshare $flag, is_owner $isOwner",
      ({ role, flag, isOwner }) => {
        authState.teamRole = role
        routeRequests([])
        renderDialog({
          app: teamConnector({
            is_owner: isOwner,
            can_unshare: flag as boolean | undefined,
          }),
        })

        const stated = typeof flag === "boolean" ? flag : undefined
        const allowed = stated ?? (isOwner === true && role === "admin")
        const name = isOwner === true ? UNSHARE : `${STOP}action`
        const other = isOwner === true ? `${STOP}action` : UNSHARE
        if (allowed) {
          expect(screen.getByRole("button", { name })).toBeInTheDocument()
        } else {
          expect(screen.queryByRole("button", { name })).toBeNull()
        }
        expect(screen.queryByRole("button", { name: other })).toBeNull()
      },
    )

    it("offers neither button for a connector that is not shared", () => {
      routeRequests([])
      renderDialog({ app: teamConnector({ shared: false, is_owner: true, can_unshare: true }) })
      expect(screen.queryByRole("button", { name: UNSHARE })).toBeNull()
      expect(screen.queryByRole("button", { name: `${STOP}action` })).toBeNull()
    })

    it("keeps the owner's button behind the connection gate but not the non-owner's", () => {
      routeRequests([])
      const { unmount } = renderDialog({
        app: teamConnector({ is_owner: true }),
        isGloballyConnected: false,
      })
      expect(screen.queryByRole("button", { name: UNSHARE })).toBeNull()
      unmount()

      renderDialog({ app: teamConnector({ is_connected: false }), isGloballyConnected: false })
      expect(screen.getByRole("button", { name: `${STOP}action` })).toBeInTheDocument()
      // Signing in stays available next to it for a connector the viewer has not signed in to.
      expect(screen.getByRole("button", { name: "tools.mcp.dialog.connect" })).toBeInTheDocument()
    })

    it("offers a non-owner nothing else when the connector is open from the Tools page", () => {
      routeRequests([])
      renderDialog({
        app: teamConnector({ id: "google-drive", picker_configured: true }),
        canConfigure: true,
      })
      expect(screen.getAllByRole("button").map((button) => button.textContent?.trim())).toEqual([
        `${STOP}action`,
      ])
    })

  })

  describe("confirming and cancelling", () => {
    it("asks first and sends nothing when the confirmation is cancelled", async () => {
      routeRequests([])
      renderDialog({ app: teamConnector() })
      fireEvent.click(screen.getByRole("button", { name: `${STOP}action` }))

      expect(within(sub()).getByText(`${STOP}title`)).toBeInTheDocument()
      expect(within(sub()).getByText(`${STOP}body`)).toBeInTheDocument()
      expect(within(sub()).getByText(`${STOP}keyNotice`)).toBeInTheDocument()
      expect(within(sub()).getByText(`${STOP}signInNotice`)).toBeInTheDocument()
      expect(unshareCalls()).toHaveLength(0)

      fireEvent.click(within(sub()).getByRole("button", { name: "common.cancel" }))
      await vi.waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())
      expect(unshareCalls()).toHaveLength(0)
    })

    it("sends nothing when the delete confirmation is cancelled", async () => {
      routeRequests([wouldBeDeleted()])
      renderDialog({ app: teamConnector() })
      fireEvent.click(screen.getByRole("button", { name: `${STOP}action` }))
      fireEvent.click(within(sub()).getByRole("button", { name: `${STOP}action` }))
      await screen.findByRole("button", { name: DELETE })
      expect(within(sub()).getByText(`${STOP}deleteTitle`)).toBeInTheDocument()
      expect(within(sub()).getByText(`${STOP}deleteBody`)).toBeInTheDocument()

      fireEvent.click(within(sub()).getByRole("button", { name: "common.cancel" }))
      await vi.waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())
      expect(unshareCalls()).toHaveLength(1)
    })

    it("closes the agent list without a request", async () => {
      routeRequests([refusal("team_agents_still_reference")])
      renderDialog({ app: teamConnector() })
      fireEvent.click(screen.getByRole("button", { name: `${STOP}action` }))
      fireEvent.click(within(sub()).getByRole("button", { name: `${STOP}action` }))
      await screen.findByRole("link", { name: "Agent A" })
      expect(within(sub()).getByText(`${STOP}keyNotice`)).toBeInTheDocument()

      fireEvent.click(within(sub()).getByRole("button", { name: "teamReferences.close" }))
      await vi.waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())
      expect(unshareCalls()).toHaveLength(1)
    })
  })

  describe("the request body", () => {
    it("never asks for deletion before the delete confirmation, and keeps the agent ids through it", async () => {
      routeRequests([
        refusal("team_agents_still_reference", [ref(12, "Agent A"), ref(15, "Agent B")]),
        wouldBeDeleted(),
        new Response(null, { status: 204 }),
      ])
      const onSuccess = vi.fn()
      renderDialog({ app: teamConnector(), onSuccess })
      fireEvent.click(screen.getByRole("button", { name: `${STOP}action` }))
      fireEvent.click(within(sub()).getByRole("button", { name: `${STOP}action` }))
      await screen.findByRole("link", { name: "Agent A" })
      fireEvent.click(within(sub()).getByRole("button", { name: DETACH }))
      await screen.findByRole("button", { name: DELETE })
      fireEvent.click(within(sub()).getByRole("button", { name: DELETE }))

      await vi.waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1))
      expect(bodies()).toEqual([
        { allow_delete: false },
        { allow_delete: false, detach_agent_ids: [12, 15] },
        { allow_delete: true, detach_agent_ids: [12, 15] },
      ])
    })

    it("keeps today's request for a backend that does not state can_unshare, and deletes only after confirmation", async () => {
      routeRequests([
        refusal("team_agents_still_reference", [ref(12, "Agent A")]),
        wouldBeDeleted(),
        new Response(null, { status: 204 }),
      ])
      const onSuccess = vi.fn()
      const onDisconnect = vi.fn()
      renderDialog({
        app: teamConnector({ is_owner: true, can_unshare: undefined }),
        onSuccess,
        onDisconnect,
      })
      fireEvent.click(screen.getByRole("button", { name: UNSHARE }))
      await screen.findByRole("link", { name: "Agent A" })
      fireEvent.click(within(sub()).getByRole("button", { name: DETACH_PERSONAL }))
      await screen.findByRole("button", { name: DELETE })
      fireEvent.click(within(sub()).getByRole("button", { name: DELETE }))

      await vi.waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1))
      expect(unshareCalls()[0][1]).toEqual({ method: "POST" })
      expect(bodies()).toEqual([
        undefined,
        { detach_agent_ids: [12] },
        { detach_agent_ids: [12], allow_delete: true },
      ])
      // Deleted, so not even the owner keeps it.
      expect(onDisconnect).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ server_id: 9 }))
    })
  })


  describe("every response, from every place the request can start", () => {
    type Source = "stop" | "references" | "delete" | "owner"
    const sources: Source[] = ["stop", "references", "delete", "owner"]

    async function start(source: Source, final: Response | Error) {
      const posts: Array<Response | Error> = []
      if (source === "references") posts.push(refusal("team_agents_still_reference"))
      if (source === "delete") posts.push(wouldBeDeleted())
      posts.push(final)
      routeRequests(posts)
      const onSuccess = vi.fn()
      const onOpenChange = vi.fn()
      const onDisconnect = vi.fn()
      renderDialog({
        app: teamConnector({ is_owner: source === "owner" }),
        onSuccess,
        onOpenChange,
        onDisconnect,
      })
      if (source === "owner") {
        fireEvent.click(screen.getByRole("button", { name: UNSHARE }))
      } else {
        fireEvent.click(screen.getByRole("button", { name: `${STOP}action` }))
        fireEvent.click(within(sub()).getByRole("button", { name: `${STOP}action` }))
        if (source === "references") {
          await screen.findByRole("link", { name: "Agent A" })
          fireEvent.click(within(sub()).getByRole("button", { name: DETACH }))
        } else if (source === "delete") {
          await screen.findByRole("button", { name: DELETE })
          fireEvent.click(within(sub()).getByRole("button", { name: DELETE }))
        }
      }
      return { onSuccess, onOpenChange, onDisconnect }
    }

    // A connector someone else owns is gone for the viewer once its sharing
    // has stopped; the owner keeps theirs.
    const expectGone = (source: Source, onDisconnect: ReturnType<typeof vi.fn>) => {
      if (source === "owner") expect(onDisconnect).not.toHaveBeenCalled()
      else expect(onDisconnect).toHaveBeenCalledWith(expect.objectContaining({ server_id: 9 }))
    }

    async function stays(source: Source) {
      if (source === "owner") {
        expect(screen.queryByRole("alertdialog")).toBeNull()
        return
      }
      const title = {
        stop: `${STOP}title`,
        references: "teamReferences.detachTitle",
        delete: `${STOP}deleteTitle`,
      }[source]
      expect(screen.getAllByRole("alertdialog")).toHaveLength(1)
      expect(within(sub()).getByText(title)).toBeInTheDocument()
      // The buttons come back once the request has settled.
      await vi.waitFor(() => {
        for (const button of within(sub()).getAllByRole("button")) expect(button).toBeEnabled()
      })
    }

    const successToast = (source: Source) =>
      source === "owner" ? "tools.mcp.sharing.private" : `${STOP}success`

    it.each(sources)("204 from %s closes everything and reports success", async (source) => {
      const { onSuccess, onOpenChange, onDisconnect } = await start(source, new Response(null, { status: 204 }))
      await vi.waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1))
      expectGone(source, onDisconnect)
      expect(toast.success).toHaveBeenCalledWith(successToast(source))
      expect(bodies()[0]).toEqual({ allow_delete: false })
      expect(onOpenChange).toHaveBeenCalledWith(false)
      await vi.waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())
    })

    it.each(sources)("404 from %s closes everything and says it is already stopped", async (source) => {
      const { onSuccess, onOpenChange, onDisconnect } = await start(source, new Response(null, { status: 404 }))
      await vi.waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1))
      expectGone(source, onDisconnect)
      expect(toast.success).toHaveBeenCalledWith(`${STOP}alreadyStopped`)
      expect(onOpenChange).toHaveBeenCalledWith(false)
      await vi.waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())
    })

    it.each(sources)("a changed reference list from %s replaces what is shown", async (source) => {
      const { onSuccess } = await start(
        source,
        refusal("team_agent_references_changed", [ref(40, "Fresh Agent")]),
      )
      expect(await screen.findByRole("link", { name: "Fresh Agent" })).toBeInTheDocument()
      expect(screen.getAllByRole("alertdialog")).toHaveLength(1)
      expect(onSuccess).not.toHaveBeenCalled()
    })

    it.each(sources)("would-be-deleted from %s opens only the delete confirmation", async (source) => {
      const { onSuccess } = await start(source, wouldBeDeleted())
      await vi.waitFor(() =>
        expect(within(sub()).getByRole("button", { name: DELETE })).toBeInTheDocument(),
      )
      expect(screen.getAllByRole("alertdialog")).toHaveLength(1)
      expect(screen.queryByRole("link", { name: "Agent A" })).toBeNull()
      expect(onSuccess).not.toHaveBeenCalled()
    })

    it.each(sources)("a legacy 403 from %s keeps the current dialog and explains", async (source) => {
      const { onSuccess } = await start(
        source,
        new Response(JSON.stringify({ detail: "connector still used by a team agent" }), {
          status: 403,
        }),
      )
      await vi.waitFor(() =>
        expect(toast.error).toHaveBeenCalledWith("tools.mcp.sharing.stillUsedByAgent"),
      )
      await stays(source)
      expect(onSuccess).not.toHaveBeenCalled()
    })

    it.each(sources)("any other 403 from %s keeps the current dialog and explains who may do it", async (source) => {
      const { onSuccess } = await start(
        source,
        new Response(JSON.stringify({ detail: "Team admin required" }), { status: 403 }),
      )
      const expected =
        source === "owner" ? "tools.mcp.sharing.onlyAdminMakePersonal" : `${STOP}adminsOnly`
      await vi.waitFor(() => expect(toast.error).toHaveBeenCalledWith(expected))
      await stays(source)
      expect(onSuccess).not.toHaveBeenCalled()
    })

    const failures: Array<[Source, string, () => Response | Error]> = sources.flatMap((source) => [
      [source, "409 with a string", () => new Response(JSON.stringify({ detail: "busy" }), { status: 409 })],
      [source, "422", () => new Response(JSON.stringify({ detail: [] }), { status: 422 })],
      [source, "500", () => new Response("boom", { status: 500 })],
      [source, "a network error", () => new Error("offline")],
    ] as Array<[Source, string, () => Response | Error]>)

    it.each(failures)("%s: %s keeps the current dialog and shows the save failure", async (source, _name, reply) => {
      const { onSuccess } = await start(source, reply())
      await vi.waitFor(() =>
        expect(toast.error).toHaveBeenCalledWith("tools.mcp.alerts.saveFailed"),
      )
      await stays(source)
      expect(onSuccess).not.toHaveBeenCalled()
    })
  })

  describe("while a request from a confirmation is in flight", () => {
    it.each([
      ["stop confirmation", 0, `${STOP}action`],
      ["delete confirmation", 1, DELETE],
    ])("disables the buttons, ignores Escape and sends once for the %s", async (_name, earlier, action) => {
      routeRequests([
        ...(earlier ? [wouldBeDeleted()] : []),
        new Promise<Response>(() => {}),
      ])
      renderDialog({ app: teamConnector() })
      fireEvent.click(screen.getByRole("button", { name: `${STOP}action` }))
      fireEvent.click(within(sub()).getByRole("button", { name: `${STOP}action` }))
      if (earlier) {
        await screen.findByRole("button", { name: DELETE })
        fireEvent.click(within(sub()).getByRole("button", { name: DELETE }))
      }
      await vi.waitFor(() => expect(unshareCalls()).toHaveLength(earlier + 1))

      await vi.waitFor(() =>
        expect(within(sub()).getByRole("button", { name: action })).toBeDisabled(),
      )
      expect(within(sub()).getByRole("button", { name: "common.cancel" })).toBeDisabled()
      fireEvent.click(within(sub()).getByRole("button", { name: action }))
      fireEvent.keyDown(sub(), { key: "Escape" })
      expect(unshareCalls()).toHaveLength(earlier + 1)
      expect(screen.getByRole("alertdialog")).toBeInTheDocument()
    })
  })

  describe("an answer that never comes, or comes after the dialog moved on", () => {
    it.each([
      ["the request itself", "request"],
      ["the body of a refusal", "body"],
    ])("releases the confirmation and says the outcome is unknown when %s times out", async (_name, stalled) => {
      const deadline = new AbortController()
      const timeout = vi.spyOn(AbortSignal, "timeout").mockReturnValue(deadline.signal)
      const untilDeadline = () =>
        new Promise<never>((_resolve, reject) =>
          deadline.signal.addEventListener("abort", () => reject(deadline.signal.reason)),
        )
      try {
        const refused = { ok: false, status: 409, json: untilDeadline } as unknown as Response
        routeRequests([
          stalled === "body" ? refused : untilDeadline(),
          new Response(null, { status: 404 }),
        ])
        const onOpenChange = vi.fn()
        renderDialog({ app: teamConnector(), onOpenChange })
        fireEvent.click(screen.getByRole("button", { name: `${STOP}action` }))
        fireEvent.click(within(sub()).getByRole("button", { name: `${STOP}action` }))
        await vi.waitFor(() =>
          expect(within(sub()).getByRole("button", { name: "common.cancel" })).toBeDisabled(),
        )

        await act(async () =>
          deadline.abort(new DOMException("The operation timed out.", "TimeoutError")),
        )

        expect(unshareCalls()[0][1].signal).toBe(deadline.signal)
        expect(toast.error).toHaveBeenCalledExactlyOnceWith(`${STOP}timedOut`)
        expect(within(sub()).getByRole("button", { name: "common.cancel" })).toBeEnabled()
        // Trying again settles it: a stop that did go through answers 404.
        fireEvent.click(within(sub()).getByRole("button", { name: `${STOP}action` }))
        await vi.waitFor(() => expect(onOpenChange).toHaveBeenCalledWith(false))
        expect(toast.success).toHaveBeenCalledWith(`${STOP}alreadyStopped`)
      } finally {
        timeout.mockRestore()
      }
    })

    it.each([204, 404])("a late %s for one connector refreshes the list but leaves another one's dialog open", async (status) => {
      let answer!: (response: Response) => void
      routeRequests([new Promise<Response>((resolve) => { answer = resolve })])
      const onSuccess = vi.fn()
      const onOpenChange = vi.fn()
      const show = (target: AppIntegration) => (
        <OfficialMcpSettingsDialog
          open
          onOpenChange={onOpenChange}
          onSuccess={onSuccess}
          app={target}
          isGloballyConnected
        />
      )
      const view = render(show(teamConnector({ id: "other", name: "Other", server_id: 9, is_owner: true })))
      fireEvent.click(screen.getByRole("button", { name: UNSHARE }))
      await vi.waitFor(() => expect(unshareCalls()).toHaveLength(1))
      view.rerender(show(teamConnector({ server_id: 10 })))
      fireEvent.click(screen.getByRole("button", { name: `${STOP}action` }))

      await act(async () => answer(new Response(null, { status })))

      expect(onSuccess).toHaveBeenCalledTimes(1)
      expect(onOpenChange).not.toHaveBeenCalled()
      expect(within(sub()).getByText(`${STOP}title`)).toBeInTheDocument()
    })
  })

  it("reports a connector that stopped being shared after the dialog moved on as gone", async () => {
    let answer!: (response: Response) => void
    routeRequests([new Promise<Response>((resolve) => { answer = resolve })])
    const onDisconnect = vi.fn()
    const show = (target: AppIntegration) => (
      <OfficialMcpSettingsDialog
        open
        onOpenChange={vi.fn()}
        onDisconnect={onDisconnect}
        app={target}
        isGloballyConnected
      />
    )
    const view = render(show(teamConnector()))
    fireEvent.click(screen.getByRole("button", { name: `${STOP}action` }))
    fireEvent.click(within(sub()).getByRole("button", { name: `${STOP}action` }))
    await vi.waitFor(() => expect(unshareCalls()).toHaveLength(1))
    view.rerender(show(teamConnector({ id: "other", name: "Other", server_id: 10 })))

    await act(async () => answer(new Response(null, { status: 204 })))

    expect(onDisconnect).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ server_id: 9 }))
  })

  describe("a would-be-deleted answer that arrives after the dialog moved on", () => {
    async function holdThenMove(next: React.ReactElement) {
      let answer!: (response: Response) => void
      const pending = new Promise<Response>((resolve) => {
        answer = resolve
      })
      apiRequestMock.mockImplementation((url: string, init?: { method?: string }) => {
        if (url === UNSHARE_URL && init?.method === "POST") return pending
        if (url === USAGE_URL) return Promise.resolve(new Response("{}", { status: 200 }))
        return Promise.reject(new Error(`Unexpected request: ${url}`))
      })
      const view = renderDialog({ app: teamConnector() })
      fireEvent.click(screen.getByRole("button", { name: `${STOP}action` }))
      fireEvent.click(within(sub()).getByRole("button", { name: `${STOP}action` }))
      await vi.waitFor(() => expect(unshareCalls()).toHaveLength(1))
      view.rerender(next)
      await act(async () => {
        answer(wouldBeDeleted())
        await new Promise((resolve) => setTimeout(resolve, 0))
      })
    }

    it.each([
      [
        "was closed",
        () => (
          <OfficialMcpSettingsDialog
            open={false}
            onOpenChange={vi.fn()}
            app={teamConnector()}
            isGloballyConnected
          />
        ),
      ],
      [
        "moved to another connector",
        () => (
          <OfficialMcpSettingsDialog
            open
            onOpenChange={vi.fn()}
            app={teamConnector({ id: "other", name: "Other", server_id: 10 })}
            isGloballyConnected
          />
        ),
      ],
    ])("shows nothing after the dialog %s", async (_name, next) => {
      await holdThenMove(next())
      expect(screen.queryByRole("alertdialog")).toBeNull()
    })
  })

  describe("the usage list", () => {
    it("is requested again after a would-be-deleted answer to a request that carried agent ids", async () => {
      routeRequests([refusal("team_agents_still_reference"), wouldBeDeleted()])
      renderDialog({ app: teamConnector() })
      await vi.waitFor(() => expect(usageCalls()).toHaveLength(1))
      fireEvent.click(screen.getByRole("button", { name: `${STOP}action` }))
      fireEvent.click(within(sub()).getByRole("button", { name: `${STOP}action` }))
      await screen.findByRole("link", { name: "Agent A" })
      await vi.waitFor(() => expect(usageCalls()).toHaveLength(2))
      fireEvent.click(within(sub()).getByRole("button", { name: DETACH }))
      await screen.findByRole("button", { name: DELETE })
      await vi.waitFor(() => expect(usageCalls()).toHaveLength(3))
    })

    it("is not requested again after a would-be-deleted answer to a request without agent ids", async () => {
      routeRequests([wouldBeDeleted()])
      renderDialog({ app: teamConnector() })
      await vi.waitFor(() => expect(usageCalls()).toHaveLength(1))
      fireEvent.click(screen.getByRole("button", { name: `${STOP}action` }))
      fireEvent.click(within(sub()).getByRole("button", { name: `${STOP}action` }))
      await screen.findByRole("button", { name: DELETE })
      await new Promise((resolve) => setTimeout(resolve, 20))
      expect(usageCalls()).toHaveLength(1)
    })
  })
})
