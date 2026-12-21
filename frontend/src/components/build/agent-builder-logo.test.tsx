import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

// Issue #976: the remove-logo button should let a logo be cleared without a
// replacement, and issue #975's cache-busting fix must not mark an agent
// dirty for a logo it never had (upload-then-remove on a logo-less agent).
//
// The same builder setup also covers the History and Activity views of a
// saved agent (bottom of the file).

const apiRequestMock = vi.hoisted(() => vi.fn())
const toastErrorMock = vi.hoisted(() => vi.fn())
// What the mocked auth context reports; the history describe turns ``inTeam`` on so
// the ownership control renders.
const authState = vi.hoisted(() => ({ inTeam: false }))
// The first ``onUpdateConfig`` the chat was given: the real chat socket keeps the
// closure it opened with, so a test that calls this one catches a stale counter.
const chatState = vi.hoisted(() => ({
  firstOnUpdateConfig: null as null | ((updates: Record<string, unknown>) => void),
}))

vi.mock("@/lib/api-wrapper", async () => {
  const actual = await vi.importActual<typeof import("@/lib/api-wrapper")>(
    "@/lib/api-wrapper"
  )
  return { ...actual, apiRequest: apiRequestMock }
})

vi.mock("@/lib/utils", async () => {
  const actual = await vi.importActual<typeof import("@/lib/utils")>("@/lib/utils")
  return {
    ...actual,
    getApiUrl: () => "http://api.local",
    getUploadApiUrl: () => "http://api.local",
    getWsUrl: () => "ws://api.local",
  }
})

vi.mock("@/contexts/app-context-chat", () => ({
  useApp: () => ({
    state: {
      messages: [],
      traceEvents: [],
      currentTask: null,
      isProcessing: false,
      isHistoryLoading: false,
      taskId: null,
      filePreview: { isOpen: false },
      dagExecution: null,
      steps: [],
    },
    setTaskId: vi.fn(),
    sendMessage: vi.fn(),
    dispatch: vi.fn(),
    closeFilePreview: vi.fn(),
    pauseTask: vi.fn(),
    resumeTask: vi.fn(),
    openFilePreview: vi.fn(),
    requestStatus: vi.fn(),
  }),
}))

vi.mock("@/contexts/auth-context", () => ({
  useAuth: () => ({
    token: "token",
    user: { id: "1", is_admin: false },
    inTeam: authState.inTeam,
    teamRole: "member",
  }),
}))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    locale: "en",
    t: (key: string, vars?: Record<string, string>) =>
      vars?.appName ? `${key}:${vars.appName}` : key,
  }),
}))

vi.mock("@/contexts/mcp-apps-context", () => ({
  useMcpApps: () => ({ apps: [], getAppIcon: () => null }),
}))

vi.mock("@/lib/branding", () => ({
  getBrandingFromEnv: () => ({ appName: "Xagent" }),
}))

vi.mock("sonner", () => ({ toast: { error: toastErrorMock, success: vi.fn() } }))

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  useSearchParams: () => ({ get: () => null }),
}))

vi.mock("@/components/layout/resizable-three-column-layout", () => ({
  ResizableThreeColumnLayout: ({
    leftPanel,
    middlePanel,
  }: {
    leftPanel: React.ReactNode
    middlePanel: React.ReactNode
  }) => (
    <div>
      {leftPanel}
      {middlePanel}
    </div>
  ),
}))

vi.mock("@/components/task/task-conversation-panel", () => ({
  TaskConversationPanel: () => null,
}))

vi.mock("@/components/build/agent-builder-chat", () => ({
  AgentBuilderChat: ({
    onUpdateConfig,
  }: {
    onUpdateConfig: (updates: Record<string, unknown>) => void
  }) => {
    chatState.firstOnUpdateConfig ??= onUpdateConfig
    return null
  },
}))
// Not under test; it does not import React, so rendering it with inTeam fails.
vi.mock("@/components/build/agent-ssh-bindings", () => ({ AgentSshBindings: () => null }))
vi.mock("@/components/kb/knowledge-base-creation-dialog", () => ({
  KnowledgeBaseCreationDialog: () => null,
}))
vi.mock("@/components/mcp/connect-mcp-dialog", () => ({
  ConnectMcpDialog: () => null,
}))
vi.mock("@/components/chat/FileMentionDropdown", () => ({ FileMentionDropdown: () => null }))
vi.mock("@/hooks/use-file-mention", () => ({
  useFileMention: () => ({
    checkTrigger: vi.fn(),
    isOpen: false,
    items: [],
    selectedIndex: 0,
    selectItem: vi.fn(),
    close: vi.fn(),
  }),
}))
vi.mock("@/components/ui/multi-select", () => ({
  MultiSelect: (props: any) => (
    <div data-testid="multi-select" data-placeholder={props.placeholder}>
      {(props.options || []).map((o: any) => o.value).join("|")}
    </div>
  ),
}))
// Radix selects are not drivable with fireEvent in jsdom: the ownership control is a native select.
vi.mock("@/components/ui/select", () => ({
  Select: () => null,
  SelectRadix: ({
    value,
    onValueChange,
    children,
  }: {
    value?: string
    onValueChange: (value: string) => void
    children: React.ReactNode
  }) => (
    <select value={value} onChange={(e) => onValueChange(e.target.value)}>
      {children}
    </select>
  ),
  SelectTrigger: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  SelectValue: () => null,
  SelectContent: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  SelectItem: ({ value, children }: { value: string; children: React.ReactNode }) => (
    <option value={value}>{children}</option>
  ),
}))
// The real Radix Dialog is awkward to drive in jsdom.
vi.mock("@/components/ui/dialog", () => ({
  Dialog: ({ open, children }: { open: boolean; children: React.ReactNode }) =>
    open ? <div>{children}</div> : null,
  DialogContent: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  DialogHeader: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  DialogTitle: ({ children }: { children: React.ReactNode }) => <h1>{children}</h1>,
  DialogDescription: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  DialogFooter: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
}))
vi.mock("@/components/build/build-file-preview-sheet", () => ({
  BuildFilePreviewSheet: () => null,
}))

import { AgentBuilder } from "./agent-builder"

const AGENT_ID = "5"

function agentResponse(logoUrl: string | null) {
  return {
    id: Number(AGENT_ID),
    user_id: 1,
    team_id: null,
    name: "Logo Test Agent",
    description: "",
    instructions: "You are a test agent.",
    execution_mode: "balanced",
    models: { general: "10" },
    knowledge_bases: [],
    skills: [],
    tool_categories: [],
    suggested_prompts: [],
    logo_url: logoUrl,
    status: "draft",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    widget_enabled: false,
    allowed_domains: [],
    share_enabled: false,
    share_updated_at: null,
    current_version_no: 1,
    can_edit: true,
  }
}

function installApi(logoUrl: string | null) {
  apiRequestMock.mockImplementation((url: string, opts?: { method?: string; body?: string }) => {
    if (opts?.method === "PUT") {
      const body = JSON.parse(opts.body || "{}")
      const nextLogoUrl = body.logo_base64 === "" ? null : logoUrl
      return Promise.resolve(
        new Response(JSON.stringify(agentResponse(nextLogoUrl)), { status: 200 })
      )
    }
    if (url.endsWith("/api/kb/collections"))
      return Promise.resolve(new Response(JSON.stringify({ collections: [] }), { status: 200 }))
    if (url.endsWith("/api/skills/"))
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }))
    if (url.endsWith("/api/tools/available?include_usage=false"))
      return Promise.resolve(new Response(JSON.stringify({ tools: [] }), { status: 200 }))
    if (url.endsWith("/api/models/?category=llm"))
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }))
    if (url.endsWith("/api/models/user-default"))
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }))
    if (url.includes(`/api/agents/${AGENT_ID}/triggers`))
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }))
    if (url.endsWith(`/api/agents/${AGENT_ID}`))
      return Promise.resolve(new Response(JSON.stringify(agentResponse(logoUrl)), { status: 200 }))
    if (url.includes("/api/mcp/servers"))
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }))
    return Promise.resolve(new Response(JSON.stringify({}), { status: 200 }))
  })
}

const updateButton = () => screen.getByText("builds.editor.header.update")
const logoFileInput = (container: HTMLElement) =>
  container.querySelector('input[type="file"][accept="image/*"]') as HTMLInputElement
const removeLogoButton = () =>
  screen.queryByRole("button", { name: "builds.configForm.logo.remove" })
const pngFile = (name: string) => new File(["fake-bytes"], name, { type: "image/png" })

beforeEach(() => {
  apiRequestMock.mockReset()
  toastErrorMock.mockReset()
  chatState.firstOnUpdateConfig = null
  ;(globalThis as any).WebSocket = vi.fn()
})

afterEach(() => {
  cleanup()
  authState.inTeam = false
})

describe("AgentBuilder logo removal (issue #976)", () => {
  it("does not show a remove button when the agent has no logo", async () => {
    installApi(null)
    render(<AgentBuilder agentId={AGENT_ID} />)

    await waitFor(() =>
      expect(screen.getByDisplayValue("Logo Test Agent")).toBeInTheDocument()
    )
    expect(removeLogoButton()).toBeNull()
  })

  it("clears an existing logo and sends logo_base64: '' on save", async () => {
    installApi("/uploads/agent_logos/agent_5_abcd1234.png")
    const { container } = render(<AgentBuilder agentId={AGENT_ID} />)

    await waitFor(() => expect(removeLogoButton()).toBeTruthy())
    expect(updateButton()).toBeDisabled()

    fireEvent.click(removeLogoButton()!)

    // Removing a logo the agent actually had is a real change.
    expect(updateButton()).not.toBeDisabled()
    expect(removeLogoButton()).toBeNull()

    fireEvent.click(updateButton())

    await waitFor(() => {
      const putCall = apiRequestMock.mock.calls.find(
        ([, opts]) => (opts as any)?.method === "PUT"
      )
      expect(putCall).toBeTruthy()
      const body = JSON.parse((putCall![1] as any).body)
      expect(body.logo_base64).toBe("")
    })

    void container
  })

  it("does not enable Update for upload-then-remove on a logo-less agent", async () => {
    installApi(null)
    const { container } = render(<AgentBuilder agentId={AGENT_ID} />)

    await waitFor(() =>
      expect(screen.getByDisplayValue("Logo Test Agent")).toBeInTheDocument()
    )
    expect(updateButton()).toBeDisabled()

    fireEvent.change(logoFileInput(container), { target: { files: [pngFile("logo.png")] } })
    await waitFor(() => expect(removeLogoButton()).toBeTruthy())
    expect(updateButton()).not.toBeDisabled()

    fireEvent.click(removeLogoButton()!)

    // Net effect is a no-op: this agent never had a logo to begin with.
    expect(updateButton()).toBeDisabled()
  })
})

function versionSummary(versionNo: number) {
  return {
    version_no: versionNo,
    kind: versionNo === 1 ? "create" : "save",
    created_at: "2026-01-01T00:00:00Z",
    actor_kind: "user",
    actor_user_id: 1,
    actor_source: "web",
    changed_fields: versionNo === 1 ? [] : ["instructions"],
  }
}

interface HistoryApiOptions {
  canEdit?: boolean
  status?: string
  teamId?: number | null
  /** The first promote-team call answers 422 and asks to share a knowledge base. */
  promoteNeedsSharing?: boolean
  /** Fails every write (a request with a method) whose URL contains ``path``. */
  fail?: { path: string; status: number }
}

/**
 * ``installApi`` plus the history endpoints. A save records a version only when the
 * execution mode changes, as the server does not version a rename.
 */
function installHistoryApi({
  canEdit = true,
  status = "draft",
  teamId = null,
  promoteNeedsSharing = false,
  fail,
}: HistoryApiOptions = {}) {
  installApi(null)
  const base = apiRequestMock.getMockImplementation()!
  let current = 1
  let storedMode = "balanced"
  let promoteCalls = 0
  apiRequestMock.mockImplementation(
    (url: string, opts?: { method?: string; body?: string }) => {
      // A write answers after a task of its own, as over a network, so the page renders
      // between two writes of one save instead of batching their effects into one render.
      const answer = (response: Response) =>
        opts?.method
          ? new Promise<Response>((done) => setTimeout(() => done(response), 0))
          : Promise.resolve(response)
      const reply = (body: unknown, code = 200) =>
        answer(new Response(JSON.stringify(body), { status: code }))
      if (fail && opts?.method && url.includes(fail.path)) return reply({ detail: "boom" }, fail.status)
      if (url.includes(`/api/agents/${AGENT_ID}/versions`)) {
        const items = Array.from({ length: current }, (_, i) => versionSummary(current - i))
        return reply({ current_version_no: current, items })
      }
      if (url.includes(`/api/agents/${AGENT_ID}/operations`)) return reply([])
      if (url.endsWith(`/api/agents/${AGENT_ID}/promote-team`)) {
        promoteCalls += 1
        if (promoteNeedsSharing && promoteCalls === 1)
          return reply({ detail: { unshared_knowledge_bases: [{ name: "demo" }] } }, 422)
        return reply({ ...agentResponse(null), team_id: 7, visibility: "team" })
      }
      if (url.endsWith("/api/knowledge-bases/demo/promote-team"))
        return answer(new Response(null, { status: 204 }))
      if (url.endsWith(`/api/agents/${AGENT_ID}/demote-personal`)) return reply({})
      if (url.endsWith(`/api/agents/${AGENT_ID}/publish`)) return reply({})
      if (url.endsWith(`/api/agents/${AGENT_ID}/unpublish`)) return reply({})
      if (opts?.method === "PUT") {
        const body = JSON.parse(opts.body || "{}")
        if (body.execution_mode !== storedMode) {
          current += 1
          storedMode = body.execution_mode
        }
        return reply({
          ...agentResponse(null),
          name: body.name,
          execution_mode: storedMode,
          current_version_no: current,
          team_id: teamId,
        })
      }
      if (url.endsWith(`/api/agents/${AGENT_ID}`))
        return reply({
          ...agentResponse(null),
          current_version_no: current,
          execution_mode: storedMode,
          status,
          team_id: teamId,
          readonly: !canEdit,
          can_edit: canEdit,
        })
      return base(url, opts)
    },
  )
}

const viewTab = (name: "history" | "activity") =>
  screen.getByRole("button", { name: `builds.editor.viewTabs.${name}` })

describe("AgentBuilder history and activity", () => {
  it.each([
    ["an editor", true],
    ["a read-only viewer", false],
  ])("shows the version history and activity to %s", async (_who, canEdit) => {
    installHistoryApi({ canEdit })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await waitFor(() => expect(screen.getByDisplayValue("Logo Test Agent")).toBeInTheDocument())

    fireEvent.click(viewTab("history"))
    expect(await screen.findByText("builds.editor.history.kinds.create")).toBeInTheDocument()
    // The configuration form is hidden while the history is shown.
    expect(screen.getByDisplayValue("Logo Test Agent").closest("fieldset")).toHaveClass("hidden")

    fireEvent.click(viewTab("activity"))
    expect(await screen.findByText("builds.editor.activity.empty")).toBeInTheDocument()
    expect(apiRequestMock).toHaveBeenCalledWith(
      `http://api.local/api/agents/${AGENT_ID}/operations?page=1&size=50`,
    )
  })

  const reads = (path: string) =>
    apiRequestMock.mock.calls.filter(([url]) => String(url).includes(path)).length
  const ACTIVITY = "/operations?page=1"
  const HISTORY = "/versions?page=1"

  async function openBuilder(options?: HistoryApiOptions) {
    authState.inTeam = true
    installHistoryApi(options)
    render(<AgentBuilder agentId={AGENT_ID} />)
    await screen.findByDisplayValue("Logo Test Agent")
    // Let the agent load settle before touching the ownership select, which it would reset.
    await waitFor(() => expect(reads(`/api/agents/${AGENT_ID}/triggers`)).toBeGreaterThan(0))
  }
  // Lets the writes of one action finish, so a count that is still rising is seen.
  const settle = () => act(async () => void (await new Promise((done) => setTimeout(done, 50))))
  const chooseOwnership = (value: "team" | "personal") =>
    fireEvent.change(document.querySelector("select") as HTMLSelectElement, { target: { value } })
  const rename = () =>
    fireEvent.change(screen.getByDisplayValue("Logo Test Agent"), { target: { value: "Renamed Agent" } })

  it("reloads the history after a save that records a version", async () => {
    installHistoryApi()
    render(<AgentBuilder agentId={AGENT_ID} />)
    await screen.findByDisplayValue("Logo Test Agent")
    fireEvent.click(screen.getByText("builds.configForm.executionMode.flash.title"))
    fireEvent.click(viewTab("history"))
    expect(await screen.findByText("builds.editor.history.kinds.create")).toBeInTheDocument()
    expect(screen.queryByText("builds.editor.history.kinds.save")).toBeNull()

    fireEvent.click(updateButton())

    expect(await screen.findByText("builds.editor.history.kinds.save")).toBeInTheDocument()
  })

  it("reloads the history after a save that records a version even when the team move after it fails", async () => {
    await openBuilder({ fail: { path: "/promote-team", status: 500 } })
    chooseOwnership("team")
    fireEvent.click(screen.getByText("builds.configForm.executionMode.flash.title"))
    fireEvent.click(viewTab("history"))
    expect(await screen.findByText("builds.editor.history.kinds.create")).toBeInTheDocument()

    fireEvent.click(updateButton())

    expect(await screen.findByText("builds.editor.history.kinds.save")).toBeInTheDocument()
    expect(toastErrorMock).toHaveBeenCalled()
  })

  it.each([
    [
      "a rename that records no version",
      {},
      async () => {
        rename()
        fireEvent.click(viewTab("activity"))
      },
      async () => fireEvent.click(updateButton()),
      [2],
    ],
    [
      "publish",
      {},
      async () => fireEvent.click(viewTab("activity")),
      async () => fireEvent.click(screen.getByText("builds.editor.header.publish")),
      [2],
    ],
    [
      "unpublish",
      { status: "published" },
      async () => fireEvent.click(viewTab("activity")),
      async () => fireEvent.click(screen.getByText("builds.editor.header.unpublish")),
      [2],
    ],
    [
      "a move to the team",
      {},
      async () => {
        chooseOwnership("team")
        fireEvent.click(viewTab("activity"))
      },
      async () => fireEvent.click(updateButton()),
      // The save and the move are two writes, counted in separate renders.
      [3],
    ],
    [
      "a move back to personal",
      { teamId: 7 },
      async () => {
        chooseOwnership("personal")
        fireEvent.click(viewTab("activity"))
      },
      async () => fireEvent.click(updateButton()),
      [3],
    ],
    [
      "a move to the team after sharing first",
      { promoteNeedsSharing: true },
      async () => {
        chooseOwnership("team")
        fireEvent.click(viewTab("activity"))
      },
      async () => fireEvent.click(updateButton()),
      // The save is counted, the blocked move is not; sharing and moving then is.
      [2, 3],
    ],
  ])(
    "reloads Activity after %s",
    async (_name, options, prepare, perform, expected) => {
      await openBuilder(options as HistoryApiOptions)
      await prepare()
      await waitFor(() => expect(reads(ACTIVITY)).toBe(1))

      await perform()

      await waitFor(() => expect(reads(ACTIVITY)).toBe(expected[0]))
      if (expected.length > 1) {
        // The blocked move opens the share dialog; once it shows, nothing more is counted.
        const share = await screen.findByRole("button", {
          name: "builds.configForm.connectorNotShared.shareAndContinue",
        })
        await settle()
        expect(reads(ACTIVITY)).toBe(expected[0])
        fireEvent.click(share)
        await waitFor(() => expect(reads(ACTIVITY)).toBe(expected[1]))
      }
      await settle()
      expect(reads(ACTIVITY)).toBe(expected[expected.length - 1])
    },
  )

  it.each([
    [
      "a failed save",
      { fail: { path: `/api/agents/${AGENT_ID}`, status: 500 } },
      async () => {
        rename()
        fireEvent.click(viewTab("activity"))
      },
      async () => fireEvent.click(updateButton()),
    ],
    [
      "a failed publish",
      { fail: { path: "/publish", status: 500 } },
      async () => fireEvent.click(viewTab("activity")),
      async () => fireEvent.click(screen.getByText("builds.editor.header.publish")),
    ],
  ])("does not reload Activity after %s", async (_name, options, prepare, perform) => {
    await openBuilder(options)
    await prepare()
    await waitFor(() => expect(reads(ACTIVITY)).toBe(1))

    await perform()

    await waitFor(() => expect(toastErrorMock).toHaveBeenCalled())
    expect(reads(ACTIVITY)).toBe(1)
  })

  it.each([
    ["history", HISTORY],
    ["activity", ACTIVITY],
  ] as const)(
    "reloads the %s view after every update by the AI assistant",
    async (view, path) => {
      await openBuilder()
      fireEvent.click(viewTab(view))
      await waitFor(() => expect(reads(path)).toBe(1))
      // The chat keeps the callback it opened with, so the counter must advance functionally.
      const update = chatState.firstOnUpdateConfig!

      act(() => update({ id: 5, instructions: "x", saved: true }))
      await waitFor(() => expect(reads(path)).toBe(2))
      act(() => update({ id: 5, instructions: "y", saved: true }))
      await waitFor(() => expect(reads(path)).toBe(3))
    },
  )

  it.each([
    ["history", HISTORY],
    ["activity", ACTIVITY],
  ] as const)(
    "does not reload the %s view after a proposed update by the AI assistant",
    async (view, path) => {
      await openBuilder()
      fireEvent.click(viewTab(view))
      await waitFor(() => expect(reads(path)).toBe(1))
      if (view === "history")
        expect(await screen.findByText("builds.editor.history.kinds.create")).toBeInTheDocument()
      const update = chatState.firstOnUpdateConfig!

      // The server wrote nothing for a proposal.
      act(() => update({ id: 5, instructions: "x", saved: false }))
      // Real time, outside act: a refetch caused by the update would show up as a second read.
      await new Promise((done) => setTimeout(done, 50))

      expect(reads(path)).toBe(1)
      if (view === "history")
        expect(screen.getByText("builds.editor.history.kinds.create")).toBeInTheDocument()
    },
  )

  it("has no history or activity before the agent is saved", async () => {
    installApi(null)
    render(<AgentBuilder />)

    expect(
      await screen.findByRole("button", { name: "builds.editor.viewTabs.configure" }),
    ).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "builds.editor.viewTabs.history" })).toBeNull()
    expect(screen.queryByRole("button", { name: "builds.editor.viewTabs.activity" })).toBeNull()
  })
})
