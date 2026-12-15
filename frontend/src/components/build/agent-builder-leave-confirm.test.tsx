import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

// Leaving the builder with unsaved edits asks first; the assistant naming a
// different agent no longer navigates the page.

const apiRequestMock = vi.hoisted(() => vi.fn())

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

vi.mock("@/contexts/app-context-chat", () => {
  // Stable across renders, like the real provider's value: a fresh object or
  // callback per render would re-run the page's effects after every reload.
  const value = {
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
  }
  return { useApp: () => value }
})

const authUser = vi.hoisted(() => ({
  current: { id: "1", is_admin: false } as { id: string; is_admin: boolean },
}))

vi.mock("@/contexts/auth-context", () => ({
  useAuth: () => ({ token: "token", user: authUser.current }),
}))

vi.mock("@/contexts/i18n-context", () => {
  // Stable across renders, like the real provider's value.
  const value = {
    locale: "en",
    t: (key: string, vars?: Record<string, string>) =>
      vars?.appName ? `${key}:${vars.appName}` : key,
  }
  return { useI18n: () => value }
})

vi.mock("@/contexts/mcp-apps-context", () => ({
  useMcpApps: () => ({ apps: [], getAppIcon: () => null }),
}))

vi.mock("@/lib/branding", () => ({
  getBrandingFromEnv: () => ({ appName: "Xagent" }),
}))

const toastMock = vi.hoisted(() =>
  Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn(), dismiss: vi.fn() })
)
vi.mock("@/components/ui/sonner", () => ({ toast: toastMock }))
vi.mock("sonner", () => ({ toast: toastMock }))

const routerPush = vi.hoisted(() => vi.fn())
const routerReplace = vi.hoisted(() => vi.fn())
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: routerPush, replace: routerReplace }),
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

const chatProps = vi.hoisted(() => ({ current: null as null | { onUpdateConfig: (u: any) => void } }))
vi.mock("@/components/build/agent-builder-chat", () => ({
  AgentBuilderChat: (props: { onUpdateConfig: (u: any) => void }) => {
    chatProps.current = props
    return null
  },
}))
type HistoryProps = {
  onRolledBack: () => void
  onRollbackStarted: () => void
  onRollbackFailed: () => void
}
const historyProps = vi.hoisted(() => ({ current: null as null | HistoryProps }))
vi.mock("@/components/build/agent-history-panel", () => ({
  AgentHistoryPanel: (props: HistoryProps) => {
    historyProps.current = props
    return null
  },
}))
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
vi.mock("@/components/ui/select", () => ({
  Select: ({ value, onValueChange, options }: any) => (
    <select
      data-testid="model-select"
      value={value ?? ""}
      onChange={(e) => onValueChange(e.target.value)}
    >
      {(options || []).map((o: any) => (
        <option key={o.value} value={o.value}>
          {o.label}
        </option>
      ))}
    </select>
  ),
}))
vi.mock("@/components/build/build-file-preview-sheet", () => ({
  BuildFilePreviewSheet: () => null,
}))

import { AgentBuilder } from "./agent-builder"

const AGENT_ID = "5"
const DEFAULT_MODEL_ID = 42

function agentResponse(models: unknown, canEdit = true) {
  return {
    id: Number(AGENT_ID),
    user_id: 1,
    team_id: null,
    name: "Seed Test Agent",
    description: "",
    instructions: "You are a test agent.",
    execution_mode: "balanced",
    models,
    knowledge_bases: [],
    skills: [],
    tool_categories: [],
    suggested_prompts: [],
    logo_url: null,
    status: "draft",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    widget_enabled: false,
    allowed_domains: [],
    share_enabled: false,
    share_updated_at: null,
    can_edit: canEdit,
  }
}

const userDefault = (modelId: number) => [
  { config_type: "general", model: { id: modelId, model_name: "seeded-llm" } },
]

type Gate = { release: () => void }

function installApi(opts: {
  models: unknown
  status?: "draft" | "published"
  userDefaults?: unknown[]
  llms?: unknown[]
  canEdit?: boolean
  gateAgent?: Gate
  gateDefaults?: Gate
  gateOwnerMcp?: Gate
  storedPatch?: { current: Record<string, unknown> }
}) {
  const defer = (gate: Gate | undefined, value: Response) => {
    if (!gate) return Promise.resolve(value)
    return new Promise<Response>(resolve => {
      gate.release = () => resolve(value)
    })
  }
  apiRequestMock.mockImplementation(
    (url: string, o?: { method?: string; body?: string }) => {
      if (o?.method === "PUT") {
        const sent = JSON.parse(o.body || "{}")
        return Promise.resolve(
          new Response(
            JSON.stringify({ ...agentResponse(sent.models ?? opts.models), status: opts.status ?? "draft" }),
            { status: 200 }
          )
        )
      }
      if (url.endsWith("/api/kb/collections"))
        return Promise.resolve(
          new Response(JSON.stringify({ collections: [] }), { status: 200 })
        )
      if (url.endsWith("/api/skills/"))
        return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }))
      if (url.endsWith("/api/tools/available?include_usage=false"))
        return Promise.resolve(new Response(JSON.stringify({ tools: [] }), { status: 200 }))
      if (url.endsWith("/api/models/?category=llm"))
        // The default general model is always in this list for real: both go
        // through the same visibility filter.
        return Promise.resolve(
          new Response(
            JSON.stringify(
              opts.llms ?? [{ id: DEFAULT_MODEL_ID, model_name: "seeded-llm" }]
            ),
            { status: 200 }
          )
        )
      if (url.endsWith("/api/models/user-default"))
        return defer(
          opts.gateDefaults,
          new Response(
            JSON.stringify(opts.userDefaults ?? userDefault(DEFAULT_MODEL_ID)),
            { status: 200 }
          )
        )
      if (/\/api\/agents\/\d+\/triggers/.test(url))
        return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }))
      if (url.endsWith(`/api/agents/${AGENT_ID}`))
        return defer(
          opts.gateAgent,
          new Response(
            JSON.stringify({ ...agentResponse(opts.models, opts.canEdit ?? true), status: opts.status ?? "draft", ...(opts.storedPatch?.current ?? {}) }),
            { status: 200 }
          )
        )
      if (url.includes("/api/mcp/servers?user_id="))
        return defer(
          opts.gateOwnerMcp,
          new Response(JSON.stringify([]), { status: 200 })
        )
      if (url.includes("/api/mcp/servers"))
        return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }))
      return Promise.resolve(new Response(JSON.stringify({}), { status: 200 }))
    }
  )
}


import { confirmLeave } from "@/lib/leave-guard"

const updateButton = () => screen.getByText("builds.editor.header.update")
const nameBox = () => screen.getByDisplayValue("Seed Test Agent")
const loaded = () =>
  waitFor(() => expect(screen.getByDisplayValue("Seed Test Agent")).toBeInTheDocument())
const generalSelect = () =>
  screen.getAllByTestId("model-select")[0] as HTMLSelectElement

let confirmSpy: ReturnType<typeof vi.spyOn>

beforeEach(() => {
  apiRequestMock.mockReset()
  routerPush.mockReset()
  toastMock.mockReset()
  toastMock.dismiss.mockReset()
  chatProps.current = null
  authUser.current = { id: "1", is_admin: false }
  ;(globalThis as any).WebSocket = vi.fn()
  confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true)
})

afterEach(() => {
  window.history.replaceState(null, "", "/")
  cleanup()
  vi.restoreAllMocks()
})

describe("builder leave confirmation: what counts as unsaved", () => {
  it.each([
    ["an edited name", { models: { general: 7 } }, "edit-name", 1],
    ["a changed general model", { models: { general: 7 } }, "edit-model", 1],
    ["nothing touched", { models: { general: 7 } }, "none", 0],
    ["only the model auto-filled for an agent stored without one", { models: null }, "none", 0],
  ])("%s", async (_label, stored, action, expectedAsks) => {
    installApi({
      models: stored.models,
      llms: [
        { id: DEFAULT_MODEL_ID, model_name: "seeded-llm" },
        { id: 7, model_name: "other-llm" },
        { id: 8, model_name: "third-llm" },
      ],
    })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
    await waitFor(() => expect(generalSelect().value).not.toBe(""))

    if (action === "edit-name") fireEvent.change(nameBox(), { target: { value: "Renamed" } })
    if (action === "edit-model") fireEvent.change(generalSelect(), { target: { value: "8" } })

    expect(confirmLeave()).toBe(true)
    expect(confirmSpy).toHaveBeenCalledTimes(expectedAsks)
  })

  it("does not ask for a draft that has no agent yet", async () => {
    installApi({ models: { general: 7 } })
    render(<AgentBuilder />)
    const nameInput = await screen.findByPlaceholderText(/builds\.editor\.basic\.namePlaceholder|name/i)
    fireEvent.change(nameInput, { target: { value: "Draft" } })

    expect(confirmLeave()).toBe(true)
    expect(confirmSpy).not.toHaveBeenCalled()
  })

  it("stops asking once Update has saved the edits", async () => {
    installApi({ models: { general: 7 } })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
    fireEvent.change(nameBox(), { target: { value: "Renamed" } })
    fireEvent.click(updateButton())
    await waitFor(() =>
      expect(apiRequestMock.mock.calls.some(([, o]) => (o as any)?.method === "PUT")).toBe(true)
    )
    await waitFor(() => expect(updateButton()).toBeDisabled())

    expect(confirmLeave()).toBe(true)
    expect(confirmSpy).not.toHaveBeenCalled()
  })
})

describe("builder no longer follows the assistant to another agent", () => {
  const push = (update: Record<string, unknown>) =>
    act(() => {
      chatProps.current!.onUpdateConfig(update)
    })

  it("a different agent id shows a notice and leaves the page and form alone", async () => {
    installApi({ models: { general: 7 } })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()

    push({ id: 9, name: "Other form name", reportedAgentName: "Other agent" })

    expect(toastMock).toHaveBeenCalledTimes(1)
    expect(toastMock.mock.calls[0][0]).toBe("builds.editor.leave.agentUpdated")
    expect(routerPush).not.toHaveBeenCalled()
    expect(routerReplace).not.toHaveBeenCalled()
    expect(nameBox()).toBeInTheDocument()
    expect(screen.queryByDisplayValue("Other form name")).not.toBeInTheDocument()
    expect(
      apiRequestMock.mock.calls.some(([url]) => String(url).endsWith("/api/agents/9"))
    ).toBe(false)
  })

  it.each([
    ["clean form, accepted", false, true, 0],
    ["unsaved edits, declined", true, false, 1],
    ["unsaved edits, accepted", true, true, 1],
  ])("Open on the notice goes through the leave confirmation: %s", async (_l, dirty, accept, asks) => {
    installApi({ models: { general: 7 } })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
    if (dirty) fireEvent.change(nameBox(), { target: { value: "Renamed" } })
    push({ id: 9, reportedAgentName: "Other agent" })

    confirmSpy.mockReturnValue(accept)
    const preventDefault = vi.fn()
    toastMock.mock.calls[0][1].action.onClick({ preventDefault })

    expect(confirmSpy).toHaveBeenCalledTimes(asks)
    if (accept) {
      expect(routerPush).toHaveBeenCalledWith("/build/9")
      expect(preventDefault).not.toHaveBeenCalled()
    } else {
      expect(routerPush).not.toHaveBeenCalled()
      expect(preventDefault).toHaveBeenCalled()
    }
  })

  it("the same agent id puts the assistant's values in the form", async () => {
    installApi({ models: { general: 7 } })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()

    push({ id: Number(AGENT_ID), name: "Renamed by assistant" })

    expect(screen.getByDisplayValue("Renamed by assistant")).toBeInTheDocument()
    expect(toastMock).not.toHaveBeenCalled()
  })

  it.each([
    ["created", true, "builds.editor.leave.agentCreated"],
    ["edited", false, "builds.editor.leave.agentUpdated"],
  ])("with an agent open, an agent the assistant %s is announced with the matching wording", async (_l, created, key) => {
    installApi({ models: { general: 7 } })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()

    push({ id: 9, created, reportedAgentName: "Other agent" })

    expect(toastMock.mock.calls[0][0]).toBe(key)
    expect(routerPush).not.toHaveBeenCalled()
  })

  it("on the create page, an existing agent the assistant edited gets a notice, the draft and the address stay, and a created agent is then entered", async () => {
    window.history.replaceState(null, "", "/build/new")
    installApi({ models: { general: 7 } })
    render(<AgentBuilder />)
    await waitFor(() => expect(chatProps.current).not.toBeNull())
    const nameInput = await screen.findByPlaceholderText(/builds\.editor\.basic\.namePlaceholder|name/i)
    fireEvent.change(nameInput, { target: { value: "My draft" } })

    push({ id: 12, name: "Existing", reportedAgentName: "Existing" })

    expect(toastMock.mock.calls[0][0]).toBe("builds.editor.leave.agentUpdated")
    expect(screen.getByDisplayValue("My draft")).toBeInTheDocument()
    expect(screen.queryByDisplayValue("Existing")).not.toBeInTheDocument()
    expect(apiRequestMock.mock.calls.some(([url]) => String(url).endsWith("/api/agents/12"))).toBe(false)
    expect(window.location.pathname).toBe("/build/new")

    push({ id: 13, name: "Fresh agent", created: true })

    expect(window.location.pathname).toBe("/build/13")
    expect(screen.getByDisplayValue("Fresh agent")).toBeInTheDocument()
  })

  it("on the create page, an agent the assistant created is entered", async () => {
    installApi({ models: { general: 7 } })
    render(<AgentBuilder />)
    await waitFor(() => expect(chatProps.current).not.toBeNull())

    push({ id: 12, name: "Fresh agent", created: true })

    expect(toastMock).not.toHaveBeenCalled()
    expect(screen.getByDisplayValue("Fresh agent")).toBeInTheDocument()
    await waitFor(() =>
      expect(
        apiRequestMock.mock.calls.some(([url]) => String(url).endsWith("/api/agents/12"))
      ).toBe(true)
    )
  })

  it("dismisses its notices when the builder unmounts", async () => {
    installApi({ models: { general: 7 } })
    const { unmount } = render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
    push({ id: 9, reportedAgentName: "Other agent" })

    unmount()

    expect(toastMock.dismiss).toHaveBeenCalledWith("builder-agent-updated-9")
  })
})

describe("assistant edits to the open agent go into the form, not the database", () => {

  const push = (update: Record<string, unknown>) =>
    act(() => {
      chatProps.current!.onUpdateConfig({ id: Number(AGENT_ID), ...update })
    })
  const agentGets = () =>
    apiRequestMock.mock.calls.filter(
      ([url, o]) => String(url).endsWith(`/api/agents/${AGENT_ID}`) && !(o as any)?.method
    ).length
  const unsaved = () => expect(updateButton()).toBeEnabled()

  // Holds every later read of the open agent until the test releases it.
  const holdReads = () => {
    const base = apiRequestMock.getMockImplementation()!
    const held: Array<(response?: Response) => void> = []
    apiRequestMock.mockImplementation((url: string, o?: { method?: string }) => {
      if (String(url).endsWith(`/api/agents/${AGENT_ID}`) && !o?.method) {
        return new Promise<Response>((resolve) => {
          held.push((override) => resolve(override ?? (base(url, o) as Promise<Response>)))
        })
      }
      return base(url, o)
    })
    return held
  }
  const openHistory = async () => {
    fireEvent.click(screen.getByText("builds.editor.viewTabs.history"))
    await waitFor(() => expect(historyProps.current).not.toBeNull())
  }
  const backToForm = () => fireEvent.click(screen.getByText("builds.editor.viewTabs.configure"))
  const startReload = async () => {
    await openHistory()
    act(() => historyProps.current!.onRolledBack())
    backToForm()
  }
  // Holds the saving request (PUT) until the test releases it.
  const holdSave = () => {
    const base = apiRequestMock.getMockImplementation()!
    let release!: (response?: Response) => void
    apiRequestMock.mockImplementation((url: string, o?: { method?: string }) => {
      if (o?.method === "PUT") {
        return new Promise<Response>((resolve) => {
          release = (override) => resolve(override ?? (base(url, o) as Promise<Response>))
        })
      }
      return base(url, o)
    })
    return { release: (response?: Response) => release(response) }
  }
  const open = async () => {
    installApi({ models: { general: 7 } })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
  }

  it("a push with nothing loading is applied at once, counts as unsaved, and reads nothing from the server", async () => {
    await open()
    const before = agentGets()

    push({ name: "By assistant" })

    expect(screen.getByDisplayValue("By assistant")).toBeInTheDocument()
    unsaved()
    expect(confirmLeave()).toBe(true)
    expect(confirmSpy).toHaveBeenCalledTimes(1)
    expect(agentGets()).toBe(before)
  })

  it("pushes made while the agent reloads wait and land in arrival order once it is loaded", async () => {
    await open()
    const held = holdReads()
    await startReload()

    push({ name: "first" })
    push({ name: "second", description: "from assistant" })
    expect(screen.getByDisplayValue("Seed Test Agent")).toBeInTheDocument()

    await act(async () => held[0]())

    expect(screen.getByDisplayValue("second")).toBeInTheDocument()
    expect(screen.getByDisplayValue("from assistant")).toBeInTheDocument()
    unsaved()
  })

  it("a push made before a reload is dropped with the rest of the unsaved form", async () => {
    await open()
    const held = holdReads()
    push({ name: "early" })
    await startReload()

    await act(async () => held[0]())

    expect(screen.getByDisplayValue("Seed Test Agent")).toBeInTheDocument()
  })

  it("a reload that is superseded leaves the waiting pushes for the one that replaces it", async () => {
    await open()
    const held = holdReads()
    await startReload()
    push({ name: "waiting" })
    act(() => historyProps.current!.onRolledBack())

    await act(async () => held[0]())
    expect(screen.queryByDisplayValue("waiting")).not.toBeInTheDocument()

    await act(async () => held[1]())
    expect(screen.getByDisplayValue("waiting")).toBeInTheDocument()
  })

  it("a reload that fails keeps the form of the same agent and applies the waiting pushes to it", async () => {
    await open()
    const held = holdReads()
    await startReload()
    push({ name: "waiting" })

    await act(async () => held[0](new Response("boom", { status: 500 })))

    expect(screen.getByDisplayValue("waiting")).toBeInTheDocument()
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })

  it("a reload that finds the agent gone drops the waiting pushes", async () => {
    await open()
    const held = holdReads()
    await startReload()
    await act(async () => held[0](new Response("gone", { status: 404 })))

    expect(screen.getByText("builds.editor.error.notFound")).toBeInTheDocument()
  })

  it("a push made while a rollback request is in flight waits for the reload that follows", async () => {
    await open()
    const held = holdReads()
    await openHistory()
    act(() => historyProps.current!.onRollbackStarted())
    backToForm()

    push({ name: "waiting" })
    expect(screen.queryByDisplayValue("waiting")).not.toBeInTheDocument()

    act(() => historyProps.current!.onRolledBack())
    await act(async () => held[0]())

    expect(screen.getByDisplayValue("waiting")).toBeInTheDocument()
  })

  it("a rollback that fails puts the waiting push into the form as it is", async () => {
    await open()
    await openHistory()
    act(() => historyProps.current!.onRollbackStarted())
    backToForm()
    push({ name: "waiting" })

    act(() => historyProps.current!.onRollbackFailed())

    expect(screen.getByDisplayValue("waiting")).toBeInTheDocument()
  })

  describe("a push made while Update is saving", () => {
    const startSave = async () => {
      await open()
      fireEvent.change(screen.getByDisplayValue("Seed Test Agent"), { target: { value: "My edit" } })
      const save = holdSave()
      fireEvent.click(updateButton())
      await screen.findByText("builds.editor.header.updating")
      push({ description: "from assistant" })
      expect(screen.queryByDisplayValue("from assistant")).not.toBeInTheDocument()
      return save
    }

    it("lands after the response is applied and keeps the page unsaved", async () => {
      const save = await startSave()

      await act(async () => save.release())

      await waitFor(() => expect(screen.getByDisplayValue("from assistant")).toBeInTheDocument())
      expect(screen.getByDisplayValue("My edit")).toBeInTheDocument()
      expect(updateButton()).toBeEnabled()
      expect(confirmLeave()).toBe(true)
      expect(confirmSpy).toHaveBeenCalledTimes(1)
    })

    it("lands in the current form when the save fails", async () => {
      const save = await startSave()

      await act(async () => save.release(new Response("{}", { status: 500 })))

      await waitFor(() => expect(screen.getByDisplayValue("from assistant")).toBeInTheDocument())
      expect(screen.getByDisplayValue("My edit")).toBeInTheDocument()
      expect(updateButton()).toBeEnabled()
    })
  })

  it("a push made while a save and a failed rollback overlap waits for the save and stays unsaved", async () => {
    await open()
    fireEvent.change(screen.getByDisplayValue("Seed Test Agent"), { target: { value: "My edit" } })
    const save = holdSave()
    fireEvent.click(updateButton())
    await screen.findByText("builds.editor.header.updating")
    await openHistory()
    act(() => historyProps.current!.onRollbackStarted())
    backToForm()
    push({ name: "from assistant" })

    act(() => historyProps.current!.onRollbackFailed())
    expect(screen.queryByDisplayValue("from assistant")).not.toBeInTheDocument()

    await act(async () => save.release())

    await waitFor(() => expect(screen.getByDisplayValue("from assistant")).toBeInTheDocument())
    expect(confirmLeave()).toBe(true)
    expect(confirmSpy).toHaveBeenCalledTimes(1)
  })

  describe("a form that does not belong to the agent the page points at", () => {
    const failFirstRead = (id: number) => {
      const base = apiRequestMock.getMockImplementation()!
      let failed = false
      apiRequestMock.mockImplementation((url: string, o?: { method?: string }) => {
        if (String(url).endsWith(`/api/agents/${id}`) && !o?.method) {
          if (!failed) {
            failed = true
            return Promise.resolve(new Response("boom", { status: 500 }))
          }
          return Promise.resolve(
            new Response(
              JSON.stringify({ ...agentResponse({ general: 7 }), id, name: "Server copy" }),
              { status: 200 }
            )
          )
        }
        return base(url, o)
      })
    }

    it.each([
      ["opened directly", false],
      ["entered after the assistant created it", true],
    ])("%s: Update is disabled with a Retry, and pushes wait for the retry", async (_l, viaCreate) => {
      const id = viaCreate ? 12 : Number(AGENT_ID)
      installApi({ models: { general: 7 } })
      failFirstRead(id)
      render(viaCreate ? <AgentBuilder /> : <AgentBuilder agentId={AGENT_ID} />)
      if (viaCreate) {
        await waitFor(() => expect(chatProps.current).not.toBeNull())
        act(() => chatProps.current!.onUpdateConfig({ id, created: true, name: "Fresh" }))
      }
      await screen.findByRole("alert")
      expect(updateButton()).toBeDisabled()

      act(() => chatProps.current!.onUpdateConfig({ id, name: "waiting" }))
      expect(screen.queryByDisplayValue("waiting")).not.toBeInTheDocument()

      fireEvent.click(screen.getByText("builds.editor.loadFailed.retry"))

      await waitFor(() => expect(screen.getByDisplayValue("waiting")).toBeInTheDocument())
      expect(screen.queryByRole("alert")).not.toBeInTheDocument()
      expect(updateButton()).toBeEnabled()
    })

    it("a push still waiting in the queue counts as unsaved when leaving", async () => {
      installApi({ models: { general: 7 } })
      failFirstRead(Number(AGENT_ID))
      render(<AgentBuilder agentId={AGENT_ID} />)
      await screen.findByRole("alert")
      expect(confirmLeave()).toBe(true)
      expect(confirmSpy).not.toHaveBeenCalled()

      act(() => chatProps.current!.onUpdateConfig({ id: Number(AGENT_ID), name: "waiting" }))

      expect(confirmLeave()).toBe(true)
      expect(confirmSpy).toHaveBeenCalledTimes(1)
    })
  })
})
