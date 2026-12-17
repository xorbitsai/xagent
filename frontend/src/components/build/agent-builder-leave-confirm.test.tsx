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
  inTeam: false,
}))

vi.mock("@/contexts/auth-context", () => ({
  useAuth: () => ({ token: "token", user: authUser.current, inTeam: authUser.inTeam }),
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
  Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn(), warning: vi.fn(), dismiss: vi.fn() })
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

type ChatTestProps = {
  onUpdateConfig: (u: any) => void
  onReplyingChange?: (replying: boolean) => void
  sendBlocked?: boolean
  agentConfig: { id?: number }
}
// `first` is the onUpdateConfig of the first render: the chat's socket keeps
// the callback of the render that opened it, so pushes go through that one.
const chatProps = vi.hoisted(() => ({
  current: null as null | ChatTestProps,
  first: null as null | ChatTestProps["onUpdateConfig"],
}))
// What the page gave the chat on every render, for the tests about when the
// chat is released.
const chatRenders = vi.hoisted(() => ({
  current: [] as Array<{ sendBlocked: boolean; id: number | undefined }>,
}))
// Most tests call the chat's callbacks directly; the ones about the user's
// Create and an assistant reply use the real chat.
const realChat = vi.hoisted(() => ({ current: false }))
vi.mock("@/components/build/agent-builder-chat", async () => {
  const actual = await vi.importActual<typeof import("@/components/build/agent-builder-chat")>(
    "@/components/build/agent-builder-chat"
  )
  return {
    ...actual,
    AgentBuilderChat: (props: ChatTestProps) => {
      chatProps.current = props
      chatProps.first ??= props.onUpdateConfig
      chatRenders.current.push({ sendBlocked: !!props.sendBlocked, id: props.agentConfig.id })
      if (realChat.current) return <actual.AgentBuilderChat {...(props as any)} />
      return null
    },
  }
})
// The real module's other exports stay: the chat reads EXECUTION_MODES from it.
vi.mock("@/components/chat/ChatInput", async () => ({
  ...(await vi.importActual<typeof import("@/components/chat/ChatInput")>("@/components/chat/ChatInput")),
  ChatInput: ({
    onSend,
    isLoading,
  }: {
    onSend?: (message: string) => void | Promise<void>
    isLoading?: boolean
  }) => (
    <div>
      <span data-testid="input-busy">{String(!!isLoading)}</span>
      <button type="button" onClick={() => onSend?.("chat input message")}>
        send-chat-input
      </button>
    </div>
  ),
}))
vi.mock("@/components/chat/ChatMessage", () => ({
  ChatMessage: ({
    onSendInteraction,
  }: {
    onSendInteraction?: (text: string, files?: File[], meta?: unknown) => Promise<void>
  }) => {
    const [status, setStatus] = React.useState("idle")
    return (
      <div>
        <button
          type="button"
          onClick={async () => {
            try {
              await onSendInteraction?.("answer", [], {})
              setStatus("sent")
            } catch {
              setStatus("not_sent")
            }
          }}
        >
          send-interaction
        </button>
        <span data-testid="interaction-status">{status}</span>
      </div>
    )
  },
}))
vi.mock("@/components/ui/scroll-area", () => ({
  ScrollArea: React.forwardRef<HTMLDivElement, React.HTMLAttributes<HTMLDivElement>>(
    ({ children, ...props }, ref) => (
      <div ref={ref} {...props}>
        {children}
      </div>
    )
  ),
}))
vi.mock("@/components/file/file-attachment", () => ({
  FileAttachment: () => null,
}))
type HistoryProps = {
  onRolledBack: () => void
  onRollbackPendingChange: (pending: boolean) => void
}
const historyProps = vi.hoisted(() => ({ current: null as null | HistoryProps }))
// Most tests call the panel's callbacks directly; the ones about overlapping
// rollbacks switch to the real panel and its real rollback dialog.
const realHistory = vi.hoisted(() => ({ current: false }))
vi.mock("@/components/build/agent-history-panel", async () => {
  const actual = await vi.importActual<typeof import("@/components/build/agent-history-panel")>(
    "@/components/build/agent-history-panel"
  )
  return {
    ...actual,
    AgentHistoryPanel: (props: HistoryProps & React.ComponentProps<typeof actual.AgentHistoryPanel>) => {
      if (realHistory.current) return <actual.AgentHistoryPanel {...props} />
      historyProps.current = props
      return null
    },
  }
})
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
  // The ownership and visibility controls, shown only to a team member.
  SelectRadix: ({
    value,
    onValueChange,
    children,
  }: {
    value?: string
    onValueChange: (value: string) => void
    children?: React.ReactNode
  }) => (
    <select
      data-testid="radix-select"
      value={value ?? ""}
      onChange={(e) => onValueChange(e.target.value)}
    >
      {children}
    </select>
  ),
  SelectTrigger: () => null,
  SelectValue: () => null,
  SelectContent: ({ children }: { children?: React.ReactNode }) => <>{children}</>,
  SelectItem: ({ value, children }: { value: string; children?: React.ReactNode }) => (
    <option value={value}>{children}</option>
  ),
}))
vi.mock("@/components/build/agent-ssh-bindings", () => ({
  AgentSshBindings: () => null,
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
  chatProps.first = null
  chatRenders.current = []
  historyProps.current = null
  authUser.current = { id: "1", is_admin: false }
  authUser.inTeam = false
  ;(globalThis as any).WebSocket = vi.fn()
  confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true)
})

afterEach(() => {
  realHistory.current = false
  realChat.current = false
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
      chatProps.first!(update)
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
      chatProps.first!({ id: Number(AGENT_ID), ...update })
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

  it("a reload the page asked for that fails keeps the pushes out of the old form and Update off until Retry loads the agent", async () => {
    await open()
    const held = holdReads()
    await startReload()
    push({ name: "waiting" })

    await act(async () => held[0](new Response("boom", { status: 500 })))
    expect(screen.queryByDisplayValue("waiting")).not.toBeInTheDocument()
    expect(screen.getByRole("alert")).toBeInTheDocument()
    expect(updateButton()).toBeDisabled()
    push({ description: "after the failure" })
    expect(screen.queryByDisplayValue("after the failure")).not.toBeInTheDocument()

    fireEvent.click(screen.getByText("builds.editor.loadFailed.retry"))
    await act(async () => held[1](new Response("boom", { status: 500 })))
    expect(screen.getByRole("alert")).toBeInTheDocument()
    expect(screen.queryByDisplayValue("waiting")).not.toBeInTheDocument()

    fireEvent.click(screen.getByText("builds.editor.loadFailed.retry"))
    await act(async () => held[2]())
    expect(screen.getByDisplayValue("waiting")).toBeInTheDocument()
    expect(screen.getByDisplayValue("after the failure")).toBeInTheDocument()
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    unsaved()
  })

  it("a load still in flight when a reload is requested cannot clear the mark by succeeding in the gap before its cleanup", async () => {
    await open()
    const held = holdReads()
    await startReload()
    push({ name: "waiting" })

    // The older load (held[0]) succeeds after the page asks to read again but
    // before React renders and runs the effect cleanup that would stop it.
    await act(async () => {
      historyProps.current!.onRolledBack()
      held[0]()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    await waitFor(() => expect(held.length).toBe(2))
    await act(async () => held[1](new Response("boom", { status: 500 })))

    expect(screen.getByRole("alert")).toBeInTheDocument()
    expect(screen.queryByDisplayValue("waiting")).not.toBeInTheDocument()
    expect(updateButton()).toBeDisabled()
  })

  it.each([
    ["no reload asked for before", false],
    ["after a reload that succeeded", true],
  ])("a load the page did not ask for that fails (%s) puts the pushes into the form and keeps it usable", async (_l, reloadedBefore) => {
    installApi({ models: { general: 7 } })
    const view = render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
    const held = holdReads()
    if (reloadedBefore) {
      await startReload()
      await act(async () => held[0]())
    }
    const n = held.length
    // A change of the signed-in user's admin flag reads the agent again by itself.
    authUser.current = { id: "1", is_admin: true }
    view.rerender(<AgentBuilder agentId={AGENT_ID} />)
    await waitFor(() => expect(held.length).toBe(n + 1))
    push({ name: "waiting" })

    await act(async () => held[n](new Response("boom", { status: 500 })))

    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    expect(screen.getByDisplayValue("waiting")).toBeInTheDocument()
    unsaved()
  })

  it.each([
    ["nothing typed", false, true, 0],
    ["typed text, declined", true, false, 1],
    ["typed text, accepted", true, true, 1],
  ])("Retry asks before discarding the form's unsaved edits: %s", async (_l, typed, accept, asks) => {
    await open()
    const held = holdReads()
    await startReload()
    await act(async () => held[0](new Response("boom", { status: 500 })))
    if (typed) fireEvent.change(nameBox(), { target: { value: "typed" } })
    confirmSpy.mockClear()
    confirmSpy.mockReturnValue(accept)

    fireEvent.click(screen.getByText("builds.editor.loadFailed.retry"))

    expect(confirmSpy).toHaveBeenCalledTimes(asks)
    if (asks) expect(confirmSpy).toHaveBeenCalledWith("builds.editor.loadFailed.discardConfirm")
    expect(held.length).toBe(accept ? 2 : 1)
    if (!accept) {
      expect(screen.getByDisplayValue("typed")).toBeInTheDocument()
      expect(screen.getByRole("alert")).toBeInTheDocument()
    } else if (typed) {
      await act(async () => held[1]())
      expect(screen.queryByDisplayValue("typed")).not.toBeInTheDocument()
      expect(screen.getByDisplayValue("Seed Test Agent")).toBeInTheDocument()
    }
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
    act(() => historyProps.current!.onRollbackPendingChange(true))
    backToForm()

    push({ name: "waiting" })
    expect(screen.queryByDisplayValue("waiting")).not.toBeInTheDocument()

    // The dialog's order on a rollback: the reload starts, then the request ends.
    act(() => {
      historyProps.current!.onRolledBack()
      historyProps.current!.onRollbackPendingChange(false)
    })
    await act(async () => held[0]())

    expect(screen.getByDisplayValue("waiting")).toBeInTheDocument()
  })

  it("the Chat button asks before leaving while an assistant edit is still waiting", async () => {
    installApi({ models: { general: 7 }, status: "published" })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
    await openHistory()
    act(() => historyProps.current!.onRollbackPendingChange(true))
    backToForm()
    push({ name: "waiting" })
    expect(screen.queryByDisplayValue("waiting")).not.toBeInTheDocument()
    const chat = screen.getByText("builds.editor.header.startChat").closest("button")!
    expect(chat).toBeEnabled()
    const taskHref = `/task?agent=${AGENT_ID}`

    confirmSpy.mockReturnValue(false)
    fireEvent.click(chat)
    expect(confirmSpy).toHaveBeenCalledTimes(1)
    expect(routerPush).not.toHaveBeenCalledWith(taskHref)

    confirmSpy.mockReturnValue(true)
    fireEvent.click(chat)
    expect(confirmSpy).toHaveBeenCalledTimes(2)
    expect(routerPush).toHaveBeenCalledWith(taskHref)
  })

  it("a rollback that fails puts the waiting push into the form as it is", async () => {
    await open()
    await openHistory()
    act(() => historyProps.current!.onRollbackPendingChange(true))
    backToForm()
    push({ name: "waiting" })

    act(() => historyProps.current!.onRollbackPendingChange(false))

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
    act(() => historyProps.current!.onRollbackPendingChange(true))
    backToForm()
    push({ name: "from assistant" })

    act(() => historyProps.current!.onRollbackPendingChange(false))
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
        act(() => chatProps.first!({ id, created: true, name: "Fresh" }))
      }
      await screen.findByRole("alert")
      expect(updateButton()).toBeDisabled()

      act(() => chatProps.first!({ id, name: "waiting" }))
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

      act(() => chatProps.first!({ id: Number(AGENT_ID), name: "waiting" }))

      expect(confirmLeave()).toBe(true)
      expect(confirmSpy).toHaveBeenCalledTimes(1)
    })
  })
})

describe("assistant edits that wait while loads, rollbacks and saves overlap", () => {
  // The real history panel and its real rollback dialog drive these: only the
  // network is replaced. Every request the test must control is held until it
  // is released with the response the test wants.
  type Resolver = (response?: Response) => void
  const ok = (body: unknown) => new Response(JSON.stringify(body), { status: 200 })
  const failure = (status: number) =>
    status === 409
      ? new Response(JSON.stringify({ detail: { code: "version_conflict" } }), { status })
      : new Response(JSON.stringify({ detail: "x" }), { status })

  const server = (opts: { holdReadsFrom?: number; failReads?: number[] } = {}) => {
    installApi({ models: { general: 7 } })
    const base = apiRequestMock.getMockImplementation()!
    let readNo = 0
    const reads: Resolver[] = []
    const rollbacks: Resolver[] = []
    const log: string[] = []
    apiRequestMock.mockImplementation((url: string, o?: { method?: string }) => {
      const u = String(url)
      if (u.endsWith(`/api/agents/${AGENT_ID}`) && !o?.method) {
        readNo += 1
        log.push(`GET agent #${readNo}`)
        if (opts.failReads?.includes(readNo)) {
          return Promise.resolve(new Response("boom", { status: 500 }))
        }
        if (opts.holdReadsFrom !== undefined && readNo >= opts.holdReadsFrom) {
          return new Promise<Response>((resolve) => {
            reads.push((override) => resolve(override ?? (base(url, o) as Promise<Response>)))
          })
        }
        return base(url, o)
      }
      if (u.includes(`/api/agents/${AGENT_ID}/versions?`)) {
        const version = (n: number) => ({
          version_no: n,
          kind: n === 1 ? "create" : "save",
          created_at: "2026-11-01T10:00:00Z",
          actor_kind: "user",
          actor_user_id: 1,
          actor_source: "web",
          changed_fields: n === 1 ? [] : ["instructions"],
        })
        return Promise.resolve(ok({ current_version_no: 3, items: [version(3), version(2), version(1)] }))
      }
      if (u.includes(`/api/agents/${AGENT_ID}/rollback-preview`)) {
        const v = Number(new URL(u).searchParams.get("version"))
        return Promise.resolve(
          ok({ version_no: v, current_version_no: 3, changed_fields: ["instructions"], kept_models: [], problems: [], can_roll_back: true })
        )
      }
      if (u.endsWith(`/api/agents/${AGENT_ID}/rollback`) && o?.method === "POST") {
        log.push("POST rollback")
        return new Promise<Response>((resolve) => {
          rollbacks.push((override) =>
            resolve(override ?? ok({ status: "applied", version_no: 4, restored_from_version_no: 1 }))
          )
        })
      }
      return base(url, o)
    })
    return { reads, rollbacks, log }
  }

  const push = (update: Record<string, unknown>) =>
    act(() => {
      chatProps.first!({ id: Number(AGENT_ID), ...update })
    })
  const rollbackButtons = () =>
    screen.getAllByRole("button", { name: /builds.editor.history.rollback.action/ })
  const showHistory = async () => {
    fireEvent.click(screen.getByText("builds.editor.viewTabs.history"))
    await waitFor(() => expect(rollbackButtons().length).toBeGreaterThan(0))
  }
  // The user clicks Rollback on a row, waits for the preview, clicks Confirm.
  const rollBackRow1 = async () => {
    fireEvent.click(rollbackButtons()[1])
    const confirm = await screen.findByRole("button", { name: /builds.editor.history.rollback.confirm/ })
    await waitFor(() => expect(confirm).toBeEnabled())
    fireEvent.click(confirm)
  }
  const settle = () =>
    act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50))
    })
  const inForm = (value: string) => screen.queryByDisplayValue(value) !== null
  const leaveAsks = () => {
    confirmSpy.mockClear()
    confirmLeave()
    return confirmSpy.mock.calls.length
  }

  beforeEach(() => {
    realHistory.current = true
  })

  type Srv = ReturnType<typeof server>
  // The first rollback succeeded and its reload is held; the second rollback
  // is in flight. Returns the index of the rollback request still pending.
  const reloadAndSecondRollbackPending = async () => {
    const srv = server({ holdReadsFrom: 2 })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
    await showHistory()
    await rollBackRow1()
    await act(async () => srv.rollbacks[0]())
    await waitFor(() => expect(srv.reads.length).toBe(1))
    await waitFor(() =>
      expect(screen.queryByRole("button", { name: /builds.editor.history.rollback.confirm/ })).toBeNull()
    )
    await rollBackRow1()
    await waitFor(() => expect(srv.rollbacks.length).toBe(2))
    return { srv, rollback: 1 }
  }
  // The load is still pending and a rollback request is in flight.
  const loadAndRollbackPending = async (kind: "first load" | "reload after a rollback" | "retry") => {
    if (kind === "reload after a rollback") return reloadAndSecondRollbackPending()
    const srv: Srv =
      kind === "first load"
        ? server({ holdReadsFrom: 1 })
        : server({ failReads: [1], holdReadsFrom: 2 })
    render(<AgentBuilder agentId={AGENT_ID} />)
    if (kind === "retry") {
      await screen.findByRole("alert")
      fireEvent.click(screen.getByText("builds.editor.loadFailed.retry"))
    }
    await waitFor(() => expect(srv.reads.length).toBe(1))
    await showHistory()
    await rollBackRow1()
    await waitFor(() => expect(srv.rollbacks.length).toBe(1))
    return { srv, rollback: 0 }
  }

  it.each([
    ["first load", 500],
    ["first load", 409],
    ["reload after a rollback", 500],
    ["reload after a rollback", 409],
    ["retry", 500],
    ["retry", 409],
  ] as const)(
    "a %s still loading when the rollback request fails (status %s): the push keeps waiting for the load",
    async (kind, status) => {
      const { srv, rollback } = await loadAndRollbackPending(kind)
      push({ name: "waiting" })

      await act(async () => srv.rollbacks[rollback](failure(status)))
      expect(inForm("waiting")).toBe(false)
      expect(leaveAsks()).toBe(1)

      await act(async () => srv.reads[0]())
      await settle()
      expect(inForm("waiting")).toBe(true)
      expect(leaveAsks()).toBe(1)
    }
  )

  it("a failed rollback and a failed retry do not put the push into the blank form", async () => {
    const { srv, rollback } = await loadAndRollbackPending("retry")
    push({ name: "waiting" })
    await act(async () => srv.rollbacks[rollback](failure(500)))
    expect(inForm("waiting")).toBe(false)

    await act(async () => srv.reads[0](new Response("boom", { status: 500 })))
    await screen.findByText("builds.editor.loadFailed.message")

    expect(inForm("waiting")).toBe(false)
    expect(leaveAsks()).toBe(1)

    fireEvent.click(screen.getByText("builds.editor.loadFailed.retry"))
    await waitFor(() => expect(srv.reads.length).toBe(2))
    await act(async () => srv.reads[1]())
    await waitFor(() => expect(inForm("waiting")).toBe(true))
  })

  it.each([
    ["first load", "succeeds", undefined],
    ["reload after a rollback", "succeeds", undefined],
    ["reload after a rollback", "fails", new Response("boom", { status: 500 })],
  ] as const)(
    "a %s that %s before the rollback request answers does not let the push in",
    async (kind, _outcome, loadResponse) => {
      const { srv, rollback } = await loadAndRollbackPending(kind)
      push({ name: "waiting" })

      await act(async () => srv.reads[0](loadResponse))
      await settle()
      expect(inForm("waiting")).toBe(false)
      // A failed reload after a rollback leaves the form from before it, so the
      // failure message is up. (The open rollback dialog hides it from roles.)
      expect(screen.queryByText("builds.editor.loadFailed.message") !== null).toBe(loadResponse !== undefined)

      await act(async () => srv.rollbacks[rollback]())
      await waitFor(() => expect(srv.reads.length).toBe(2))
      expect(inForm("waiting")).toBe(false)
      await act(async () => srv.reads[1]())
      await settle()

      expect(inForm("waiting")).toBe(true)
      expect(leaveAsks()).toBe(1)
    }
  )

  it.each([500, 409] as const)(
    "a rollback that fails (%s) after the load ended puts the push into the current form",
    async (status) => {
      const { srv, rollback } = await loadAndRollbackPending("reload after a rollback")
      await act(async () => srv.reads[0]())
      await settle()
      push({ name: "waiting" })
      expect(inForm("waiting")).toBe(false)

      await act(async () => srv.rollbacks[rollback](failure(status)))

      expect(inForm("waiting")).toBe(true)
      expect(leaveAsks()).toBe(1)
    }
  )

  it("a push made while a rollback request is in flight lands once the reload that follows it ends", async () => {
    const srv = server({ holdReadsFrom: 2 })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
    await showHistory()
    await rollBackRow1()
    await waitFor(() => expect(srv.rollbacks.length).toBe(1))
    push({ name: "waiting" })
    expect(inForm("waiting")).toBe(false)

    await act(async () => srv.rollbacks[0]())
    await waitFor(() => expect(srv.reads.length).toBe(1))
    expect(inForm("waiting")).toBe(false)
    await act(async () => srv.reads[0]())

    await waitFor(() => expect(inForm("waiting")).toBe(true))
    expect(leaveAsks()).toBe(1)
  })

  it.each([500, 409] as const)(
    "a rollback that fails (%s) with nothing else loading puts the push into the form and reloads nothing",
    async (status) => {
      const srv = server({ holdReadsFrom: 2 })
      render(<AgentBuilder agentId={AGENT_ID} />)
      await loaded()
      await showHistory()
      await rollBackRow1()
      await waitFor(() => expect(srv.rollbacks.length).toBe(1))
      push({ name: "waiting" })
      expect(inForm("waiting")).toBe(false)

      await act(async () => srv.rollbacks[0](failure(status)))

      expect(inForm("waiting")).toBe(true)
      expect(srv.log.filter((entry) => entry.startsWith("GET agent"))).toEqual(["GET agent #1"])
      expect(leaveAsks()).toBe(1)
    }
  )

  describe("a save in flight at the same time", () => {
    const startSave = async (srv: Srv) => {
      fireEvent.change(screen.getByDisplayValue("Seed Test Agent"), { target: { value: "My edit" } })
      const save = (() => {
        const base = apiRequestMock.getMockImplementation()!
        let release!: Resolver
        apiRequestMock.mockImplementation((url: string, o?: { method?: string }) => {
          if (o?.method === "PUT") {
            return new Promise<Response>((resolve) => {
              release = (override) => resolve(override ?? (base(url, o) as Promise<Response>))
            })
          }
          return base(url, o)
        })
        return { release: (response?: Response) => release(response) }
      })()
      fireEvent.click(updateButton())
      await screen.findByText("builds.editor.header.updating")
      await showHistory()
      await rollBackRow1()
      await waitFor(() => expect(srv.rollbacks.length).toBe(1))
      return save
    }

    it("the reload after a rollback ends before the save: the push waits for the save", async () => {
      const srv = server({ holdReadsFrom: 2 })
      render(<AgentBuilder agentId={AGENT_ID} />)
      await loaded()
      const save = await startSave(srv)
      push({ description: "waiting" })

      await act(async () => srv.rollbacks[0]())
      await waitFor(() => expect(srv.reads.length).toBe(1))
      await act(async () => srv.reads[0]())
      await settle()
      expect(inForm("waiting")).toBe(false)

      await act(async () => save.release())
      await settle()

      expect(inForm("waiting")).toBe(true)
      expect(leaveAsks()).toBe(1)
    })

    it("the save ends before the reload after a rollback: the push waits for the reload", async () => {
      const srv = server({ holdReadsFrom: 2 })
      render(<AgentBuilder agentId={AGENT_ID} />)
      await loaded()
      const save = await startSave(srv)
      push({ description: "waiting" })

      await act(async () => srv.rollbacks[0]())
      await waitFor(() => expect(srv.reads.length).toBe(1))
      await act(async () => save.release())
      await settle()
      expect(inForm("waiting")).toBe(false)

      await act(async () => srv.reads[0]())
      await settle()

      expect(inForm("waiting")).toBe(true)
      expect(leaveAsks()).toBe(1)
    })

    it("the save ends before the rollback request answers: the push waits for the answer", async () => {
      const srv = server({ holdReadsFrom: 2 })
      render(<AgentBuilder agentId={AGENT_ID} />)
      await loaded()
      const save = await startSave(srv)
      push({ description: "waiting" })

      await act(async () => save.release())
      await settle()
      expect(inForm("waiting")).toBe(false)

      await act(async () => srv.rollbacks[0](failure(500)))

      expect(inForm("waiting")).toBe(true)
      expect(leaveAsks()).toBe(1)
    })
  })
})

class MockSocket {
  static OPEN = 1
  static instances: MockSocket[] = []
  readyState = 0
  sent: Array<Record<string, unknown>> = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: string }) => void) | null = null
  onerror: ((event?: unknown) => void) | null = null
  onclose: (() => void) | null = null
  constructor(public url: string) {
    MockSocket.instances.push(this)
  }
  send(message: string) {
    this.sent.push(JSON.parse(message))
  }
  close() {
    this.readyState = 3
    this.onclose?.()
  }
  open() {
    this.readyState = MockSocket.OPEN
    this.onopen?.()
  }
  frame(payload: Record<string, unknown>) {
    this.onmessage?.({ data: JSON.stringify(payload) })
  }
}

describe("on the create page, the user's Create and an assistant reply", () => {
  const ok = (body: unknown) => new Response(JSON.stringify(body), { status: 200 })
  const toolEnd = (toolName: string, result: Record<string, unknown>, params: Record<string, unknown>) => ({
    type: "trace_event",
    event_id: `${toolName}-end`,
    event_type: "tool_execution_end",
    data: { tool_name: toolName, tool_params: params, result },
  })
  const createButton = () =>
    screen.getByText(/builds\.editor\.header\.(create|creating)$/).closest("button") as HTMLButtonElement
  const createPosts = () =>
    apiRequestMock.mock.calls.filter(
      ([url, o]) => String(url).endsWith("/api/agents") && (o as any)?.method === "POST"
    ).length

  // The user fills the create page; the POST is held until the test answers it.
  const openCreatePage = async () => {
    window.history.replaceState(null, "", "/build/new")
    installApi({ models: { general: 7 } })
    const base = apiRequestMock.getMockImplementation()!
    let answerPost!: (response: Response) => void
    apiRequestMock.mockImplementation((url: string, o?: { method?: string }) => {
      const u = String(url)
      if (o?.method === "POST" && u.endsWith("/api/agents")) {
        return new Promise<Response>((resolve) => {
          answerPost = resolve
        })
      }
      if (u.endsWith("/api/agents/12") && !o?.method) {
        return Promise.resolve(ok({ ...agentResponse({ general: 7 }), id: 12, name: "Assistant created 12" }))
      }
      if (u.endsWith("/api/agents/13") && !o?.method) {
        return Promise.resolve(ok({ ...agentResponse({ general: DEFAULT_MODEL_ID }), id: 13, name: "User created 13" }))
      }
      return base(url, o)
    })
    render(<AgentBuilder />)
    const nameInput = await screen.findByPlaceholderText("builds.configForm.name.placeholder")
    fireEvent.change(nameInput, { target: { value: "My draft" } })
    const editor = document.querySelector("[contenteditable]") as HTMLElement
    editor.textContent = "You are a new agent."
    fireEvent.input(editor)
    await waitFor(() => expect(generalSelect().value).toBe(String(DEFAULT_MODEL_ID)))
    return {
      answerCreated: () =>
        act(async () =>
          answerPost(ok({ ...agentResponse({ general: DEFAULT_MODEL_ID }), id: 13, name: "User created 13" }))
        ),
      failCreate: () =>
        act(async () => answerPost(new Response(JSON.stringify({ detail: "no" }), { status: 500 }))),
    }
  }

  describe("with the real chat", () => {
    beforeEach(() => {
      realChat.current = true
      MockSocket.instances = []
      ;(globalThis as any).WebSocket = MockSocket
    })

    const sendFromInput = async () => {
      fireEvent.click(screen.getByText("send-chat-input"))
      const ws = MockSocket.instances[MockSocket.instances.length - 1]
      await act(async () => ws.open())
      await waitFor(() => expect(ws.sent.length).toBeGreaterThan(0))
      return ws
    }

    it("never run at the same time: a running reply keeps Create off, and the agent the assistant creates is entered with its proposal in the form", async () => {
      // A reply is running first.
      await openCreatePage()
      const ws = await sendFromInput()
      expect(ws.sent[0].id).toBeUndefined()
      expect(createButton()).toBeDisabled()
      fireEvent.click(createButton())
      expect(createPosts()).toBe(0)

      act(() => ws.frame(toolEnd("create_agent", { status: "success", agent_id: 12, agent_name: "Assistant created 12" }, { name: "Assistant created 12" })))
      await waitFor(() => expect(window.location.pathname).toBe("/build/12"))
      act(() =>
        ws.frame(toolEnd("update_agent", { status: "proposed", agent_id: 12, proposed: { description: "meant for 12" } }, { agent_id: 12, description: "raw" }))
      )
      await waitFor(() => expect(screen.getByDisplayValue("meant for 12")).toBeInTheDocument())
    })

    it("never run at the same time: a running Create blocks the input and the clarification form, and the next message names the agent it created", async () => {
      const create = await openCreatePage()
      fireEvent.click(createButton())
      await screen.findByText("builds.editor.header.creating")
      expect(createPosts()).toBe(1)

      fireEvent.click(screen.getByText("send-chat-input"))
      fireEvent.click(screen.getByText("send-interaction"))
      await waitFor(() => expect(screen.getByTestId("interaction-status")).toHaveTextContent("not_sent"))
      expect(screen.getByTestId("input-busy")).toHaveTextContent("true")
      expect(MockSocket.instances).toHaveLength(0)

      await create.answerCreated()
      await waitFor(() => expect(window.location.pathname).toBe("/build/13"))
      await waitFor(() => expect(screen.getByTestId("input-busy")).toHaveTextContent("false"))

      const ws = await sendFromInput()
      expect(ws.sent[0].id).toBe(13)
    })
  })

  describe("with the chat's props recorded", () => {
    const rendersAfter = (start: number) => chatRenders.current.slice(start)

    it.each([
      ["succeeds", true],
      ["fails", false],
    ])("the chat is released in the render that opens the created agent, or when the Create %s", async (_label, succeeds) => {
      const create = await openCreatePage()
      const start = chatRenders.current.length
      fireEvent.click(createButton())
      await screen.findByText("builds.editor.header.creating")

      if (succeeds) await create.answerCreated()
      else await create.failCreate()
      await waitFor(() => expect(screen.queryByText("builds.editor.header.creating")).not.toBeInTheDocument())

      const renders = rendersAfter(start)
      expect(renders[0].sendBlocked).toBe(true)
      expect(renders[renders.length - 1]).toEqual({ sendBlocked: false, id: succeeds ? 13 : undefined })
      if (succeeds) {
        // No render has the chat released while the page has no agent yet.
        expect(renders.some((r) => !r.sendBlocked && r.id === undefined)).toBe(false)
      }
    })
  })
})

describe("on an open agent, a reply and Update", () => {
  it("a reply leaves Update alone", async () => {
    installApi({ models: { general: 7 } })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
    fireEvent.change(nameBox(), { target: { value: "Renamed" } })

    act(() => chatProps.current!.onReplyingChange!(true))

    expect(updateButton().closest("button")).toBeEnabled()
  })

  it("Update leaves the chat alone", async () => {
    installApi({ models: { general: 7 } })
    const base = apiRequestMock.getMockImplementation()!
    apiRequestMock.mockImplementation((url: string, o?: { method?: string }) =>
      o?.method === "PUT" ? new Promise<Response>(() => {}) : base(url, o)
    )
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
    fireEvent.change(nameBox(), { target: { value: "Renamed" } })

    fireEvent.click(updateButton())
    await screen.findByText("builds.editor.header.updating")

    expect(chatProps.current!.sendBlocked).toBe(false)
  })
})

describe("Update sends the version the page saw and handles a refusal", () => {
  const stored = (versionNo: number | null) => ({ current: { current_version_no: versionNo } as Record<string, unknown> })

  // Records every PUT body and answers it with the next scripted response.
  const scriptSaves = (answers: Array<() => Response>) => {
    const base = apiRequestMock.getMockImplementation()!
    const bodies: Array<Record<string, unknown>> = []
    apiRequestMock.mockImplementation((url: string, o?: { method?: string; body?: string }) => {
      if (o?.method === "PUT") {
        bodies.push(JSON.parse(o.body || "{}"))
        const next = answers[Math.min(bodies.length - 1, answers.length - 1)]
        return Promise.resolve(next())
      }
      return base(url, o)
    })
    return bodies
  }
  const saved = (versionNo: number) => () =>
    new Response(JSON.stringify({ ...agentResponse({ general: 7 }), current_version_no: versionNo }), { status: 200 })
  const refused = (current: number | null) => () =>
    new Response(
      JSON.stringify({
        detail: { code: "version_conflict", message: "newer", ...(current === null ? {} : { current_version_no: current }) },
      }),
      { status: 409 }
    )
  const edit = (value: string) =>
    fireEvent.change(screen.getByPlaceholderText("builds.configForm.description.placeholder"), { target: { value } })
  const update = async () => {
    fireEvent.click(updateButton())
    await waitFor(() => expect(screen.getByText("builds.editor.header.update")).toBeInTheDocument())
  }
  const openAt = async (versionNo: number | null) => {
    const patch = stored(versionNo)
    installApi({ models: { general: 7 }, storedPatch: patch })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
    return patch
  }

  it("sends the loaded version, then the version each save returned", async () => {
    await openAt(3)
    const bodies = scriptSaves([saved(4), saved(5)])

    edit("one")
    await update()
    edit("two")
    await update()

    expect(bodies.map((b) => b.base_version_no)).toEqual([3, 4])
  })

  it("sends nothing when the agent's detail carried no version number", async () => {
    await openAt(null)
    const bodies = scriptSaves([saved(1)])

    edit("one")
    await update()

    expect("base_version_no" in bodies[0]).toBe(false)
  })

  it("keeps the base through publishing and through the assistant editing another agent", async () => {
    await openAt(3)
    const bodies = scriptSaves([saved(4)])
    fireEvent.click(screen.getByText("builds.editor.header.publish"))
    await waitFor(() => expect(apiRequestMock.mock.calls.some(([u]) => String(u).endsWith("/publish"))).toBe(true))
    act(() => chatProps.first!({ id: 9, reportedAgentName: "Other" }))

    edit("one")
    await update()

    expect(bodies[0].base_version_no).toBe(3)
  })

  it("takes the base from the reload that follows a rollback", async () => {
    const patch = await openAt(3)
    const bodies = scriptSaves([saved(8)])
    patch.current = { current_version_no: 7 }
    fireEvent.click(screen.getByText("builds.editor.viewTabs.history"))
    await waitFor(() => expect(historyProps.current).not.toBeNull())
    act(() => historyProps.current!.onRolledBack())
    fireEvent.click(screen.getByText("builds.editor.viewTabs.configure"))
    await waitFor(() => expect(screen.getByDisplayValue("Seed Test Agent")).toBeInTheDocument())

    edit("one")
    await update()

    expect(bodies[0].base_version_no).toBe(7)
  })

  describe("when the server refuses the save as stale", () => {
    const startStale = async (current: number | null) => {
      const patch = await openAt(3)
      const bodies = scriptSaves([refused(current), saved(10)])
      edit("mine")
      fireEvent.click(updateButton())
      await screen.findByText("builds.editor.conflict.title")
      return { patch, bodies }
    }

    it("keeps the form and the base, shows the notice and no error toast", async () => {
      const { bodies } = await startStale(9)

      expect(screen.getByText("builds.editor.conflict.description")).toBeInTheDocument()
      expect(toastMock.error).not.toHaveBeenCalled()
      expect(screen.getByDisplayValue("mine")).toBeInTheDocument()
      expect(updateButton()).toBeEnabled()

      fireEvent.click(screen.getByText("builds.editor.conflict.keepEditing"))
      await waitFor(() => expect(screen.queryByText("builds.editor.conflict.title")).not.toBeInTheDocument())
      fireEvent.click(updateButton())
      await waitFor(() => expect(bodies).toHaveLength(2))
      expect(bodies[1].base_version_no).toBe(3)
    })

    it("words the notice without a number when the server gave none", async () => {
      await startStale(null)

      expect(screen.getByText("builds.editor.conflict.descriptionNoNumber")).toBeInTheDocument()
    })

    it("keeps an assistant edit that arrived during the save", async () => {
      await openAt(3)
      const base = apiRequestMock.getMockImplementation()!
      let answer!: () => void
      apiRequestMock.mockImplementation((url: string, o?: { method?: string }) =>
        o?.method === "PUT"
          ? new Promise<Response>((resolve) => {
              answer = () => resolve(refused(9)())
            })
          : base(url, o)
      )
      edit("mine")
      fireEvent.click(updateButton())
      await screen.findByText("builds.editor.header.updating")
      act(() => chatProps.first!({ id: Number(AGENT_ID), name: "from assistant" }))

      await act(async () => answer())

      await screen.findByText("builds.editor.conflict.title")
      expect(screen.getByDisplayValue("from assistant")).toBeInTheDocument()
      expect(screen.getByDisplayValue("mine")).toBeInTheDocument()
    })

    it.each([
      ["declined", false],
      ["accepted", true],
    ])("Reload latest asks first and %s", async (_l, accept) => {
      const { patch, bodies } = await startStale(9)
      patch.current = { current_version_no: 9, name: "Latest name" }
      const gets = () =>
        apiRequestMock.mock.calls.filter(
          ([u, o]) => String(u).endsWith(`/api/agents/${AGENT_ID}`) && !(o as { method?: string })?.method
        ).length
      const before = gets()
      confirmSpy.mockReturnValue(accept)

      fireEvent.click(screen.getByText("builds.editor.conflict.reload"))

      expect(confirmSpy).toHaveBeenCalledTimes(1)
      expect(confirmSpy).toHaveBeenCalledWith("builds.editor.loadFailed.discardConfirm")
      if (!accept) {
        expect(gets()).toBe(before)
        expect(screen.getByText("builds.editor.conflict.title")).toBeInTheDocument()
        expect(screen.getByDisplayValue("mine")).toBeInTheDocument()
        return
      }
      await waitFor(() => expect(screen.getByDisplayValue("Latest name")).toBeInTheDocument())
      expect(screen.queryByText("builds.editor.conflict.title")).not.toBeInTheDocument()
      edit("again")
      fireEvent.click(updateButton())
      await waitFor(() => expect(bodies).toHaveLength(2))
      expect(bodies[1].base_version_no).toBe(9)
    })
  })

  describe("when the page loads the agent again before an earlier request answers", () => {
    // The held answer of the one request whose URL ends with ``suffix``.
    const holdAnswer = (method: string, suffix: string) => {
      const base = apiRequestMock.getMockImplementation()!
      const held: { answer?: (r: Response) => void } = {}
      apiRequestMock.mockImplementation((url: string, o?: { method?: string }) =>
        o?.method === method && String(url).endsWith(suffix) && !held.answer
          ? new Promise<Response>((resolve) => {
              held.answer = resolve
            })
          : base(url, o)
      )
      return held
    }
    const reopen = async () => {
      authUser.current = { id: "1", is_admin: !authUser.current.is_admin }
      const before = apiRequestMock.mock.calls.length
      page.rerender(<AgentBuilder agentId={AGENT_ID} />)
      await waitFor(() => expect(apiRequestMock.mock.calls.length).toBeGreaterThan(before))
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 20))
      })
    }
    let page: ReturnType<typeof render>
    const open = async (versionNo: number, status: "draft" | "published" = "draft") => {
      const patch = stored(versionNo)
      installApi({ models: { general: 7 }, storedPatch: patch, status })
      page = render(<AgentBuilder agentId={AGENT_ID} />)
      await loaded()
      return patch
    }

    it.each([
      ["saved", saved(4), "warning", "builds.editor.conflict.savedButReloaded"],
      ["refused", refused(9), "error", "builds.editor.conflict.title"],
    ] as const)("a save answered as %s after the load leaves the loaded form and number and says so", async (_l, answer, kind, notice) => {
      const patch = await open(3)
      const bodies = scriptSaves([saved(8)])
      const held = holdAnswer("PUT", `/api/agents/${AGENT_ID}`)
      edit("mine")
      fireEvent.click(updateButton())
      await waitFor(() => expect(held.answer).toBeDefined())
      patch.current = { current_version_no: 7, description: "loaded" }
      await reopen()
      expect(screen.getByDisplayValue("loaded")).toBeInTheDocument()

      await act(async () => held.answer!(answer()))

      await waitFor(() => expect(screen.getByText("builds.editor.header.update")).toBeInTheDocument())
      expect(screen.getByDisplayValue("loaded")).toBeInTheDocument()
      expect(updateButton()).toBeDisabled()
      expect(screen.queryByText("builds.editor.conflict.title")).not.toBeInTheDocument()
      expect(toastMock[kind]).toHaveBeenCalledTimes(1)
      expect(toastMock[kind]).toHaveBeenCalledWith(notice)
      expect(toastMock[kind === "warning" ? "error" : "warning"]).not.toHaveBeenCalled()
      edit("next")
      await update()
      expect(bodies[0].base_version_no).toBe(7)
    })

    it("a logo stored by a save answered after the load is not sent again", async () => {
      const patch = await open(3)
      const bodies = scriptSaves([saved(4), saved(8)])
      const held = holdAnswer("PUT", `/api/agents/${AGENT_ID}`)
      fireEvent.change(page.container.querySelector('input[type="file"][accept="image/*"]')!, {
        target: { files: [new File(["bytes"], "logo.png", { type: "image/png" })] },
      })
      fireEvent.click(updateButton())
      await waitFor(() => expect(held.answer).toBeDefined())
      patch.current = { current_version_no: 7, description: "loaded" }
      await reopen()

      await act(async () => held.answer!(saved(4)()))

      await waitFor(() => expect(screen.getByText("builds.editor.header.update")).toBeInTheDocument())
      expect(updateButton()).toBeDisabled()
      edit("next")
      await update()
      expect(bodies[0].logo_base64).toBeUndefined()
    })

    it("a logo chosen while the save waits is kept", async () => {
      const patch = await open(3)
      const bodies = scriptSaves([saved(4), saved(8)])
      const held = holdAnswer("PUT", `/api/agents/${AGENT_ID}`)
      const input = () => page.container.querySelector('input[type="file"][accept="image/*"]')!
      const choose = (name: string) =>
        fireEvent.change(input(), { target: { files: [new File([name], name, { type: "image/png" })] } })
      choose("first.png")
      fireEvent.click(updateButton())
      await waitFor(() => expect(held.answer).toBeDefined())
      patch.current = { current_version_no: 7, description: "loaded" }
      await reopen()
      choose("second.png")

      await act(async () => held.answer!(saved(4)()))

      await waitFor(() => expect(screen.getByText("builds.editor.header.update")).toBeInTheDocument())
      expect(updateButton()).not.toBeDisabled()
      await update()
      expect(bodies[0].logo_base64).toBe(`data:image/png;base64,${btoa("second.png")}`)
    })

    it.each([
      ["promote", "personal", "team", null],
      ["demote", "team", "personal", 3],
    ] as const)(
      "a save answered after the load says the ownership change (%s) was not made",
      async (_l, from, to, teamId) => {
        authUser.inTeam = true
        const patch = stored(3)
        patch.current = { current_version_no: 3, team_id: teamId }
        installApi({ models: { general: 7 }, storedPatch: patch })
        page = render(<AgentBuilder agentId={AGENT_ID} />)
        await loaded()
        scriptSaves([saved(4)])
        const held = holdAnswer("PUT", `/api/agents/${AGENT_ID}`)
        fireEvent.change(
          screen.getAllByTestId("radix-select").find((el) => (el as HTMLSelectElement).value === from)!,
          { target: { value: to } }
        )
        fireEvent.click(updateButton())
        await waitFor(() => expect(held.answer).toBeDefined())
        patch.current = { current_version_no: 7, team_id: teamId, description: "loaded" }
        await reopen()

        await act(async () => held.answer!(saved(4)()))

        await waitFor(() => expect(toastMock.warning).toHaveBeenCalledTimes(1))
        expect(toastMock.warning).toHaveBeenCalledWith("builds.editor.conflict.savedButReloadedOwnership")
        expect(
          apiRequestMock.mock.calls.filter(([url]) => /\/(promote-team|demote-personal)$/.test(String(url)))
        ).toHaveLength(0)
      }
    )

    it.each([
      ["publish", "draft"],
      ["unpublish", "published"],
    ] as const)("a %s answered after the load keeps the loaded number", async (action, status) => {
      const patch = await open(3, status)
      const bodies = scriptSaves([saved(8)])
      const held = holdAnswer("POST", `/${action}`)
      fireEvent.click(screen.getByText(`builds.editor.header.${action}`))
      await waitFor(() => expect(held.answer).toBeDefined())
      patch.current = { current_version_no: 7 }
      await reopen()

      await act(async () => held.answer!(new Response("{}", { status: 200 })))
      edit("next")
      await update()

      expect(bodies[0].base_version_no).toBe(7)
    })

    it("a load that lands while the notice is open closes it", async () => {
      const patch = await open(3)
      scriptSaves([refused(9)])
      edit("mine")
      fireEvent.click(updateButton())
      await screen.findByText("builds.editor.conflict.title")
      patch.current = { current_version_no: 9, description: "loaded" }

      await reopen()

      expect(screen.getByDisplayValue("loaded")).toBeInTheDocument()
      expect(screen.queryByText("builds.editor.conflict.title")).not.toBeInTheDocument()
    })

    it("a failed ownership change after a replaced form still says the save was stored, and its logo is not sent again", async () => {
      authUser.inTeam = true
      const patch = await open(3)
      const bodies = scriptSaves([saved(4), saved(8)])
      const held = holdAnswer("POST", `/api/agents/${AGENT_ID}/promote-team`)
      fireEvent.change(
        screen.getAllByTestId("radix-select").find((el) => (el as HTMLSelectElement).value === "personal")!,
        { target: { value: "team" } }
      )
      fireEvent.change(page.container.querySelector('input[type="file"][accept="image/*"]')!, {
        target: { files: [new File(["bytes"], "logo.png", { type: "image/png" })] },
      })
      fireEvent.click(updateButton())
      await waitFor(() => expect(held.answer).toBeDefined())
      patch.current = { current_version_no: 7, description: "loaded" }
      await reopen()

      await act(async () => held.answer!(new Response(JSON.stringify({ detail: "no" }), { status: 500 })))

      await waitFor(() => expect(toastMock.warning).toHaveBeenCalledTimes(1))
      expect(toastMock.warning).toHaveBeenCalledWith("builds.editor.conflict.savedButReloaded")
      expect(toastMock.error).toHaveBeenCalledTimes(1)
      expect(screen.getByDisplayValue("loaded")).toBeInTheDocument()
      expect(updateButton()).toBeDisabled()
      edit("next")
      await update()
      expect(typeof bodies[0].logo_base64).toBe("string")
      expect(bodies[1].logo_base64).toBeUndefined()
    })

    it("a load that lands during the ownership change keeps the loaded form and number", async () => {
      authUser.inTeam = true
      const patch = await open(3)
      const bodies = scriptSaves([saved(4), saved(8)])
      const held = holdAnswer("POST", `/api/agents/${AGENT_ID}/promote-team`)
      fireEvent.change(
        screen.getAllByTestId("radix-select").find((el) => (el as HTMLSelectElement).value === "personal")!,
        { target: { value: "team" } }
      )
      edit("mine")
      fireEvent.click(updateButton())
      await waitFor(() => expect(held.answer).toBeDefined())
      patch.current = { current_version_no: 7, description: "loaded" }
      await reopen()
      expect(screen.getByDisplayValue("loaded")).toBeInTheDocument()

      await act(async () =>
        held.answer!(new Response(JSON.stringify({ team_id: 3, visibility: "team" }), { status: 200 }))
      )

      await waitFor(() => expect(screen.getByText("builds.editor.header.update")).toBeInTheDocument())
      expect(screen.getByDisplayValue("loaded")).toBeInTheDocument()
      expect(updateButton()).toBeDisabled()
      expect(toastMock.warning).toHaveBeenCalledTimes(1)
      expect(toastMock.warning).toHaveBeenCalledWith("builds.editor.conflict.savedButReloaded")
      edit("next")
      await update()
      expect(bodies.map((b) => b.base_version_no)).toEqual([3, 7])
    })

    const unshared = () =>
      new Response(JSON.stringify({ detail: { unshared_knowledge_bases: [{ name: "demo" }] } }), { status: 422 })
    const shareDialog = () => screen.queryByText("builds.configForm.connectorNotShared.title")
    const chooseTeam = () =>
      fireEvent.change(
        screen.getAllByTestId("radix-select").find((el) => (el as HTMLSelectElement).value === "personal")!,
        { target: { value: "team" } }
      )

    it("a promote refused for unshared resources after the load opens no share dialog", async () => {
      authUser.inTeam = true
      const patch = await open(3)
      scriptSaves([saved(4)])
      const held = holdAnswer("POST", `/api/agents/${AGENT_ID}/promote-team`)
      chooseTeam()
      edit("mine")
      fireEvent.click(updateButton())
      await waitFor(() => expect(held.answer).toBeDefined())
      patch.current = { current_version_no: 7, description: "loaded" }
      await reopen()

      await act(async () => held.answer!(unshared()))

      await waitFor(() => expect(toastMock.warning).toHaveBeenCalledTimes(1))
      expect(toastMock.warning).toHaveBeenCalledWith("builds.editor.conflict.savedButReloadedOwnership")
      expect(toastMock.error).not.toHaveBeenCalled()
      expect(shareDialog()).not.toBeInTheDocument()
    })

    it("a load that lands while the share dialog of a save is open closes it", async () => {
      authUser.inTeam = true
      const patch = await open(3)
      scriptSaves([saved(4)])
      const held = holdAnswer("POST", `/api/agents/${AGENT_ID}/promote-team`)
      chooseTeam()
      edit("mine")
      fireEvent.click(updateButton())
      await waitFor(() => expect(held.answer).toBeDefined())
      await act(async () => held.answer!(unshared()))
      await waitFor(() => expect(shareDialog()).toBeInTheDocument())
      patch.current = { current_version_no: 7, description: "loaded" }

      await reopen()

      expect(screen.getByDisplayValue("loaded")).toBeInTheDocument()
      expect(shareDialog()).not.toBeInTheDocument()
    })

    it("a failed load leaves the share dialog to the form that is still there", async () => {
      authUser.inTeam = true
      await open(3)
      scriptSaves([saved(4)])
      const held = holdAnswer("POST", `/api/agents/${AGENT_ID}/promote-team`)
      chooseTeam()
      edit("mine")
      fireEvent.click(updateButton())
      await waitFor(() => expect(held.answer).toBeDefined())
      const base = apiRequestMock.getMockImplementation()!
      apiRequestMock.mockImplementation((url: string, o?: { method?: string }) =>
        (!o?.method || o.method === "GET") && String(url).endsWith(`/api/agents/${AGENT_ID}`)
          ? Promise.resolve(new Response("{}", { status: 500 }))
          : base(url, o)
      )
      await reopen()

      await act(async () => held.answer!(unshared()))

      await waitFor(() => expect(shareDialog()).toBeInTheDocument())
      expect(toastMock.warning).not.toHaveBeenCalled()
    })

    it.each([
      ["a resource is being shared", "/api/knowledge-bases/demo/promote-team", [], "builds.editor.conflict.savedButReloadedOwnership"],
      ["the agent is being made a team agent", `/api/agents/${AGENT_ID}/promote-team`, ["demo", "other"], "builds.editor.conflict.savedButReloaded"],
    ] as const)("a load that lands while %s ends the share flow", async (_l, heldUrl, shared, notice) => {
      authUser.inTeam = true
      const patch = await open(3)
      scriptSaves([saved(4)])
      const posts: string[] = []
      const base = apiRequestMock.getMockImplementation()!
      apiRequestMock.mockImplementation((url: string, o?: { method?: string }) => {
        const path = String(url).replace(/^.*(?=\/api\/)/, "")
        if (o?.method !== "POST" || !path.endsWith("/promote-team")) return base(url, o)
        posts.push(path)
        if (path.startsWith("/api/knowledge-bases/")) return Promise.resolve(new Response(null, { status: 204 }))
        return Promise.resolve(
          new Response(JSON.stringify({ detail: { unshared_knowledge_bases: [{ name: "demo" }, { name: "other" }] } }), { status: 422 })
        )
      })
      chooseTeam()
      edit("mine")
      fireEvent.click(updateButton())
      await waitFor(() => expect(shareDialog()).toBeInTheDocument())
      posts.length = 0
      const held = holdAnswer("POST", heldUrl)
      fireEvent.click(screen.getByText("builds.configForm.connectorNotShared.shareAndContinue"))
      await waitFor(() => expect(held.answer).toBeDefined())
      patch.current = { current_version_no: 7, description: "loaded" }
      await reopen()

      await act(async () =>
        held.answer!(new Response(JSON.stringify({ team_id: 9, visibility: "team" }), { status: 200 }))
      )

      await waitFor(() => expect(toastMock.warning).toHaveBeenCalledTimes(1))
      expect(toastMock.warning).toHaveBeenCalledWith(notice)
      // Nothing is sent after the held request, which is not in ``posts``.
      expect(posts).toEqual(shared.map((name) => `/api/knowledge-bases/${name}/promote-team`))
      expect(screen.queryByText("builds.editor.success.created")).not.toBeInTheDocument()
      expect(shareDialog()).not.toBeInTheDocument()
    })

    it("the load that enters a created agent keeps the share dialog its create opened", async () => {
      authUser.inTeam = true
      installApi({ models: { general: 7 }, storedPatch: stored(1) })
      const base = apiRequestMock.getMockImplementation()!
      apiRequestMock.mockImplementation((url: string, o?: { method?: string }) => {
        if (o?.method === "POST" && String(url).endsWith("/api/agents")) return Promise.resolve(saved(1)())
        if (String(url).endsWith(`/api/agents/${AGENT_ID}/promote-team`)) return Promise.resolve(unshared())
        return base(url, o)
      })
      render(<AgentBuilder />)
      fireEvent.change(await screen.findByPlaceholderText("builds.configForm.name.placeholder"), { target: { value: "New" } })
      act(() => chatProps.first!({ instructions: "Do it", models: { general: 7 } }))
      chooseTeam()

      fireEvent.click(screen.getAllByText("builds.editor.header.create")[0])

      await loaded()
      expect(shareDialog()).toBeInTheDocument()
    })

    it.each([
      ["the form was replaced", true, false, "warning", "builds.editor.conflict.savedButReloaded"],
      ["the form was replaced and its ownership change skipped", true, true, "warning", "builds.editor.conflict.savedButReloadedOwnership"],
      ["the form is still the one saved", false, false, "error", "builds.editor.error.unknown"],
    ] as const)("a stored save whose answer cannot be read gives one message when %s", async (_l, replaced, ownership, kind, notice) => {
      authUser.inTeam = true
      const patch = await open(3)
      const held = holdAnswer("PUT", `/api/agents/${AGENT_ID}`)
      if (ownership) chooseTeam()
      edit("mine")
      fireEvent.click(updateButton())
      await waitFor(() => expect(held.answer).toBeDefined())
      if (replaced) {
        patch.current = { current_version_no: 7, description: "loaded" }
        await reopen()
      }

      await act(async () => held.answer!(new Response('{"id": 5, trunc', { status: 200 })))

      await waitFor(() => expect(toastMock[kind]).toHaveBeenCalledTimes(1))
      expect(toastMock[kind]).toHaveBeenCalledWith(notice)
      expect(toastMock[kind === "warning" ? "error" : "warning"]).not.toHaveBeenCalled()
    })

    it("a save answered after the load leaves the loaded tool use and reasoning effort", async () => {
      const patch = await open(3)
      const bodies = scriptSaves([saved(4), saved(8)])
      const held = holdAnswer("PUT", `/api/agents/${AGENT_ID}`)
      const pressed = (id: string) => expect(screen.getByTestId(id)).toHaveAttribute("aria-pressed", "true")
      fireEvent.click(screen.getByTestId("tool-choice-auto"))
      fireEvent.click(screen.getByTestId("reasoning-effort-high"))
      fireEvent.click(updateButton())
      await waitFor(() => expect(held.answer).toBeDefined())
      patch.current = { current_version_no: 7, tool_choice: "required", reasoning_effort: "off" }
      await reopen()

      await act(async () => held.answer!(saved(4)()))

      await waitFor(() => expect(toastMock.warning).toHaveBeenCalledTimes(1))
      pressed("tool-choice-required")
      pressed("reasoning-effort-off")
      expect(updateButton()).toBeDisabled()
      edit("next")
      await update()
      expect(bodies[0]).toMatchObject({ tool_choice: "required", reasoning_effort: "off", base_version_no: 7 })
    })
  })
})
