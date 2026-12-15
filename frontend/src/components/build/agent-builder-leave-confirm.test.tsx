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

const authUser = vi.hoisted(() => ({
  current: { id: "1", is_admin: false } as { id: string; is_admin: boolean },
}))

vi.mock("@/contexts/auth-context", () => ({
  useAuth: () => ({ token: "token", user: authUser.current }),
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

  it("the same agent id still reloads the form from the assistant's result", async () => {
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

describe("an assistant edit to the open agent is already stored", () => {
  const settle = async (stored: { current: Record<string, unknown> }) => {
    const gets = () =>
      apiRequestMock.mock.calls.filter(([url, o]) => String(url).endsWith(`/api/agents/${AGENT_ID}`) && !(o as any)?.method).length
    stored.current = { name: "Renamed by assistant" } // the assistant's write
    const before = gets()
    act(() => {
      chatProps.current!.onUpdateConfig({ id: Number(AGENT_ID), name: stored.current.name })
    })
    await waitFor(() => expect(gets()).toBe(before + 1))
    await act(async () => {})
  }

  it("does not prompt when the user changed nothing themselves", async () => {
    const stored: { current: Record<string, unknown> } = { current: {} }
    installApi({ models: { general: 7 }, storedPatch: stored })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()

    await settle(stored)

    expect(screen.getByDisplayValue("Renamed by assistant")).toBeInTheDocument()
    expect(confirmLeave()).toBe(true)
    expect(confirmSpy).not.toHaveBeenCalled()
  })

  it("still prompts for the user's own unsaved edit in another field", async () => {
    const stored: { current: Record<string, unknown> } = { current: {} }
    installApi({ models: { general: 7 }, storedPatch: stored })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
    fireEvent.change(screen.getByPlaceholderText("builds.configForm.description.placeholder"), {
      target: { value: "My own description" },
    })

    await settle(stored)

    expect(screen.getByDisplayValue("My own description")).toBeInTheDocument()
    expect(confirmLeave()).toBe(true)
    expect(confirmSpy).toHaveBeenCalledTimes(1)
  })

  it("ignores a baseline re-read that returns after a save", async () => {
    installApi({ models: { general: 7 } })
    render(<AgentBuilder agentId={AGENT_ID} />)
    await loaded()
    const base = apiRequestMock.getMockImplementation()!
    let release: (() => void) | undefined
    apiRequestMock.mockImplementation((url: string, o?: { method?: string }) => {
      if (String(url).endsWith(`/api/agents/${AGENT_ID}`) && !o?.method && !release) {
        // The re-read the assistant's edit triggers: answered late, with the pre-save content.
        return new Promise<Response>((resolve) => {
          release = () => resolve(base(url, o))
        })
      }
      return base(url, o)
    })

    act(() => {
      chatProps.current!.onUpdateConfig({ id: Number(AGENT_ID), name: "Renamed" })
    })
    await waitFor(() => expect(release).toBeDefined())
    fireEvent.click(updateButton())
    await waitFor(() => expect(updateButton()).toBeDisabled())

    await act(async () => {
      release!()
    })
    await act(async () => {})

    expect(updateButton()).toBeDisabled()
    expect(confirmLeave()).toBe(true)
    expect(confirmSpy).not.toHaveBeenCalled()
  })
})
