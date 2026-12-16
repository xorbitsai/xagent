import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from "vitest"
import type { AppProviderTransportConfig } from "@/contexts/app-context-chat"
import { MessageDeliveryError } from "@/hooks/use-websocket"
import { W_SEND_FAILED } from "@/hooks/use-widget-open-message"
import { clientErrorTranslationKey } from "@/lib/client-errors"

const app = vi.hoisted(() => ({
  dispatch: vi.fn(),
  sendMessage: vi.fn(),
  setTaskId: vi.fn(),
  connectionError: null as Error | null,
  state: {
    taskId: null as number | null,
    currentTask: null as null | { id: string; status: string; stateVersion?: number; waitingRequestId?: string },
    isHistoryLoading: false,
    isProcessing: false,
  },
  rerender: null as null | React.Dispatch<React.SetStateAction<number>>,
  // Sends started through the double's sendMessage and not yet settled; the
  // double exposes it as isSendInFlight, like AppProvider does.
  sendsInFlight: 0,
  // As AppProvider reports it: from a send until the state version moves on.
  isTurnStarting: false,
  isConnected: true,
  connectionPhase: "connected",
  provider: null as null | {
    token: string
    transport?: AppProviderTransportConfig
  },
  startScreenProps: null as null | {
    onSend?: (message: string, files: File[], config?: Record<string, string>) => Promise<void>
    voiceInputEnabled?: boolean
    inputValue?: string
    onInputChange?: (value: string) => void
  },
  conversationPanelProps: null as null | {
    onSend?: (
      message: string,
      config?: Record<string, string>,
      files?: File[],
    ) => Promise<void> | void
  },
}))

const i18n = vi.hoisted(() => ({ t: (key: string) => key }))
const toastMock = vi.hoisted(() => ({ error: vi.fn() }))

vi.mock("@/contexts/app-context-chat", () => ({
  AppProvider: ({
    children,
    token,
    transport,
  }: {
    children: React.ReactNode
    token: string
    transport?: AppProviderTransportConfig
  }) => {
    app.provider = { token, transport }
    return <>{children}</>
  },
  useApp: () => {
    const [, rerender] = React.useState(0)
    app.rerender = rerender
    return {
      state: app.state,
      dispatch: app.dispatch,
      sendMessage: app.sendMessage,
      setTaskId: app.setTaskId,
      connectionError: app.connectionError,
      isSendInFlight: app.sendsInFlight > 0,
      isTurnStarting: app.isTurnStarting,
      isConnected: app.isConnected,
      connectionPhase: app.connectionPhase,
      voiceInputEnabled:
        app.provider?.transport?.capabilities?.voice !== "disabled",
    }
  },
}))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => i18n,
}))

vi.mock("@/components/ui/sonner", () => ({
  toast: toastMock,
}))

vi.mock("@/components/chat/ChatStartScreen", () => ({
  ChatStartScreen: (props: {
    onSend: (message: string, files: File[], config?: Record<string, string>) => Promise<void>
    title: string
    voiceInputEnabled?: boolean
  }) => {
    app.startScreenProps = props
    return (
      <button
        type="button"
        onClick={() => {
          void props.onSend("first message", [], { mode: "balanced" }).catch(() => undefined)
        }}
      >
        start:{props.title}
      </button>
    )
  },
}))

// The widget's own start screen stands in for ChatStartScreen in widget mode,
// so it gets the same stand-in: a button that sends the first message.
vi.mock("@/components/widget/widget-chat-start", () => ({
  WidgetChatStartScreen: (props: {
    onSend: (message: string, files: File[], config?: Record<string, string>) => Promise<void>
    agentName: string
    voiceInputEnabled?: boolean
    welcomeMessage: string
  }) => {
    app.startScreenProps = props
    return (
      <div>
        <p data-testid="welcome">{props.welcomeMessage}</p>
        <button
          type="button"
          onClick={() => {
            void props.onSend("first message", [], { mode: "balanced" }).catch(() => undefined)
          }}
        >
          start:{props.agentName}
        </button>
      </div>
    )
  },
  WidgetWelcomeMessage: (props: { text: string }) => <p data-testid="welcome">{props.text}</p>,
}))

vi.mock("@/components/task/task-conversation-panel", () => ({
  TaskConversationPanel: (props: {
    showProcessView?: boolean
    onSend?: (
      message: string,
      config?: Record<string, string>,
      files?: File[],
    ) => Promise<void> | void
  }) => {
    app.conversationPanelProps = props
    return (
      <div data-testid="conversation-panel" data-show-process-view={String(props.showProcessView)}>
        {(props as { leadingContent?: React.ReactNode }).leadingContent}
      </div>
    )
  },
}))

vi.mock("@/lib/utils", async () => {
  const actual = await vi.importActual<typeof import("@/lib/utils")>("@/lib/utils")
  return {
    ...actual,
    getApiUrl: () => "https://api.example",
  }
})

import { PublicAgentChatPage } from "./public-agent-chat-page"

// Vitest copies jsdom's window properties onto the global through accessors
// whose setter keeps the last assigned value for good. React 18's dev build
// assigns window.event while it dispatches a React event handler, so the first
// fireEvent.click otherwise stays in window.event for the rest of this file.
// React reads window.event to prioritize updates made outside its own event
// dispatch, and would then treat a fetch callback's setTaskId as a discrete
// click: a sync render that runs ahead of the default-priority take/bootstrap
// updates the open-message effect queued, sees the new task with the message
// still pending, and ends that conversation. Read the live jsdom value instead,
// and let an assignment replace the property the way the browser's
// [Replaceable] window.event does, so React's restore of the saved descriptor
// undoes it. Fail loudly if the jsdom instance is not exposed, rather than
// silently falling back to the pinned value.
const jsdomWindow = (globalThis as { jsdom?: { window: Window } }).jsdom?.window
if (!jsdomWindow) {
  throw new Error("globalThis.jsdom is missing; cannot read the live window.event")
}
Object.defineProperty(globalThis, "event", {
  configurable: true,
  get: () => jsdomWindow.event,
  set: (value: unknown) => {
    Object.defineProperty(globalThis, "event", { configurable: true, writable: true, value })
  },
})

const successfulAgentAuth = {
  access_token: "public-access-token",
  token_type: "bearer",
  agent_id: 17,
  agent_name: "Support Agent",
  agent_logo: null,
  agent_description: "Answers questions",
  suggested_prompts: [],
  workforce_id: null,
}

const successfulWorkforceAuth = {
  access_token: "public-access-token",
  token_type: "bearer",
  agent_id: null,
  agent_name: "Support Workforce",
  agent_logo: null,
  agent_description: null,
  suggested_prompts: [],
  workforce_id: 8,
}

function jsonResponse(payload: unknown, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

function renderWidgetPage(overrides: Partial<React.ComponentProps<typeof PublicAgentChatPage>> = {}) {
  return render(
    <PublicAgentChatPage
      authMode="widget"
      routeToken="default"
      guestId="guest-1"
      searchAgentId={17}
      {...overrides}
    />,
  )
}

function renderSharePage(overrides: Partial<React.ComponentProps<typeof PublicAgentChatPage>> = {}) {
  return render(
    <PublicAgentChatPage
      authMode="share"
      routeToken="share-tok"
      guestId={null}
      searchAgentId={null}
      {...overrides}
    />,
  )
}

const SHARE_AUTH_KEY = "share_auth_share-tok"

// Build a JWT-shaped token whose (unverified) exp claim the client reads as a
// liveness pre-filter. base64url payload, matching isShareTokenExpired's decode.
function makeShareJwt(claims: Record<string, unknown>): string {
  const b64 = (obj: object) =>
    btoa(JSON.stringify(obj)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "")
  return `${b64({ alg: "none" })}.${b64(claims)}.sig`
}

async function expectWidgetAuthFailure(detail: string) {
  expect(await screen.findByText(detail)).toBeInTheDocument()
  expect(screen.queryByRole("button", { name: /start:/ })).toBeNull()
  expect(sessionStorage.getItem("xagent_public_access_token")).toBeNull()
  expect(app.setTaskId).not.toHaveBeenCalled()
  // This early-return branch renders no header at all -- widget.js's mobile
  // full-screen FAB-hiding guard depends on WidgetChromeControls never
  // rendering (and thus never announcing chrome-ready) here.
  expect(screen.queryByRole("button", { name: "widgetChat.minimize" })).toBeNull()
}

function expectPublicProviderToken() {
  expect(sessionStorage.getItem("xagent_public_access_token")).toBeNull()
  expect(app.provider).toMatchObject({ token: "public-access-token" })
  expect(app.provider?.transport?.legacyErrorProse).toBe("untrusted")
  expect(app.provider?.transport?.capabilities).toEqual({
    agentCards: "disabled",
    voice: "disabled",
    linksOpenInNewTab: "enabled",
  })
  expect(app.startScreenProps?.voiceInputEnabled).toBe(false)
  // The guest token rides the handshake header / Authorization header, so
  // neither the socket URL nor any file URL carries it.
  expect(app.provider?.transport?.buildWebSocketUrl?.({
    baseUrl: "wss://api.example",
    taskId: 42,
  })).toBe("wss://api.example/api/widget/chat/ws/42")
  expect(app.provider?.transport?.fileAccess?.inlinePreviewUrl("public-file")).toBe(
    "https://api.example/api/files/public/preview/public-file",
  )
  expect(app.provider?.transport?.fileAccess?.inlineDownloadUrl("public-file")).toBe(
    "https://api.example/api/files/public/download/public-file",
  )
  expect(app.provider?.transport?.uploadFiles).toEqual(expect.any(Function))
}

function widgetTaskResponse(taskId: number, status: "pending" | "running") {
  return {
    task_id: taskId,
    title: "first message",
    status,
    created_at: "2026-07-24T00:00:00Z",
    model_id: null,
    small_fast_model_id: null,
    visual_model_id: null,
    compact_model_id: null,
    model_name: null,
    small_fast_model_name: null,
    visual_model_name: null,
    compact_model_name: null,
    execution_mode: null,
    channel_id: null,
    channel_name: "Web Widget",
    agent_id: null,
    agent_name: null,
    agent_logo_url: null,
    run_id: null,
    state_version: 0,
    control_state: "idle",
  }
}

describe("PublicAgentChatPage", () => {
  const fetchMock = vi.fn()

  beforeEach(() => {
    app.dispatch.mockReset()
    app.sendMessage.mockReset()
    app.setTaskId.mockImplementation((taskId: number | null) => {
      app.state = { ...app.state, taskId }
      app.rerender?.((value) => value + 1)
    })
    app.setTaskId.mockClear()
    app.connectionError = null
    app.state = {
      taskId: null,
      currentTask: null,
      isHistoryLoading: false,
      isProcessing: false,
    }
    app.rerender = null
    app.sendsInFlight = 0
    app.isTurnStarting = false
    app.isConnected = true
    app.connectionPhase = "connected"
    app.provider = null
    app.startScreenProps = null
    app.conversationPanelProps = null
    sessionStorage.clear()
    fetchMock.mockReset()
    vi.stubGlobal("fetch", fetchMock)
    // Pinned so the create-body assertions below do not depend on the host zone.
    vi.spyOn(Intl.DateTimeFormat.prototype, "resolvedOptions").mockReturnValue(
      { timeZone: "Australia/Melbourne" } as Intl.ResolvedDateTimeFormatOptions,
    )
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it("renders no header, and thus no close control, while auth is still in flight", () => {
    // Same underlying risk as expectWidgetAuthFailure's assertion below, but
    // for the *other* early-return branch (isInitializing) -- this widget
    // mode result never resolves within the test, keeping it in that state.
    fetchMock.mockReturnValueOnce(new Promise(() => {}))

    renderWidgetPage({ embedTicket: "embed-ticket", widgetKey: "widget-secret" })

    expect(screen.queryByRole("button", { name: "widgetChat.minimize" })).toBeNull()
    // Pin a positive assertion too, not just the negative above -- otherwise
    // a bug that made this branch render nothing at all would pass this test
    // undetected. The loading spinner has no accessible role/text of its own
    // to query by.
    expect(document.querySelector("svg.animate-spin")).not.toBeNull()
  })

  it("authenticates embedded widgets with the ticket and never sends the widget key", async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

    renderWidgetPage({ embedTicket: "embed-ticket", widgetKey: "widget-secret" })

    await screen.findByRole("button", { name: "start:Support Agent" })
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "https://api.example/api/widget/auth",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          guest_id: "guest-1",
          agent_id: 17,
          embed_ticket: "embed-ticket",
        }),
      },
    )
    expectPublicProviderToken()
  })

  it("authenticates direct widget visits with their widget key", async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

    renderWidgetPage({ widgetKey: "widget-secret" })

    await screen.findByRole("button", { name: "start:Support Agent" })
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "https://api.example/api/widget/auth",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          guest_id: "guest-1",
          agent_id: 17,
          widget_key: "widget-secret",
        }),
      },
    )
    expectPublicProviderToken()
  })

  it("fails closed for an invalid direct widget key", async () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined)
    fetchMock.mockResolvedValueOnce(jsonResponse({ detail: "Invalid widget key" }, 403))

    renderWidgetPage({ widgetKey: "wk-not-a-real-key" })

    await expectWidgetAuthFailure("Invalid widget key")
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "https://api.example/api/widget/auth",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          guest_id: "guest-1",
          agent_id: 17,
          widget_key: "wk-not-a-real-key",
        }),
      },
    )
    expect(errorSpy).toHaveBeenCalledWith(expect.objectContaining({ message: "Invalid widget key" }))
  })

  it("fails closed when an embed ticket domain is no longer allowed", async () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined)
    fetchMock.mockResolvedValueOnce(jsonResponse({
      detail: "Domain not allowed: embedded.example",
    }, 403))

    renderWidgetPage({ embedTicket: "domain-bound-ticket", widgetKey: "widget-secret" })

    await expectWidgetAuthFailure("Domain not allowed: embedded.example")
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "https://api.example/api/widget/auth",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          guest_id: "guest-1",
          agent_id: 17,
          embed_ticket: "domain-bound-ticket",
        }),
      },
    )
    expect(errorSpy).toHaveBeenCalledWith(expect.objectContaining({
      message: "Domain not allowed: embedded.example",
    }))
  })

  it("fails closed when a widget is disabled after its embed ticket was issued", async () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined)
    fetchMock.mockResolvedValueOnce(jsonResponse({
      detail: "Widget is disabled for this agent",
    }, 403))

    renderWidgetPage({
      embedTicket: "ticket-issued-before-disable",
      widgetKey: "widget-secret",
    })

    await expectWidgetAuthFailure("Widget is disabled for this agent")
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "https://api.example/api/widget/auth",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          guest_id: "guest-1",
          agent_id: 17,
          embed_ticket: "ticket-issued-before-disable",
        }),
      },
    )
    expect(errorSpy).toHaveBeenCalledWith(expect.objectContaining({
      message: "Widget is disabled for this agent",
    }))
  })

  it("resumes the saved task instead of showing a new-chat screen", async () => {
    localStorage.setItem("widget_task_17_guest-1", "71")
    fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

    renderWidgetPage()

    const panel = await screen.findByTestId("conversation-panel")
    expect(app.setTaskId).toHaveBeenCalledWith(71, { navigate: false })
    // A widget visitor gets the answer, never the execution trace.
    expect(panel).toHaveAttribute("data-show-process-view", "false")
  })

  it("shows the start screen and defers task creation until the first agent message", async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

    renderWidgetPage()

    expect(await screen.findByRole("button", { name: "start:Support Agent" })).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledTimes(1)
    // No conversation yet — nothing to end, so that particular menu item is
    // absent, but the "..." trigger itself still renders since expand/
    // collapse is always offered regardless of conversation state.
    expect(screen.queryByRole("button", { name: "widgetChat.newConversation" })).toBeNull()
    expect(screen.getByRole("button", { name: "widgetChat.moreOptions" })).toBeInTheDocument()
    // The close control still renders — it toggles the host panel, not the
    // chat itself, so it's independent of whether a conversation exists.
    expect(screen.getByRole("button", { name: "widgetChat.minimize" })).toBeInTheDocument()
  })

  it("offers no conversation history in the menu", async () => {
    const taskKey = "widget_task_17_guest-1"
    localStorage.setItem(taskKey, "71")
    fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

    renderWidgetPage()

    await screen.findByTestId("conversation-panel")
    fireEvent.click(screen.getByRole("button", { name: "widgetChat.moreOptions" }))

    expect(screen.getAllByRole("menuitem").map((item) => item.textContent)).toEqual([
      "widgetChat.newConversation",
      "widgetChat.expandWindow",
    ])
  })

  it("ends the conversation and returns to the start screen", async () => {
    const taskKey = "widget_task_17_guest-1"
    localStorage.setItem(taskKey, "71")
    fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

    renderWidgetPage()

    await screen.findByTestId("conversation-panel")
    fireEvent.click(screen.getByRole("button", { name: "widgetChat.moreOptions" }))
    fireEvent.click(screen.getByRole("menuitem", { name: "widgetChat.newConversation" }))

    // The persisted id is dropped, so a reload cannot resurrect the old task,
    // and the next message goes through the fresh-task path in handleSend.
    expect(await screen.findByRole("button", { name: "start:Support Agent" })).toBeInTheDocument()
    expect(app.setTaskId).toHaveBeenCalledWith(null, { navigate: false })
    expect(localStorage.getItem(taskKey)).toBeNull()
  })

  it("clears stale run state when ending a conversation", async () => {
    localStorage.setItem("widget_task_17_guest-1", "71")
    fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

    renderWidgetPage()

    await screen.findByTestId("conversation-panel")
    fireEvent.click(screen.getByRole("button", { name: "widgetChat.moreOptions" }))
    fireEvent.click(screen.getByRole("menuitem", { name: "widgetChat.newConversation" }))

    expect(app.dispatch).toHaveBeenCalledWith({ type: "SET_CURRENT_TASK", payload: null })
    // The onConnect timer that normally clears this may never have been
    // scheduled, so the reset must clear it or the header sticks on
    // "Initializing".
    expect(app.dispatch).toHaveBeenCalledWith({ type: "SET_HISTORY_LOADING", payload: false })
  })

  it("creates an agent task and then sends its opening message", async () => {
    fetchMock
      .mockResolvedValueOnce(jsonResponse(successfulAgentAuth))
      .mockResolvedValueOnce(jsonResponse(widgetTaskResponse(42, "pending")))

    const { unmount } = renderWidgetPage({ widgetKey: "widget-secret" })

    fireEvent.click(await screen.findByRole("button", { name: "start:Support Agent" }))

    await waitFor(() => {
      expect(app.sendMessage).toHaveBeenCalledWith(
        "first message",
        { mode: "balanced", targetTaskId: 42 },
        [],
      )
    })
    expect(fetchMock).toHaveBeenCalledTimes(2)
    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "https://api.example/api/widget/auth",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          guest_id: "guest-1",
          agent_id: 17,
          widget_key: "widget-secret",
        }),
      },
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      "https://api.example/api/widget/chat/task/create",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer public-access-token",
        },
        body: JSON.stringify({
          title: "first message",
          description: "first message",
          timezone: "Australia/Melbourne",
          agent_id: 17,
        }),
      },
    )
    await waitFor(() => {
      expect(localStorage.getItem("widget_task_17_guest-1")).toBe("42")
    })

    unmount()
    app.state = {
      taskId: null,
      currentTask: null,
      isHistoryLoading: false,
      isProcessing: false,
    }
    app.setTaskId.mockClear()
    app.rerender = null
    fetchMock.mockReset()
    fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

    renderWidgetPage({ widgetKey: "widget-secret" })

    expect(await screen.findByTestId("conversation-panel")).toBeInTheDocument()
    expect(app.setTaskId).toHaveBeenCalledWith(42, { navigate: false })
  })

  function dispatchPromptContext(
    values: unknown,
    source: MessageEventSource = window.parent as unknown as MessageEventSource,
  ) {
    window.dispatchEvent(new MessageEvent("message", {
      data: { xagent: true, v: 1, type: "prompt_context", values },
      source,
    }))
  }

  function stubParent(reply?: () => unknown) {
    const postMessage = vi.fn((message: { type?: string }) => {
      if (message.type === "prompt_context_request" && reply) {
        dispatchPromptContext(reply())
      }
    })
    vi.stubGlobal("parent", { postMessage })
    return postMessage
  }

  it("does not request prompt context on mount", async () => {
    const parentPost = stubParent()
    fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

    renderWidgetPage()

    await screen.findByRole("button", { name: "start:Support Agent" })
    expect(parentPost.mock.calls.filter(([data]) => data.type === "prompt_context_request")).toEqual([])
  })

  it("includes the values returned at send time in the create body", async () => {
    const parentPost = stubParent(() => ({ "product.sku": "B-200" }))
    fetchMock
      .mockResolvedValueOnce(jsonResponse(successfulAgentAuth))
      .mockResolvedValueOnce(jsonResponse(widgetTaskResponse(46, "pending")))

    renderWidgetPage({ widgetKey: "widget-secret" })
    await screen.findByRole("button", { name: "start:Support Agent" })
    fireEvent.click(screen.getByRole("button", { name: "start:Support Agent" }))

    await waitFor(() => {
      expect(app.setTaskId).toHaveBeenCalledWith(46, { navigate: false })
    })
    expect(parentPost).toHaveBeenCalledWith(
      { xagent: true, v: 1, type: "prompt_context_request" },
      "*",
    )
    const createBody = JSON.parse(fetchMock.mock.calls[1][1].body)
    expect(createBody.prompt_context).toEqual({ "product.sku": "B-200" })
  })

  it("uses newly returned values after starting a new conversation", async () => {
    let reply: Record<string, unknown> = { "product.sku": "A-100" }
    stubParent(() => reply)
    fetchMock
      .mockResolvedValueOnce(jsonResponse(successfulAgentAuth))
      .mockResolvedValueOnce(jsonResponse(widgetTaskResponse(46, "pending")))
      .mockResolvedValueOnce(jsonResponse(widgetTaskResponse(50, "pending")))

    renderWidgetPage({ widgetKey: "widget-secret" })
    fireEvent.click(await screen.findByRole("button", { name: "start:Support Agent" }))
    await waitFor(() => {
      expect(app.setTaskId).toHaveBeenCalledWith(46, { navigate: false })
    })

    reply = { "product.sku": "B-200" }
    fireEvent.click(screen.getByRole("button", { name: "widgetChat.moreOptions" }))
    fireEvent.click(screen.getByRole("menuitem", { name: "widgetChat.newConversation" }))
    fireEvent.click(await screen.findByRole("button", { name: "start:Support Agent" }))

    await waitFor(() => {
      expect(app.setTaskId).toHaveBeenCalledWith(50, { navigate: false })
    })
    const secondCreateBody = JSON.parse(fetchMock.mock.calls[2][1].body)
    expect(secondCreateBody.prompt_context).toEqual({ "product.sku": "B-200" })
  })

  it("neither requests nor sends prompt context in share mode", async () => {
    const parentPost = stubParent(() => ({ "product.sku": "A-100" }))
    fetchMock
      .mockResolvedValueOnce(jsonResponse(successfulAgentAuth))
      .mockResolvedValueOnce(jsonResponse(widgetTaskResponse(48, "pending")))

    renderSharePage()
    await screen.findByRole("button", { name: "start:Support Agent" })
    expect(parentPost.mock.calls.filter(([data]) => data.type === "prompt_context_request")).toEqual([])
    fireEvent.click(screen.getByRole("button", { name: "start:Support Agent" }))

    await waitFor(() => {
      expect(app.setTaskId).toHaveBeenCalledWith(48, { navigate: false })
    })
    const createBody = JSON.parse(fetchMock.mock.calls[1][1].body)
    expect(createBody.prompt_context).toBeUndefined()
  })

  it("omits prompt context from follow-up messages", async () => {
    const parentPost = stubParent(() => ({ "product.sku": "A-100" }))
    fetchMock
      .mockResolvedValueOnce(jsonResponse(successfulAgentAuth))
      .mockResolvedValueOnce(jsonResponse(widgetTaskResponse(49, "pending")))

    renderWidgetPage({ widgetKey: "widget-secret" })
    fireEvent.click(await screen.findByRole("button", { name: "start:Support Agent" }))

    await waitFor(() => {
      expect(app.setTaskId).toHaveBeenCalledWith(49, { navigate: false })
    })
    const createBody = JSON.parse(fetchMock.mock.calls[1][1].body)
    expect(createBody.prompt_context).toEqual({ "product.sku": "A-100" })

    app.sendMessage.mockClear()
    fetchMock.mockClear()
    parentPost.mockClear()
    await app.conversationPanelProps!.onSend!("follow up", { mode: "balanced" }, [])

    expect(app.sendMessage).toHaveBeenCalledWith("follow up", { mode: "balanced" }, [])
    expect(fetchMock).not.toHaveBeenCalled()
    expect(parentPost).not.toHaveBeenCalled()
  })

  it("creates the task without prompt context when the parent never replies", async () => {
    stubParent()
    fetchMock
      .mockResolvedValueOnce(jsonResponse(successfulAgentAuth))
      .mockResolvedValueOnce(jsonResponse(widgetTaskResponse(51, "pending")))

    renderWidgetPage({ widgetKey: "widget-secret" })
    fireEvent.click(await screen.findByRole("button", { name: "start:Support Agent" }))

    await waitFor(() => {
      expect(app.setTaskId).toHaveBeenCalledWith(51, { navigate: false })
    }, { timeout: 2000 })
    const createBody = JSON.parse(fetchMock.mock.calls[1][1].body)
    expect(createBody.prompt_context).toBeUndefined()
  })

  it("omits the timezone from the opening turn when the browser resolves none", async () => {
    vi.spyOn(Intl.DateTimeFormat.prototype, "resolvedOptions").mockReturnValue(
      { timeZone: "" } as Intl.ResolvedDateTimeFormatOptions,
    )
    fetchMock
      .mockResolvedValueOnce(jsonResponse(successfulWorkforceAuth))
      .mockResolvedValueOnce(jsonResponse(widgetTaskResponse(44, "running")))

    renderWidgetPage({ searchAgentId: null, widgetKey: "widget-secret" })

    fireEvent.click(await screen.findByRole("button", { name: "start:Support Workforce" }))

    await waitFor(() => {
      expect(app.setTaskId).toHaveBeenCalledWith(44, { navigate: false })
    })
    const createBody = JSON.parse(fetchMock.mock.calls[1][1].body)
    expect("timezone" in createBody).toBe(false)
    expect(createBody.description).toBe("first message")
  })

  it("lets workforce task creation start the opening turn without sending it again", async () => {
    fetchMock
      .mockResolvedValueOnce(jsonResponse(successfulWorkforceAuth))
      .mockResolvedValueOnce(jsonResponse(widgetTaskResponse(43, "running")))

    renderWidgetPage({ searchAgentId: null, widgetKey: "widget-secret" })

    fireEvent.click(await screen.findByRole("button", { name: "start:Support Workforce" }))

    await waitFor(() => {
      expect(app.setTaskId).toHaveBeenCalledWith(43, { navigate: false })
    })
    expect(app.sendMessage).not.toHaveBeenCalled()
    expect(fetchMock).toHaveBeenCalledTimes(2)
    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "https://api.example/api/widget/auth",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          guest_id: "guest-1",
          agent_id: null,
          widget_key: "widget-secret",
        }),
      },
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      "https://api.example/api/widget/chat/task/create",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer public-access-token",
        },
        body: JSON.stringify({
          title: "first message",
          description: "first message",
          timezone: "Australia/Melbourne",
        }),
      },
    )
    await waitFor(() => {
      expect(localStorage.getItem("widget_task_wf8_guest-1")).toBe("43")
    })
  })

  it("rejects duplicate workforce upload identifiers before task creation", async () => {
    fetchMock
      .mockResolvedValueOnce(jsonResponse(successfulWorkforceAuth))
      .mockResolvedValueOnce(jsonResponse({ success: true, file_id: "file-1" }))
      .mockResolvedValueOnce(jsonResponse({ success: true, file_id: " file-1 " }))

    renderWidgetPage({ searchAgentId: null, widgetKey: "widget-secret" })

    await screen.findByRole("button", { name: "start:Support Workforce" })
    await expect(app.startScreenProps?.onSend?.(
      "analyze attachments",
      [
        new File(["first"], "first.txt"),
        new File(["second"], "second.txt"),
      ],
    )).rejects.toThrow("clientErrors.uploadFailed")

    expect(fetchMock).toHaveBeenCalledTimes(3)
    expect(fetchMock.mock.calls.some(([url]) => (
      url === "https://api.example/api/widget/chat/task/create"
    ))).toBe(false)
  })

  it("authenticates a share link and persists the guest token for reuse", async () => {
    localStorage.clear()
    fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

    renderSharePage()

    await screen.findByRole("button", { name: "start:Support Agent" })
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "https://api.example/api/share/auth",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ share_token: "share-tok" }),
      },
    )
    // The server-minted guest token is persisted per link so a reload reuses
    // the same guest_id instead of minting a fresh (task-orphaning) session.
    expect(JSON.parse(localStorage.getItem(SHARE_AUTH_KEY) ?? "null")).toMatchObject({
      access_token: "public-access-token",
    })
    expect(app.provider).toMatchObject({ token: "public-access-token" })
    expect(app.provider?.transport?.legacyErrorProse).toBe("untrusted")
    expect(app.provider?.transport?.buildWebSocketUrl?.({
      baseUrl: "wss://api.example",
      taskId: 42,
    })).toBe("wss://api.example/api/share/chat/ws/42")
    // A share visitor already has the full page; unlike the embedded widget
    // iframe, an in-tab navigation away from it is ordinary browser behavior.
    expect(app.provider?.transport?.capabilities?.linksOpenInNewTab).toBe("disabled")
    // A share link has no parent widget.js panel to signal close to. (The
    // "..." trigger's absence isn't asserted here -- it would also be absent
    // in widget mode at this same taskless start screen, so it wouldn't
    // prove anything about the share/widget exclusion specifically; that's
    // covered instead once there's an active share conversation, below.)
    expect(screen.queryByRole("button", { name: "widgetChat.minimize" })).toBeNull()
  })

  it("reuses a persisted, unexpired share token without re-authing", async () => {
    localStorage.clear()
    localStorage.setItem(SHARE_AUTH_KEY, JSON.stringify(successfulAgentAuth))

    renderSharePage()

    await screen.findByRole("button", { name: "start:Support Agent" })
    expect(fetchMock).not.toHaveBeenCalled()
    expect(app.provider).toMatchObject({ token: "public-access-token" })
  })

  it("drops an expired persisted share token and re-authenticates", async () => {
    localStorage.clear()
    const expired = makeShareJwt({ exp: Math.floor(Date.now() / 1000) - 60 })
    localStorage.setItem(
      SHARE_AUTH_KEY,
      JSON.stringify({ ...successfulAgentAuth, access_token: expired }),
    )
    fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

    renderSharePage()

    await screen.findByRole("button", { name: "start:Support Agent" })
    // Expired token ignored -> a fresh /api/share/auth is issued.
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "https://api.example/api/share/auth",
      expect.objectContaining({ method: "POST" }),
    )
  })

  it("ignores a corrupt persisted share auth blob and re-authenticates", async () => {
    localStorage.clear()
    // No access_token -> fails the shape guard -> clean re-auth.
    localStorage.setItem(SHARE_AUTH_KEY, JSON.stringify({ agent_id: 17 }))
    fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

    renderSharePage()

    await screen.findByRole("button", { name: "start:Support Agent" })
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it("drops the guest token and re-auths when share task creation is rejected", async () => {
    localStorage.clear()
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined)
    fetchMock
      .mockResolvedValueOnce(jsonResponse(successfulAgentAuth))
      .mockResolvedValueOnce(jsonResponse({ detail: "Share link is unavailable" }, 403))
      .mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

    renderSharePage()

    fireEvent.click(await screen.findByRole("button", { name: "start:Support Agent" }))

    // A 401/403 on task-create invalidates the guest token: it's dropped and a
    // fresh /api/share/auth is forced instead of stranding the visitor.
    await waitFor(() => {
      const authCalls = fetchMock.mock.calls.filter(
        (call) => call[0] === "https://api.example/api/share/auth",
      )
      expect(authCalls.length).toBe(2)
    })
    errorSpy.mockRestore()
  })

  const futureExp = () => Math.floor(Date.now() / 1000) + 3600

  it("resumes a task persisted under the caller's own guest_id", async () => {
    localStorage.clear()
    const token = makeShareJwt({ guest_id: "guest-A", exp: futureExp() })
    localStorage.setItem(
      SHARE_AUTH_KEY,
      JSON.stringify({ ...successfulAgentAuth, access_token: token }),
    )
    // The task-id key is scoped by guest_id (agent 17 / guest-A).
    localStorage.setItem("share_task_share-tok_17_guest-A", "71")

    renderSharePage()

    const panel = await screen.findByTestId("conversation-panel")
    expect(app.setTaskId).toHaveBeenCalledWith(71, { navigate: false })
    expect(fetchMock).not.toHaveBeenCalled()
    // Hiding the trace is scoped to the widget (#1041); share links keep it.
    expect(panel).toHaveAttribute("data-show-process-view", "true")
    // The share/widget exclusion only means something once there's an active
    // conversation -- in widget mode this same state renders the "..." menu
    // and close button (see the standalone-newConversation share button
    // asserted below).
    expect(screen.queryByRole("button", { name: "widgetChat.moreOptions" })).toBeNull()
    expect(screen.queryByRole("button", { name: "widgetChat.minimize" })).toBeNull()
    expect(screen.getByRole("button", { name: "widgetChat.newConversation" })).toBeInTheDocument()
  })

  it("ends a share conversation and returns to the start screen", async () => {
    localStorage.clear()
    const token = makeShareJwt({ guest_id: "guest-A", exp: futureExp() })
    localStorage.setItem(
      SHARE_AUTH_KEY,
      JSON.stringify({ ...successfulAgentAuth, access_token: token }),
    )
    const taskKey = "share_task_share-tok_17_guest-A"
    localStorage.setItem(taskKey, "71")

    renderSharePage()

    await screen.findByTestId("conversation-panel")
    fireEvent.click(screen.getByRole("button", { name: "widgetChat.newConversation" }))

    expect(await screen.findByRole("button", { name: "start:Support Agent" })).toBeInTheDocument()
    expect(app.setTaskId).toHaveBeenCalledWith(null, { navigate: false })
    expect(localStorage.getItem(taskKey)).toBeNull()
    // Only the task pointer is dropped — the guest auth survives, so no re-auth.
    expect(localStorage.getItem(SHARE_AUTH_KEY)).not.toBeNull()
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it("does not resume a task persisted under a different guest_id", async () => {
    localStorage.clear()
    const token = makeShareJwt({ guest_id: "guest-A", exp: futureExp() })
    localStorage.setItem(
      SHARE_AUTH_KEY,
      JSON.stringify({ ...successfulAgentAuth, access_token: token }),
    )
    // A task minted under guest-B lives under guest-B's key. guest-A must never
    // read it back — otherwise that foreign task would be permanently orphaned.
    localStorage.setItem("share_task_share-tok_17_guest-B", "99")

    renderSharePage()

    expect(await screen.findByRole("button", { name: "start:Support Agent" })).toBeInTheDocument()
    expect(app.setTaskId).toHaveBeenCalledWith(null, { navigate: false })
    expect(app.setTaskId).not.toHaveBeenCalledWith(99, { navigate: false })
  })

  it("clears a stale task when the server denies access for this guest", async () => {
    localStorage.clear()
    const token = makeShareJwt({ guest_id: "guest-A", exp: futureExp() })
    localStorage.setItem(
      SHARE_AUTH_KEY,
      JSON.stringify({ ...successfulAgentAuth, access_token: token }),
    )
    const taskKey = "share_task_share-tok_17_guest-A"
    localStorage.setItem(taskKey, "71")
    // The WS layer reports a per-guest access denial as a post-accept 4003
    // whose reason surfaces here (see use-websocket.ts onclose 4003 handling).
    // The backend reuses its not-found detail for guest mismatches so task ids
    // can't be enumerated (#973).
    app.connectionError = new Error("Task not found or access denied")

    renderSharePage()

    // The recovery effect drops the stale task and its persisted pointer so the
    // visitor lands on the start screen instead of a dead session.
    await waitFor(() => {
      expect(app.setTaskId).toHaveBeenCalledWith(null, { navigate: false })
    })
    expect(localStorage.getItem(taskKey)).toBeNull()
  })

  it("keeps an active task on a transient (non-access-denied) connection error", async () => {
    localStorage.clear()
    const token = makeShareJwt({ guest_id: "guest-A", exp: futureExp() })
    localStorage.setItem(
      SHARE_AUTH_KEY,
      JSON.stringify({ ...successfulAgentAuth, access_token: token }),
    )
    const taskKey = "share_task_share-tok_17_guest-A"
    localStorage.setItem(taskKey, "71")
    // A generic transport drop is NOT in SHARE_ACCESS_DENIED_REASONS — the
    // load-bearing guard must leave the live session untouched (a reconnect
    // resumes it) rather than wiping the task like an access denial would.
    app.connectionError = new Error(
      "WebSocket connection failed. The backend WebSocket endpoint may not be available.",
    )

    renderSharePage()

    // The session resumes and is never torn down by the recovery effect.
    expect(await screen.findByTestId("conversation-panel")).toBeInTheDocument()
    expect(app.setTaskId).toHaveBeenCalledWith(71, { navigate: false })
    expect(app.setTaskId).not.toHaveBeenCalledWith(null, { navigate: false })
    expect(localStorage.getItem(taskKey)).toBe("71")
  })

  describe("initial message from the host page", () => {
    function deliverInitialMessage(value: unknown) {
      window.dispatchEvent(new MessageEvent("message", {
        data: { xagent: true, v: 1, type: "initial_message", value },
        source: window.parent as unknown as MessageEventSource,
      }))
    }

    const initialRequests = (post: ReturnType<typeof vi.fn>) => (
      post.mock.calls.filter(([data]) => data.type === "initial_message_request")
    )

    it("starts the conversation with the delivered message", async () => {
      const post = vi.fn()
      vi.stubGlobal("parent", { postMessage: post })
      fetchMock
        .mockResolvedValueOnce(jsonResponse(successfulAgentAuth))
        .mockResolvedValueOnce(jsonResponse(widgetTaskResponse(60, "pending")))

      renderWidgetPage({ widgetKey: "widget-secret" })
      await screen.findByRole("button", { name: "start:Support Agent" })
      await waitFor(() => expect(initialRequests(post)).toHaveLength(1))

      deliverInitialMessage("hello agent")

      await waitFor(() => {
        expect(app.setTaskId).toHaveBeenCalledWith(60, { navigate: false })
      })
      const createBody = JSON.parse(fetchMock.mock.calls[1][1].body)
      expect(createBody.title).toBe("hello agent")
      expect(createBody.description).toBe("hello agent")
      expect(app.sendMessage).toHaveBeenCalledWith("hello agent", { targetTaskId: 60 }, [])

      expect(app.sendMessage).toHaveBeenCalledTimes(1)
    })

    it("does not ask while a conversation already exists", async () => {
      const post = vi.fn()
      vi.stubGlobal("parent", { postMessage: post })
      app.state.taskId = 42
      localStorage.setItem("widget_task_17_guest-1", "42")
      fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

      renderWidgetPage({ widgetKey: "widget-secret" })
      await screen.findByTestId("conversation-panel")

      expect(initialRequests(post)).toEqual([])
    })

    it("does not ask in share mode", async () => {
      const post = vi.fn()
      vi.stubGlobal("parent", { postMessage: post })
      fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

      renderSharePage()
      await screen.findByRole("button", { name: "start:Support Agent" })

      expect(initialRequests(post)).toEqual([])
    })

    it("keeps the header clean when only the send after task creation fails", async () => {
      const post = vi.fn()
      vi.stubGlobal("parent", { postMessage: post })
      app.sendMessage.mockRejectedValueOnce(new Error("delivery failed"))
      fetchMock
        .mockResolvedValueOnce(jsonResponse(successfulAgentAuth))
        .mockResolvedValueOnce(jsonResponse(widgetTaskResponse(61, "pending")))

      renderWidgetPage({ widgetKey: "widget-secret" })
      await screen.findByRole("button", { name: "start:Support Agent" })
      await waitFor(() => expect(initialRequests(post)).toHaveLength(1))

      deliverInitialMessage("hello agent")

      await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(1))
      await new Promise((resolve) => setTimeout(resolve, 0))
      expect(screen.queryByText("widgetChat.messages.error_init")).toBeNull()
    })

    it("shows a network failure on the start screen too", async () => {
      const post = vi.fn()
      vi.stubGlobal("parent", { postMessage: post })
      fetchMock
        .mockResolvedValueOnce(jsonResponse(successfulAgentAuth))
        .mockRejectedValueOnce(new TypeError("Failed to fetch"))

      renderWidgetPage({ widgetKey: "widget-secret" })
      await screen.findByRole("button", { name: "start:Support Agent" })
      await waitFor(() => expect(initialRequests(post)).toHaveLength(1))

      deliverInitialMessage("hello agent")

      expect(await screen.findByText("widgetChat.messages.error_init")).toBeInTheDocument()
      expect(app.sendMessage).not.toHaveBeenCalled()
    })

    it("shows the failure on the start screen and does not retry", async () => {
      const post = vi.fn()
      vi.stubGlobal("parent", { postMessage: post })
      fetchMock
        .mockResolvedValueOnce(jsonResponse(successfulAgentAuth))
        .mockResolvedValueOnce(jsonResponse({ detail: "task create failed" }, 500))

      renderWidgetPage({ widgetKey: "widget-secret" })
      await screen.findByRole("button", { name: "start:Support Agent" })
      await waitFor(() => expect(initialRequests(post)).toHaveLength(1))

      deliverInitialMessage("hello agent")

      expect(await screen.findByText("task create failed")).toBeInTheDocument()
      expect(app.sendMessage).not.toHaveBeenCalled()
      expect(initialRequests(post)).toHaveLength(1)
    })
  })

  describe("open message from the host page", () => {
    type Deferred<T> = { promise: Promise<T>; resolve: (value: T) => void; reject: (error: unknown) => void }
    function deferred<T = void>(): Deferred<T> {
      let resolve!: (value: T) => void
      let reject!: (error: unknown) => void
      const promise = new Promise<T>((resolvePromise, rejectPromise) => {
        resolve = resolvePromise
        reject = rejectPromise
      })
      return { promise, resolve, reject }
    }

    const STORAGE_KEY = "widget_task_17_guest-1"
    const CREATE_URL = "https://api.example/api/widget/chat/task/create"
    // Calls of the doubles below, in the order they happen; tests add their
    // own markers ("resolve", "release") at the moment they let a send go.
    let order: string[]
    let storedAtCreate: Array<string | null>
    let heldDeliveries: Array<Deferred<void>>
    let holdDeliveries: boolean
    let createResponses: Array<() => Promise<Response>>
    let authResponse: () => Promise<Response>
    let nextTaskId: number
    let parentPost: ReturnType<typeof vi.fn>
    let warn: MockInstance<typeof console.warn>

    beforeEach(() => {
      localStorage.clear()
      order = []
      storedAtCreate = []
      heldDeliveries = []
      holdDeliveries = false
      createResponses = []
      authResponse = () => Promise.resolve(jsonResponse(successfulAgentAuth))
      nextTaskId = 101
      toastMock.error.mockReset()
      warn = vi.spyOn(console, "warn").mockImplementation(() => undefined)
      // Counted synchronously at the call, and released when the test's
      // delivery settles, the way AppProvider's isSendInFlight is.
      app.sendMessage.mockImplementation((message: string) => {
        order.push(`sendMessage(${message})`)
        app.sendsInFlight += 1
        app.isTurnStarting = app.state.currentTask?.stateVersion !== undefined
        app.rerender?.((value) => value + 1)
        const delivery = deferred()
        if (holdDeliveries) {
          heldDeliveries.push(delivery)
        } else {
          delivery.resolve()
        }
        return delivery.promise.finally(() => {
          app.sendsInFlight -= 1
          app.rerender?.((value) => value + 1)
        })
      })
      app.setTaskId.mockImplementation((taskId: number | null) => {
        order.push(`setTaskId(${taskId})`)
        app.state = { ...app.state, taskId }
        app.rerender?.((value) => value + 1)
      })
      // A task this page creates shows as pending, without a state version,
      // until the server reports on it.
      app.dispatch.mockImplementation((action: { type: string; payload?: unknown }) => {
        if (action.type !== "SET_CURRENT_TASK") return
        app.state = { ...app.state, currentTask: action.payload as typeof app.state.currentTask }
        app.rerender?.((value) => value + 1)
      })
      parentPost = vi.fn((message: { type?: string }) => {
        if (message.type === "prompt_context_request") dispatchPromptContext(null)
      })
      vi.stubGlobal("parent", { postMessage: parentPost })
      fetchMock.mockImplementation((url: string, init?: RequestInit) => {
        if (url !== CREATE_URL) return authResponse()
        order.push(`create(${JSON.parse(String(init?.body)).title})`)
        storedAtCreate.push(localStorage.getItem(STORAGE_KEY))
        const respond = createResponses.shift()
        if (respond) return respond()
        return Promise.resolve(jsonResponse(widgetTaskResponse(nextTaskId++, "pending")))
      })
    })

    const postedOfType = (type: string) => parentPost.mock.calls.filter(([data]) => data.type === type)
    const creates = () => order.filter((entry) => entry.startsWith("create("))

    function deliverOpen(id: string, value: string, extra: Record<string, unknown> = {}) {
      window.dispatchEvent(new MessageEvent("message", {
        data: { xagent: true, v: 1, type: "open_message", id, value, ...extra },
        source: window.parent as unknown as MessageEventSource,
      }))
    }

    async function deliver(id: string, value: string) {
      await act(async () => { deliverOpen(id, value) })
    }

    async function ask(id: string, value: string) {
      await act(async () => { deliverOpen(id, value, { continueConversation: true }) })
    }

    // A status frame for the open conversation. The server raises the version
    // each time the status changes.
    async function setStatus(status: string, stateVersion: number, waitingRequestId?: string) {
      await act(async () => {
        if (app.state.currentTask?.stateVersion !== stateVersion) app.isTurnStarting = false
        app.state = {
          ...app.state,
          isProcessing: status === "running",
          currentTask: { id: String(app.state.taskId), status, stateVersion, waitingRequestId },
        }
        app.rerender?.((value) => value + 1)
      })
    }

    // Lets every queued promise callback and effect run.
    async function settle() {
      await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)) })
    }

    async function renderReady({ storedTaskId, workforce = false }: { storedTaskId?: number; workforce?: boolean } = {}) {
      if (storedTaskId) localStorage.setItem(STORAGE_KEY, String(storedTaskId))
      if (workforce) authResponse = () => Promise.resolve(jsonResponse(successfulWorkforceAuth))
      const view = renderWidgetPage(workforce
        ? { searchAgentId: null, widgetKey: "widget-secret" }
        : { widgetKey: "widget-secret" })
      if (storedTaskId) {
        await screen.findByTestId("conversation-panel")
      } else {
        await screen.findByRole("button", { name: /^start:/ })
      }
      await waitFor(() => expect(postedOfType("open_message_request")).toHaveLength(1))
      // Mounting resolves the stored task through setTaskId; count from here.
      app.setTaskId.mockClear()
      order.length = 0
      storedAtCreate.length = 0
      return view
    }

    async function startsWithStoredConversation(isProcessing: boolean) {
      app.state = { ...app.state, isProcessing }
      await renderReady({ storedTaskId: 42 })

      await deliver("1", "B")
      await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(1))

      expect(order).toEqual(["setTaskId(null)", "create(B)", "setTaskId(101)", "sendMessage(B)"])
      expect(storedAtCreate).toEqual([null])
      expect(app.sendMessage.mock.calls).toEqual([["B", { targetTaskId: 101 }, []]])
    }

    async function failsAfterTaskCreation(error: unknown, toasts: unknown[][]) {
      holdDeliveries = true
      await renderReady()
      await deliver("1", "A")
      await waitFor(() => expect(heldDeliveries).toHaveLength(1))

      heldDeliveries[0].reject(error)
      await settle()

      expect(toastMock.error.mock.calls).toEqual(toasts)
      expect(warn.mock.calls).toEqual([[W_SEND_FAILED]])
      expect(screen.queryByText("widgetChat.messages.error_init")).toBeNull()
      expect(screen.getByText("widgetChat.status.online")).toBeInTheDocument()
    }

    type GuestCaseId =
      | "noConversation" | "finishedConversation" | "agentStillAnswering"
      | "previousMessageStillStarting" | "rapidClicks" | "visitorSendInFlight"
      | "startScreenDraft" | "taskCreationFails" | "sendFailsAfterTaskCreation"
      | "shareLink" | "workforceWidget" | "authenticationPending" | "pageUnmounted"
      | "continuedConversation"
    type GuestCase = { name: string; run: () => Promise<void> }

    // One key per guest-mode case of an open message; a new case needs a new
    // key in GuestCaseId, and the Record type then requires its entry here.
    // Not in this table: an iframe reloaded after acknowledging, before the
    // message was taken (the message is lost, a known residual with nothing to
    // drive), and a persisted pagehide and pageshow (widget.js's side is
    // covered in widget-open.test.ts, and the iframe side lands on the cases
    // here).
    const GUEST_CASES: Record<GuestCaseId, readonly GuestCase[]> = {
      noConversation: [{
        name: "with no conversation, creates the task and sends the message to it",
        run: async () => {
          await renderReady()

          await deliver("1", "A")
          await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(1))

          expect(creates()).toEqual(["create(A)"])
          expect(app.sendMessage.mock.calls).toEqual([["A", { targetTaskId: 101 }, []]])
        },
      }],
      finishedConversation: [{
        name: "ends a finished conversation first, then creates the task in a later render",
        run: () => startsWithStoredConversation(false),
      }],
      agentStillAnswering: [{
        name: "ends a conversation whose agent is still running, without stopping it",
        run: async () => {
          await startsWithStoredConversation(true)
          expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
            "https://api.example/api/widget/auth",
            CREATE_URL,
          ])
        },
      }],
      previousMessageStillStarting: [{
        name: "holds a message that arrives while the previous one is still being sent",
        run: async () => {
          holdDeliveries = true
          await renderReady()
          await deliver("1", "A")
          await waitFor(() => expect(heldDeliveries).toHaveLength(1))
          await settle()

          await deliver("2", "B")
          await settle()
          expect(app.setTaskId.mock.calls).toEqual([[101, { navigate: false }]])
          expect(creates()).toEqual(["create(A)"])

          order.push("resolve")
          heldDeliveries[0].resolve()
          await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(2))

          expect(order).toEqual([
            "create(A)", "setTaskId(101)", "sendMessage(A)",
            "resolve",
            "setTaskId(null)", "create(B)", "setTaskId(102)", "sendMessage(B)",
          ])
        },
      }],
      rapidClicks: [
        {
          name: "rapid clicks while one is starting: the last waiting one replaces the others",
          run: async () => {
            holdDeliveries = true
            await renderReady()
            await deliver("1", "A")
            await waitFor(() => expect(heldDeliveries).toHaveLength(1))
            await deliver("2", "B")
            await deliver("3", "C")

            heldDeliveries[0].resolve()
            await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(2))
            await settle()

            expect(creates()).toEqual(["create(A)", "create(C)"])
          },
        },
        {
          name: "rapid clicks before any is taken: only the last one is sent",
          run: async () => {
            await renderReady()

            await act(async () => {
              deliverOpen("1", "A")
              deliverOpen("2", "B")
              deliverOpen("3", "C")
            })
            await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(1))
            await settle()

            expect(creates()).toEqual(["create(C)"])
            expect(app.sendMessage.mock.calls).toEqual([["C", { targetTaskId: 101 }, []]])
          },
        },
      ],
      visitorSendInFlight: [
        {
          name: "waits for the visitor's own start-screen send",
          run: async () => {
            const visitorCreate = deferred<Response>()
            createResponses.push(() => visitorCreate.promise)
            await renderReady()
            fireEvent.click(screen.getByRole("button", { name: "start:Support Agent" }))
            await waitFor(() => expect(creates()).toEqual(["create(first message)"]))

            await deliver("1", "A")
            await settle()
            expect(creates()).toEqual(["create(first message)"])
            expect(app.setTaskId).not.toHaveBeenCalledWith(null, { navigate: false })

            order.push("release")
            visitorCreate.resolve(jsonResponse(widgetTaskResponse(100, "pending")))
            await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(2))

            expect(order).toEqual([
              "create(first message)",
              "release",
              "setTaskId(100)", "sendMessage(first message)",
              "setTaskId(null)", "create(A)", "setTaskId(101)", "sendMessage(A)",
            ])
          },
        },
        {
          name: "waits for the visitor's own conversation-panel send",
          run: async () => {
            holdDeliveries = true
            await renderReady({ storedTaskId: 42 })
            await act(async () => {
              void Promise.resolve(app.conversationPanelProps!.onSend!("x", undefined, [])).catch(() => undefined)
            })

            await deliver("1", "A")
            await settle()
            expect(app.setTaskId).not.toHaveBeenCalled()
            expect(creates()).toEqual([])

            order.push("resolve")
            heldDeliveries[0].resolve()
            await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(2))

            expect(order).toEqual([
              "sendMessage(x)",
              "resolve",
              "setTaskId(null)", "create(A)", "setTaskId(101)", "sendMessage(A)",
            ])
          },
        },
        {
          // A form answer and a form's skip-connector send both go through
          // useApp().sendMessage, so at this double they are the same
          // in-flight count; one row stands for both.
          name: "waits for a form answer sent through useApp().sendMessage",
          run: async () => {
            await renderReady({ storedTaskId: 42 })
            act(() => {
              app.sendsInFlight = 1
              app.rerender?.((value) => value + 1)
            })

            await deliver("1", "A")
            await settle()
            expect(app.setTaskId).not.toHaveBeenCalled()
            expect(creates()).toEqual([])

            act(() => {
              app.sendsInFlight = 0
              app.rerender?.((value) => value + 1)
            })
            await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(1))

            expect(order).toEqual(["setTaskId(null)", "create(A)", "setTaskId(101)", "sendMessage(A)"])
          },
        },
      ],
      startScreenDraft: [{
        name: "clears the start-screen draft once the opening send succeeds",
        run: async () => {
          await renderReady()
          act(() => app.startScreenProps!.onInputChange!("draft"))
          expect(app.startScreenProps!.inputValue).toBe("draft")
          // Keep the start screen on the page so its draft stays observable:
          // this double does not apply the new task id.
          app.setTaskId.mockImplementation((taskId: number | null) => {
            order.push(`setTaskId(${taskId})`)
          })

          await deliver("1", "A")
          await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(1))
          await settle()

          expect(app.startScreenProps!.inputValue).toBe("")
        },
      }],
      taskCreationFails: [
        {
          name: "a failed task creation shows the start screen's header error and toast, then the next message still goes",
          run: async () => {
            createResponses.push(() => Promise.resolve(jsonResponse({ detail: "task create failed" }, 500)))
            await renderReady()

            await deliver("1", "A")
            expect(await screen.findByText("task create failed")).toBeInTheDocument()
            await settle()
            expect(toastMock.error.mock.calls).toEqual([["builds.list.chat.sendFailed"]])
            expect(warn.mock.calls).toEqual([[W_SEND_FAILED]])

            await deliver("2", "B")
            await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(1))
            expect(creates()).toEqual(["create(A)", "create(B)"])
          },
        },
        {
          name: "a created task without an id shows only the start screen's toast",
          run: async () => {
            createResponses.push(() => Promise.resolve(jsonResponse({ title: "A" })))
            await renderReady()

            await deliver("1", "A")
            await waitFor(() => expect(warn).toHaveBeenCalled())
            await settle()

            expect(toastMock.error.mock.calls).toEqual([["builds.list.chat.sendFailed"]])
            expect(warn.mock.calls).toEqual([[W_SEND_FAILED]])
            expect(screen.queryByText("widgetChat.messages.error_init")).toBeNull()
            expect(screen.getByText("widgetChat.status.online")).toBeInTheDocument()
            expect(app.sendMessage).not.toHaveBeenCalled()
          },
        },
        {
          name: "a lost connection reported before the task exists still raises the start screen's toast",
          run: async () => {
            createResponses.push(() => Promise.reject(
              Object.assign(new Error("Connection lost"), { connectionLost: true }),
            ))
            await renderReady()

            await deliver("1", "A")
            await waitFor(() => expect(warn).toHaveBeenCalled())
            await settle()

            expect(toastMock.error.mock.calls).toEqual([["builds.list.chat.sendFailed"]])
            expect(warn.mock.calls).toEqual([[W_SEND_FAILED]])
            expect(screen.queryByText("widgetChat.messages.error_init")).toBeNull()
            expect(app.setTaskId).not.toHaveBeenCalled()
            expect(app.sendMessage).not.toHaveBeenCalled()
          },
        },
      ],
      sendFailsAfterTaskCreation: [
        {
          name: "a send that timed out waiting for the task connection raises the generic toast",
          run: () => failsAfterTaskCreation(
            new MessageDeliveryError("Message not sent: timed out waiting for the task connection.", "not_sent"),
            [["builds.list.chat.sendFailed"]],
          ),
        },
        {
          name: "a send dropped because the conversation was reset raises the generic toast",
          run: () => failsAfterTaskCreation(
            new MessageDeliveryError("Message not sent: the conversation was reset before it could be delivered.", "not_sent"),
            [["builds.list.chat.sendFailed"]],
          ),
        },
        {
          name: "a send the server rejected raises its error code's toast",
          run: () => failsAfterTaskCreation(
            new MessageDeliveryError("Task is currently running; retry after it completes.", "rejected", {
              errorCode: "task_busy",
              userFacing: true,
            }),
            [[clientErrorTranslationKey("task_busy")]],
          ),
        },
        {
          name: "a send whose connection closed before acceptance raises no toast",
          run: () => failsAfterTaskCreation(
            new MessageDeliveryError("Connection closed before the message was accepted.", "outcome_unknown", {
              connectionLost: true,
            }),
            [],
          ),
        },
      ],
      shareLink: [{
        name: "a share link neither asks for nor sends open messages",
        run: async () => {
          renderSharePage()
          await screen.findByRole("button", { name: "start:Support Agent" })

          await deliver("1", "A")
          await settle()

          expect(postedOfType("open_message_request")).toEqual([])
          expect(creates()).toEqual([])
        },
      }],
      workforceWidget: [{
        name: "a workforce widget starts each message in task creation and still sends one at a time",
        run: async () => {
          const firstCreate = deferred<Response>()
          createResponses.push(() => firstCreate.promise)
          await renderReady({ workforce: true })

          await deliver("1", "A")
          await waitFor(() => expect(creates()).toEqual(["create(A)"]))
          await deliver("2", "B")
          await settle()
          expect(creates()).toEqual(["create(A)"])

          order.push("release")
          firstCreate.resolve(jsonResponse(widgetTaskResponse(100, "running")))
          await waitFor(() => expect(creates()).toEqual(["create(A)", "create(B)"]))
          await settle()

          expect(order).toEqual([
            "create(A)", "release", "setTaskId(100)",
            "setTaskId(null)", "create(B)", "setTaskId(101)",
          ])
          expect(app.sendMessage).not.toHaveBeenCalled()
        },
      }],
      authenticationPending: [{
        name: "before authentication completes, nothing asks for or takes a message",
        run: async () => {
          authResponse = () => new Promise(() => {})
          renderWidgetPage({ widgetKey: "widget-secret" })
          await settle()

          await deliver("1", "A")
          await settle()

          expect(postedOfType("open_message_request")).toEqual([])
          expect(creates()).toEqual([])
        },
      }],
      continuedConversation: [
        {
          name: "adds a question to a finished conversation without ending it",
          run: async () => {
            await renderReady({ storedTaskId: 42 })
            await setStatus("completed", 1)

            await ask("1", "A")
            await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(1))
            await settle()

            expect(order).toEqual(["sendMessage(A)"])
            expect(app.sendMessage.mock.calls).toEqual([["A", undefined, []]])
            expect(warn).not.toHaveBeenCalled()
          },
        },
        {
          name: "holds every question while the agent answers, then sends them in order, one per turn",
          run: async () => {
            await renderReady({ storedTaskId: 42 })
            await setStatus("running", 1)

            await ask("1", "A")
            await ask("2", "B")
            await settle()
            expect(order).toEqual([])

            await setStatus("completed", 2)
            await settle()
            expect(order).toEqual(["sendMessage(A)"])
            // The server accepts a message, then shows the finished turn once
            // more before it starts the next one.
            await setStatus("completed", 2)
            await settle()
            expect(order).toEqual(["sendMessage(A)"])
            await setStatus("running", 3)
            await settle()
            expect(order).toEqual(["sendMessage(A)"])
            await setStatus("completed", 4)
            await settle()
            expect(order).toEqual(["sendMessage(A)", "sendMessage(B)"])
          },
        },
        {
          name: "holds a question until a restored conversation has been replayed",
          run: async () => {
            app.state = { ...app.state, isHistoryLoading: true }
            await renderReady({ storedTaskId: 42 })
            await ask("1", "A")
            await setStatus("completed", 1)
            await settle()
            expect(order).toEqual([])

            app.state = { ...app.state, isHistoryLoading: false }
            await setStatus("completed", 1)
            await waitFor(() => expect(order).toEqual(["sendMessage(A)"]))
          },
        },
        {
          name: "answers the question the agent is waiting on with one message, as a typed message does",
          run: async () => {
            await renderReady({ storedTaskId: 42 })
            await setStatus("waiting_for_user", 1, "req-1")

            await ask("1", "A")
            await ask("2", "B")
            await settle()
            expect(app.sendMessage.mock.calls).toEqual([["A", { metadata: { request_id: "req-1" } }, []]])

            await setStatus("running", 2)
            await setStatus("completed", 3)
            await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(2))
            expect(app.sendMessage.mock.calls[1]).toEqual(["B", undefined, []])
          },
        },
        {
          name: "sends a question on a connection that will not come back, so that the visitor is told",
          run: async () => {
            app.isConnected = false
            app.connectionPhase = "lost"
            await renderReady({ storedTaskId: 42 })
            holdDeliveries = true

            await ask("1", "A")
            await waitFor(() => expect(heldDeliveries).toHaveLength(1))
            heldDeliveries[0].reject(new Error("WebSocket is not connected"))
            await settle()

            expect(order).toEqual(["sendMessage(A)"])
            expect(toastMock.error).toHaveBeenCalledTimes(1)
            expect(warn.mock.calls).toEqual([[W_SEND_FAILED]])
          },
        },
        {
          name: "waits for the conversation's connection before adding a question to it",
          run: async () => {
            app.isConnected = false
            app.connectionPhase = "reconnecting"
            await renderReady({ storedTaskId: 42 })
            await setStatus("completed", 1)
            await ask("1", "A")
            await settle()
            expect(order).toEqual([])

            app.isConnected = true
            app.connectionPhase = "connected"
            await setStatus("completed", 1)
            await waitFor(() => expect(order).toEqual(["sendMessage(A)"]))
          },
        },
        {
          name: "starts a conversation for a question when none is open",
          run: async () => {
            await renderReady()

            await ask("1", "A")
            await ask("2", "B")
            await settle()
            expect(order).toEqual(["create(A)", "setTaskId(101)", "sendMessage(A)"])
            await setStatus("completed", 2)
            await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(2))

            expect(order).toEqual(["create(A)", "setTaskId(101)", "sendMessage(A)", "sendMessage(B)"])
          },
        },
        {
          name: "follows a message that starts a new conversation into that conversation",
          run: async () => {
            await renderReady({ storedTaskId: 42 })

            await act(async () => {
              deliverOpen("1", "A")
              deliverOpen("2", "B", { continueConversation: true })
            })
            await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(1))
            await setStatus("completed", 2)
            await waitFor(() => expect(app.sendMessage).toHaveBeenCalledTimes(2))

            expect(order).toEqual([
              "setTaskId(null)", "create(A)", "setTaskId(101)", "sendMessage(A)", "sendMessage(B)",
            ])
          },
        },
        {
          name: "a question that cannot be sent raises the toast a typed one does",
          run: async () => {
            holdDeliveries = true
            await renderReady({ storedTaskId: 42 })
            await setStatus("completed", 1)
            await ask("1", "A")
            await waitFor(() => expect(heldDeliveries).toHaveLength(1))

            heldDeliveries[0].reject(new MessageDeliveryError("Connection closed.", "outcome_unknown", {
              connectionLost: true,
            }))
            await settle()

            expect(toastMock.error.mock.calls).toEqual([[clientErrorTranslationKey("message_outcome_unknown")]])
            expect(warn.mock.calls).toEqual([[W_SEND_FAILED]])
          },
        },
      ],
      pageUnmounted: [{
        name: "after the page unmounts, a message is neither acknowledged nor sent",
        run: async () => {
          const view = await renderReady()
          view.unmount()

          await deliver("1", "A")
          await settle()

          expect(postedOfType("open_message_ack")).toEqual([])
          expect(creates()).toEqual([])
        },
      }],
    }

    for (const [id, guestCases] of Object.entries(GUEST_CASES)) {
      for (const guestCase of guestCases) {
        it(`${id}: ${guestCase.name}`, guestCase.run)
      }
    }
  })

  describe("widget appearance", () => {
    const ICON = `/uploads/widget_appearance/agent_17_${"b".repeat(32)}.png`

    afterEach(() => {
      localStorage.clear()
    })

    function header() {
      return screen.getByTestId("widget-chat-header")
    }

    it("opens with the default welcome message and the default header", async () => {
      fetchMock.mockResolvedValueOnce(jsonResponse(successfulAgentAuth))

      renderWidgetPage({ widgetKey: "widget-secret" })

      await screen.findByRole("button", { name: "start:Support Agent" })
      expect(screen.getByTestId("welcome")).toHaveTextContent("widgetChat.messages.welcome")
      expect(header()).toHaveClass("bg-card")
      expect(header().getAttribute("style")).toBeNull()
    })

    it("applies the owner's welcome message, header color and header logo", async () => {
      fetchMock.mockResolvedValueOnce(jsonResponse({
        ...successfulAgentAuth,
        agent_logo: "/uploads/agent_logos/agent.png",
        appearance: {
          welcome_message: "  Welcome to Acme support!  ",
          header_color: "#1A2B3C",
          header_logo_url: ICON,
        },
      }))

      renderWidgetPage({ widgetKey: "widget-secret" })

      await screen.findByRole("button", { name: "start:Support Agent" })
      expect(screen.getByTestId("welcome")).toHaveTextContent("Welcome to Acme support!")
      expect(header()).not.toHaveClass("bg-card")
      expect(header().style.backgroundColor).toBe("rgb(26, 43, 60)")
      // A dark header gets white text.
      expect(header().style.color).toBe("rgb(255, 255, 255)")
      expect(within(header()).getByRole("img")).toHaveAttribute("src", `https://api.example${ICON}`)
      expect(app.startScreenProps).toMatchObject({ avatarUrl: `https://api.example${ICON}` })
      expect(screen.getByRole("button", { name: "widgetChat.minimize" }).className).toContain("text-current")
    })

    it("falls back to the agent logo when the owner logo fails to load", async () => {
      fetchMock.mockResolvedValueOnce(jsonResponse({
        ...successfulAgentAuth,
        agent_logo: "/uploads/agent_logos/agent.png",
        appearance: { header_logo_url: ICON, header_color: "#767676" },
      }))

      renderWidgetPage({ widgetKey: "widget-secret" })

      await screen.findByRole("button", { name: "start:Support Agent" })
      fireEvent.error(within(header()).getByRole("img"))

      expect(within(header()).getByRole("img")).toHaveAttribute(
        "src",
        "https://api.example/uploads/agent_logos/agent.png",
      )
      expect(app.startScreenProps).toMatchObject({ avatarUrl: "https://api.example/uploads/agent_logos/agent.png" })
      // The status line keeps the header's full text color.
      expect(within(header()).getByText("widgetChat.status.online")).not.toHaveClass("opacity-80")
    })

    it("puts black text on a light header", async () => {
      fetchMock.mockResolvedValueOnce(jsonResponse({
        ...successfulAgentAuth,
        appearance: { header_color: "#f5f5dc" },
      }))

      renderWidgetPage({ widgetKey: "widget-secret" })

      await screen.findByRole("button", { name: "start:Support Agent" })
      expect(header().style.color).toBe("rgb(0, 0, 0)")
    })

    it("falls back to the agent logo and drops values that fail its checks", async () => {
      fetchMock.mockResolvedValueOnce(jsonResponse({
        ...successfulAgentAuth,
        agent_logo: "/uploads/agent_logos/agent.png",
        appearance: {
          welcome_message: "x".repeat(501),
          header_color: "red",
          header_logo_url: "https://evil.example/logo.png",
        },
      }))

      renderWidgetPage({ widgetKey: "widget-secret" })

      await screen.findByRole("button", { name: "start:Support Agent" })
      expect(screen.getByTestId("welcome")).toHaveTextContent("widgetChat.messages.welcome")
      expect(header()).toHaveClass("bg-card")
      expect(within(header()).getByRole("img")).toHaveAttribute(
        "src",
        "https://api.example/uploads/agent_logos/agent.png",
      )
    })

    it("keeps the welcome message above a conversation in progress", async () => {
      localStorage.setItem("widget_task_17_guest-1", "71")
      fetchMock.mockResolvedValueOnce(jsonResponse({
        ...successfulAgentAuth,
        appearance: { welcome_message: "Hi from Acme" },
      }))

      renderWidgetPage({ widgetKey: "widget-secret" })

      const panel = await screen.findByTestId("conversation-panel")
      expect(within(panel).getByTestId("welcome")).toHaveTextContent("Hi from Acme")
    })

    it("keeps the default look and start screen on share links", async () => {
      localStorage.clear()
      fetchMock.mockResolvedValueOnce(jsonResponse({
        ...successfulAgentAuth,
        appearance: { welcome_message: "Hi from Acme", header_color: "#1a2b3c" },
      }))

      renderSharePage()

      await screen.findByRole("button", { name: "start:Support Agent" })
      expect(screen.queryByTestId("welcome")).toBeNull()
      expect(header()).toHaveClass("bg-card")
      expect(app.startScreenProps).not.toHaveProperty("welcomeMessage")
    })
  })
})
