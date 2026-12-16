import React from "react"
import { act, cleanup, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

vi.mock("@/contexts/auth-context", () => {
  const auth = { token: null, user: null, refreshAccessToken: vi.fn(async () => false) }
  return { useAuth: () => auth }
})
vi.mock("next/navigation", () => {
  const router = { push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }
  return { useRouter: () => router }
})
vi.mock("@/contexts/i18n-context", () => {
  const i18n = { t: (key: string) => key }
  return { useI18n: () => i18n }
})
const toastError = vi.hoisted(() => vi.fn())
vi.mock("@/components/ui/sonner", () => ({ toast: { error: toastError } }))

// The visitor's own messages go through the callback the page gives its panel.
const panel = vi.hoisted(() => ({ onSend: null as null | ((message: string) => Promise<void>) }))
vi.mock("@/components/task/task-conversation-panel", () => ({
  TaskConversationPanel: (props: { onSend: (message: string) => Promise<void> }) => {
    panel.onSend = props.onSend
    return <div data-testid="conversation-panel" />
  },
}))

import { PublicAgentChatPage } from "./public-agent-chat-page"

const TASK_ID = 41

class MockWebSocket {
  static readonly OPEN = 1
  static instances: MockWebSocket[] = []
  readyState = 0
  protocol = "xagent-auth-v1"
  onopen: (() => void) | null = null
  onclose: ((event: CloseEvent) => void) | null = null
  onmessage: ((event: MessageEvent) => void) | null = null
  send = vi.fn()
  close = vi.fn(() => { this.readyState = 3 })

  constructor(public url: string) {
    MockWebSocket.instances.push(this)
  }
}

// The guest page with the real AppProvider and socket hook: what the page holds
// and what releases it is decided by the frames a server sends.
describe("a host page question on the guest page", () => {
  beforeEach(() => {
    localStorage.clear()
    localStorage.setItem("widget_task_17_guest-1", String(TASK_ID))
    MockWebSocket.instances = []
    toastError.mockReset()
    panel.onSend = null
    vi.spyOn(console, "log").mockImplementation(() => undefined)
    vi.spyOn(console, "trace").mockImplementation(() => undefined)
    vi.spyOn(console, "warn").mockImplementation(() => undefined)
    vi.stubGlobal("WebSocket", MockWebSocket)
    vi.stubGlobal("parent", { postMessage: vi.fn() })
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({
      access_token: "public-access-token",
      token_type: "bearer",
      agent_id: 17,
      agent_name: "Support Agent",
      suggested_prompts: [],
      workforce_id: null,
    }), { status: 200, headers: { "Content-Type": "application/json" } })))
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    localStorage.clear()
  })

  const socket = () => MockWebSocket.instances[MockWebSocket.instances.length - 1]
  const chats = () => MockWebSocket.instances
    .flatMap((each) => each.send.mock.calls.map(([raw]) => JSON.parse(String(raw))))
    .filter((frame) => frame.type === "chat")
  const texts = () => chats().map((frame) => frame.message)
  const receive = (frame: Record<string, unknown>) => act(async () => {
    socket().onmessage?.(new MessageEvent("message", {
      data: JSON.stringify({ task_id: TASK_ID, timestamp: "2026-12-16T00:00:00Z", ...frame }),
    }))
  })
  const showTask = (status: string, stateVersion: number) => receive({
    type: "trace_event",
    data: {
      event_id: `task-info-${stateVersion}-${status}`,
      event_type: "task_info",
      data: {
        id: TASK_ID, title: "Task", status, state_version: stateVersion, description: "",
        created_at: "2026-12-16T00:00:00Z", updated_at: "2026-12-16T00:00:00Z",
      },
    },
  })
  const answerLast = (type: "message_accepted" | "message_rejected", extra: Record<string, unknown> = {}) => {
    const { client_message_id } = chats()[chats().length - 1]
    return receive({ type, client_message_id, turn_id: client_message_id, ...extra })
  }
  let asked = 0
  const ask = (message: string) => act(async () => {
    asked += 1
    window.dispatchEvent(new MessageEvent("message", {
      data: { xagent: true, v: 1, type: "open_message", id: `q${asked}`, value: message, continueConversation: true },
      source: window.parent as unknown as MessageEventSource,
    }))
  })
  const open = () => act(async () => {
    socket().readyState = MockWebSocket.OPEN
    socket().onopen?.()
  })
  const settle = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)) })

  async function mountConnecting() {
    render(
      <PublicAgentChatPage
        authMode="widget" routeToken="default" guestId="guest-1" searchAgentId={17} widgetKey="widget-secret"
      />,
    )
    await screen.findByTestId("conversation-panel")
    await waitFor(() => expect(MockWebSocket.instances).toHaveLength(1))
  }
  // A restored conversation whose last turn has finished.
  async function mountFinished() {
    await mountConnecting()
    await open()
    await showTask("completed", 2)
    await receive({ type: "historical_data_complete" })
  }

  it("is sent once the turn of the question before it has run", async () => {
    await mountFinished()
    await ask("A")
    await ask("B")
    expect(texts()).toEqual(["A"])

    await answerLast("message_accepted")
    await showTask("completed", 2)
    await settle()
    expect(texts()).toEqual(["A"])
    await showTask("running", 3)
    await settle()
    expect(texts()).toEqual(["A"])
    await showTask("completed", 4)
    await waitFor(() => expect(texts()).toEqual(["A", "B"]))
  })

  it("is sent when the server then cannot run the question before it", async () => {
    await mountFinished()
    await ask("A")
    await ask("B")
    await answerLast("message_accepted")
    await settle()
    expect(texts()).toEqual(["A"])

    await receive({
      type: "agent_error", error_code: "task_busy", message: "busy",
      status: "completed", state_version: 2, control_state: "completed",
    })
    await waitFor(() => expect(texts()).toEqual(["A", "B"]))
  })

  it("is sent when the question before it is refused", async () => {
    await mountFinished()
    await ask("A")
    await ask("B")
    await answerLast("message_rejected", { error_code: "task_busy", message: "busy", rejection_outcome: "not_accepted" })
    await waitFor(() => expect(texts()).toEqual(["A", "B"]))
  })

  it("still waits when a message the visitor types in between is refused", async () => {
    await mountFinished()
    await ask("A")
    await answerLast("message_accepted")
    await ask("B")
    let typed!: Promise<unknown>
    await act(async () => { typed = panel.onSend!("C").catch((error: unknown) => error) })
    await answerLast("message_rejected", { error_code: "task_busy", message: "busy", rejection_outcome: "not_accepted" })
    await act(async () => { await typed })
    await settle()

    expect(texts()).toEqual(["A", "C"])
  })

  describe("when the connection drops before the question before it is accepted", () => {
    async function drop(sockets: number) {
      await act(async () => {
        socket().readyState = 3
        socket().onclose?.(new CloseEvent("close", { code: 1006 }))
      })
      await waitFor(() => expect(MockWebSocket.instances).toHaveLength(sockets), { timeout: 8000 })
      await open()
      await settle()
    }

    it("waits while that question is sent again", async () => {
      await mountFinished()
      await ask("A")
      await ask("B")
      await drop(2)
      await showTask("completed", 2)
      await receive({ type: "historical_data_complete" })
      await settle()
      expect(texts()).toEqual(["A", "A"])
      expect(new Set(chats().map((frame) => frame.client_message_id)).size).toBe(1)

      await answerLast("message_accepted")
      await settle()
      expect(texts()).toEqual(["A", "A"])
      await showTask("completed", 4)
      await waitFor(() => expect(texts()).toEqual(["A", "A", "B"]))
    })

    // Whether the server took A stays unknown: the visitor is told, and what
    // the next connection replays decides.
    it.each([
      ["waits for its turn if the server took it", "running", 3],
      ["is sent if the server never got it", "completed", 2],
    ])("and is lost again: %s", async (_name, status, stateVersion) => {
      await mountFinished()
      await ask("A")
      await ask("B")
      await drop(2)
      await drop(3)
      expect(toastError).toHaveBeenCalledTimes(1)
      const sent = texts()
      expect(sent).not.toContain("B")

      await showTask(status, stateVersion)
      await receive({ type: "historical_data_complete" })
      await settle()
      if (status === "running") {
        expect(texts()).toEqual(sent)
        await showTask("completed", stateVersion + 1)
      }
      await waitFor(() => expect(texts()).toEqual([...sent, "B"]))
    }, 15_000)
  })

  // The turn ends while the conversation is being replayed: the live frame
  // comes first, and the replayed status is then dropped as older.
  it("is sent when a restored conversation never shows its status", async () => {
    await mountConnecting()
    await ask("A")
    await open()
    await receive({
      type: "task_completed", status: "completed", state_version: 5, control_state: "completed", result: "Done",
    })
    await showTask("running", 4)
    await settle()
    expect(texts()).toEqual([])

    await receive({ type: "historical_data_complete" })
    await waitFor(() => expect(texts()).toEqual(["A"]))
  })
})
