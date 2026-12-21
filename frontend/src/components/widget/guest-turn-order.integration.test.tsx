import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { PublicAgentChatPage } from "./public-agent-chat-page"

vi.mock("@/contexts/auth-context", () => {
  const auth = { token: null, user: null, refreshAccessToken: vi.fn(async () => false) }
  return { useAuth: () => auth }
})
vi.mock("next/navigation", () => {
  const router = { push: vi.fn(), replace: vi.fn() }
  return { useRouter: () => router }
})
vi.mock("@/contexts/i18n-context", () => {
  const i18n = { t: (key: string) => key }
  return { useI18n: () => i18n }
})

const taskId = 41
const storageKey = "widget_task_17_guest-1"

class GuestSocket {
  static readonly OPEN = 1
  readyState = 0
  protocol = "xagent-auth-v1"
  onopen?: () => void
  onmessage?: (event: MessageEvent) => void
  chats: { message: string; client_message_id: string }[] = []

  send(raw: string) {
    const frame = JSON.parse(raw)
    if (frame.type === "chat") this.chats.push(frame)
  }

  close() {
    this.readyState = 3
  }

  receive(frame: Record<string, unknown>) {
    return act(async () => {
      this.onmessage?.(new MessageEvent("message", {
        data: JSON.stringify({ task_id: taskId, timestamp: new Date().toISOString(), ...frame }),
      }))
    })
  }

  accept(index: number) {
    const { client_message_id } = this.chats[index]
    return this.receive({ type: "message_accepted", client_message_id, turn_id: client_message_id })
  }

  start(version: number) {
    return this.receive({
      type: "task_started", status: "running", control_state: "running", state_version: version,
    })
  }

  answer(text: string) {
    return this.receive({
      type: "trace_event", event_type: "ai_message", event_id: `reply-${text}`,
      data: { status: "completed", content: text },
    })
  }

  complete(version: number) {
    return this.receive({
      type: "task_completed", status: "completed", control_state: "completed",
      state_version: version, success: true,
    })
  }
}

beforeEach(() => {
  localStorage.setItem(storageKey, String(taskId))
  vi.spyOn(console, "log").mockImplementation(() => {})
  vi.spyOn(console, "trace").mockImplementation(() => {})
  vi.stubGlobal("parent", { postMessage: vi.fn() })
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({
    access_token: "test-guest", token_type: "bearer", agent_id: 17, agent_name: "Support",
    suggested_prompts: [], workforce_id: null,
  })))
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  localStorage.removeItem(storageKey)
})

async function mountGuest() {
  const sockets: GuestSocket[] = []
  vi.stubGlobal("WebSocket", class extends GuestSocket {
    constructor() {
      super()
      sockets.push(this)
    }
  })
  render(<PublicAgentChatPage authMode="widget" routeToken="default" guestId="guest-1" searchAgentId={17} widgetKey="test" />)
  await waitFor(() => expect(sockets).toHaveLength(1))
  const [socket] = sockets
  await act(async () => {
    socket.readyState = GuestSocket.OPEN
    socket.onopen?.()
  })
  await socket.receive({
    type: "trace_event", event_type: "task_info", event_id: "restore",
    data: { id: taskId, title: "Support", status: "running", control_state: "running", state_version: 1 },
  })
  await socket.receive({ type: "historical_data_complete" })
  return socket
}

const ask = (value: string) => act(async () => {
  window.dispatchEvent(new MessageEvent("message", {
    data: { xagent: true, v: 1, type: "open_message", id: value, value, continueConversation: true },
    source: window.parent,
  }))
})

it.each([
  { order: "before", replies: ["A", "B"] },
  { order: "after", replies: ["A", "B"] },
  { order: "before", replies: ["A", "B", "C", "D", "E", "F"] },
])("waits for each of $replies when the ack arrives $order task_started", async ({ order, replies }) => {
  const socket = await mountGuest()
  const sent = () => socket.chats.map(chat => chat.message)
  const questions = replies.map(letter => `Question ${letter}`)
  for (const question of questions) await ask(question)
  expect(screen.queryByRole("list", { name: "messageQueue.listLabel" })).not.toBeInTheDocument()
  expect(screen.queryByRole("button", { name: "messageQueue.remove" })).not.toBeInTheDocument()

  await socket.answer("Long answer")
  expect(screen.getByText("Long answer")).toBeInTheDocument()
  expect(sent()).toEqual([])

  let version = 2
  await socket.complete(version)
  for (const [index, letter] of replies.entries()) {
    const expected = questions.slice(0, index + 1)
    await waitFor(() => expect(sent()).toEqual(expected))
    if (order === "before") await socket.accept(index)
    // A repeated completion of the preceding turn cannot release another question.
    await socket.complete(version)
    expect(sent()).toEqual(expected)
    await socket.start(++version)
    if (order === "after") await socket.accept(index)
    await socket.answer(letter)
    expect(screen.getAllByText(letter)).toHaveLength(1)
    expect(sent()).toEqual(expected)
    await socket.complete(++version)
  }
  expect(sent()).toEqual(questions)
})

it("lets the visitor type live guidance while a host question waits", async () => {
  const socket = await mountGuest()
  await ask("Question A")
  const editor = screen.getByRole("textbox")
  editor.textContent = "Use local time"
  fireEvent.input(editor)
  fireEvent.keyDown(editor, { key: "Enter" })
  await waitFor(() => expect(socket.chats.map(chat => chat.message)).toEqual(["Use local time"]))
  await socket.accept(0)
  await socket.complete(2)
  await waitFor(() => expect(socket.chats.map(chat => chat.message)).toEqual(["Use local time", "Question A"]))
  await socket.accept(1)
})

it("uses a waiting host message to answer a clarification on the current turn", async () => {
  const socket = await mountGuest()
  await ask("Tonight")
  await socket.receive({
    type: "task_waiting_for_user", status: "waiting_for_user", control_state: "waiting_for_user",
    state_version: 2, question: "Which shift?", request_id: "choose-shift",
  })
  await waitFor(() => expect(socket.chats).toMatchObject([{ message: "Tonight", request_id: "choose-shift" }]))
  await socket.accept(0)
})
