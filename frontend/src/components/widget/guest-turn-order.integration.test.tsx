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
  const i18n = { t: (key: string) => key, tDynamic: (_: string, fallback: string) => fallback }
  return { useI18n: () => i18n }
})

const toastError = vi.hoisted(() => vi.fn())
vi.mock("@/components/ui/sonner", () => ({ toast: { error: toastError } }))

const taskId = 41
const storageKey = "widget_task_17_guest-1"

class GuestSocket {
  static readonly OPEN = 1
  readyState = 0
  protocol = "xagent-auth-v1"
  onopen?: () => void
  onclose?: (event: CloseEvent) => void
  onmessage?: (event: MessageEvent) => void
  chats: { message: string; client_message_id: string }[] = []

  statusRequests: number[] = []

  sentMessages() {
    return this.chats.map(chat => chat.message)
  }

  send(raw: string) {
    const frame = JSON.parse(raw)
    if (frame.type === "status_request") this.statusRequests.push(frame.task_id)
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
  vi.useRealTimers()
  toastError.mockClear()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  localStorage.removeItem(storageKey)
})

async function mountGuest(sockets: GuestSocket[] = []) {
  vi.stubGlobal("WebSocket", class extends GuestSocket {
    constructor() {
      super()
      sockets.push(this)
    }
  })
  render(<PublicAgentChatPage authMode="widget" routeToken="default" guestId="guest-1" searchAgentId={17} widgetKey="test" />)
  await waitFor(() => expect(sockets).toHaveLength(1))
  return restoreRunningTask(sockets[0])
}

async function restoreRunningTask(socket: GuestSocket) {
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
  { order: "after", replies: ["A", "B", "C", "D", "E", "F"] },
])("waits for each of $replies when the ack arrives $order task_started", async ({ order, replies }) => {
  const socket = await mountGuest()
  const questions = replies.map(letter => `Question ${letter}`)
  for (const question of questions) await ask(question)
  expect(screen.queryByRole("list", { name: "messageQueue.listLabel" })).not.toBeInTheDocument()
  expect(screen.queryByRole("button", { name: "messageQueue.remove" })).not.toBeInTheDocument()

  await socket.answer("Long answer")
  expect(screen.getByText("Long answer")).toBeInTheDocument()
  expect(socket.sentMessages()).toEqual([])

  let version = 2
  await socket.complete(version)
  for (const [index, letter] of replies.entries()) {
    const expected = questions.slice(0, index + 1)
    await waitFor(() => expect(socket.sentMessages()).toEqual(expected))
    if (order === "before") await socket.accept(index)
    // A repeated completion of the preceding turn cannot release another question.
    await socket.complete(version)
    expect(socket.sentMessages()).toEqual(expected)
    await socket.start(++version)
    if (order === "after") await socket.accept(index)
    await socket.answer(letter)
    expect(screen.getAllByText(letter)).toHaveLength(1)
    expect(socket.sentMessages()).toEqual(expected)
    await socket.complete(++version)
  }
  expect(socket.sentMessages()).toEqual(questions)
})

it("lets the visitor type live guidance while a host question waits", async () => {
  const socket = await mountGuest()
  await ask("Question A")
  const editor = screen.getByRole("textbox")
  editor.textContent = "Use local time"
  fireEvent.input(editor)
  fireEvent.keyDown(editor, { key: "Enter" })
  await waitFor(() => expect(socket.sentMessages()).toEqual(["Use local time"]))
  await socket.accept(0)
  await socket.complete(2)
  await waitFor(() => expect(socket.sentMessages()).toEqual(["Use local time", "Question A"]))
  await socket.accept(1)
})

it("sends a queued host reply exactly once for a live clarification", async () => {
  const socket = await mountGuest()
  await ask("Tonight")
  expect(socket.chats).toHaveLength(0)
  await socket.receive({
    type: "trace_event", event_type: "agent_message", event_id: "clarification",
    data: {
      message: "Which shift?", message_type: "question", visible: true,
      display: "chat", expect_response: true, metadata: {},
    },
  })
  await socket.receive({
    type: "trace_event", event_type: "task_info", event_id: "settled",
    data: {
      id: taskId, title: "Support", status: "waiting_for_user", control_state: "waiting_for_user",
      state_version: 2, waiting_question: "Which shift?",
    },
  })
  await waitFor(() => expect(socket.chats).toHaveLength(1))
  await socket.accept(0)
  expect(socket.sentMessages()).toEqual(["Tonight"])
})

const advance = (ms: number) => act(async () => {
  await vi.advanceTimersByTimeAsync(ms)
})

it("rechecks a missing completion and releases just one question on a terminal snapshot", async () => {
  const socket = await mountGuest()
  vi.useFakeTimers()
  await ask("Question A")
  await ask("Question B")
  await socket.answer("Long answer")
  await advance(5_000)
  expect(socket.statusRequests).toEqual([taskId])
  expect(socket.chats).toHaveLength(0)
  await socket.receive({
    type: "task_stream_snapshot", status: "running", control_state: "running", state_version: 1,
  })
  await advance(5_000)
  expect(socket.statusRequests).toEqual([taskId, taskId])
  expect(socket.chats).toHaveLength(0)
  const terminal = {
    type: "task_stream_snapshot", status: "completed", control_state: "completed", state_version: 2,
  }
  await socket.receive({ ...terminal, state_version: 0 })
  expect(socket.chats).toHaveLength(0)
  await socket.receive(terminal)
  expect(socket.sentMessages()).toEqual(["Question A"])
  await socket.accept(0)
  await socket.receive(terminal)
  expect(socket.sentMessages()).toEqual(["Question A"])
  await socket.start(3)
  await socket.answer("Answer A")
  await socket.complete(4)
  expect(socket.sentMessages()).toEqual(["Question A", "Question B"])
  await socket.accept(1)
  await advance(20_000)
  expect(socket.statusRequests).toHaveLength(2)
  expect(toastError).not.toHaveBeenCalled()
})

it.each(["broadcast", "snapshot"])("keeps the batch while running probes succeed until a late %s", async (settlement) => {
  const socket = await mountGuest()
  vi.useFakeTimers()
  await ask("Question A")
  await ask("Question B")
  await socket.answer("Long answer")
  const running = {
    type: "task_stream_snapshot", status: "running", control_state: "running", state_version: 1,
    run_id: "current", lease_attempt_id: "active", completion_outcome: null,
  }
  for (const count of [1, 2]) {
    await advance(5_000)
    expect(socket.statusRequests).toHaveLength(count)
    await socket.receive(running)
    expect(socket.chats).toHaveLength(0)
  }
  await socket.receive({
    type: "final_answer_end", message_id: "final_answer_old", content: "Superseded answer",
    stream_run_id: "current", stream_attempt_id: "superseded", execution_sequence: 10,
  })
  expect(screen.queryByText("Superseded answer")).not.toBeInTheDocument()
  await advance(5_000)
  expect(toastError).not.toHaveBeenCalled()
  expect(socket.statusRequests).toEqual([taskId, taskId, taskId])
  if (settlement === "broadcast") {
    await socket.receive(running)
    await advance(3_000)
    expect(socket.chats).toHaveLength(0)
    await socket.complete(2)
  } else {
    // The task committed after the second probe and the broadcast never arrived.
    await socket.receive({
      type: "task_stream_snapshot", status: "completed", control_state: "completed", state_version: 2,
    })
  }
  expect(socket.sentMessages()).toEqual(["Question A"])
  await socket.accept(0)
  await socket.start(3)
  await socket.answer("Answer A")
  await socket.complete(4)
  expect(socket.sentMessages()).toEqual(["Question A", "Question B"])
  await socket.accept(1)
  await advance(20_000)
  expect(toastError).not.toHaveBeenCalled()
})

it("does not restart the unanswered probe deadline on repeated reconnects", async () => {
  const sockets: GuestSocket[] = []
  let socket = await mountGuest(sockets)
  vi.useFakeTimers()
  await ask("Question A")
  await socket.answer("Long answer")
  // Drop at 6s and 12s. Replaying the task does not answer either probe.
  for (const delay of [6_000, 4_000]) {
    await advance(delay)
    expect(socket.statusRequests).toEqual([taskId])
    await act(async () => {
      socket.close()
      socket.onclose?.(new CloseEvent("close", { code: 1006 }))
    })
    await advance(2_000)
    socket = await restoreRunningTask(sockets.at(-1)!)
  }
  expect(sockets).toHaveLength(3)
  expect(toastError).not.toHaveBeenCalled()
  await advance(1_000)
  expect(toastError).toHaveBeenCalledTimes(1)
  await socket.complete(2)
  expect(sockets.flatMap(connection => connection.sentMessages())).toEqual([])
})

it("reports an unrecoverable hold and never sends failed questions on a late completion", async () => {
  const socket = await mountGuest()
  vi.useFakeTimers()
  await socket.answer("Long answer")
  await ask("Question A")
  await ask("Question B")
  await advance(30_000)
  expect(toastError).toHaveBeenCalledWith("builds.list.chat.sendFailed")
  expect(socket.statusRequests).toEqual([taskId, taskId])
  expect(socket.chats).toHaveLength(0)
  await socket.complete(2)
  expect(socket.chats).toHaveLength(0)
  await ask("Retry")
  expect(socket.sentMessages()).toEqual(["Retry"])
  await socket.accept(0)
})

it("can reconcile a retry after the previous probe reported a running turn", async () => {
  const socket = await mountGuest()
  vi.useFakeTimers()
  await ask("First try")
  await socket.answer("Long answer")
  await advance(5_000)
  await socket.receive({
    type: "task_stream_snapshot", status: "running", control_state: "running", state_version: 1,
  })
  await advance(10_000)
  // A stale running snapshot cannot renew the current turn's deadline.
  await socket.receive({
    type: "task_stream_snapshot", status: "running", control_state: "running", state_version: 0,
  })
  expect(toastError).not.toHaveBeenCalled()
  await advance(5_000)
  expect(socket.chats).toHaveLength(0)
  expect(toastError).toHaveBeenCalledTimes(1)
  await ask("Retry")
  await advance(5_000)
  expect(socket.statusRequests).toEqual([taskId, taskId, taskId, taskId])
  await socket.complete(2)
  expect(socket.sentMessages()).toEqual(["Retry"])
  await socket.accept(0)
})

it("reconciles a V2 streamed answer when completion facts are timeline-only", async () => {
  const socket = await mountGuest()
  vi.useFakeTimers()
  await ask("Question A")
  await socket.receive({
    type: "final_answer_start", message_id: "final_answer_v2", execution_sequence: 10,
  })
  const editor = screen.getByRole("textbox")
  editor.textContent = "Use local time"
  fireEvent.input(editor)
  fireEvent.keyDown(editor, { key: "Enter" })
  await socket.accept(0)
  expect(screen.getByText("Use local time")).toBeInTheDocument()
  await socket.receive({
    type: "final_answer_end", message_id: "final_answer_v2", content: "Streamed answer", execution_sequence: 12,
  })
  await socket.receive({
    type: "trace_event", event_type: "ai_message", event_id: "timeline",
    data: { display: "timeline", content: "Streamed answer", stream_message_id: "final_answer_v2" },
  })
  expect(screen.getByText("Streamed answer")).toBeInTheDocument()
  await advance(5_000)
  expect(socket.statusRequests).toEqual([taskId])
  expect(socket.sentMessages()).toEqual(["Use local time"])
  await socket.receive({
    type: "task_stream_snapshot", status: "completed", control_state: "completed", state_version: 2,
  })
  expect(socket.sentMessages()).toEqual(["Use local time", "Question A"])
  await socket.accept(1)
  await socket.start(3)
  await ask("Question B")
  await advance(20_000)
  expect(socket.statusRequests).toHaveLength(1)
  expect(toastError).not.toHaveBeenCalled()
  await socket.complete(4)
  expect(socket.sentMessages()).toEqual(["Use local time", "Question A", "Question B"])
  await socket.accept(2)
})

it("does not start final-answer recovery for an intermediate V2 tool message", async () => {
  const socket = await mountGuest()
  vi.useFakeTimers()
  await ask("Question A")
  await socket.receive({
    type: "trace_event", event_type: "agent_message", event_id: "progress", execution_sequence: 4,
    data: {
      message_id: "execution_message_progress", message: "Still checking",
      visible: true, display: "chat", expect_response: false,
    },
  })
  expect(screen.getByText("Still checking")).toBeInTheDocument()
  await advance(20_000)
  expect(socket.statusRequests).toHaveLength(0)
  expect(toastError).not.toHaveBeenCalled()
  await socket.complete(2)
  expect(socket.sentMessages()).toEqual(["Question A"])
  await socket.accept(0)
})
