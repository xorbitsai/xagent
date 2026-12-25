import React from "react"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { TaskConversationPanel } from "./task-conversation-panel"

const state = vi.hoisted(() => ({
  taskId: 42,
  currentTask: { id: "42", status: "failed" },
  messages: [] as Record<string, unknown>[],
  traceEvents: [] as Record<string, unknown>[],
  stoppedTurnAnchorIds: [] as string[],
  filePreview: { isOpen: false },
  steps: [],
}))

vi.mock("@/contexts/app-context-chat", () => ({ useApp: () => ({ state }) }))
vi.mock("@/contexts/file-access-context", () => ({ useFileAccess: () => ({}) }))
vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    t: (key: string, vars?: { id?: number }) => vars?.id ? `${key}(${vars.id})` : key,
    tDynamic: (_key: string, fallback: string) => fallback,
  }),
}))
vi.mock("next/navigation", () => ({ useRouter: () => ({}) }))
vi.mock("@/components/chat/ChatInput", () => ({ ChatInput: () => null }))

const request = { id: "ask", role: "user", content: "Look up a train", timestamp: "1000" }
const followUp = { ...request, id: "next", content: "Try again", timestamp: "2000" }
const tool = {
  event_id: "tool", event_type: "tool_execution_start", timestamp: 1100,
  data: { tool_name: "web_search", tool_call_id: "call" },
}
const outage = {
  event_id: "outage", event_type: "trace_error", timestamp: 1200,
  data: { error_code: "model_error", kind: "timeout" },
}
const failedStream = {
  id: "final_answer_1", role: "assistant", isResult: true, timestamp: "1300",
  status: "failed", content: "private exception", traceEvents: [tool, outage],
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  state.messages = []
  state.traceEvents = []
  state.stoppedTurnAnchorIds = []
  state.currentTask = { id: "42", status: "failed" }
})

describe("provider failures in the conversation timeline", () => {
  it("marks an earlier process failed when only its failed answer stream survives", () => {
    state.currentTask = { id: "42", status: "running" }
    state.messages = [request, failedStream, followUp]

    render(<TaskConversationPanel mode="embedded-preview" toolCallsOnly />)

    expect(screen.getByText("agent.layout.status.failed")).toBeInTheDocument()
    expect(screen.getByText("common.errors.taskFailed")).toBeInTheDocument()
    expect(screen.getByTestId("task-failure-reference")).toHaveTextContent("common.errors.taskIdReference(42)")
    expect(screen.queryByText(/private exception/)).toBeNull()
  })

  it("shows a later failed stream even when a clarification was completed first", () => {
    state.currentTask = { id: "42", status: "running" }
    state.messages = [
      request,
      {
        id: "question", role: "assistant", isResult: true, timestamp: "1050", status: "completed",
        content: "Which station?", interactions: [{ type: "text", field: "station", label: "Station" }],
      },
      failedStream,
      followUp,
    ]

    render(<TaskConversationPanel mode="embedded-preview" toolCallsOnly />)

    expect(screen.getByText("common.errors.taskFailed")).toBeInTheDocument()
    expect(screen.getByTestId("task-failure-reference")).toHaveTextContent("common.errors.taskIdReference(42)")
    expect(screen.queryByText(/private exception/)).toBeNull()
  })

  it("keeps the successful retry when both historical result messages carry trace arrays", () => {
    state.currentTask = { id: "42", status: "running" }
    state.messages = [
      request,
      failedStream,
      {
        id: "final_answer_2", role: "assistant", isResult: true, timestamp: "1400",
        status: "completed", content: "Train departs at noon", traceEvents: [],
      },
      followUp,
    ]

    render(<TaskConversationPanel mode="embedded-preview" toolCallsOnly />)

    expect(screen.getByText("Train departs at noon")).toBeInTheDocument()
    expect(screen.getByText("agent.layout.status.completed")).toBeInTheDocument()
    expect(screen.queryByTestId("task-failure-reference")).toBeNull()
    expect(screen.queryByText(/private exception|common.errors.taskFailed/)).toBeNull()
  })

  it.each([true, false])("uses generic guidance for a failed process with no terminal row (process view %s)", (showProcessView) => {
    state.messages = [request]
    state.traceEvents = [outage]

    render(<TaskConversationPanel mode="embedded-preview" showProcessView={showProcessView} />)

    expect(screen.getByText("common.errors.taskFailed")).toBeInTheDocument()
    expect(screen.getByTestId("task-failure-reference")).toHaveTextContent("common.errors.taskIdReference(42)")
    expect(screen.queryByText(/common.errors.(unknown|modelUnavailable|modelAccess)/)).toBeNull()
  })

  it("shows the selected process failure after a completed clarification", () => {
    state.messages = [request, {
      id: "question", role: "assistant", isResult: true, timestamp: "1400", status: "completed",
      content: "Which station?", interactions: [{ type: "text", field: "station", label: "Station" }],
    }]
    state.traceEvents = [tool, outage]
    render(<TaskConversationPanel mode="embedded-preview" toolCallsOnly />)

    expect(screen.getByText("agent.layout.status.failed")).toBeInTheDocument()
    expect(screen.getByText("common.errors.taskFailed")).toBeInTheDocument()
    expect(screen.getByTestId("task-failure-reference")).toHaveTextContent("common.errors.taskIdReference(42)")
  })

  it.each([[true, true], [true, false], [false, true], [false, false]])(
    "hides a stopped stream failure (latest %s, stopped bubble %s)", (latest, withBubble) => {
      state.currentTask.status = latest ? "failed" : "running"
      state.stoppedTurnAnchorIds = [request.id]
      state.messages = [request, failedStream]
      if (withBubble) state.messages.push({
        id: "stopped", role: "assistant", content: "Stopped", timestamp: "1400", status: "completed", isResult: true,
      })
      if (!latest) state.messages.push(followUp)
      render(<TaskConversationPanel mode="embedded-preview" toolCallsOnly />)

      if (withBubble) expect(screen.getByText("Stopped")).toBeInTheDocument()
      expect(screen.queryByText(/private exception|common.errors.taskFailed/)).toBeNull()
      expect(screen.queryByTestId("task-failure-reference")).toBeNull()
    },
  )

  it("keeps process steps visible and copies only the displayed failure with its task reference", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal("navigator", { clipboard: { writeText } })
    state.messages = [
      request,
      {
        id: "result", role: "assistant", isResult: true, timestamp: "1400", status: "failed",
        content: "private exception", providerFailure: "common.errors.modelAccess", traceEvents: [tool, outage],
      },
    ]

    render(<TaskConversationPanel mode="embedded-preview" toolCallsOnly />)

    expect(screen.getByText("agent.layout.status.failed")).toBeInTheDocument()
    expect(screen.getByText("common.errors.modelAccess")).toBeInTheDocument()
    expect(screen.getByTestId("task-failure-reference")).toHaveTextContent("common.errors.taskIdReference(42)")
    expect(screen.queryByText(/private exception|common.errors.unknown/)).toBeNull()
    const buttons = screen.getAllByTitle("common.copy")
    expect(buttons).toHaveLength(2) // The user message and the visible result.
    await act(async () => { fireEvent.click(buttons[1]) })
    expect(writeText).toHaveBeenCalledWith("common.errors.modelAccess\ncommon.errors.taskIdReference(42)")
  })
})
