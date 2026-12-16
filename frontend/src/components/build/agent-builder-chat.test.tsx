import React from "react"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi, type Mock } from "vitest"
import type { ClarificationOnSend } from "@/components/chat/clarification-delivery"

const apiRequestMock = vi.hoisted(() => vi.fn())
const toastErrorMock = vi.hoisted(() => vi.fn())

vi.mock("@/lib/api-wrapper", async () => {
  const actual = await vi.importActual<typeof import("@/lib/api-wrapper")>(
    "@/lib/api-wrapper"
  )
  return {
    ...actual,
    apiRequest: apiRequestMock,
  }
})

vi.mock("@/lib/utils", async () => ({
  ...(await vi.importActual<typeof import("@/lib/utils")>("@/lib/utils")),
  getApiUrl: () => "http://api.local",
  getUploadApiUrl: () => "http://api.local",
}))

vi.mock("@/contexts/auth-context", () => ({
  useAuth: () => ({ token: "token" }),
}))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    t: (key: string, vars?: Record<string, string>) =>
      vars?.appName ? `${key}:${vars.appName}` : key,
  }),
}))

vi.mock("@/lib/branding", () => ({
  getBrandingFromEnv: () => ({ appName: "Xagent" }),
}))

vi.mock("sonner", () => ({
  toast: {
    error: toastErrorMock,
  },
}))

// The real module's other exports stay: the chat reads EXECUTION_MODES from it.
vi.mock("@/components/chat/ChatInput", async () => ({
  ...(await vi.importActual<typeof import("@/components/chat/ChatInput")>("@/components/chat/ChatInput")),
  ChatInput: ({
    onSend,
    files = [],
    onFilesChange,
    isLoading,
  }: {
    onSend?: (message: string) => void | Promise<void>
    files?: File[]
    onFilesChange?: (files: File[]) => void
    isLoading?: boolean
  }) => (
    <div>
      <span data-testid="input-busy">{String(!!isLoading)}</span>
      <button
        type="button"
        onClick={() =>
          onFilesChange?.([
            ...files,
            new File(["chat-input"], "chat-input.txt", { type: "text/plain" }),
          ])
        }
      >
        attach-chat-input-file
      </button>
      <button
        type="button"
        onClick={() => {
          const file = new File(["chat-input"], "chat-input.txt", { type: "text/plain" }) as File & { file_id?: string }
          file.file_id = "existing-file-id"
          onFilesChange?.([...files, file])
        }}
      >
        attach-preuploaded-chat-input-file
      </button>
      <button
        type="button"
        onClick={() => {
          const preUploaded = new File(["existing"], "existing.txt", {
            type: "text/plain",
          }) as File & { file_id?: string }
          preUploaded.file_id = "duplicate-file-id"
          onFilesChange?.([
            preUploaded,
            new File(["new"], "new.txt", { type: "text/plain" }),
          ])
        }}
      >
        attach-mixed-chat-input-files
      </button>
      <button type="button" onClick={() => onSend?.("chat input message")}>
        send-chat-input
      </button>
    </div>
  ),
}))

vi.mock("@/components/chat/ChatMessage", () => ({
  ChatMessage: ({
    content,
    onSendInteraction,
    processStatus,
    traceEvents,
  }: {
    content?: React.ReactNode
    onSendInteraction?: ClarificationOnSend
    processStatus?: string
    traceEvents?: unknown[]
  }) => {
    const [status, setStatus] = React.useState("idle")

    if (!onSendInteraction) {
      return (
        <div
          data-testid="chat-message"
          data-process-status={processStatus || ""}
          data-trace-count={traceEvents?.length ?? 0}
        >
          {content || "message"}
        </div>
      )
    }

    return (
      <div
        data-testid="chat-message"
        data-process-status={processStatus || ""}
        data-trace-count={traceEvents?.length ?? 0}
      >
        {/* Rendered so the rollback tests can tell the surviving row apart
            from the optimistic bubbles it is supposed to have removed. */}
        <div>{content}</div>
        <button
          type="button"
          onClick={async () => {
            try {
              await onSendInteraction("upload this", [
                new File(["data"], "data.txt", { type: "text/plain" }),
              ], {})
              setStatus("resolved")
            } catch (error) {
              // Surface the declared delivery contract (#1485): the form
              // probes `disposition` off whatever this callback rejects with.
              const disposition = (error as { disposition?: unknown })?.disposition
              setStatus(
                `rejected:${typeof disposition === "string" ? disposition : "untyped"}`,
              )
            }
          }}
        >
          send-file-interaction
        </button>
        <span>{status}</span>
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
  FileAttachment: () => <div>attachment</div>,
}))

vi.mock("lucide-react", async () => ({
  ...(await vi.importActual<typeof import("lucide-react")>("lucide-react")),
  Bot: (props: React.SVGProps<SVGSVGElement>) => <svg {...props} />,
}))

import { AgentBuilderChat, type AgentConfig } from "./agent-builder-chat"

class MockWebSocket {
  static OPEN = 1
  static CONNECTING = 0
  static instances: MockWebSocket[] = []

  readyState = MockWebSocket.CONNECTING
  sentMessages: string[] = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: string }) => void) | null = null
  onerror: ((event?: unknown) => void) | null = null
  onclose: (() => void) | null = null

  constructor(public url: string, public protocols?: string[]) {
    MockWebSocket.instances.push(this)
  }

  send(message: string) {
    this.sentMessages.push(message)
  }

  close() {
    this.readyState = 3
    this.onclose?.()
  }

  open() {
    this.readyState = MockWebSocket.OPEN
    this.onopen?.()
  }
}

const originalWebSocket = globalThis.WebSocket

const agentConfig: AgentConfig = {
  name: "Demo",
  description: "Demo",
  instructions: "Help",
  executionMode: "balanced",
  suggestedPrompts: [],
  selectedToolCategories: [],
  modelConfig: {
    general: null,
    small_fast: null,
    visual: null,
    compact: null,
  },
}

const successfulUploadResponse = (files: unknown[]) =>
  new Response(JSON.stringify({ success: true, files }), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  })

const renderBuilderChat = () =>
  render(
    <AgentBuilderChat
      agentConfig={agentConfig}
      onUpdateConfig={vi.fn()}
    />
  )

const expectUploadRejectedWithoutSend = async () => {
  await waitFor(() => {
    expect(apiRequestMock).toHaveBeenCalledTimes(1)
  })
  MockWebSocket.instances.forEach((ws) => ws.open())
  await waitFor(() => {
    expect(toastErrorMock.mock.calls[0]?.[0]).toBe("Failed to upload files")
  })
  expect(MockWebSocket.instances.flatMap((ws) => ws.sentMessages)).toEqual([])
}

describe("AgentBuilderChat", () => {
  beforeEach(() => {
    apiRequestMock.mockReset()
    toastErrorMock.mockReset()
    MockWebSocket.instances = []
    globalThis.WebSocket = MockWebSocket as unknown as typeof WebSocket
  })

  afterEach(() => {
    cleanup()
    globalThis.WebSocket = originalWebSocket
  })

  it("shows backend upload error details when file upload is unavailable", async () => {
    apiRequestMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Startup file storage sync failed" }), {
        status: 503,
        statusText: "Service Unavailable",
        headers: { "Content-Type": "application/json" },
      })
    )

    render(
      <AgentBuilderChat
        agentConfig={agentConfig}
        onUpdateConfig={vi.fn()}
      />
    )

    fireEvent.click(await screen.findByText("send-file-interaction"))

    await waitFor(() => {
      expect(toastErrorMock.mock.calls[0]?.[0]).toBe(
        "Startup file storage sync failed"
      )
    })

    await waitFor(() => {
      // The upload failed before anything reached the agent, and the typed
      // failure must say so - "not_sent" is what lets ClarificationForm tell
      // the visitor a resubmit is safe.
      expect(screen.getByText("rejected:not_sent")).toBeInTheDocument()
    })
    // The resubmit that hint invites must not stack a duplicate answer: both
    // optimistic bubbles (user + assistant placeholder) are rolled back,
    // leaving only the initial greeting.
    expect(screen.getAllByTestId("chat-message")).toHaveLength(1)
    expect(screen.getAllByTestId("chat-message")[0]).toHaveTextContent(
      "builds.configForm.chat.initialMessage"
    )
  })

  it("rolls back both optimistic bubbles when the connection setup throws", async () => {
    apiRequestMock.mockResolvedValueOnce(
      successfulUploadResponse([{ file_id: "file-1", filename: "data.txt" }])
    )
    class ThrowingWebSocket {
      static OPEN = 1
      constructor(_url: string) {
        throw new Error("SecurityError: insecure WebSocket")
      }
    }
    globalThis.WebSocket = ThrowingWebSocket as unknown as typeof WebSocket

    renderBuilderChat()
    fireEvent.click(await screen.findByText("send-file-interaction"))

    // Nothing reached the wire, so the interaction rejects as not_sent and
    // the transcript returns to just the greeting - a hinted resubmit must
    // not find a stranded answer bubble or blank placeholder.
    await waitFor(() => {
      expect(screen.getByText("rejected:not_sent")).toBeInTheDocument()
    })
    expect(screen.getAllByTestId("chat-message")).toHaveLength(1)
    expect(screen.getAllByTestId("chat-message")[0]).toHaveTextContent(
      "builds.configForm.chat.initialMessage"
    )
  })

  it.each([
    {
      caseName: "contains a blank file id",
      files: [{ file_id: "   ", filename: "data.txt" }],
    },
    { caseName: "has the wrong result count", files: [] },
  ])("does not send when an upload response $caseName", async ({ files }) => {
    apiRequestMock.mockResolvedValueOnce(successfulUploadResponse(files))
    renderBuilderChat()

    fireEvent.click(await screen.findByText("send-file-interaction"))

    await expectUploadRejectedWithoutSend()
  })

  it("does not send when a new upload duplicates a pre-uploaded file id", async () => {
    apiRequestMock.mockResolvedValueOnce(
      successfulUploadResponse([
        { file_id: "duplicate-file-id", filename: "new.txt" },
      ])
    )
    renderBuilderChat()

    fireEvent.click(screen.getByText("attach-mixed-chat-input-files"))
    fireEvent.click(screen.getByText("send-chat-input"))

    await expectUploadRejectedWithoutSend()
  })

  it("reuses pre-uploaded file ids from compact chat input instead of uploading again", async () => {
    render(
      <AgentBuilderChat
        agentConfig={agentConfig}
        onUpdateConfig={vi.fn()}
      />
    )

    fireEvent.click(screen.getByText("attach-preuploaded-chat-input-file"))
    fireEvent.click(screen.getByText("send-chat-input"))

    expect(MockWebSocket.instances).toHaveLength(1)
    expect(new URL(MockWebSocket.instances[0].url).searchParams.has("token")).toBe(false)
    expect(MockWebSocket.instances[0].protocols).toEqual(["xagent-auth-v1", "xagent-auth-token.token"])
    MockWebSocket.instances[0].open()

    await waitFor(() => {
      expect(MockWebSocket.instances[0].sentMessages).toHaveLength(1)
    })

    const payload = JSON.parse(MockWebSocket.instances[0].sentMessages[0])
    expect(payload.files).toEqual([
      {
        file_id: "existing-file-id",
        name: "chat-input.txt",
        size: 10,
        type: "text/plain",
      },
    ])
    expect(apiRequestMock).not.toHaveBeenCalled()
  })

  const emitAgentToolEnd = async (
    onUpdateConfig: Mock<(config: Partial<AgentConfig>) => void>,
    toolParams: Record<string, unknown>,
    storedCategories: string[] | null,
    toolName = "update_agent",
    resultExtra: Record<string, unknown> = {},
  ) => {
    render(
      <AgentBuilderChat agentConfig={agentConfig} onUpdateConfig={onUpdateConfig} />
    )

    fireEvent.click(screen.getByText("send-chat-input"))
    const ws = MockWebSocket.instances[0]
    ws.open()
    await waitFor(() => {
      expect(ws.sentMessages).toHaveLength(1)
    })

    ws.onmessage?.({
      data: JSON.stringify({
        type: "trace_event",
        event_id: "tool-end",
        event_type: "tool_execution_end",
        step_id: "react-1",
        timestamp: 3,
        data: {
          tool_name: toolName,
          tool_params: { agent_id: 7, ...toolParams },
          result: { status: "success", agent_id: 7, tool_categories: storedCategories, ...resultExtra },
        },
      }),
    })

    await waitFor(() => {
      expect(onUpdateConfig).toHaveBeenCalled()
    })
    return onUpdateConfig.mock.calls.map((call) => call[0])
  }

  it.each([
    ["the stored list, not the model's", { tool_categories: [" file", "file"] }, ["file"]],
    ["an explicit empty list", { tool_categories: [] }, []],
  ])("forwards %s to the parent", async (_label, toolParams, stored) => {
    const updates = await emitAgentToolEnd(vi.fn(), toolParams, stored)
    const update = updates.find((arg) => arg?.selectedToolCategories !== undefined)
    expect(update?.selectedToolCategories).toEqual(stored)
  })

  it.each([
    ["an omitted argument", { name: "Renamed" }, ["file"]],
    ["an explicit null argument", { name: "Renamed", tool_categories: null }, ["file"]],
    ["a null stored result", { tool_categories: ["file"] }, null],
  ])("leaves the unsaved selection alone on %s", async (_label, toolParams, stored) => {
    const updates = await emitAgentToolEnd(vi.fn(), toolParams, stored)
    expect(updates.some((arg) => arg?.selectedToolCategories !== undefined)).toBe(false)
  })

  it.each([
    ["create_agent", true],
    ["update_agent", undefined],
  ])("marks only a %s result as created", async (toolName, created) => {
    const updates = await emitAgentToolEnd(vi.fn(), { name: "Agent" }, null, toolName)
    expect(updates.find((arg) => arg?.id !== undefined)?.created).toBe(created)
  })

  it.each(["create_agent", "update_agent"])("a %s result does not touch the address bar", async (toolName) => {
    window.history.replaceState(null, "", "/build/new")
    try {
      await emitAgentToolEnd(vi.fn(), { name: "Agent" }, null, toolName)
      expect(window.location.pathname).toBe("/build/new")
    } finally {
      window.history.replaceState(null, "", "/")
    }
  })

  it.each([
    ["the name the result reports", { agent_name: "Reported" }, "Reported"],
    ["no name when the result has none", {}, undefined],
    ["no name when the reported one is empty", { agent_name: "" }, undefined],
  ])("forwards %s", async (_label, resultExtra, expected) => {
    const updates = await emitAgentToolEnd(vi.fn(), { name: "Arg name" }, null, "update_agent", resultExtra)
    expect(updates.find((arg) => arg?.id !== undefined)?.reportedAgentName).toBe(expected)
  })

  it.each([
    ["success", "think", "think"],
    ["proposed", "think", "think"],
    ["success", "turbo", undefined],
    ["proposed", "turbo", undefined],
  ])("a %s result forwards execution_mode %s to the form as %s", async (status, mode, expected) => {
    const updates = await emitAgentToolEnd(vi.fn(), { execution_mode: mode }, null, "update_agent", {
      status,
      ...(status === "proposed" ? { proposed: { execution_mode: mode } } : {}),
    })
    expect(updates.find((arg) => arg?.id !== undefined)?.executionMode).toBe(expected)
  })

  it("a proposed result applies the server's values, never the raw arguments", async () => {
    const updates = await emitAgentToolEnd(
      vi.fn(),
      { name: "raw name", skills: ["['s1', 's2']"], execution_mode: "flash" },
      ["file"],
      "update_agent",
      { status: "proposed", proposed: { name: "Clean", skills: ["s1", "s2"], execution_mode: "think" } },
    )
    const update = updates.find((arg) => arg?.id !== undefined)
    expect(update?.name).toBe("Clean")
    expect(update?.selectedSkills).toEqual(["s1", "s2"])
    expect(update?.executionMode).toBe("think")
  })

  it("a proposed result puts the categories the result reports in the form, not the raw arguments", async () => {
    const updates = await emitAgentToolEnd(vi.fn(), { tool_categories: [" file", "file", "web"] }, ["file", "web"], "update_agent", {
      status: "proposed",
      proposed: { tool_categories: ["file", "web"] },
    })
    expect(updates.find((arg) => arg?.id !== undefined)?.selectedToolCategories).toEqual(["file", "web"])
  })

  it("a proposed empty knowledge base list clears the selection", async () => {
    const updates = await emitAgentToolEnd(vi.fn(), { knowledge_bases: [] }, null, "update_agent", {
      status: "proposed",
      proposed: { knowledge_bases: [] },
    })
    expect(updates.find((arg) => arg?.id !== undefined)?.selectedKbs).toEqual([])
  })

  it.each([
    ["success", true],
    ["proposed", false],
  ])("a %s result is forwarded with saved=%s", async (status, saved) => {
    const updates = await emitAgentToolEnd(vi.fn(), { name: "n" }, null, "update_agent", {
      status,
      ...(status === "proposed" ? { proposed: { name: "n" } } : {}),
    })
    expect(updates.find((arg) => arg?.id !== undefined)?.saved).toBe(saved)
  })

  it("a proposed result without its values pushes no fields", async () => {
    const updates = await emitAgentToolEnd(vi.fn(), { name: "raw name" }, null, "update_agent", { status: "proposed" })
    expect(updates.find((arg) => arg?.id !== undefined)?.name).toBeUndefined()
  })

  it("passes failed task completion status into the process renderer", async () => {
    render(
      <AgentBuilderChat
        agentConfig={agentConfig}
        onUpdateConfig={vi.fn()}
      />
    )

    fireEvent.click(screen.getByText("send-chat-input"))

    expect(MockWebSocket.instances).toHaveLength(1)
    const ws = MockWebSocket.instances[0]
    ws.open()

    await waitFor(() => {
      expect(ws.sentMessages).toHaveLength(1)
    })

    ws.onmessage?.({
      data: JSON.stringify({
        type: "trace_event",
        event_id: "react-start",
        event_type: "react_task_start",
        step_id: "react-1",
        timestamp: 1,
        data: { pattern: "ReActPattern" },
      }),
    })
    ws.onmessage?.({
      data: JSON.stringify({
        type: "trace_event",
        event_id: "llm-start",
        event_type: "llm_call_start",
        step_id: "react-1",
        timestamp: 2,
        data: { model_name: "demo-model" },
      }),
    })
    ws.onmessage?.({
      data: JSON.stringify({
        type: "task_completed",
        success: false,
        result: "All patterns failed",
      }),
    })

    await waitFor(() => {
      const messages = screen.getAllByTestId("chat-message")
      expect(messages[messages.length - 1]).toHaveAttribute(
        "data-process-status",
        "failed"
      )
    })
  })

  it("handles null task completion results without crashing", async () => {
    render(
      <AgentBuilderChat
        agentConfig={agentConfig}
        onUpdateConfig={vi.fn()}
      />
    )

    fireEvent.click(screen.getByText("send-chat-input"))

    expect(MockWebSocket.instances).toHaveLength(1)
    const ws = MockWebSocket.instances[0]
    ws.open()

    await waitFor(() => {
      expect(ws.sentMessages).toHaveLength(1)
    })

    ws.onmessage?.({
      data: JSON.stringify({
        type: "task_completed",
        success: true,
        status: "completed",
        result: null,
      }),
    })

    await waitFor(() => {
      const messages = screen.getAllByTestId("chat-message")
      const latestMessage = messages[messages.length - 1]
      expect(latestMessage).toHaveAttribute("data-process-status", "completed")
    })
  })

  const lastReplying = (spy: Mock<(replying: boolean) => void>) =>
    spy.mock.calls[spy.mock.calls.length - 1]?.[0]

  const startTurn = async (onReplyingChange: Mock<(replying: boolean) => void>) => {
    render(
      <AgentBuilderChat
        agentConfig={agentConfig}
        onUpdateConfig={vi.fn()}
        onReplyingChange={onReplyingChange}
      />
    )
    fireEvent.click(screen.getByText("send-chat-input"))
    const ws = MockWebSocket.instances[0]
    ws.open()
    await waitFor(() => {
      expect(ws.sentMessages).toHaveLength(1)
    })
    expect(lastReplying(onReplyingChange)).toBe(true)
    return ws
  }

  const frame = (ws: MockWebSocket, payload: Record<string, unknown>) =>
    ws.onmessage?.({ data: JSON.stringify(payload) })

  it.each([
    ["task_completed", (ws: MockWebSocket) => frame(ws, { type: "task_completed", success: true, status: "completed", result: "done" })],
    // The socket close that follows an error frame would end the reply too, so
    // these two rows keep it from firing and pin the frame's own handling.
    ["an error frame", (ws: MockWebSocket) => { ws.close = () => {}; frame(ws, { type: "error", message: "boom" }) }],
    ["a task_error frame", (ws: MockWebSocket) => { ws.close = () => {}; frame(ws, { type: "task_error", message: "boom" }) }],
    ["a closed connection", (ws: MockWebSocket) => ws.onclose?.()],
    ["a connection error", (ws: MockWebSocket) => ws.onerror?.(new Event("error"))],
    ["a question that waits for the answer", (ws: MockWebSocket) => frame(ws, {
      type: "trace_event",
      event_id: "ask",
      event_type: "agent_message",
      data: { message: "Which one?", message_type: "question", expect_response: true },
    })],
  ])("reports the reply to the page from the send until the turn ends: %s", async (_label, end) => {
    const onReplyingChange = vi.fn<(replying: boolean) => void>()
    const ws = await startTurn(onReplyingChange)

    end(ws)

    await waitFor(() => {
      expect(lastReplying(onReplyingChange)).toBe(false)
    })
  })

  it("reports the end of the reply when the upload fails", async () => {
    apiRequestMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "nope" }), {
        status: 503,
        headers: { "Content-Type": "application/json" },
      })
    )
    const onReplyingChange = vi.fn<(replying: boolean) => void>()
    render(
      <AgentBuilderChat
        agentConfig={agentConfig}
        onUpdateConfig={vi.fn()}
        onReplyingChange={onReplyingChange}
      />
    )

    fireEvent.click(await screen.findByText("send-file-interaction"))

    await waitFor(() => {
      expect(screen.getByText("rejected:not_sent")).toBeInTheDocument()
    })
    expect(onReplyingChange.mock.calls.map((call) => call[0])).toEqual([true, false])
  })

  it("reports the end of the reply when the connection setup throws", async () => {
    class ThrowingWebSocket {
      static OPEN = 1
      constructor(_url: string) {
        throw new Error("SecurityError: insecure WebSocket")
      }
    }
    globalThis.WebSocket = ThrowingWebSocket as unknown as typeof WebSocket
    const onReplyingChange = vi.fn<(replying: boolean) => void>()
    render(
      <AgentBuilderChat
        agentConfig={agentConfig}
        onUpdateConfig={vi.fn()}
        onReplyingChange={onReplyingChange}
      />
    )

    fireEvent.click(screen.getByText("send-chat-input"))

    await waitFor(() => {
      expect(lastReplying(onReplyingChange)).toBe(false)
    })
  })

  it("keeps the chat busy through a question that does not wait, and still shows it", async () => {
    const onReplyingChange = vi.fn<(replying: boolean) => void>()
    const ws = await startTurn(onReplyingChange)

    frame(ws, {
      type: "trace_event",
      event_id: "note",
      event_type: "agent_message",
      data: { message: "Quick question while I work", message_type: "question", expect_response: false },
    })

    await waitFor(() => {
      expect(screen.getByText("Quick question while I work")).toBeInTheDocument()
    })
    expect(lastReplying(onReplyingChange)).toBe(true)
    expect(screen.getByTestId("input-busy")).toHaveTextContent("true")
    fireEvent.click(screen.getByText("send-chat-input"))
    expect(ws.sentMessages).toHaveLength(1)
  })

  it("unmounting ends the reported reply once and never calls the page afterwards", async () => {
    const onReplyingChange = vi.fn<(replying: boolean) => void>()
    const ws = await startTurn(onReplyingChange)
    const callsBeforeUnmount = onReplyingChange.mock.calls.length

    cleanup()
    expect(onReplyingChange).toHaveBeenCalledTimes(callsBeforeUnmount + 1)
    expect(lastReplying(onReplyingChange)).toBe(false)

    ws.onclose?.()
    expect(onReplyingChange).toHaveBeenCalledTimes(callsBeforeUnmount + 1)
  })

  it("keeps reporting to the page after React re-runs the mount effects", async () => {
    const onReplyingChange = vi.fn<(replying: boolean) => void>()
    render(
      <React.StrictMode>
        <AgentBuilderChat
          agentConfig={agentConfig}
          onUpdateConfig={vi.fn()}
          onReplyingChange={onReplyingChange}
        />
      </React.StrictMode>
    )

    fireEvent.click(screen.getByText("send-chat-input"))

    expect(lastReplying(onReplyingChange)).toBe(true)
  })
})
