import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { ComposerAttachmentStatus } from "@/components/chat/ChatInput"
import type { MessageQueuePhase, MessageQueueState } from "@/contexts/session-message-queue"
import type { SessionMessageQueueControls, SessionStopState } from "@/contexts/app-context-chat"
import { VoiceCallStoreProvider, usePublishVoiceCall, useVoiceCallView } from "@/contexts/voice-call-store"
import type { VoiceCall } from "@/hooks/use-voice-call"

type PanelTraceEvent = {
  event_id?: string
  event_type?: string
  timestamp?: string | number
  data?: Record<string, unknown>
  [key: string]: unknown
}

const appState = vi.hoisted(() => ({
  messages: [] as Array<Record<string, unknown>>,
  traceEvents: [] as PanelTraceEvent[],
  currentTask: null as null | Record<string, unknown>,
  taskRuntimeExtensions: {} as Record<string, Record<string, unknown>>,
  isProcessing: false,
  isHistoryLoading: false,
  taskId: 42,
  stoppedTurnAnchorIds: [] as string[],
  filePreview: { isOpen: false, fileId: "", fileName: "", viewMode: "preview" },
  dagExecution: null,
  steps: [],
}))
const realChatMessage = vi.hoisted(() => ({ enabled: false, virtualRenders: 0 }))
const personaAccentColorMock = vi.hoisted(() => vi.fn())
const openFilePreviewMock = vi.hoisted(() => vi.fn())
const sendMessageMock = vi.hoisted(() => vi.fn())
const voiceProps = vi.hoisted(() => ({ current: null as null | {
  disabled: boolean; busy: boolean; onSend: (text: string, id: string) => Promise<void>; onInterrupt: () => void
  open: boolean; onOpenChange: (open: boolean) => void
} }))
const pauseTaskMock = vi.hoisted(() => vi.fn())
const resumeTaskMock = vi.hoisted(() => vi.fn())
const stopTaskMock = vi.hoisted(() => vi.fn())
const requestStatusMock = vi.hoisted(() => vi.fn())
const dispatchMock = vi.hoisted(() => vi.fn())
const cancelTaskAutoResumeMock = vi.hoisted(() => vi.fn())
const toastErrorMock = vi.hoisted(() => vi.fn())
const toastInfoMock = vi.hoisted(() => vi.fn())
const getFileDownloadUrlMock = vi.hoisted(() => vi.fn())
const fileAccessRequestMock = vi.hoisted(() => vi.fn())
const connectorApiMock = vi.hoisted(() => ({
  saveConnector: vi.fn(),
  skipConnector: vi.fn(),
  completeConnector: vi.fn(),
  resumeConnector: vi.fn(),
  getConnectorState: vi.fn(),
  testCustomMcpServer: vi.fn(),
  saveCustomMcpServer: vi.fn(),
}))
const appControls = vi.hoisted(() => ({
  filesDisabled: false,
  voiceInputEnabled: true,
  taskControlsEnabled: true,
  canStopTask: false,
  stopState: "idle" as SessionStopState,
  isConversationResetPending: false,
  isMessageDeliveryPending: false,
  isSessionInteractionLocked: false,
  connectionNotice: null as "reconnecting" | "lost" | null,
  messageQueue: null as null | SessionMessageQueueControls,
  newTurnDelivery: "supported",
  sendNowDelivery: "supported",
  sessionConversationAttachment: "attached",
  sessionConversationState: "bound",
}))
const queueControls = (
  phase: MessageQueuePhase,
  submit: SessionMessageQueueControls["submit"] = vi.fn(),
  items: MessageQueueState["items"] = [{ clientMessageId: "q1", text: "queued text", seq: 1, status: "waiting" }],
): SessionMessageQueueControls => ({
  state: {
    items,
    phase,
    observed: { version: undefined, status: undefined },
  },
  submit,
  continueSending: vi.fn(),
  sendNow: vi.fn(),
  remove: vi.fn(),
  clear: vi.fn(),
})

const chatInputProps = vi.hoisted(() => ({
  current: null as null | {
    files?: File[]
    filesDisabled?: boolean
    voiceInputEnabled?: boolean
    onVoiceConversation?: () => void
    voiceConversationDisabled?: boolean
    hideFileUpload?: boolean
    isLoading?: boolean
    currentInteractionRequestId?: string
    attachments?: { accept: string; maxFiles: number; maxFileBytes: number }
    attachmentStatuses?: ReadonlyMap<File, string>
    onRetryAttachment?: (file: File) => void
    onFilesChange?: (files: File[]) => void
    onPause?: () => void
    onResume?: () => void
    onStop?: () => void
    stopState?: string
    onSend: (message: string, config?: unknown, files?: File[]) => Promise<void> | void
  },
}))

vi.mock("@/contexts/app-context-chat", () => ({
  useApp: () => ({
    state: appState,
    filesDisabled: appControls.filesDisabled,
    voiceInputEnabled: appControls.voiceInputEnabled,
    taskControlsEnabled: appControls.taskControlsEnabled,
    sendMessage: sendMessageMock,
    isConnected: true,
    pauseTask: pauseTaskMock,
    resumeTask: resumeTaskMock,
    canStopTask: appControls.canStopTask,
    stopTask: stopTaskMock,
    stopState: appControls.stopState,
    openFilePreview: openFilePreviewMock,
    closeFilePreview: vi.fn(),
    requestStatus: requestStatusMock,
    dispatch: dispatchMock,
    getFileDownloadUrl: getFileDownloadUrlMock,
    isConversationResetPending: appControls.isConversationResetPending,
    isMessageDeliveryPending: appControls.isMessageDeliveryPending,
    isSessionInteractionLocked: appControls.isSessionInteractionLocked,
    connectionNotice: appControls.connectionNotice,
    messageQueue: appControls.messageQueue,
    newTurnDelivery: appControls.newTurnDelivery,
    sendNowDelivery: appControls.sendNowDelivery,
    sessionConversationAttachment: appControls.sessionConversationAttachment,
    sessionConversationState: appControls.sessionConversationState,
  }),
}))

vi.mock("@/components/chat/voice-conversation", () => ({
  VoiceConversation: (props: NonNullable<typeof voiceProps.current>) => {
    voiceProps.current = props
    return props.open ? <button onClick={() => props.onOpenChange(false)}>Close voice conversation</button> : null
  },
}))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({ t: (key: string) => key, tDynamic: (key: string) => key }),
}))

vi.mock("@/contexts/file-access-context", () => ({
  useFileAccess: () => ({ request: fileAccessRequestMock }),
}))

vi.mock("dagre", () => {
  class Graph {
    nodes = new Map<string, unknown>()
    edges: Array<{ source: string; target: string; data?: unknown }> = []

    setGraph() { }
    setDefaultEdgeLabel() { }
    setNode(id: string, data: unknown) {
      if (id === "throw-step") {
        throw new Error("bad node")
      }
      this.nodes.set(id, data)
    }
    setEdge(source: string, target: string, data?: unknown) {
      this.edges.push({ source, target, data })
    }
    node(id: string) {
      return this.nodes.get(id) || { x: 0, y: 0 }
    }
  }

  return {
    default: {
      graphlib: { Graph },
      layout: () => undefined,
    },
  }
})

vi.mock("@/lib/avatar-style-extension", () => ({
  usePersonaAccentColor: personaAccentColorMock,
}))

vi.mock("@/components/chat/ChatMessage", async () => {
  const actual = await vi.importActual<typeof import("@/components/chat/ChatMessage")>(
    "@/components/chat/ChatMessage",
  )
  const MockChatMessage = ({
    content,
    interactionsActive,
    traceEvents,
    taskStatus,
    processStatus,
    showEmptyStatus,
    showProcessView,
    onOpenExecutionPlan,
    contextBadges,
    taskRuntimeExtensionMetadata,
    interactionRequestId,
    interactions,
    failureTaskId,
    agent,
    visualization,
  }: {
    content?: string | null
    interactionsActive?: boolean
    traceEvents?: unknown[]
    taskStatus?: string
    processStatus?: string
    showEmptyStatus?: boolean
    showProcessView?: boolean
    onOpenExecutionPlan?: () => void
    contextBadges?: Array<{ kind: string; label: string; detail: string }>
    taskRuntimeExtensionMetadata?: {
      bindings: string[]
      publicMetadata: Record<string, Record<string, unknown>>
    }
    interactionRequestId?: string
    interactions?: unknown[]
    failureTaskId?: number | null
    agent?: { name: string; avatar?: string | null }
    visualization?: unknown
  }) => (
    <div
      data-testid="chat-message"
      data-active={interactionsActive ? "true" : "false"}
      data-trace-count={traceEvents?.length ?? 0}
      data-task-status={taskStatus || ""}
      data-process-status={processStatus || ""}
      data-show-empty-status={showEmptyStatus ? "true" : "false"}
      data-show-process-view={showProcessView ? "true" : "false"}
      data-context-badges={JSON.stringify(contextBadges || [])}
      data-runtime-extension-metadata={JSON.stringify(taskRuntimeExtensionMetadata || {})}
      data-request-id={interactionRequestId || ""}
      data-interactions={JSON.stringify(interactions || [])}
      data-failure-task-id={failureTaskId ?? ""}
      data-agent={agent ? JSON.stringify(agent) : ""}
      data-visualization={visualization ? JSON.stringify(visualization) : ""}
    >
      {content}
      {onOpenExecutionPlan && traceEvents?.some((event) => {
        if (!event || typeof event !== "object" || !("event_type" in event)) return false
        return typeof event.event_type === "string" && (
          event.event_type === "dag_execution" ||
          event.event_type === "dag_execute_start" ||
          event.event_type === "dag_execute_end" ||
          event.event_type === "dag_plan_start" ||
          event.event_type === "dag_plan_end" ||
          event.event_type.startsWith("dag_step_")
        )
      }) && (
        <button type="button" title="chatPage.executionPlan.tooltip" onClick={onOpenExecutionPlan}>
          chatPage.executionPlan.view
        </button>
      )}
    </div>
  )
  // Tests that assert on the real trace rendering opt in through realChatMessage.
  return {
    ...actual,
    ChatMessage: (props: React.ComponentProps<typeof actual.ChatMessage>) => {
      if (realChatMessage.enabled && props.isVirtual) realChatMessage.virtualRenders += 1
      return realChatMessage.enabled ? <actual.ChatMessage {...props} /> : <MockChatMessage {...(props as React.ComponentProps<typeof MockChatMessage>)} />
    },
  }
})

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock("@/lib/task-auto-resume-api", () => ({ cancelTaskAutoResume: cancelTaskAutoResumeMock }))
vi.mock("@/components/ui/sonner", () => ({ toast: { error: toastErrorMock, info: toastInfoMock } }))
vi.mock("@/components/file/docx-preview-renderer", () => ({ DocxPreviewRenderer: () => null }))
vi.mock("@/components/file/excel-preview-renderer", () => ({ ExcelPreviewRenderer: () => null }))
vi.mock("@/components/file/pptx-preview-renderer", () => ({ PptxPreviewRenderer: () => null }))
vi.mock("@/lib/connector-connect", () => connectorApiMock)

vi.mock("@/components/chat/ChatInput", () => ({
  ChatInput: (props: NonNullable<typeof chatInputProps.current>) => {
    chatInputProps.current = props
    return (
      <div data-testid="chat-input">
        {props.voiceInputEnabled && props.onVoiceConversation && <button
          disabled={props.voiceConversationDisabled}
          onClick={props.onVoiceConversation}
        >Composer voice mode</button>}
        <button
          type="button"
          disabled={props.isLoading}
          onClick={() => props.onFilesChange?.([
            new File(["draft"], "draft.txt", { type: "text/plain" }),
          ])}
        >
          stage file
        </button>
        <button
          type="button"
          disabled={props.isLoading}
          onClick={() => void props.onSend("send draft", { mode: "balanced" })}
        >
          send draft
        </button>
      </div>
    )
  },
}))

vi.mock("@/components/chat/TokenUsageDisplay", () => ({
  TokenUsageDisplay: () => null,
}))

vi.mock("@/components/file/task-file-manager", () => ({
  TaskFileManager: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="task-file-manager">{children}</div>
  ),
}))

vi.mock("@/components/file/file-preview-content", () => ({
  FilePreviewContent: () => <div data-testid="file-preview-content" />,
}))

vi.mock("@/components/file/file-preview-action-buttons", () => ({
  FilePreviewActionButtons: ({ onDownload }: { onDownload: () => void }) => (
    <button type="button" data-testid="file-preview-actions" onClick={onDownload}>
      download
    </button>
  ),
}))

vi.mock("@/components/preview-sheet", () => ({
  PreviewSheet: ({ children, actions }: { children: React.ReactNode; actions?: React.ReactNode }) => (
    <>{actions}{children}</>
  ),
}))

vi.mock("@/components/layout/center-panel", () => ({
  CenterPanel: ({
    dagNodes,
    dagEdges,
  }: {
    dagNodes?: unknown[]
    dagEdges?: unknown[]
  }) => (
    <div
      data-testid="center-panel"
      data-node-count={dagNodes?.length ?? 0}
      data-edge-count={dagEdges?.length ?? 0}
    />
  ),
}))

import { TaskConversationPanel } from "./task-conversation-panel"

const pageCall: VoiceCall = {
  open: true, phase: "listening", active: true, caption: "", muted: false,
  status: "voiceConversation.states.listening", settingsLink: false, retryable: false, retryDisabled: false,
  level: () => 0, retry: vi.fn(), end: vi.fn(), toggleMute: vi.fn(),
}
function PublishedCall() { usePublishVoiceCall(pageCall); return null }
function CallPhase() { return <span data-testid="call-phase">{useVoiceCallView()?.phase ?? "none"}</span> }

describe("TaskConversationPanel", () => {
  beforeEach(() => {
    vi.spyOn(console, "error").mockImplementation(() => undefined)
    openFilePreviewMock.mockReset()
    sendMessageMock.mockReset()
    sendMessageMock.mockResolvedValue(undefined)
    pauseTaskMock.mockReset()
    resumeTaskMock.mockReset()
    stopTaskMock.mockReset()
    requestStatusMock.mockReset()
    dispatchMock.mockReset()
    cancelTaskAutoResumeMock.mockReset()
    toastErrorMock.mockReset()
    toastInfoMock.mockReset()
    personaAccentColorMock.mockReset()
    personaAccentColorMock.mockReturnValue(null)
    getFileDownloadUrlMock.mockReset()
    fileAccessRequestMock.mockReset()
    connectorApiMock.saveConnector.mockReset()
    connectorApiMock.skipConnector.mockReset()
    connectorApiMock.completeConnector.mockReset()
    connectorApiMock.resumeConnector.mockReset()
    connectorApiMock.getConnectorState.mockReset()
    connectorApiMock.testCustomMcpServer.mockReset()
    connectorApiMock.saveCustomMcpServer.mockReset()
    connectorApiMock.getConnectorState.mockResolvedValue({ state: "pending", tools: [] })
    chatInputProps.current = null
    voiceProps.current = null
    appControls.isConversationResetPending = false
    appControls.isMessageDeliveryPending = false
    appControls.isSessionInteractionLocked = false
    appControls.connectionNotice = null
    appControls.messageQueue = null
    appControls.newTurnDelivery = "supported"
    appControls.sendNowDelivery = "supported"
    appControls.sessionConversationAttachment = "attached"
    appControls.sessionConversationState = "bound"
    appControls.filesDisabled = false
    appControls.voiceInputEnabled = true
    appControls.taskControlsEnabled = true
    appControls.canStopTask = false
    appControls.stopState = "idle"
    vi.stubGlobal("ResizeObserver", class {
      observe() { }
      unobserve() { }
      disconnect() { }
    })
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    realChatMessage.enabled = false
    realChatMessage.virtualRenders = 0
    appState.messages = []
    appState.traceEvents = []
    appState.stoppedTurnAnchorIds = []
    appState.currentTask = null
    appState.taskRuntimeExtensions = {}
    appState.taskId = 42
    appState.isProcessing = false
    appState.isHistoryLoading = false
    appState.filePreview = { isOpen: false, fileId: "", fileName: "", viewMode: "preview" }
  })

  describe("a send through the message queue", () => {
    it.each([
      ["sent", true, 1],
      ["queued", false, 0],
      ["refused", false, 0],
    ])("a submit that was %s: file leaves the selection %s, send callback calls %s", async (outcome, removed, sends) => {
      const submit = vi.fn(async (_text: string, _options: unknown, send: () => void | Promise<void>) => {
        if (outcome === "refused") throw new Error("refused")
        if (outcome === "sent") await send()
        return outcome as "sent" | "queued"
      })
      appControls.messageQueue = queueControls({ kind: "idle" }, submit, [])
      render(<TaskConversationPanel mode="page" />)
      fireEvent.click(screen.getByRole("button", { name: "stage file" }))
      let result: unknown
      await act(async () => {
        result = await Promise.resolve(chatInputProps.current!.onSend("send draft", { clientMessageId: "m1" }))
          .then(() => "returned", (error: unknown) => error)
      })
      expect(result).toEqual(outcome === "refused" ? new Error("refused") : "returned")
      expect(submit).toHaveBeenCalledWith("send draft", { hasFiles: true, clientMessageId: "m1" }, expect.any(Function))
      expect(sendMessageMock).toHaveBeenCalledTimes(sends)
      expect(chatInputProps.current?.files).toHaveLength(removed ? 0 : 1)
    })
  })

  describe("message queue", () => {
    it("lists nothing when the page offers no queue", () => {
      render(<TaskConversationPanel mode="page" />)
      expect(screen.queryByRole("list", { name: "messageQueue.listLabel" })).toBeNull()
    })

    it.each([
      ["supported", "bound", true],
      ["unsupported", "bound", false],
      ["unknown", "bound", false],
      ["supported", "reload_required", false],
    ])("lists the queue above the composer; continue with %s delivery in a %s conversation is enabled: %s", (delivery, phase, enabled) => {
      appControls.messageQueue = queueControls({ kind: "held", reason: "turn_failed" })
      appControls.newTurnDelivery = delivery
      appControls.sessionConversationState = phase
      render(<TaskConversationPanel mode="page" />)
      const list = screen.getByRole("list", { name: "messageQueue.listLabel" })
      expect(list.compareDocumentPosition(screen.getByTestId("chat-input")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
      expect(screen.getByRole("button", { name: "messageQueue.continue" })).toHaveProperty("disabled", !enabled)
    })

    it.each([
      ["announced", "supported", "supported", "bound", "attached", true],
      ["not announced", "supported", "unsupported", "bound", "attached", false],
      ["not yet known", "supported", "unknown", "bound", "attached", false],
      ["announced, new turns not yet announced", "unknown", "supported", "bound", "attached", false],
      ["announced without new turns", "unsupported", "supported", "bound", "attached", false],
      ["announced, conversation not bound", "supported", "supported", "reload_required", "attached", false],
      ["announced, conversation still attaching", "supported", "supported", "bound", "pending", false],
    ])("passes send-now availability to the queued list [%s]", (_name, newTurn, delivery, phase, attachment, shown) => {
      appControls.messageQueue = queueControls({ kind: "waiting", since: 1, answerRequired: false })
      appControls.newTurnDelivery = newTurn
      appControls.sendNowDelivery = delivery
      appControls.sessionConversationState = phase
      appControls.sessionConversationAttachment = attachment
      render(<TaskConversationPanel mode="page" />)
      expect(screen.queryByRole("button", { name: "messageQueue.sendNow" }) !== null).toBe(shown)
    })

    it.each([
      ["the panel's own call", () => {
        render(<TaskConversationPanel mode="page" voiceConversationEnabled />)
        fireEvent.click(screen.getByText("Composer voice mode"))
        expect(screen.getByText("Close voice conversation")).toBeInTheDocument()
      }],
      ["a call the page runs", () => {
        render(
          <VoiceCallStoreProvider>
            <PublishedCall />
            <CallPhase />
            <TaskConversationPanel mode="page" compactInput onProvidedVoiceConversation={vi.fn()} />
          </VoiceCallStoreProvider>,
        )
        expect(screen.getByTestId("call-phase")).toHaveTextContent("listening")
      }],
    ])("keeps the queue listed while %s is open", (_name, startCall) => {
      appControls.messageQueue = queueControls({ kind: "waiting", since: 1, answerRequired: false })
      startCall()
      expect(screen.getByRole("list", { name: "messageQueue.listLabel" })).toHaveTextContent("queued text")
    })
  })

  it("labels the file manager icon button", () => {
    render(<TaskConversationPanel mode="page" />)
    expect(screen.getByRole("button", { name: "files.header.title" }))
      .toHaveAttribute("aria-label", "files.header.title")
  })

  it.each(["completed", "partial", "blocked"])("shows the current settled outcome %s, including on history load", (completionOutcome) => {
    appState.currentTask = { id: "42", status: "completed", completionOutcome }
    const { rerender } = render(<TaskConversationPanel mode="page" />)
    expect(screen.getByText(`taskCompletion.${completionOutcome}`)).toBeInTheDocument()
    appState.currentTask = { ...appState.currentTask, status: "running" }
    rerender(<TaskConversationPanel mode="page" />)
    expect(screen.queryByText(`taskCompletion.${completionOutcome}`)).not.toBeInTheDocument()
  })

  it.each([
    ["lease_expired", "taskInterruption.leaseExpired"],
    ["persistence_failure", "taskInterruption.persistenceFailure"],
    ["llm_unavailable", "taskInterruption.llmUnavailable"],
    ["model_output_invalid", "taskInterruption.modelOutputInvalid"],
    ["shutdown", "taskInterruption.paused"],
  ])("explains a %s pause and drops the notice once the task leaves paused", (reason, key) => {
    appState.currentTask = { id: "42", status: "paused", autoRecovery: { reason } }
    const { rerender } = render(<TaskConversationPanel mode="page" />)
    expect(screen.getByTestId("task-interruption-notice")).toHaveTextContent(key)
    appState.currentTask = { ...appState.currentTask, status: "running" }
    rerender(<TaskConversationPanel mode="page" />)
    expect(screen.queryByTestId("task-interruption-notice")).not.toBeInTheDocument()
  })

  it.each([
    [{ status: "scheduled" }, "taskInterruption.autoResumeScheduled"],
    [{ status: "scheduled", nextAttemptAt: "2026-10-10T08:00:12+00:00" }, "taskInterruption.autoResumeScheduledAt"],
    [{ status: "resuming" }, "taskInterruption.autoResumeResuming"],
    [{ status: "stopped", stopReason: "limit_reached" }, "taskInterruption.autoResumeStoppedLimit"],
    [{ status: "stopped", stopReason: "disabled" }, "taskInterruption.autoResumeStoppedDisabled"],
    [{ status: "stopped", stopReason: "expired" }, "taskInterruption.autoResumeStoppedExpired"],
    [{ status: "stopped", stopReason: "superseded" }, "taskInterruption.autoResumeStoppedSuperseded"],
    [{ status: "stopped", stopReason: "failed" }, "taskInterruption.autoResumeStoppedFailed"],
    [{ status: "stopped", stopReason: "cancelled" }, "taskInterruption.autoResumeStoppedCancelled"],
    [{ status: "stopped", stopReason: "ineligible" }, "taskInterruption.autoResumeStoppedIneligible"],
    // A time that does not parse falls back to the plain scheduled copy.
    [{ status: "scheduled", nextAttemptAt: "not a time" }, "taskInterruption.autoResumeScheduled"],
    [{ status: "stopped", stopReason: "other" }, "taskInterruption.autoResumeStopped"],
  ])("says what automatic resume is doing (%o)", (autoResume, key) => {
    appState.currentTask = {
      id: "42",
      status: "paused",
      autoRecovery: { reason: "lease_expired" },
      autoResume: { runId: "run-1", stateVersion: 4, ...autoResume },
    }
    const { rerender } = render(<TaskConversationPanel mode="page" />)
    expect(screen.getByTestId("task-interruption-notice")).toHaveTextContent(key)
    appState.currentTask = { ...appState.currentTask, status: "running" }
    rerender(<TaskConversationPanel mode="page" />)
    expect(screen.queryByTestId("task-interruption-notice")).not.toBeInTheDocument()
  })

  it.each(["limit_reached", "expired"])("shows the provider failure and task ID after recovery stops with %s", (stopReason) => {
    appState.currentTask = {
      id: "42", status: "paused", autoRecovery: { reason: "llm_unavailable" },
      autoResume: { status: "scheduled", runId: "run-1", stateVersion: 4 },
    }
    const { rerender } = render(<TaskConversationPanel mode="page" />)
    expect(screen.queryByText(/common.errors.modelUnavailable/)).toBeNull()
    appState.currentTask = {
      ...appState.currentTask,
      autoResume: { status: "stopped", stopReason, runId: "run-1", stateVersion: 4 },
    }
    rerender(<TaskConversationPanel mode="page" />)
    expect(screen.getByTestId("task-interruption-notice")).toHaveTextContent("common.errors.modelUnavailable")
    expect(screen.getByTestId("task-interruption-notice")).toHaveTextContent("common.errors.taskIdReference")
    fireEvent.click(screen.getByRole("button", { name: "agent.input.actions.resumeTask" }))
    expect(resumeTaskMock).toHaveBeenCalledTimes(1)
  })

  it.each([
    "limit_reached",
    "expired",
    "failed",
    "disabled",
    "cancelled",
    "ineligible",
    "other",
  ])("offers manual resume after automatic resume stops with %s", (stopReason) => {
    appState.currentTask = {
      id: "42",
      status: "paused",
      autoResume: {
        status: "stopped",
        stopReason,
        runId: "run-1",
        stateVersion: 4,
      },
    }
    render(<TaskConversationPanel mode="page" />)
    fireEvent.click(screen.getByRole("button", { name: "agent.input.actions.resumeTask" }))
    expect(resumeTaskMock).toHaveBeenCalledTimes(1)
    expect(chatInputProps.current?.onResume).toBe(resumeTaskMock)
  })

  it("suppresses every manual resume entry point when a run was superseded", () => {
    appState.currentTask = {
      id: "42",
      status: "paused",
      autoResume: {
        status: "stopped",
        stopReason: "superseded",
        runId: "run-1",
        stateVersion: 4,
      },
    }
    render(<TaskConversationPanel mode="page" />)
    expect(screen.queryByRole("button", { name: "agent.input.actions.resumeTask" })).not.toBeInTheDocument()
    expect(chatInputProps.current?.onResume).toBeUndefined()
  })

  it("cancels a scheduled automatic resume at its run fence", async () => {
    appState.currentTask = {
      id: "42",
      status: "paused",
      autoResume: { status: "scheduled", runId: "run-1", stateVersion: 4 },
    }
    const snapshot = {
      taskId: 42,
      outcome: "cancelled",
      status: "paused",
      controlState: "paused",
      runId: "run-1",
      stateVersion: 5,
      autoRecovery: {
        run_id: "run-1",
        state_version: 5,
        auto_resume: { status: "stopped", stop_reason: "cancelled", attempt: 1 },
      },
      notice: null,
    } as const
    cancelTaskAutoResumeMock.mockResolvedValue({ ok: true, snapshot })

    render(<TaskConversationPanel mode="page" />)

    fireEvent.click(screen.getByRole("button", { name: "taskInterruption.cancelAutoResume" }))

    await waitFor(() => expect(cancelTaskAutoResumeMock).toHaveBeenCalledWith(42, "run-1"))
    await waitFor(() => expect(dispatchMock).toHaveBeenCalledWith({
      type: "RECONCILE_AUTO_RESUME_CANCEL",
      payload: snapshot,
    }))
  })

  it("does not offer cancellation once automatic resume is under way", () => {
    appState.currentTask = {
      id: "42",
      status: "paused",
      autoResume: { status: "resuming", runId: "run-1", stateVersion: 4 },
    }
    render(<TaskConversationPanel mode="page" />)
    expect(screen.queryByRole("button", { name: "taskInterruption.cancelAutoResume" })).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "agent.input.actions.resumeTask" })).not.toBeInTheDocument()
  })

  it.each([
    ["already_cancelled", null],
    ["resume_in_progress", "taskInterruption.autoResumeAlreadyStarted"],
    ["not_pending", "taskInterruption.autoResumeNotPending"],
  ] as const)("reconciles the %s cancellation outcome", async (outcome, infoKey) => {
    appState.currentTask = {
      id: "42",
      status: "paused",
      autoResume: { status: "scheduled", runId: "run-1", stateVersion: 4 },
    }
    const snapshot = {
      taskId: 42,
      outcome,
      status: outcome === "not_pending" ? "running" : "paused",
      controlState: outcome === "resume_in_progress" ? "resume_requested" : "paused",
      runId: "run-1",
      stateVersion: 5,
      autoRecovery: outcome === "already_cancelled"
        ? { auto_resume: { status: "stopped", stop_reason: "cancelled", attempt: 1 } }
        : null,
      notice: null,
    }
    cancelTaskAutoResumeMock.mockResolvedValue({ ok: true, snapshot })
    render(<TaskConversationPanel mode="page" />)

    fireEvent.click(screen.getByRole("button", { name: "taskInterruption.cancelAutoResume" }))

    await waitFor(() => expect(dispatchMock).toHaveBeenCalledWith({
      type: "RECONCILE_AUTO_RESUME_CANCEL",
      payload: snapshot,
    }))
    if (infoKey) expect(toastInfoMock).toHaveBeenCalledWith(infoKey)
    else expect(toastInfoMock).not.toHaveBeenCalled()
  })

  it.each([
    [{ kind: "transport" }, "taskInterruption.autoResumeCancelFailed"],
    [{ kind: "http", status: 409, code: "auto_resume_cancel_raced" }, "taskInterruption.autoResumeCancelRaced"],
    [{ kind: "http", status: 404 }, "taskInterruption.autoResumeCancelUnavailable"],
    [{ kind: "http", status: 410, code: "task_expired" }, "taskInterruption.autoResumeCancelUnavailable"],
    [{ kind: "http", status: 409, code: "auto_resume_not_cancellable" }, "taskInterruption.autoResumeNotCancellable"],
    [{ kind: "http", status: 422 }, "taskInterruption.autoResumeCancelRejected"],
    [{ kind: "http", status: 500 }, "taskInterruption.autoResumeCancelFailed"],
  ] as const)("reports cancellation failure %#", async (failure, errorKey) => {
    appState.currentTask = {
      id: "42",
      status: "paused",
      autoResume: { status: "scheduled", runId: "run-1", stateVersion: 4 },
    }
    cancelTaskAutoResumeMock.mockResolvedValue({ ok: false, failure })
    render(<TaskConversationPanel mode="page" />)

    fireEvent.click(screen.getByRole("button", { name: "taskInterruption.cancelAutoResume" }))

    await waitFor(() => expect(toastErrorMock).toHaveBeenCalledWith(errorKey))
    expect(screen.getByRole("button", { name: "taskInterruption.cancelAutoResume" })).toBeEnabled()
    expect(dispatchMock).not.toHaveBeenCalled()
  })

  it("disables the cancellation action while the request is in flight", async () => {
    appState.currentTask = {
      id: "42",
      status: "paused",
      autoResume: { status: "scheduled", runId: "run-1", stateVersion: 4 },
    }
    let resolveCancel!: (value: unknown) => void
    cancelTaskAutoResumeMock.mockReturnValue(new Promise(resolve => { resolveCancel = resolve }))
    render(<TaskConversationPanel mode="page" />)

    fireEvent.click(screen.getByRole("button", { name: "taskInterruption.cancelAutoResume" }))

    const cancelling = await screen.findByRole("button", {
      name: "taskInterruption.cancellingAutoResume",
    })
    expect(cancelling).toBeDisabled()

    await act(async () => resolveCancel({
      ok: false,
      failure: { kind: "transport" },
    }))
    await waitFor(() => expect(screen.getByRole("button", {
      name: "taskInterruption.cancelAutoResume",
    })).toBeEnabled())
  })

  it("does not offer manual resume when task controls are disabled", () => {
    appControls.taskControlsEnabled = false
    appState.currentTask = {
      id: "42",
      status: "paused",
      autoResume: {
        status: "stopped",
        stopReason: "expired",
        runId: "run-1",
        stateVersion: 4,
      },
    }
    render(<TaskConversationPanel mode="page" />)
    expect(screen.queryByRole("button", { name: "agent.input.actions.resumeTask" })).not.toBeInTheDocument()
    expect(chatInputProps.current?.onResume).toBeUndefined()
  })

  it("does not offer automatic-resume cancellation when task controls are disabled", () => {
    appControls.taskControlsEnabled = false
    appState.currentTask = {
      id: "42",
      status: "paused",
      autoResume: { status: "scheduled", runId: "run-1", stateVersion: 4 },
    }
    render(<TaskConversationPanel mode="page" />)
    expect(screen.queryByRole("button", { name: "taskInterruption.cancelAutoResume" })).not.toBeInTheDocument()
  })

  it("keeps the resume button outside the interruption live region", () => {
    appState.currentTask = {
      id: "42",
      status: "paused",
      autoResume: {
        status: "stopped",
        stopReason: "expired",
        runId: "run-1",
        stateVersion: 4,
      },
    }
    render(<TaskConversationPanel mode="page" />)
    const liveRegion = screen.getByRole("status")
    expect(liveRegion).toHaveTextContent("taskInterruption.autoResumeStoppedExpired")
    expect(liveRegion.querySelector("button")).toBeNull()
  })

  it("does not show the previous task's automatic-resume notice after a switch", () => {
    appState.currentTask = {
      id: "41",
      status: "paused",
      autoResume: { status: "scheduled", runId: "run-1", stateVersion: 4 },
    }
    appState.taskId = 42
    render(<TaskConversationPanel mode="page" />)
    expect(screen.queryByTestId("task-interruption-notice")).not.toBeInTheDocument()
  })

  it("does not show the previous task's interruption notice after a switch", () => {
    appState.currentTask = { id: "41", status: "paused", autoRecovery: { reason: "lease_expired" } }
    appState.taskId = 42
    render(<TaskConversationPanel mode="page" />)
    expect(screen.queryByTestId("task-interruption-notice")).not.toBeInTheDocument()
  })

  it("shows no interruption notice for the user's own pause or an unexplained one", () => {
    appState.currentTask = { id: "42", status: "paused", autoRecovery: { reason: "user_pause" } }
    const { rerender } = render(<TaskConversationPanel mode="page" />)
    expect(screen.queryByTestId("task-interruption-notice")).not.toBeInTheDocument()
    appState.currentTask = { id: "42", status: "paused" }
    rerender(<TaskConversationPanel mode="page" />)
    expect(screen.queryByTestId("task-interruption-notice")).not.toBeInTheDocument()
  })

  it("hands its agent to each message and tints the conversation with the avatar's color", () => {
    const agent = { name: "Maya", avatar: null }
    personaAccentColorMock.mockReturnValue([17, 78, 184])
    appState.messages = [{
      id: "user-1",
      role: "user",
      content: "Find flights",
      timestamp: "2026-08-07T07:00:00Z",
    }]

    const { container } = render(<TaskConversationPanel mode="page" agent={agent} />)

    expect(screen.getByTestId("chat-message")).toHaveAttribute("data-agent", JSON.stringify(agent))
    const tinted = container.querySelector("[data-agent-accent]") as HTMLElement
    expect(tinted).toBe(container.firstElementChild)
    expect(tinted.style.getPropertyValue("--agent-accent")).toBe("rgb(17 78 184)")
  })

  it("holds the leading content back while the history loads", () => {
    appState.messages = []
    appState.isHistoryLoading = true

    render(<TaskConversationPanel mode="page" leadingContent={<p data-testid="leading">Welcome</p>} />)

    expect(screen.getByText("common.loading")).toBeInTheDocument()
    expect(screen.queryByTestId("leading")).not.toBeInTheDocument()
  })

  it("draws the leading content above the first message once the history has loaded", () => {
    appState.isHistoryLoading = false
    appState.messages = [{
      id: "user-1",
      role: "user",
      content: "Find flights",
      timestamp: "2026-08-07T07:00:00Z",
    }]

    render(<TaskConversationPanel mode="page" leadingContent={<p data-testid="leading">Welcome</p>} />)

    const leading = screen.getByTestId("leading")
    const firstMessage = screen.getByTestId("chat-message")
    expect(
      leading.compareDocumentPosition(firstMessage) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
  })

  it("keeps the theme colors when the agent's avatar has no color of its own", () => {
    const { container } = render(
      <TaskConversationPanel mode="page" agent={{ name: "Maya", avatar: "/avatars/maya.png" }} />,
    )

    expect(container.querySelector("[data-agent-accent]")).toBeNull()
  })

  it("names no agent and sets no accent unless the caller passes one", () => {
    appState.messages = [{
      id: "user-1",
      role: "user",
      content: "Find flights",
      timestamp: "2026-08-07T07:00:00Z",
    }]

    const { container } = render(<TaskConversationPanel mode="page" />)

    expect(screen.getByTestId("chat-message")).toHaveAttribute("data-agent", "")
    expect(container.querySelector("[data-agent-accent]")).toBeNull()
    expect(personaAccentColorMock).toHaveBeenCalledWith(undefined)
  })

  it("marks user turns with the task's Local browser context", () => {
    appState.messages = [{
      id: "user-1",
      role: "user",
      content: "Inspect this window",
      timestamp: "2026-08-07T07:00:00Z",
    }]
    appState.taskRuntimeExtensions = {
      local_browser: { kind: "local_browser" },
    }

    render(<TaskConversationPanel mode="page" />)

    expect(screen.getByTestId("chat-message")).toHaveAttribute(
      "data-context-badges",
      JSON.stringify([{
        kind: "computer_use",
        label: "chatPage.input.localBrowser.chipLabel",
        detail: "chatPage.input.localBrowser.label",
      }]),
    )
  })

  it("passes bindings and public metadata through the message extension slot", () => {
    appState.messages = [{
      id: "user-1",
      role: "user",
      content: "Inspect my browser",
      timestamp: "2026-08-07T07:00:00Z",
    }]
    appState.currentTask = {
      id: "42",
      runtimeExtensionBindings: ["browser_relay"],
    }
    appState.taskRuntimeExtensions = {
      browser_relay: { kind: "browser_relay", connected: true },
    }
    render(<TaskConversationPanel mode="page" />)

    expect(screen.getByTestId("chat-message")).toHaveAttribute(
      "data-runtime-extension-metadata",
      JSON.stringify({
        bindings: ["browser_relay"],
        publicMetadata: {
          browser_relay: { kind: "browser_relay", connected: true },
        },
      }),
    )
  })

  it("restores the Computer use badge from the task's persisted binding", () => {
    appState.messages = [{
      id: "user-1",
      role: "user",
      content: "Inspect this window",
      timestamp: "2026-08-07T07:00:00Z",
    }]
    appState.currentTask = {
      id: "823",
      title: "Local browser task",
      description: "Inspect this window",
      status: "completed",
      createdAt: "2026-08-07T07:00:00Z",
      updatedAt: "2026-08-07T07:01:00Z",
      runtimeExtensionBindings: ["local_browser"],
    }
    appState.taskId = 823

    render(<TaskConversationPanel mode="page" />)

    expect(screen.getByTestId("chat-message")).toHaveAttribute(
      "data-context-badges",
      JSON.stringify([{
        kind: "computer_use",
        label: "chatPage.input.localBrowser.chipLabel",
        detail: "chatPage.input.localBrowser.label",
      }]),
    )
  })

  it("does not reuse the previous task's Computer use badge", () => {
    appState.messages = [{
      id: "user-1",
      role: "user",
      content: "Inspect this window",
      timestamp: "2026-08-07T07:00:00Z",
    }]
    appState.taskId = 824
    appState.currentTask = {
      id: "823",
      title: "Previous local browser task",
      description: "Inspect another window",
      status: "completed",
      createdAt: "2026-08-07T07:00:00Z",
      updatedAt: "2026-08-07T07:01:00Z",
      runtimeExtensionBindings: ["local_browser"],
    }

    render(<TaskConversationPanel mode="page" />)

    expect(screen.getByTestId("chat-message")).toHaveAttribute(
      "data-context-badges",
      JSON.stringify([]),
    )
    expect(screen.getByTestId("chat-message")).toHaveAttribute(
      "data-runtime-extension-metadata",
      JSON.stringify({ bindings: [], publicMetadata: {} }),
    )
  })

  it("disables every file surface and drops staged files when the capability is disabled", async () => {
    appState.filePreview = {
      isOpen: true,
      fileId: "secret-file",
      fileName: "secret.txt",
      viewMode: "preview",
    }
    const { rerender } = render(
      <TaskConversationPanel mode="page" />
    )

    fireEvent.click(screen.getByRole("button", { name: "stage file" }))
    expect(chatInputProps.current?.files).toHaveLength(1)

    appControls.filesDisabled = true
    rerender(<TaskConversationPanel mode="page" />)

    expect(chatInputProps.current?.hideFileUpload).toBe(true)
    expect(chatInputProps.current?.filesDisabled).toBe(true)
    expect(chatInputProps.current?.files).toEqual([])
    expect(screen.queryByTestId("task-file-manager")).not.toBeInTheDocument()
    expect(screen.queryByTestId("file-preview-content")).not.toBeInTheDocument()
    expect(screen.queryByTestId("file-preview-actions")).not.toBeInTheDocument()

    window.dispatchEvent(new CustomEvent("openFilePreview", {
      detail: { filePath: "file-secret", fileName: "secret.txt" },
    }))
    expect(openFilePreviewMock).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole("button", { name: "send draft" }))
    expect(sendMessageMock).toHaveBeenCalledWith(
      "send draft",
      { mode: "balanced" },
      [],
    )
  })

  it("preserves the existing file behavior when the capability is enabled", () => {
    render(<TaskConversationPanel mode="page" />)

    expect(chatInputProps.current?.hideFileUpload).toBe(false)
    expect(chatInputProps.current?.filesDisabled).toBe(false)
    expect(screen.getByTestId("task-file-manager")).toBeInTheDocument()

    window.dispatchEvent(new CustomEvent("openFilePreview", {
      detail: { filePath: "file-default", fileName: "default.txt" },
    }))
    expect(openFilePreviewMock).toHaveBeenCalledWith(
      "file-default",
      "default.txt",
    )
  })

  it("downloads through the provider-scoped file request policy", async () => {
    appState.filePreview = {
      isOpen: true,
      fileId: "public-file-id",
      fileName: "report.pdf",
      viewMode: "preview",
    }
    getFileDownloadUrlMock.mockReturnValue(
      "/api/files/public/download/public-file-id",
    )
    fileAccessRequestMock.mockResolvedValue({
      ok: true,
      blob: async () => new Blob(["file"]),
    })

    render(<TaskConversationPanel mode="page" />)
    fireEvent.click(screen.getByTestId("file-preview-actions"))

    await Promise.resolve()
    expect(getFileDownloadUrlMock).toHaveBeenCalledWith("public-file-id")
    expect(fileAccessRequestMock).toHaveBeenCalledWith(
      "/api/files/public/download/public-file-id",
    )
  })

  it("passes the transport voice capability through to ChatInput", () => {
    const { rerender } = render(<TaskConversationPanel mode="page" />)

    expect(chatInputProps.current?.voiceInputEnabled).toBe(true)

    appControls.voiceInputEnabled = false
    rerender(<TaskConversationPanel mode="page" />)

    expect(chatInputProps.current?.voiceInputEnabled).toBe(false)
  })

  it("opens voice only for opted-in private chat and reuses message delivery and interruption", async () => {
    const view = render(<TaskConversationPanel mode="page" />)
    expect(screen.queryByText("Composer voice mode")).not.toBeInTheDocument()
    view.rerender(<TaskConversationPanel mode="page" voiceConversationEnabled />)
    fireEvent.click(screen.getByText("Composer voice mode"))
    expect(screen.getByText("Close voice conversation")).toBeInTheDocument()
    fireEvent.click(screen.getByText("Close voice conversation"))
    expect(screen.queryByText("Close voice conversation")).not.toBeInTheDocument()
    expect(voiceProps.current?.disabled).toBe(false)
    await voiceProps.current?.onSend("Spoken message", "voice-message-id")
    expect(sendMessageMock).toHaveBeenCalledWith("Spoken message", { clientMessageId: "voice-message-id", metadata: undefined }, [])
    appState.isProcessing = true
    view.rerender(<TaskConversationPanel mode="page" voiceConversationEnabled />)
    voiceProps.current?.onInterrupt()
    expect(pauseTaskMock).toHaveBeenCalledOnce()
    appControls.isSessionInteractionLocked = true
    view.rerender(<TaskConversationPanel mode="page" voiceConversationEnabled />)
    expect(screen.getByText("Composer voice mode")).toBeDisabled()
    expect(voiceProps.current?.disabled).toBe(true)
    appControls.voiceInputEnabled = false
    view.rerender(<TaskConversationPanel mode="page" voiceConversationEnabled />)
    expect(screen.queryByText("Composer voice mode")).not.toBeInTheDocument()
    appControls.voiceInputEnabled = true
    appControls.taskControlsEnabled = false
    view.rerender(<TaskConversationPanel mode="page" voiceConversationEnabled />)
    expect(chatInputProps.current?.onVoiceConversation).toBeUndefined()
  })

  it("hands a provided voice call to the composer without mounting the signed-in call", () => {
    const openVoice = vi.fn()
    appControls.voiceInputEnabled = false
    render(<TaskConversationPanel mode="page" onProvidedVoiceConversation={openVoice} />)
    const props = chatInputProps.current as unknown as Record<string, unknown>
    expect(props.voiceConversationSource).toBe("provided")
    expect(props.onVoiceConversation).toBe(openVoice)
    expect(props.voiceInputEnabled).toBe(false)
    expect(voiceProps.current).toBeNull()
  })

  it("keeps the account voice source when no call is provided", () => {
    render(<TaskConversationPanel mode="page" voiceConversationEnabled />)
    expect((chatInputProps.current as unknown as Record<string, unknown>).voiceConversationSource).toBe("account")
    expect(voiceProps.current).not.toBeNull()
  })

  it("omits task controls from ChatInput when the transport disables them", () => {
    appControls.taskControlsEnabled = false

    render(<TaskConversationPanel mode="page" />)

    expect(chatInputProps.current?.onPause).toBeUndefined()
    expect(chatInputProps.current?.onResume).toBeUndefined()
  })

  it("preserves task control callbacks when the transport leaves them enabled", () => {
    render(<TaskConversationPanel mode="page" />)

    expect(chatInputProps.current?.onPause).toBe(pauseTaskMock)
    expect(chatInputProps.current?.onResume).toBe(resumeTaskMock)
  })

  it("keeps pause and resume closed while task stop is open", () => {
    appControls.canStopTask = true
    appControls.taskControlsEnabled = false

    render(<TaskConversationPanel mode="page" />)

    expect(chatInputProps.current?.onPause).toBeUndefined()
    expect(chatInputProps.current?.onResume).toBeUndefined()
    expect(chatInputProps.current?.onStop).toBe(stopTaskMock)
  })

  it("passes the stop callback when task stop is available", () => {
    appControls.canStopTask = true

    const { rerender } = render(<TaskConversationPanel mode="page" />)

    expect(chatInputProps.current?.onStop).toBe(stopTaskMock)

    appControls.canStopTask = false
    rerender(<TaskConversationPanel mode="page" />)

    expect(chatInputProps.current?.onStop).toBeUndefined()
  })

  it("forwards the stop state to the composer", () => {
    appControls.canStopTask = true
    appControls.stopState = "stopping"

    const { rerender } = render(<TaskConversationPanel mode="page" />)

    expect(chatInputProps.current?.stopState).toBe("stopping")

    appControls.stopState = "timed_out"
    rerender(<TaskConversationPanel mode="page" />)

    expect(chatInputProps.current?.stopState).toBe("timed_out")
  })

  it("does not offer a retained waiting request identity from a different task", () => {
    appState.taskId = 43
    appState.currentTask = {
      id: "42",
      title: "Previous waiting task",
      description: "Previous waiting task",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      waitingRequestId: "inputreq_stale",
    }

    render(<TaskConversationPanel mode="page" />)

    expect(chatInputProps.current?.currentInteractionRequestId).toBeUndefined()
  })

  it("keeps the composer busy during Session reset and durable delivery", () => {
    appControls.isConversationResetPending = true
    const { rerender } = render(
      <TaskConversationPanel mode="page" />
    )
    expect(chatInputProps.current?.isLoading).toBe(true)

    appControls.isConversationResetPending = false
    appControls.isMessageDeliveryPending = true
    rerender(<TaskConversationPanel mode="page" />)
    expect(chatInputProps.current?.isLoading).toBe(true)

    appControls.isMessageDeliveryPending = false
    rerender(<TaskConversationPanel mode="page" />)
    expect(chatInputProps.current?.isLoading).toBe(false)
  })

  it("shows a status banner only once the connection is lost", () => {
    realChatMessage.enabled = true
    appState.messages = [{ id: "u1", role: "user", content: "Hello", timestamp: "1000" }]
    appState.isProcessing = true
    appControls.connectionNotice = "reconnecting"
    const { rerender } = render(<TaskConversationPanel mode="page" />)
    expect(screen.queryByText("clientErrors.connectionLost")).not.toBeInTheDocument()
    expect(screen.getByText("clientErrors.connectionReconnecting")).toBeInTheDocument()

    appControls.connectionNotice = "lost"
    rerender(<TaskConversationPanel mode="page" />)
    expect(screen.getAllByText("clientErrors.connectionLost")).toHaveLength(1)
    expect(screen.getByRole("status")).toHaveTextContent("clientErrors.connectionLost")
    expect(screen.getByText("clientErrors.connectionLostStatus")).toBeInTheDocument()
  })

  it("blocks the established-conversation composer when the Session outcome requires reload", () => {
    appControls.isSessionInteractionLocked = true
    render(<TaskConversationPanel mode="page" />)

    expect(screen.getByRole("button", { name: "send draft" })).toBeDisabled()
    fireEvent.click(screen.getByRole("button", { name: "send draft" }))
    expect(sendMessageMock).not.toHaveBeenCalled()
  })

  it("passes a visualization payload through to ChatMessage with its fallback text", () => {
    const visualization = {
      version: 1,
      id: "counts",
      title: "Counts",
      columns: [{ key: "n", label: "N", type: "integer" }],
      rows: [[1]],
      views: [{ type: "table" }],
    }
    appState.messages = [
      { id: "msg-user", role: "user", content: "Show the counts", timestamp: "1000" },
      {
        id: "msg-viz",
        role: "assistant",
        content: "Counts",
        timestamp: "2000",
        status: "completed",
        visualization,
      },
    ] as any
    appState.traceEvents = []
    appState.currentTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "completed",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    } as any
    appState.isHistoryLoading = false

    render(<TaskConversationPanel mode="page" />)

    const renderedMessages = screen.getAllByTestId("chat-message")
    expect(renderedMessages).toHaveLength(2)
    expect(renderedMessages[1]).toHaveTextContent("Counts")
    expect(renderedMessages[1]).toHaveAttribute("data-visualization", JSON.stringify(visualization))
    expect(renderedMessages[0]).toHaveAttribute("data-visualization", "")
  })

  it("does not let a trailing visualization marker hide a waiting prompt", () => {
    appState.messages = [
      { id: "msg-user", role: "user", content: "Show the counts", timestamp: "1000" },
      {
        id: "msg-viz",
        role: "assistant",
        content: "Counts",
        timestamp: "2000",
        status: "completed",
        visualization: {
          version: 1,
          id: "counts",
          title: "Counts",
          columns: [{ key: "n", label: "N", type: "integer" }],
          rows: [[1]],
          views: [{ type: "table" }],
        },
      },
    ] as any
    appState.traceEvents = []
    appState.currentTask = {
      id: "42",
      title: "Preview",
      description: "Preview",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      waitingQuestion: "Which dataset should I use?",
    } as any
    appState.isHistoryLoading = false

    render(<TaskConversationPanel mode="embedded-preview" />)

    expect(screen.getByText("Which dataset should I use?")).toBeInTheDocument()
    expect(screen.getAllByTestId("chat-message")).toHaveLength(3)
  })

  describe("latest-turn visualization", () => {
    const visualization = {
      version: 1, id: "counts", title: "Counts",
      columns: [{ key: "n", label: "N", type: "integer" }],
      rows: [[1]], views: [{ type: "table" }],
    }
    const toolTrace: PanelTraceEvent = {
      event_id: "trace-1",
      event_type: "tool_execution_start",
      timestamp: 1500,
      data: { tool_name: "web_search" },
    }
    const task = (status = "completed", extra: Record<string, unknown> = {}): Record<string, unknown> => ({
      id: "42", title: "Task", description: "Task", status,
      createdAt: "2026-01-01T00:00:00Z", updatedAt: "2026-01-01T00:00:00Z",
      ...extra,
    })
    const messages = (visualizationValue: unknown = visualization): Array<Record<string, unknown>> => [
      { id: "msg-user", role: "user", content: "Show the counts", timestamp: "1000" },
      { id: "msg-viz", role: "assistant", content: "Counts", timestamp: "2000", visualization: visualizationValue },
    ]

    beforeEach(() => {
      appState.messages = messages()
      appState.traceEvents = [toolTrace]
      appState.currentTask = task()
      appState.isHistoryLoading = false
    })

    it.each([
      ["visualization payload", visualization],
      ["null fallback marker", null],
    ])("does not show an empty process status beside a latest-turn %s", (_label, visualizationValue) => {
      appState.messages = messages(visualizationValue)
      render(<TaskConversationPanel mode="page" />)

      const processRow = screen
        .getAllByTestId("chat-message")
        .find((message) => message.getAttribute("data-trace-count") === "1")
      expect(processRow).toBeDefined()
      expect(processRow).toHaveAttribute("data-show-empty-status", "false")
      expect(processRow).toHaveAttribute("data-task-status", "")
      expect(screen.getByText("Counts")).toBeInTheDocument()
    })

    it.each([
      ["running", true],
      ["paused", false],
    ] as const)("does not show a virtual status or duplicate trace beside a latest-turn visualization (%s)", (status, isProcessing) => {
      appState.currentTask = task(status)
      appState.isProcessing = isProcessing
      render(<TaskConversationPanel mode="page" />)

      const rendered = screen.getAllByTestId("chat-message")
      const traceRows = rendered.filter((message) => message.getAttribute("data-trace-count") === "1")
      expect(traceRows).toHaveLength(1)
      expect(traceRows[0]).toHaveAttribute("data-show-empty-status", "false")
      expect(traceRows[0]).toHaveAttribute("data-task-status", "")
      expect(rendered.some((message) => message.getAttribute("data-task-status") === status)).toBe(false)
    })

    it("does not let an earlier turn's visualization hide the latest turn's empty process status", () => {
      appState.messages = [
        { id: "msg-user-1", role: "user", content: "First", timestamp: "1000" },
        { id: "msg-viz-1", role: "assistant", content: "Counts", timestamp: "1500", visualization },
        { id: "msg-user-2", role: "user", content: "Second", timestamp: "2000" },
      ]
      appState.traceEvents = [{ ...toolTrace, event_id: "trace-latest", timestamp: 2500 }]
      appState.currentTask = task("running")
      appState.isProcessing = true
      render(<TaskConversationPanel mode="page" />)

      const processRow = screen
        .getAllByTestId("chat-message")
        .find((message) => message.getAttribute("data-trace-count") === "1")
      expect(processRow).toHaveAttribute("data-show-empty-status", "true")
      expect(processRow).toHaveAttribute("data-task-status", "running")
    })

    it("keeps a waiting prompt visible beside a latest-turn visualization and its trace", () => {
      appState.currentTask = task("waiting_for_user", {
        waitingQuestion: "Which dataset should I use?",
      })
      render(<TaskConversationPanel mode="embedded-preview" />)

      expect(screen.getByText("Which dataset should I use?")).toBeInTheDocument()
      const traceRows = screen
        .getAllByTestId("chat-message")
        .filter((message) => message.getAttribute("data-trace-count") === "1")
      expect(traceRows).toHaveLength(1)
    })

    it("keeps the failed state for a latest-turn visualization with a failed trace", () => {
      appState.messages = messages(null)
      appState.traceEvents = [
        { event_id: "start", event_type: "task_start", timestamp: 1500, data: {} },
        { event_id: "fail", event_type: "task_failed", timestamp: 1600, data: { error: "boom" } },
      ]
      appState.currentTask = { id: "42", title: "Task", status: "failed" }
      render(<TaskConversationPanel mode="page" />)

      const failedRows = screen
        .getAllByTestId("chat-message")
        .filter((message) => message.getAttribute("data-failure-task-id") === "42")
      expect(failedRows).toHaveLength(1)
      expect(failedRows[0]).toHaveAttribute("data-process-status", "failed")
    })
  })

  it("renders waiting-for-user prompts from normal task state", () => {
    appState.messages = []
    appState.traceEvents = []
    appState.currentTask = {
      id: "42",
      title: "Preview",
      description: "Preview",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      waitingQuestion: "Which dataset should I use?",
      waitingInteractions: [
        {
          type: "select_one",
          field: "dataset",
          label: "Dataset",
          options: [{ label: "Sales", value: "sales" }],
        },
      ],
    } as any
    appState.isHistoryLoading = false

    render(<TaskConversationPanel mode="embedded-preview" />)

    expect(screen.getByText("Which dataset should I use?")).toBeInTheDocument()
    expect(screen.getByTestId("chat-message")).toHaveAttribute("data-active", "true")
  })

  it("keeps each rendered clarification bound to its own request id", () => {
    appState.messages = [
      {
        id: "q1",
        role: "assistant",
        content: "Which city?",
        timestamp: "1000",
        isResult: true,
        interactions: [{ type: "text_input", field: "city", label: "City" }],
        interactionRequestId: "inputreq_q1",
      },
      {
        id: "q2",
        role: "assistant",
        content: "Which hotel?",
        timestamp: "2000",
        isResult: true,
        interactions: [{ type: "text_input", field: "hotel", label: "Hotel" }],
        interactionRequestId: "inputreq_q2",
      },
    ]
    appState.traceEvents = []
    appState.currentTask = {
      id: "42",
      title: "Preview",
      description: "Preview",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      waitingQuestion: "Which hotel?",
      waitingRequestId: "inputreq_q2",
    } as any

    render(<TaskConversationPanel mode="embedded-preview" />)

    const rendered = screen.getAllByTestId("chat-message")
    expect(rendered[0]).toHaveAttribute("data-request-id", "inputreq_q1")
    expect(rendered[1]).toHaveAttribute("data-request-id", "inputreq_q2")
  })

  it("keeps an identified text-only wait separate from stale structured trace interactions", () => {
    appState.messages = [{
      id: "user-r2",
      role: "user",
      content: "Start the next question",
      timestamp: 2000,
    }]
    appState.traceEvents = [{
      event_id: "stale-r1",
      event_type: "agent_message",
      timestamp: 1000,
      data: {
        message: "Choose the old city",
        expect_response: true,
        metadata: {
          interactions: [{
            type: "select_one",
            field: "city",
            label: "City",
            options: [{ label: "Paris", value: "paris" }],
          }],
        },
      },
    }]
    appState.currentTask = {
      id: "42",
      title: "Preview",
      description: "Preview",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      waitingQuestion: "Type the current answer",
      waitingRequestId: "inputreq_r2",
    }

    render(<TaskConversationPanel mode="embedded-preview" />)

    const currentWait = screen.getAllByTestId("chat-message").find(
      (message) => message.getAttribute("data-request-id") === "inputreq_r2",
    )
    expect(currentWait).toHaveAttribute("data-interactions", "[]")
    expect(chatInputProps.current?.currentInteractionRequestId).toBe("inputreq_r2")
  })

  it("keeps the historical trace fallback for id-less waiting state", () => {
    appState.messages = [{
      id: "user-legacy",
      role: "user",
      content: "Start the legacy question",
      timestamp: 2000,
    }]
    appState.traceEvents = [{
      event_id: "legacy-wait",
      event_type: "agent_message",
      timestamp: 1000,
      data: {
        message: "Choose a city",
        expect_response: true,
        metadata: {
          interactions: [{ type: "text_input", field: "city", label: "City" }],
        },
      },
    }]
    appState.currentTask = {
      id: "42",
      title: "Legacy preview",
      description: "Legacy preview",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      waitingQuestion: "Choose a city",
    }

    render(<TaskConversationPanel mode="embedded-preview" />)

    const activeWait = screen.getAllByTestId("chat-message").find(
      (message) => message.getAttribute("data-active") === "true",
    )
    expect(activeWait).toHaveAttribute(
      "data-interactions",
      JSON.stringify([{ type: "text_input", field: "city", label: "City" }]),
    )
    expect(chatInputProps.current?.currentInteractionRequestId).toBeUndefined()
  })

  it("keeps the current connector occurrence active when only task state carries it", () => {
    const prompt = "Connect DeepWiki to continue."
    const connector = (interactionId: string) => ({
      type: "connect_connector",
      field: "connect_connector",
      label: prompt,
      interaction_id: interactionId,
      connector: { route: "custom_mcp", name: "DeepWiki", fields: [] },
    })
    appState.messages = [
      {
        id: "card-a",
        role: "assistant",
        content: prompt,
        timestamp: 1000,
        isResult: true,
        interactions: [connector("interaction-a")],
        interactionRequestId: "request-1",
      },
      { id: "user-url", role: "user", content: "https://deepwiki.test/repo", timestamp: 2000 },
    ]
    appState.traceEvents = [{
      event_id: "resumed-trace",
      event_type: "react_task_start",
      timestamp: 3000,
      data: {},
    }]
    appState.currentTask = {
      id: "42",
      title: "DeepWiki",
      description: "DeepWiki",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      waitingQuestion: prompt,
      waitingInteractions: [connector("interaction-b")],
      waitingRequestId: "request-1",
    }

    render(<TaskConversationPanel mode="embedded-preview" />)

    const rendered = screen.getAllByTestId("chat-message")
    const active = rendered.filter((message) => message.getAttribute("data-active") === "true")
    expect(active).toHaveLength(1)
    expect(JSON.parse(active[0].getAttribute("data-interactions") || "[]")).toMatchObject([
      { interaction_id: "interaction-b" },
    ])
    // The retired occurrence stays in history but cannot be acted on.
    const retired = rendered.find(
      (message) => message.getAttribute("data-interactions")?.includes('"interaction_id":"interaction-a"'),
    )
    expect(retired).toHaveAttribute("data-active", "false")
  })

  it("does not repeat the active connector card after a new user turn with no trace yet", () => {
    const prompt = "Connect DeepWiki to continue."
    const connector = (interactionId: string) => ({
      type: "connect_connector",
      field: "connect_connector",
      label: prompt,
      interaction_id: interactionId,
      connector: { route: "custom_mcp", name: "DeepWiki", fields: [] },
    })
    appState.messages = [
      {
        id: "card-a",
        role: "assistant",
        content: prompt,
        timestamp: 1000,
        isResult: true,
        interactions: [connector("interaction-a")],
        interactionRequestId: "request-1",
      },
      { id: "user-url", role: "user", content: "https://deepwiki.test/repo", timestamp: 2000 },
    ]
    appState.traceEvents = []
    appState.currentTask = {
      id: "42",
      title: "DeepWiki",
      description: "DeepWiki",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      waitingQuestion: prompt,
      waitingInteractions: [connector("interaction-a")],
      waitingRequestId: "request-1",
    }

    render(<TaskConversationPanel mode="embedded-preview" />)

    const cards = screen.getAllByTestId("chat-message").filter(
      (message) => message.getAttribute("data-interactions")?.includes('"interaction_id":"interaction-a"'),
    )
    expect(cards).toHaveLength(1)
    expect(cards[0]).toHaveAttribute("data-active", "true")
  })

  it("keeps the earlier trace before the connector card and the resumed trace after it", () => {
    const prompt = "Connect DeepWiki to continue."
    appState.messages = [
      { id: "user-url", role: "user", content: "https://deepwiki.test/repo", timestamp: 1000 },
      {
        id: "card-a",
        role: "assistant",
        content: prompt,
        timestamp: 2000,
        isResult: true,
        interactions: [{
          type: "connect_connector",
          field: "connect_connector",
          label: prompt,
          interaction_id: "interaction-a",
          connector: { route: "custom_mcp", name: "DeepWiki", fields: [] },
        }],
      },
    ]
    appState.traceEvents = [
      { event_id: "before-card", event_type: "react_task_start", timestamp: 1500, data: {} },
      { event_id: "after-card", event_type: "tool_execution_start", timestamp: 3000, data: { tool_name: "web_search" } },
    ]
    appState.currentTask = {
      id: "42",
      title: "DeepWiki",
      description: "DeepWiki",
      status: "completed",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    }

    render(<TaskConversationPanel mode="embedded-preview" />)

    const rendered = screen.getAllByTestId("chat-message")
    const cardIndex = rendered.findIndex(
      (message) => message.getAttribute("data-interactions")?.includes('"interaction_id":"interaction-a"'),
    )
    const traceIndexes = rendered.flatMap((message, index) =>
      message.getAttribute("data-trace-count") === "1" ? [index] : [],
    )
    expect(cardIndex).toBeGreaterThan(-1)
    expect(traceIndexes).toHaveLength(2)
    expect(traceIndexes[0]).toBeLessThan(cardIndex)
    expect(cardIndex).toBeLessThan(traceIndexes[1])
    expect(rendered[traceIndexes[0]]).toHaveAttribute("data-show-empty-status", "false")
  })

  it("does not split a connector trace group for a late end alone", () => {
    const prompt = "Connect DeepWiki to continue."
    appState.messages = [
      { id: "user-url", role: "user", content: "https://deepwiki.test/repo", timestamp: 1000 },
      {
        id: "card-a",
        role: "assistant",
        content: prompt,
        timestamp: 2000,
        isResult: true,
        interactions: [{
          type: "connect_connector",
          field: "connect_connector",
          label: prompt,
          interaction_id: "interaction-a",
          connector: { route: "custom_mcp", name: "DeepWiki", fields: [] },
        }],
      },
    ]
    appState.traceEvents = [
      { event_id: "before-card", event_type: "react_task_start", timestamp: 1500, data: {} },
      { event_id: "late-end", event_type: "react_task_end", timestamp: 3000, data: {} },
    ]
    appState.currentTask = {
      id: "42",
      title: "DeepWiki",
      description: "DeepWiki",
      status: "completed",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    }

    render(<TaskConversationPanel mode="embedded-preview" />)

    const rendered = screen.getAllByTestId("chat-message")
    const cardIndex = rendered.findIndex(
      (message) => message.getAttribute("data-interactions")?.includes('"interaction_id":"interaction-a"'),
    )
    const traceIndex = rendered.findIndex(
      (message) => message.getAttribute("data-trace-count") === "2",
    )
    expect(cardIndex).toBeGreaterThan(-1)
    expect(traceIndex).toBeGreaterThan(-1)
    expect(traceIndex).toBeLessThan(cardIndex)
  })

  it.each(["running", "paused", "failed", "completed"])(
    "does not reactivate an old connector card while the task is %s",
    (status) => {
      const prompt = "Connect DeepWiki to continue."
      appState.messages = [{
        id: "card-a",
        role: "assistant",
        content: prompt,
        timestamp: 2000,
        isResult: true,
        interactions: [{
          type: "connect_connector",
          field: "connect_connector",
          label: prompt,
          interaction_id: "interaction-a",
          connector: { route: "custom_mcp", name: "DeepWiki", fields: [] },
        }],
      }]
      appState.traceEvents = []
      appState.currentTask = {
        id: "42",
        title: "DeepWiki",
        description: "DeepWiki",
        status,
        createdAt: "2026-01-01T00:00:00Z",
        updatedAt: "2026-01-01T00:00:00Z",
        waitingInteractions: [{
          type: "connect_connector",
          field: "connect_connector",
          label: prompt,
          interaction_id: "interaction-b",
          connector: { route: "custom_mcp", name: "DeepWiki", fields: [] },
        }],
      }

      render(<TaskConversationPanel mode="embedded-preview" />)

      expect(screen.getAllByTestId("chat-message").every(
        (message) => message.getAttribute("data-active") === "false",
      )).toBe(true)
    },
  )

  const connectorInteraction = (
    interactionId: string,
    prompt: string,
    route: "mcp" | "custom_mcp" = "custom_mcp",
  ) => ({
    type: "connect_connector",
    field: "connect_connector",
    label: prompt,
    interaction_id: interactionId,
    live_widget: true,
    connector: route === "custom_mcp"
      ? { app_id: "acme", name: "Acme", route, logo: {}, fields: [] }
      : {
          app_id: "acme",
          name: "Acme",
          route,
          logo: {},
          what: "orders",
          key_label: "API key",
          how: ["Copy the key"],
          fields: [{ key: "api_key", label: "API key", secret: true }],
        },
  })

  it("keeps a snapshot-restored connector card mounted while its save resolves after resume", async () => {
    const prompt = "Connect Acme to continue."
    const interaction = connectorInteraction("interaction-save", prompt, "mcp")
    realChatMessage.enabled = true
    appState.messages = []
    appState.traceEvents = []
    appState.currentTask = {
      id: "42",
      title: "Acme",
      description: "Acme",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:10Z",
      waitingQuestion: prompt,
      waitingInteractions: [interaction],
      waitingRequestId: "request-save",
    }
    let resolveSave!: (value: unknown) => void
    connectorApiMock.saveConnector.mockReturnValue(new Promise((resolve) => {
      resolveSave = resolve
    }))

    const view = render(<TaskConversationPanel mode="page" />)
    expect(screen.getAllByTestId("connector-connect-card")).toHaveLength(1)

    fireEvent.change(screen.getByLabelText("API key"), {
      target: { value: "secret" },
    })
    fireEvent.click(screen.getByRole("button", { name: "connector.connect.save" }))
    expect(connectorApiMock.saveConnector).toHaveBeenCalledWith(
      "interaction-save",
      "acme",
      { api_key: "secret" },
    )

    // The host settles the card and resumes the task before replying to Save.
    appState.currentTask = {
      ...appState.currentTask,
      status: "running",
      waitingQuestion: undefined,
      waitingInteractions: undefined,
      waitingRequestId: undefined,
    }
    view.rerender(<TaskConversationPanel mode="page" />)
    expect(screen.getAllByTestId("connector-connect-card")).toHaveLength(1)

    await act(async () => resolveSave({
      state: "connected",
      errorCode: null,
      errorField: null,
      secretMasked: "•••• 1234",
      scope: "local",
      agentName: "Acme",
      tools: [{ name: "list_orders", label: "List orders" }],
      taskResumed: true,
    }))

    expect(await screen.findByText("List orders")).toBeInTheDocument()
    expect(screen.getAllByTestId("connector-connect-card")).toHaveLength(1)
  })

  it("reconciles a late connector question into the snapshot card's row", () => {
    const prompt = "Connect Acme to continue."
    const interaction = connectorInteraction("interaction-late", prompt)
    appState.messages = []
    appState.traceEvents = []
    appState.currentTask = {
      id: "42",
      title: "Acme",
      description: "Acme",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:10Z",
      waitingQuestion: prompt,
      waitingInteractions: [interaction],
      waitingRequestId: "request-late",
    }

    const view = render(<TaskConversationPanel mode="page" />)
    const initialCards = screen.getAllByTestId("chat-message").filter(
      (message) => message.getAttribute("data-interactions")?.includes("interaction-late"),
    )
    expect(initialCards).toHaveLength(1)
    expect(initialCards[0]).toHaveAttribute("data-active", "true")

    appState.messages = [{
      id: "late-question",
      role: "assistant",
      content: prompt,
      timestamp: 1500,
      isResult: true,
      interactions: [interaction],
      interactionRequestId: "request-late",
    }]
    view.rerender(<TaskConversationPanel mode="page" />)

    const cards = screen.getAllByTestId("chat-message").filter(
      (message) => message.getAttribute("data-interactions")?.includes("interaction-late"),
    )
    expect(cards).toHaveLength(1)
    expect(cards[0]).toHaveAttribute("data-active", "true")
    expect(cards[0]).toBe(initialCards[0])
  })

  it("does not persist a connector card restored only from an old trace", () => {
    const prompt = "Connect Acme to continue."
    const interaction = connectorInteraction("interaction-old-trace", prompt)
    realChatMessage.enabled = true
    appState.messages = []
    appState.traceEvents = [{
      event_id: "old-question",
      event_type: "agent_message",
      timestamp: 1500,
      data: {
        message: prompt,
        expect_response: true,
        metadata: { interactions: [interaction] },
      },
    }]
    appState.currentTask = {
      id: "42",
      title: "Acme",
      description: "Acme",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:10Z",
      waitingQuestion: prompt,
    }

    const view = render(<TaskConversationPanel mode="page" />)
    expect(screen.queryAllByTestId("connector-connect-card")).toHaveLength(0)

    appState.currentTask = {
      ...appState.currentTask,
      status: "running",
      waitingQuestion: undefined,
    }
    view.rerender(<TaskConversationPanel mode="page" />)

    expect(screen.queryAllByTestId("connector-connect-card")).toHaveLength(0)
  })

  it("does not carry a snapshot connector card across a task switch", () => {
    const prompt = "Connect Acme to continue."
    appState.messages = []
    appState.traceEvents = []
    appState.currentTask = {
      id: "42",
      title: "Acme",
      description: "Acme",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:10Z",
      waitingQuestion: prompt,
      waitingInteractions: [connectorInteraction("interaction-task-42", prompt)],
      waitingRequestId: "request-42",
    }

    const view = render(<TaskConversationPanel mode="page" />)
    expect(screen.getByText(prompt)).toBeInTheDocument()

    appState.taskId = 99
    appState.currentTask = {
      id: "99",
      title: "Other",
      description: "Other",
      status: "running",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:20Z",
    }
    view.rerender(<TaskConversationPanel mode="page" />)

    expect(screen.queryByText(prompt)).not.toBeInTheDocument()
  })

  it("keeps one process segment per connector card and pins a settlement to its original call", () => {
    const promptA = "Connect A to continue."
    const promptB = "Connect B to continue."
    appState.messages = [
      { id: "user-url", role: "user", content: "start", timestamp: 1000 },
      {
        id: "card-a",
        role: "assistant",
        content: promptA,
        timestamp: 2000,
        isResult: true,
        interactions: [connectorInteraction("interaction-a", promptA)],
      },
      {
        id: "card-b",
        role: "assistant",
        content: promptB,
        timestamp: 4000,
        isResult: true,
        interactions: [connectorInteraction("interaction-b", promptB)],
      },
    ]
    appState.traceEvents = [
      { event_id: "original-start", event_type: "react_task_start", timestamp: 1400, data: {} },
      {
        event_id: "call-start",
        event_type: "tool_execution_start",
        timestamp: 1500,
        data: { invocation_id: "inv-1", tool_name: "find_app_connection" },
      },
      {
        event_id: "call-wait",
        event_type: "tool_execution_end",
        timestamp: 1800,
        data: { invocation_id: "inv-1", tool_name: "find_app_connection", result: { status: "waiting_for_user" } },
      },
      { event_id: "resume-a", event_type: "react_task_start", timestamp: 2500, data: {} },
      {
        event_id: "next-work",
        event_type: "tool_execution_start",
        timestamp: 2600,
        data: { invocation_id: "inv-2", tool_name: "web_search" },
      },
      {
        event_id: "settle-start",
        event_type: "tool_execution_start",
        timestamp: 3000,
        data: { invocation_id: "inv-1", settlement_delivery: true, tool_name: "find_app_connection" },
      },
      {
        event_id: "settle-end",
        event_type: "tool_execution_end",
        timestamp: 3100,
        data: {
          invocation_id: "inv-1",
          settlement_delivery: true,
          tool_name: "find_app_connection",
          result: { success: true, status: "connected" },
        },
      },
    ]
    appState.currentTask = {
      id: "42",
      title: "A and B",
      description: "A and B",
      status: "completed",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:10Z",
    }

    const { rerender } = render(<TaskConversationPanel mode="embedded-preview" />)

    const rendered = screen.getAllByTestId("chat-message")
    const cardA = rendered.findIndex(
      (message) => message.getAttribute("data-interactions")?.includes("interaction-a"),
    )
    const cardB = rendered.findIndex(
      (message) => message.getAttribute("data-interactions")?.includes("interaction-b"),
    )
    const processRows = rendered.flatMap((message, index) => {
      const count = Number(message.getAttribute("data-trace-count") || 0)
      return count > 0 ? [{ index, count, message }] : []
    })
    expect(processRows).toHaveLength(2)
    expect(cardA).toBeGreaterThan(processRows[0].index)
    expect(cardA).toBeLessThan(processRows[1].index)
    expect(processRows[1].index).toBeLessThan(cardB)
    expect(processRows[0].count).toBe(5)
    expect(processRows[1].count).toBe(2)
    expect(processRows[1].message).toHaveAttribute("data-process-status", "completed")
    expect(processRows[1].message).toHaveAttribute("data-show-empty-status", "false")

    // A retry after B can fail without opening a new process segment.
    appState.traceEvents = [...appState.traceEvents, ...[1900, 4500].map(timestamp => ({
      event_id: `error-${timestamp}`, event_type: "trace_error", timestamp,
      data: { error_code: "model_error", kind: "timeout" },
    }))]
    appState.messages = [...appState.messages, {
      id: "failed", role: "assistant", content: "Failed", timestamp: 5000, status: "failed", isResult: true,
    }]
    appState.currentTask = { id: "42", status: "failed" }
    rerender(<TaskConversationPanel mode="embedded-preview" />)
    expect(processRows[0].message).toHaveAttribute("data-process-status", "completed")
    expect(processRows[1].message).toHaveAttribute("data-process-status", "failed")

    appState.messages = [...appState.messages, { id: "user-2", role: "user", content: "Retry", timestamp: 6000 }]
    appState.currentTask = { id: "42", status: "running" }
    rerender(<TaskConversationPanel mode="embedded-preview" />)
    expect(processRows[0].message).toHaveAttribute("data-process-status", "completed")
    expect(processRows[1].message).toHaveAttribute("data-process-status", "failed")
    expect(screen.getByText("Failed")).toHaveAttribute("data-failure-task-id", "42")
  })

  it("renders one terminal settlement action with the real trace renderer", () => {
    const prompt = "Connect Acme to continue."
    realChatMessage.enabled = true
    appState.messages = [
      { id: "user-url", role: "user", content: "start", timestamp: 1000 },
      {
        id: "card-acme",
        role: "assistant",
        content: prompt,
        timestamp: 2000,
        isResult: true,
        interactions: [connectorInteraction("interaction-acme", prompt)],
      },
    ]
    appState.traceEvents = [
      { event_id: "original-start", event_type: "react_task_start", timestamp: 1400, data: {} },
      {
        event_id: "call-start",
        event_type: "tool_execution_start",
        timestamp: 1500,
        data: { invocation_id: "inv-1", tool_name: "find_app_connection" },
      },
      {
        event_id: "call-wait",
        event_type: "tool_execution_end",
        timestamp: 1800,
        data: { invocation_id: "inv-1", tool_name: "find_app_connection", result: { status: "waiting_for_user" } },
      },
      { event_id: "resume", event_type: "react_task_start", timestamp: 2100, data: {} },
      {
        event_id: "settle-start",
        event_type: "tool_execution_start",
        timestamp: 3000,
        data: { invocation_id: "inv-1", settlement_delivery: true, tool_name: "find_app_connection" },
      },
      {
        event_id: "settle-end",
        event_type: "tool_execution_end",
        timestamp: 3100,
        data: {
          invocation_id: "inv-1",
          settlement_delivery: true,
          tool_name: "find_app_connection",
          result: { success: true, status: "connected" },
        },
      },
    ]
    appState.currentTask = {
      id: "42",
      title: "Acme",
      description: "Acme",
      status: "completed",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:10Z",
    }

    render(<TaskConversationPanel mode="embedded-preview" />)

    expect(screen.getAllByTestId("connector-connect-card")).toHaveLength(1)
    expect(screen.getByText(prompt)).toBeInTheDocument()
    expect(screen.queryByText("Find App Connection")).not.toBeInTheDocument()
    expect(screen.getByText("traceEventRenderer.thoughtProcess")).toBeInTheDocument()

    // A completed process is collapsed on replay; open it to inspect its steps.
    fireEvent.click(screen.getByRole("button", { name: "traceEventRenderer.showProcess" }))

    expect(screen.getAllByText("traceEventRenderer.executeTool")).toHaveLength(1)
    expect(screen.queryByText("traceEventRenderer.toolExecutionFinished")).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: /traceEventRenderer.executeTool/ }))

    expect(screen.getByText("traceEventRenderer.output")).toBeInTheDocument()
    expect(screen.getByText(/"status": "connected"/)).toBeInTheDocument()
    expect(screen.queryByText(/"status": "waiting_for_user"/)).not.toBeInTheDocument()
    expect(screen.queryByText("agent.layout.status.waiting_for_user")).not.toBeInTheDocument()
  })

  it("shows history loading before waiting-for-user content while history is loading", () => {
    appState.messages = []
    appState.traceEvents = []
    appState.currentTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      waitingQuestion: "Which dataset should I use?",
    } as any
    appState.isHistoryLoading = true

    render(<TaskConversationPanel mode="page" />)

    expect(screen.getByText("common.loading")).toBeInTheDocument()
    expect(screen.queryByText("Which dataset should I use?")).not.toBeInTheDocument()
  })

  it("does not surface ordinary agent messages as waiting prompts", () => {
    appState.messages = []
    appState.traceEvents = [
      {
        event_id: "agent-1",
        event_type: "agent_message",
        timestamp: "1000",
        data: {
          message: "Hello! What can I help you with?",
          message_type: "question",
          expect_response: false,
        },
      },
    ] as any
    appState.currentTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "waiting_for_user",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    } as any

    render(<TaskConversationPanel mode="embedded-preview" />)

    expect(screen.queryByText("Hello! What can I help you with?")).not.toBeInTheDocument()
  })

  it("hides raw Workforce Agent tool calls and delegated child traces", () => {
    appState.messages = []
    appState.traceEvents = [
      {
        event_id: "raw-agent-tool",
        event_type: "tool_execution_start",
        timestamp: 1000,
        data: {
          tool_name: "worker_editor_agent__a20",
          tool_params: { task: "Delegated task instructions" },
        },
      },
      {
        event_id: "raw-semantic-agent-tool",
        event_type: "tool_execution_start",
        timestamp: 1000.5,
        data: {
          tool_name: "agent_reviewer_agent__a7",
          tool_params: { task: "Review the delegated work" },
        },
      },
      {
        event_id: "raw-legacy-agent-tool",
        event_type: "tool_execution_start",
        timestamp: 1000.75,
        data: {
          tool_name: "call_agent_7",
          tool_params: { task: "Review the delegated work" },
        },
      },
      {
        event_id: "delegation-start",
        event_type: "workforce_delegation_start",
        timestamp: 1001,
        data: {
          worker_task_id: "agent_20_run",
          worker_alias: "Editor Agent",
          tool_name: "worker_editor_agent__a20",
        },
      },
      {
        event_id: "child-tool",
        event_type: "tool_execution_start",
        timestamp: 1002,
        data: {
          source: "xagent-agent-tool-child",
          worker_task_id: "agent_20_run",
          tool_name: "transcribe_audio",
        },
      },
      {
        event_id: "manager-progress",
        event_type: "agent_progress",
        timestamp: 1003,
        data: { message: "Editor is working" },
      },
    ] as any
    appState.currentTask = {
      id: "42",
      title: "Workforce run",
      description: "Workforce run",
      status: "running",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    } as any

    render(
      <TaskConversationPanel
        mode="embedded-preview"
        onAgentExecutionClick={vi.fn()}
      />
    )

    const processMessage = screen.getByTestId("chat-message")
    expect(processMessage).toHaveAttribute("data-trace-count", "2")
  })

  it("does not leave a closed historical turn running", () => {
    appState.messages = [
      { id: "turn-1", role: "user", content: "First turn", timestamp: 1000 },
      { id: "turn-2", role: "user", content: "Continue", timestamp: 3000 },
    ] as any
    appState.traceEvents = [
      {
        event_id: "unfinished-tool",
        event_type: "tool_execution_start",
        timestamp: 2000,
        data: { tool_name: "long_running_tool" },
      },
    ] as any
    appState.currentTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "running",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    } as any

    render(<TaskConversationPanel mode="embedded-preview" />)

    const processMessage = screen.getAllByTestId("chat-message").find(
      (element) => element.getAttribute("data-trace-count") === "1",
    )
    expect(processMessage).toHaveAttribute("data-process-status", "completed")
  })

  it("renders trace process events as separate timeline items between messages", () => {
    appState.messages = [
      {
        id: "msg-user",
        role: "user",
        content: "Run analysis",
        timestamp: "1000",
      },
      {
        id: "msg-result",
        role: "assistant",
        content: "Done",
        timestamp: "3000",
        isResult: true,
      },
    ] as any
    appState.traceEvents = [
      {
        event_id: "trace-1",
        event_type: "tool_call",
        timestamp: 2000,
        data: { message: "Using tool" },
      },
    ] as any
    appState.currentTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "completed",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    } as any
    appState.isHistoryLoading = false

    render(<TaskConversationPanel mode="page" />)

    const renderedMessages = screen.getAllByTestId("chat-message")
    expect(renderedMessages).toHaveLength(3)
    expect(renderedMessages[0]).toHaveTextContent("Run analysis")
    expect(renderedMessages[1]).toHaveAttribute("data-trace-count", "1")
    expect(renderedMessages[1]).toHaveAttribute("data-process-status", "completed")
    expect(renderedMessages[2]).toHaveTextContent("Done")
  })

  it("renders a terminal failure reason instead of a virtual unknown-error placeholder", () => {
    // A quota-gate refusal produces a failed result bubble and no trace events.
    // The bubble must render as the turn's outcome; without it the panel would
    // fall back to a virtual failed message that shows "unknown error".
    const quotaReason = "Team quota exhausted for this billing period."
    appState.messages = [
      {
        id: "msg-user",
        role: "user",
        content: "Run analysis",
        timestamp: "1000",
      },
      {
        id: "msg-task-failed",
        role: "assistant",
        content: quotaReason,
        timestamp: "2000",
        status: "failed",
        isResult: true,
      },
    ] as any
    appState.traceEvents = []
    appState.currentTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "failed",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    } as any
    appState.isHistoryLoading = false

    render(<TaskConversationPanel mode="page" />)

    const renderedMessages = screen.getAllByTestId("chat-message")
    // Only the user turn and the failure reason — no extra virtual message.
    expect(renderedMessages).toHaveLength(2)
    expect(renderedMessages[1]).toHaveTextContent(quotaReason)
    // Trace visible: the reason renders as plain content, not the failed path.
    expect(renderedMessages[1]).toHaveAttribute("data-task-status", "")
    cleanup()

    // With the trace hidden the same verbatim reason must reach ChatMessage
    // flagged as failed, so its raw text gets the generic replacement there.
    render(<TaskConversationPanel mode="page" showProcessView={false} />)
    const hiddenTraceMessages = screen.getAllByTestId("chat-message")
    expect(hiddenTraceMessages[1]).toHaveAttribute("data-task-status", "failed")
  })

  it("passes the task id only to failed assistant messages", () => {
    appState.messages = [
      { id: "msg-user", role: "user", content: "Run analysis", timestamp: "1000" },
      {
        id: "msg-failed",
        role: "assistant",
        content: "Failure reason",
        timestamp: "2000",
        status: "failed",
        isResult: true,
      },
      { id: "msg-user-2", role: "user", content: "Try again", timestamp: "3000" },
      {
        id: "msg-done",
        role: "assistant",
        content: "Answer",
        timestamp: "4000",
        status: "completed",
        isResult: true,
      },
    ] as any
    appState.traceEvents = []
    appState.currentTask = { id: "42", title: "Task", status: "completed" } as any

    render(<TaskConversationPanel mode="page" />)

    const renderedMessages = screen.getAllByTestId("chat-message")
    expect(renderedMessages).toHaveLength(4)
    expect(renderedMessages.map((message) => message.getAttribute("data-failure-task-id")))
      .toEqual(["", "42", "", ""])
  })

  it("passes the task id to a failed trace process group", () => {
    appState.messages = [
      { id: "msg-user", role: "user", content: "Run analysis", timestamp: "1000" },
    ] as any
    appState.traceEvents = [
      { event_id: "start", event_type: "task_start", timestamp: 1500, data: {} },
      { event_id: "fail", event_type: "task_failed", timestamp: 1600, data: { error: "boom" } },
    ] as any
    appState.currentTask = { id: "42", title: "Task", status: "failed" } as any

    render(<TaskConversationPanel mode="page" showProcessView={false} />)

    const renderedMessages = screen.getAllByTestId("chat-message")
    expect(renderedMessages.at(-1)).toHaveAttribute("data-failure-task-id", "42")
    expect(renderedMessages[0]).toHaveAttribute("data-failure-task-id", "")
  })

  it.each(["failed", "completed"] as const)("uses the %s result for an earlier process with a provider error", (status) => {
    appState.currentTask = { id: "42", status: "running" }
    appState.messages = [
      { id: "u1", role: "user", content: "Run analysis", timestamp: "1000" },
      { id: "r1", role: "assistant", content: "Result", timestamp: "1700", status, isResult: true },
      { id: "u2", role: "user", content: "Follow up", timestamp: "2000" },
    ]
    appState.traceEvents = [
      { event_id: "a", event_type: "tool_call", timestamp: 1200, data: {} },
      { event_id: "b", event_type: "trace_error", timestamp: 1500,
        data: { error_code: "model_error", kind: "timeout" } },
    ]

    render(<TaskConversationPanel mode="page" />)
    const [, process, result] = screen.getAllByTestId("chat-message")
    expect(process).toHaveAttribute("data-process-status", status)
    expect(process).toHaveAttribute("data-failure-task-id", "")
    expect(result).toHaveAttribute("data-failure-task-id", status === "failed" ? "42" : "")
  })

  it.each([true, false])("shows one provider failure per submitted turn (process view %s)", (showProcessView) => {
    realChatMessage.enabled = true
    appState.currentTask = { id: "42", title: "Task", status: "failed" }
    appState.messages = [
      { id: "u1", role: "user", content: "Run analysis", timestamp: "1000" },
      { id: "r1", role: "assistant", content: "Task execution failed.", timestamp: "1700",
        status: "failed", isResult: true, providerFailure: "common.errors.modelAccess", traceEvents: [
          { event_id: "a", event_type: "trace_error", timestamp: 1500,
            data: { error_code: "model_error", kind: "authentication_failed", error_message: "401 private" } },
        ] },
      { id: "u2", role: "user", content: "Try again", timestamp: "2000" },
      { id: "r2", role: "assistant", content: "Task execution failed.", timestamp: "2700",
        status: "failed", isResult: true, providerFailure: "common.errors.modelUnavailable" },
    ]
    render(<TaskConversationPanel mode="page" showProcessView={showProcessView} />)

    expect(screen.getAllByText("common.errors.modelAccess")).toHaveLength(1)
    expect(screen.getAllByText("common.errors.modelUnavailable")).toHaveLength(1)
    expect(screen.getAllByTestId("task-failure-reference")).toHaveLength(2)
    expect(screen.queryByText(/401 private|Task execution failed|common.errors.taskFailed|common.errors.unknown/)).toBeNull()
  })

  it.each([true, false])("keeps one provider failure between a failed stream and a failed notice (process view %s)", (showProcessView) => {
    realChatMessage.enabled = true
    appState.currentTask = { id: "42", title: "Task", status: "failed" }
    appState.messages = [
      { id: "u", role: "user", content: "Run analysis", timestamp: "1000" },
      { id: "final_answer_1", role: "assistant", content: "private stream error", timestamp: "1300",
        status: "failed", isResult: true },
      { id: "r", role: "assistant", content: "Task execution failed.", timestamp: "1700",
        status: "failed", isResult: true, providerFailure: "common.errors.modelUnavailable" },
      { id: "notice", role: "assistant", content: "Message outcome unknown", timestamp: "1800",
        status: "failed", isSystemNotice: true },
    ]
    appState.traceEvents = [
      { event_id: "a", event_type: "trace_error", timestamp: 1500,
        data: { error_code: "model_error", kind: "timeout", error_message: "private timeout" } },
    ]
    render(<TaskConversationPanel mode="page" showProcessView={showProcessView} />)
    expect(screen.getByText("Message outcome unknown")).toBeInTheDocument()
    expect(screen.getAllByText("common.errors.modelUnavailable")).toHaveLength(1)
    expect(screen.getAllByTestId("task-failure-reference")).toHaveLength(1)
    expect(screen.queryByText(/private|common.errors.taskFailed|common.errors.unknown/)).toBeNull()
  })

  it.each([true, false])("keeps a failed stream private while a retry can recover (process view %s)", (showProcessView) => {
    realChatMessage.enabled = true
    appState.currentTask = { id: "42", status: "running" }
    appState.messages = [
      { id: "u", role: "user", content: "Run analysis", timestamp: "1000" },
      { id: "final_answer_1", role: "assistant", content: "401 private stream error", timestamp: "1300",
        status: "failed", isResult: true },
    ]
    const panel = () => <TaskConversationPanel mode="page" showProcessView={showProcessView} />
    const { rerender } = render(panel())
    expect(screen.queryByText(/private|common.errors.taskFailed/)).toBeNull()
    expect(screen.queryByTestId("task-failure-reference")).toBeNull()

    appState.currentTask = { id: "42", status: "completed" }
    appState.messages = [...appState.messages, {
      id: "answer", role: "assistant", content: "Recovered", timestamp: "1700", status: "completed", isResult: true,
    }]
    rerender(panel())
    expect(screen.getByText("Recovered")).toBeTruthy()
    expect(screen.queryByText(/private|common.errors.taskFailed/)).toBeNull()
    expect(screen.queryByTestId("task-failure-reference")).toBeNull()
  })

  it("shows one error for a failed submission in the widget", () => {
    realChatMessage.enabled = true
    appState.messages = [
      { id: "msg-user", role: "user", content: "Run analysis", timestamp: "1000" },
      {
        id: "msg-failed",
        role: "assistant",
        content: "Task execution failed.",
        timestamp: "1700",
        status: "failed",
        isResult: true,
      },
    ]
    appState.traceEvents = [
      { event_id: "start", event_type: "task_start", timestamp: 1500, data: {} },
      { event_id: "fail", event_type: "task_failed", timestamp: 1600, data: { error: "boom" } },
    ]
    appState.currentTask = { id: "42", title: "Task", status: "failed" }

    render(<TaskConversationPanel mode="page" showProcessView={false} />)

    expect(screen.getAllByText("common.errors.taskFailed")).toHaveLength(1)
    expect(screen.getAllByTestId("task-failure-reference")).toHaveLength(1)
  })

  it("labels a failed embedded turn once when trace group and result row both fail", () => {
    appState.messages = [
      { id: "msg-user", role: "user", content: "Run analysis", timestamp: "1000" },
      {
        id: "msg-failed",
        role: "assistant",
        content: "Task execution failed.",
        timestamp: "1700",
        status: "failed",
        isResult: true,
      },
    ] as any
    appState.traceEvents = [
      { event_id: "start", event_type: "task_start", timestamp: 1500, data: {} },
      { event_id: "fail", event_type: "task_failed", timestamp: 1600, data: { error: "boom" } },
    ] as any
    appState.currentTask = { id: "42", title: "Task", status: "failed" } as any

    render(<TaskConversationPanel mode="page" showProcessView={false} />)

    const labels = screen
      .getAllByTestId("chat-message")
      .map((message) => message.getAttribute("data-failure-task-id"))
    expect(labels.filter((label) => label === "42")).toHaveLength(1)
    const failedRow = screen
      .getAllByTestId("chat-message")
      .find((message) => message.textContent?.includes("Task execution failed."))
    expect(failedRow).toHaveAttribute("data-failure-task-id", "42")
  })

  it("passes the task id to the virtual failure placeholder of the current task", () => {
    appState.messages = [
      { id: "msg-user", role: "user", content: "Run analysis", timestamp: "1000" },
    ] as any
    appState.traceEvents = []
    appState.currentTask = { id: "42", title: "Task", status: "failed" } as any

    render(<TaskConversationPanel mode="page" />)

    const renderedMessages = screen.getAllByTestId("chat-message")
    expect(renderedMessages).toHaveLength(2)
    expect(renderedMessages[1]).toHaveAttribute("data-failure-task-id", "42")
  })

  it("does not label the virtual placeholder with a mismatched task id", () => {
    appState.messages = [
      { id: "msg-user", role: "user", content: "Run analysis", timestamp: "1000" },
    ] as any
    appState.traceEvents = []
    appState.currentTask = { id: "7", title: "Previous task", status: "failed" } as any

    render(<TaskConversationPanel mode="page" />)

    const renderedMessages = screen.getAllByTestId("chat-message")
    expect(renderedMessages).toHaveLength(2)
    expect(renderedMessages[1]).toHaveAttribute("data-failure-task-id", "")
  })

  it("applies current task status only to the latest trace process group", () => {
    appState.messages = [
      {
        id: "msg-user-1",
        role: "user",
        content: "First turn",
        timestamp: "1000",
      },
      {
        id: "msg-result-1",
        role: "assistant",
        content: "First result",
        timestamp: "3000",
        isResult: true,
      },
      {
        id: "msg-user-2",
        role: "user",
        content: "Second turn",
        timestamp: "4000",
      },
    ] as any
    appState.traceEvents = [
      {
        event_id: "trace-old",
        event_type: "tool_call",
        timestamp: 2000,
        data: { message: "Old turn work" },
      },
      {
        event_id: "trace-latest",
        event_type: "tool_call",
        timestamp: 5000,
        data: { message: "Latest turn work" },
      },
    ] as any
    appState.currentTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "completed",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    } as any

    render(<TaskConversationPanel mode="page" />)

    const processMessages = screen
      .getAllByTestId("chat-message")
      .filter((message) => message.getAttribute("data-trace-count") === "1")
    expect(processMessages).toHaveLength(2)
    expect(processMessages[0]).toHaveAttribute("data-process-status", "completed")
    expect(processMessages[1]).toHaveAttribute("data-process-status", "completed")
  })

  it("keeps late react_task_end events in the same thinking group after the assistant result", () => {
    appState.messages = [
      {
        id: "msg-user",
        role: "user",
        content: "Hello",
        timestamp: "1000",
      },
      {
        id: "msg-result",
        role: "assistant",
        content: "Hi there",
        timestamp: "3000",
        isResult: true,
        status: "completed",
      },
    ] as any
    appState.traceEvents = [
      {
        event_id: "react-start",
        event_type: "react_task_start",
        step_id: "step-1",
        timestamp: 2000,
        data: {},
      },
      {
        event_id: "react-end",
        event_type: "react_task_end",
        step_id: "step-1",
        timestamp: 4000,
        data: {},
      },
    ] as any
    appState.currentTask = {
      id: "42",
      title: "Preview",
      description: "Preview",
      status: "running",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    } as any

    render(<TaskConversationPanel mode="embedded-preview" />)

    const processMessages = screen
      .getAllByTestId("chat-message")
      .filter((message) => message.getAttribute("data-trace-count") !== "0")

    expect(processMessages).toHaveLength(1)
    expect(processMessages[0]).toHaveAttribute("data-trace-count", "2")
    expect(processMessages[0]).toHaveAttribute("data-process-status", "completed")
    expect(processMessages[0]).toHaveAttribute("data-show-empty-status", "false")
  })

  it("does not apply current task status to a previous turn when the new turn has no trace yet", () => {
    appState.messages = [
      {
        id: "msg-user-1",
        role: "user",
        content: "First turn",
        timestamp: "1000",
      },
      {
        id: "msg-result-1",
        role: "assistant",
        content: "First result",
        timestamp: "3000",
        isResult: true,
      },
      {
        id: "msg-user-2",
        role: "user",
        content: "Second turn",
        timestamp: "4000",
      },
    ] as any
    appState.traceEvents = [
      {
        event_id: "trace-old",
        event_type: "tool_call",
        timestamp: 2000,
        data: { message: "Old turn work" },
      },
    ] as any
    appState.currentTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "running",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    } as any
    appState.isProcessing = true

    render(<TaskConversationPanel mode="page" />)

    const historicalProcessMessages = screen
      .getAllByTestId("chat-message")
      .filter((message) => message.getAttribute("data-trace-count") === "1")
    expect(historicalProcessMessages).toHaveLength(1)
    expect(historicalProcessMessages[0]).toHaveAttribute("data-process-status", "completed")

    const virtualProcessMessages = screen
      .getAllByTestId("chat-message")
      .filter((message) => message.getAttribute("data-trace-count") === "0")
    expect(
      virtualProcessMessages.some(
        (message) => message.getAttribute("data-process-status") === "running"
      )
    ).toBe(true)
  })

  it("normalizes invalid timestamps to zero for deterministic ordering", () => {
    appState.messages = [
      {
        id: "msg-valid",
        role: "user",
        content: "Valid timestamp",
        timestamp: "1000",
      },
      {
        id: "msg-invalid",
        role: "assistant",
        content: "Invalid timestamp",
        timestamp: {},
        isResult: true,
      },
    ] as any
    appState.traceEvents = []
    appState.currentTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "completed",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    } as any

    render(<TaskConversationPanel mode="page" />)

    const renderedMessages = screen.getAllByTestId("chat-message")
    expect(renderedMessages[0]).toHaveTextContent("Invalid timestamp")
    expect(renderedMessages[1]).toHaveTextContent("Valid timestamp")
  })

  it("keeps a process event with a missing timestamp after the user message", () => {
    appState.messages = [
      {
        id: "msg-user",
        role: "user",
        content: "Ask something",
        timestamp: "1000",
      },
      {
        id: "msg-result",
        role: "assistant",
        content: "Answer",
        timestamp: "3000",
        isResult: true,
      },
    ] as any
    appState.traceEvents = [
      {
        event_id: "trace-no-ts",
        event_type: "tool_call",
        // No timestamp: must not drag the process group above the user message.
        data: { message: "Untimed work" },
      },
    ] as any
    appState.currentTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "completed",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    } as any
    appState.isHistoryLoading = false

    render(<TaskConversationPanel mode="page" />)

    const renderedMessages = screen.getAllByTestId("chat-message")
    expect(renderedMessages).toHaveLength(3)
    expect(renderedMessages[0]).toHaveTextContent("Ask something")
    expect(renderedMessages[1]).toHaveAttribute("data-trace-count", "1")
    expect(renderedMessages[2]).toHaveTextContent("Answer")
  })

  it("renders a system notice as an inline line between messages", () => {
    appState.messages = [
      {
        id: "msg-user",
        role: "user",
        content: "Long task",
        timestamp: "1000",
      },
      {
        id: "compact-notice",
        role: "assistant",
        content: "Context compacted (56860→449 tokens)",
        timestamp: "2000",
        isSystemNotice: true,
      },
      {
        id: "msg-result",
        role: "assistant",
        content: "Answer",
        timestamp: "3000",
        isResult: true,
      },
    ] as any
    appState.traceEvents = []
    appState.currentTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "completed",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    } as any
    appState.isHistoryLoading = false

    render(<TaskConversationPanel mode="page" />)

    // The notice is a plain inline line, not a ChatMessage bubble.
    const renderedMessages = screen.getAllByTestId("chat-message")
    expect(renderedMessages).toHaveLength(2)
    expect(screen.getByText("Context compacted (56860→449 tokens)")).toBeInTheDocument()
  })

  it("scopes the execution plan action to the DAG turn instead of task actions", () => {
    appState.messages = [
      {
        id: "user-react",
        role: "user",
        content: "Use tools",
        timestamp: 1000,
      },
      {
        id: "result-react",
        role: "assistant",
        content: "Done",
        timestamp: 1500,
        isResult: true,
      },
      {
        id: "user-dag",
        role: "user",
        content: "Create a plan",
        timestamp: 2000,
      },
    ] as any
    appState.traceEvents = [
      {
        event_id: "react-start",
        event_type: "react_task_start",
        step_id: "react-step",
        timestamp: 1100,
        data: {},
      },
      {
        event_id: "dag-execution",
        event_type: "dag_execution",
        timestamp: 2100,
        data: {
          phase: "executing",
          steps: [{ id: "dag-step", task: "Create output", dependencies: [] }],
        },
      },
    ] as any
    appState.currentTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "completed",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      isDag: true,
    } as any

    render(<TaskConversationPanel mode="page" />)

    expect(screen.getAllByTitle("chatPage.executionPlan.tooltip")).toHaveLength(1)
  })

  it("ignores malformed DAG layout failures without throwing", async () => {
    appState.messages = []
    appState.traceEvents = [
      {
        event_id: "dag-execution",
        event_type: "dag_execution",
        timestamp: 1000,
        data: { phase: "executing", steps: [] },
      },
    ] as any
    appState.currentTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "running",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
      isDag: true,
    } as any
    appState.steps = [
      {
        id: "throw-step",
        name: "Throwing step",
        status: "pending",
        dependencies: [],
      },
      {
        id: "valid-step",
        name: "Valid step",
        status: "running",
        dependencies: [null, "", "missing-step"],
      },
      {
        id: "",
        name: "Malformed step",
        status: "pending",
        dependencies: ["valid-step"],
      },
    ] as any
    appState.filePreview = { isOpen: false } as any

    expect(() => render(<TaskConversationPanel mode="page" />)).not.toThrow()
    fireEvent.click(screen.getByTitle("chatPage.executionPlan.tooltip"))

    expect(await screen.findByTestId("center-panel")).toHaveAttribute("data-node-count", "3")
    expect(screen.getByTestId("center-panel")).toHaveAttribute("data-edge-count", "0")
  })

  it("shows the process view by default and hides it when asked to", () => {
    const runningTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "running",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    } as any
    appState.messages = []
    appState.traceEvents = [
      {
        event_id: "tool-1",
        event_type: "tool_call",
        timestamp: 1000,
        data: { tool_name: "web_search", args: { query: "secret" } },
      },
    ] as any
    appState.currentTask = runningTask
    appState.isProcessing = true

    const { unmount } = render(<TaskConversationPanel mode="page" />)
    for (const message of screen.getAllByTestId("chat-message")) {
      expect(message).toHaveAttribute("data-show-process-view", "true")
    }
    unmount()

    render(<TaskConversationPanel mode="page" showProcessView={false} />)
    for (const message of screen.getAllByTestId("chat-message")) {
      expect(message).toHaveAttribute("data-show-process-view", "false")
    }
    cleanup()

    // Unlike the mode-derived sibling flags, showProcessView defaults to true
    // for every mode; only the widget opts out explicitly.
    render(<TaskConversationPanel mode="embedded-preview" />)
    for (const message of screen.getAllByTestId("chat-message")) {
      expect(message).toHaveAttribute("data-show-process-view", "true")
    }
  })

  describe("trace process rendering of paused and interrupted runs", () => {
    const traceEvent = (
      id: string,
      type: string,
      stepId: string,
      timestamp: number,
      data: Record<string, unknown> = {},
    ) => ({ event_id: id, event_type: type, step_id: stepId, timestamp: String(timestamp), data })
    const task = (status: string) => ({
      id: "42",
      title: "Task",
      description: "Task",
      status,
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    })
    const turnOne = { id: "u1", role: "user", content: "First", timestamp: "1000" }

    beforeEach(() => {
      realChatMessage.enabled = true
    })

    it("passes the connection notice to a running turn that already has a trace", () => {
      appState.messages = [turnOne]
      appState.traceEvents = [
        traceEvent("a-start", "react_task_start", "react_a", 1100, { pattern: "ReActPattern" }),
      ]
      appState.currentTask = task("running")
      appState.isProcessing = true
      appControls.connectionNotice = "reconnecting"

      render(<TaskConversationPanel mode="page" />)

      expect(screen.getByText("clientErrors.connectionReconnecting")).toBeInTheDocument()
    })

    it("keeps a resumed run spinning after a pause in the same turn", () => {
      appState.messages = [turnOne]
      appState.traceEvents = [
        traceEvent("a-start", "react_task_start", "react_a", 1100, { pattern: "ReActPattern" }),
        traceEvent("a-tool", "tool_execution_start", "react_a", 1400, { tool_name: "web_search" }),
        traceEvent("a-end", "react_task_end", "react_a", 1500, {
          pattern: "ReActPattern",
          status: "interrupted",
        }),
        traceEvent("b-start", "react_task_start", "react_b", 2000, { pattern: "ReActPattern" }),
        traceEvent("b-tool", "tool_execution_start", "react_b", 2160, { tool_name: "web_search" }),
      ]
      appState.currentTask = task("running")

      const { container } = render(<TaskConversationPanel mode="page" />)

      expect(container.querySelector(".animate-spin")).not.toBeNull()
      expect(container.querySelector("svg[data-icon='interrupted']")).toBeNull()
      expect(screen.queryByText("agent.layout.status.interrupted")).toBeNull()
    })

    it("renders a paused-and-abandoned DAG step as stopped in a closed turn", () => {
      appState.messages = [
        turnOne,
        { id: "u2", role: "user", content: "Second", timestamp: "3000" },
        { id: "r2", role: "assistant", content: "ok", timestamp: "3500", isResult: true },
      ]
      appState.traceEvents = [
        traceEvent("d-start", "dag_execute_start", "root", 1100),
        traceEvent("d1-s", "dag_step_start", "s1", 1200, { step_name: "Step one" }),
        traceEvent("d1-e", "dag_step_end", "s1", 1300, { step_name: "Step one", result: "ok" }),
        traceEvent("d2-s", "dag_step_start", "s2", 1400, { step_name: "Step two" }),
        traceEvent("d2-tool", "tool_execution_start", "s2", 1450, { tool_name: "web_search" }),
        traceEvent("d-end", "dag_execute_end", "root", 1500, { status: "interrupted" }),
        traceEvent("c-start", "react_task_start", "react_c", 3100),
        traceEvent("c-end", "react_task_end", "react_c", 3400, { status: "completed" }),
      ]
      appState.currentTask = task("completed")

      const { container } = render(<TaskConversationPanel mode="page" />)

      const stepTwo = screen.getByRole("button", { name: /Step two/ })
      const icon = stepTwo.querySelector("svg[data-icon='interrupted']")
      expect(icon).not.toBeNull()
      expect(icon?.querySelector("line[x1='9'][y1='15'][x2='15'][y2='9']")).not.toBeNull()
      expect(stepTwo.querySelector(".animate-spin")).toBeNull()
      expect(container.querySelector(".animate-spin")).toBeNull()
    })
  })
  describe("collapsed process steps", () => {
    const traceEvent = (
      id: string,
      type: string,
      stepId: string,
      timestamp: number,
      data: Record<string, unknown> = {},
    ) => ({ event_id: id, event_type: type, step_id: stepId, timestamp: String(timestamp), data })
    const task = (status: string) => ({
      id: "42",
      title: "Task",
      description: "Task",
      status,
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    })
    const question = { id: "u1", role: "user", content: "First", timestamp: "1000" }
    // A DAG run with two steps: step A is done, step B is still running. (A
    // react_task_end would mark the whole process completed, so the first step
    // is closed by a dag_step_end instead.)
    const stepA = [
      traceEvent("root-start", "dag_execute_start", "root", 1100),
      traceEvent("a-start", "dag_step_start", "s1", 1200, { step_name: "Step one" }),
      traceEvent("a-end", "dag_step_end", "s1", 1300, { step_name: "Step one", result: "ok" }),
    ]
    const stepBRunning = [
      traceEvent("b-start", "dag_step_start", "s2", 2000, { step_name: "Step two" }),
      traceEvent("b-tool", "tool_execution_start", "s2", 2100, { tool_name: "web_search" }),
    ]
    const stepBEnd = [
      traceEvent("b-end", "dag_step_end", "s2", 2200, { step_name: "Step two", result: "ok" }),
      traceEvent("root-end", "dag_execute_end", "root", 2250),
    ]
    const answer = { id: "r1", role: "assistant", content: "done", timestamp: "2300", isResult: true }

    const startRun = () => {
      appState.messages = [question]
      appState.traceEvents = [...stepA, ...stepBRunning]
      appState.currentTask = task("running")
      appState.isProcessing = true
    }
    const finishRun = () => {
      appState.messages = [question, answer]
      appState.traceEvents = [...stepA, ...stepBRunning, ...stepBEnd]
      appState.currentTask = task("completed")
      appState.isProcessing = false
    }
    const toggles = () => screen.getAllByRole("button", { name: /^traceEventRenderer\.(show|hide)Process$/ })
    const labels = () => toggles().map((toggle) => toggle.textContent)
    const SHOW = "traceEventRenderer.showProcess"
    const HIDE = "traceEventRenderer.hideProcess"

    beforeEach(() => {
      realChatMessage.enabled = true
    })

    it("starts the running turn's steps collapsed, and open without the option", () => {
      startRun()

      const { unmount } = render(<TaskConversationPanel mode="page" collapseProcessSteps />)
      expect(labels()).toEqual([SHOW, SHOW])
      unmount()

      render(<TaskConversationPanel mode="page" />)
      expect(labels()).toEqual([SHOW, HIDE])
    })

    it("keeps a finished turn's steps collapsed when the run ends", () => {
      // The running turn is drawn by the timeline only: a second ChatMessage
      // for the same events would be a second set of step toggles.
      startRun()
      const { rerender } = render(<TaskConversationPanel mode="page" collapseProcessSteps />)
      expect(realChatMessage.virtualRenders).toBe(0)
      expect(toggles()).toHaveLength(2)
      const stepBTitle = screen.getByRole("button", { name: /Step two/ })

      finishRun()
      rerender(<TaskConversationPanel mode="page" collapseProcessSteps />)
      expect(labels()).toEqual([SHOW, SHOW])
      expect(realChatMessage.virtualRenders).toBe(0)
      // The same DOM node survives the end of the run: the steps are not remounted.
      expect(screen.getByRole("button", { name: /Step two/ })).toBe(stepBTitle)
      expect(stepBTitle.isConnected).toBe(true)
    })

    it.each([
      ["never opened", () => undefined, [SHOW, SHOW]],
      [
        "opened while it was running",
        () => fireEvent.click(toggles()[1]),
        // The step finishing folds it again.
        [SHOW, SHOW],
      ],
      [
        "opened after it had finished while the run goes on",
        () => fireEvent.click(toggles()[0]),
        [HIDE, SHOW],
      ],
    ])("ends a run with a step %s", (_label, act_, expected) => {
      startRun()
      const { rerender } = render(<TaskConversationPanel mode="page" collapseProcessSteps />)
      act_()

      finishRun()
      rerender(<TaskConversationPanel mode="page" collapseProcessSteps />)

      expect(labels()).toEqual(expected)
    })

    it("keeps a step opened after the run ended open", () => {
      startRun()
      const { rerender } = render(<TaskConversationPanel mode="page" collapseProcessSteps />)
      finishRun()
      rerender(<TaskConversationPanel mode="page" collapseProcessSteps />)
      fireEvent.click(toggles()[1])
      expect(labels()).toEqual([SHOW, HIDE])

      // An unrelated event in the conversation does not fold it again.
      appState.messages = [question, answer, { id: "u2", role: "user", content: "Second", timestamp: "3000" }]
      appState.currentTask = task("running")
      appState.isProcessing = true
      rerender(<TaskConversationPanel mode="page" collapseProcessSteps />)
      expect(labels()).toEqual([SHOW, HIDE])
    })
  })

  describe("a turn the visitor stopped", () => {
    const traceEvent = (id: string, type: string, stepId: string, timestamp: number, data: Record<string, unknown> = {}) => (
      { event_id: id, event_type: type, step_id: stepId, timestamp: String(timestamp), data }
    )
    const failedTask = {
      id: "42",
      title: "Task",
      description: "Task",
      status: "failed",
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    }
    const STOPPED_BUBBLE = "This response was interrupted."
    const user = (id: string, timestamp: number) => ({ id, role: "user", content: `question ${id}`, timestamp: String(timestamp) })
    const stoppedBubble = (timestamp: number) => ({
      id: "msg-stopped-1",
      role: "assistant",
      content: STOPPED_BUBBLE,
      timestamp: String(timestamp),
      status: "completed",
      isResult: true,
    })
    // A turn cut off while a tool was still running: no terminal trace event.
    const cutOffTurn = (prefix: string, start: number) => [
      traceEvent(`${prefix}-start`, "react_task_start", `react_${prefix}`, start, { pattern: "ReActPattern" }),
      traceEvent(`${prefix}-tool`, "tool_execution_start", `react_${prefix}`, start + 100, { tool_name: "web_search" }),
    ]
    const FAILURE_TEXTS = ["traceEventRenderer.unknownError", "common.errors.unknown"]
    // Where "Interrupted" is written. The turn's own line is plain text; a tool
    // that was cut off is labelled on its row, which is a button. The step
    // icon's screen-reader label carries the same words and is left out.
    const interruptedLabels = () => {
      const visible = screen
        .queryAllByText("agent.layout.status.interrupted")
        .filter((element) => !element.classList.contains("sr-only"))
      return {
        turn: visible.filter((element) => !element.closest("button")).length,
        tool: visible.filter((element) => element.closest("button")).length,
      }
    }

    beforeEach(() => {
      realChatMessage.enabled = true
      appState.currentTask = failedTask
    })

    it("shows the stopped turn's process as interrupted, not as a red failure", () => {
      appState.messages = [user("u1", 1000), stoppedBubble(2000)]
      appState.traceEvents = cutOffTurn("a", 1100)
      appState.stoppedTurnAnchorIds = ["u1"]

      const { container } = render(<TaskConversationPanel mode="page" />)

      const icon = container.querySelector("svg[data-icon='interrupted']")
      expect(icon).not.toBeNull()
      expect(icon?.querySelector("line[x1='9'][y1='15'][x2='15'][y2='9']")).not.toBeNull()
      expect(container.querySelector(".text-red-500")).toBeNull()
      expect(container.querySelector(".animate-spin")).toBeNull()
      for (const text of FAILURE_TEXTS) expect(screen.queryByText(text)).toBeNull()
    })

    it("still shows a failure for a turn the visitor did not stop", () => {
      appState.messages = [user("u1", 1000), stoppedBubble(2000)]
      appState.traceEvents = cutOffTurn("a", 1100)
      appState.stoppedTurnAnchorIds = []

      const { container } = render(<TaskConversationPanel mode="page" />)

      expect(container.querySelector("svg[data-icon='interrupted']")).toBeNull()
      expect(container.querySelector(".text-red-500")).not.toBeNull()
    })

    it("marks the turn when no bubble was added for its terminal frame", () => {
      appState.messages = [user("u1", 1000)]
      appState.traceEvents = cutOffTurn("a", 1100)
      appState.stoppedTurnAnchorIds = ["u1"]

      const { container } = render(<TaskConversationPanel mode="page" />)

      expect(container.querySelector("svg[data-icon='interrupted']")).not.toBeNull()
      expect(container.querySelector(".text-red-500")).toBeNull()
      for (const text of FAILURE_TEXTS) expect(screen.queryByText(text)).toBeNull()
      expect(screen.queryByTestId("task-failure-reference")).toBeNull()
      // No bubble says the turn was interrupted, so the process says it
      // once for the turn.
      expect(interruptedLabels()).toEqual({ turn: 1, tool: 1 })
    })

    it("shows the turn's interruption once, in its own bubble", () => {
      appState.messages = [user("u1", 1000), stoppedBubble(2000)]
      appState.traceEvents = cutOffTurn("a", 1100)
      appState.stoppedTurnAnchorIds = ["u1"]

      render(<TaskConversationPanel mode="page" />)

      expect(screen.getAllByText(STOPPED_BUBBLE)).toHaveLength(1)
      // The bubble speaks for the turn, so only the tool's row is labelled.
      expect(interruptedLabels()).toEqual({ turn: 0, tool: 1 })
    })

    it("says the turn was interrupted when there is no trace and no bubble to say it", () => {
      appState.messages = [user("u1", 1000)]
      appState.traceEvents = []
      appState.stoppedTurnAnchorIds = ["u1"]

      const { container } = render(<TaskConversationPanel mode="page" />)

      expect(screen.getByText("agent.layout.status.interrupted")).toBeInTheDocument()
      expect(container.querySelector(".text-red-500")).toBeNull()
      for (const text of FAILURE_TEXTS) expect(screen.queryByText(text)).toBeNull()
      expect(screen.queryByTestId("task-failure-reference")).toBeNull()
    })

    it("re-renders the process as interrupted when only the record changes", () => {
      appState.messages = [user("u1", 1000), stoppedBubble(2000)]
      appState.traceEvents = cutOffTurn("a", 1100)
      appState.stoppedTurnAnchorIds = []

      const { container, rerender } = render(<TaskConversationPanel mode="page" />)
      expect(container.querySelector("svg[data-icon='interrupted']")).toBeNull()

      appState.stoppedTurnAnchorIds = ["u1"]
      rerender(<TaskConversationPanel mode="page" />)

      expect(container.querySelector("svg[data-icon='interrupted']")).not.toBeNull()
      expect(container.querySelector(".text-red-500")).toBeNull()
    })

    it("leaves a later turn running normally after the stopped one", () => {
      appState.messages = [user("u1", 1000), stoppedBubble(2000), user("u2", 3000)]
      appState.traceEvents = [...cutOffTurn("a", 1100), ...cutOffTurn("b", 3100)]
      appState.stoppedTurnAnchorIds = ["u1"]
      appState.currentTask = { ...failedTask, status: "running" }

      const { container } = render(<TaskConversationPanel mode="page" />)

      expect(container.querySelectorAll("svg[data-icon='interrupted']")).toHaveLength(1)
      expect(container.querySelector(".animate-spin")).not.toBeNull()
      expect(container.querySelector(".text-red-500")).toBeNull()
    })
  })
  describe("upload-only attachments", () => {
    const attachments = { accept: ".txt", maxFiles: 3, maxFileBytes: 100 }

    it("keeps staged files and the upload control while files stay disabled", () => {
      appControls.filesDisabled = true
      render(<TaskConversationPanel mode="page" hideFileUpload={false} attachments={attachments} />)

      fireEvent.click(screen.getByRole("button", { name: "stage file" }))

      expect(chatInputProps.current?.files).toHaveLength(1)
      expect(chatInputProps.current?.onFilesChange).toEqual(expect.any(Function))
      expect(chatInputProps.current?.hideFileUpload).toBe(false)
      expect(chatInputProps.current?.filesDisabled).toBe(true)
      expect(chatInputProps.current?.attachments).toBe(attachments)
      expect(screen.queryByTestId("task-file-manager")).not.toBeInTheDocument()
      expect(screen.queryByTestId("file-preview-content")).not.toBeInTheDocument()
    })

    it("still hides the upload control when the caller hides it", () => {
      appControls.filesDisabled = true
      render(<TaskConversationPanel mode="page" hideFileUpload attachments={attachments} />)

      expect(chatInputProps.current?.hideFileUpload).toBe(true)
    })

    it("hands the staged files to onSend and clears them only after it succeeds", async () => {
      appControls.filesDisabled = true
      const onSend = vi.fn().mockResolvedValue(undefined)
      render(<TaskConversationPanel mode="page" attachments={attachments} onSend={onSend} />)
      fireEvent.click(screen.getByRole("button", { name: "stage file" }))
      const staged = chatInputProps.current?.files ?? []

      await act(async () => {
        await chatInputProps.current?.onSend("send draft", { mode: "balanced" })
      })

      expect(staged).toHaveLength(1)
      expect(onSend).toHaveBeenCalledWith("send draft", { mode: "balanced" }, staged)
      expect(sendMessageMock).not.toHaveBeenCalled()
      expect(chatInputProps.current?.files).toEqual([])
    })

    it("keeps the staged files when onSend fails", async () => {
      appControls.filesDisabled = true
      const onSend = vi.fn().mockRejectedValue(new Error("not sent"))
      render(<TaskConversationPanel mode="page" attachments={attachments} onSend={onSend} />)
      fireEvent.click(screen.getByRole("button", { name: "stage file" }))

      await act(async () => {
        await expect(chatInputProps.current?.onSend("send draft")).rejects.toThrow("not sent")
      })

      expect(chatInputProps.current?.files).toHaveLength(1)
    })

    const txt = (name: string) => new File([name], name, { type: "text/plain" })
    const pick = (next: File[]) => act(() => { chatInputProps.current?.onFilesChange?.(next) })
    const pendingSend = () => {
      let finish!: () => void
      const onSend = vi.fn(() => new Promise<void>((resolve) => { finish = resolve }))
      return { onSend, finish: () => finish() }
    }

    it.each([
      ["with files", (a: File) => [a], (a: File) => [a]],
      ["text-only", () => [], () => []],
    ])("keeps files added while a %s send is in flight and removes only the files it carried", async (_kind, before, sent) => {
      appControls.filesDisabled = true
      const { onSend, finish } = pendingSend()
      render(<TaskConversationPanel mode="page" attachments={attachments} onSend={onSend} />)
      const [a, b] = [txt("a.txt"), txt("b.txt")]
      pick(before(a))
      let sending!: Promise<void> | void
      act(() => { sending = chatInputProps.current?.onSend("draft") })
      pick([...(chatInputProps.current?.files ?? []), b])

      await act(async () => { finish(); await sending })

      expect(onSend).toHaveBeenCalledWith("draft", undefined, sent(a))
      expect(chatInputProps.current?.files).toEqual([b])
    })

    it("keeps files hidden while uploads are not offered through a text-only send", async () => {
      appControls.filesDisabled = true
      const onSend = vi.fn().mockResolvedValue(undefined)
      const { rerender } = render(
        <TaskConversationPanel mode="page" attachments={attachments} onSend={onSend} />,
      )
      const a = txt("a.txt")
      pick([a])
      rerender(<TaskConversationPanel mode="page" />)
      expect(chatInputProps.current?.files).toEqual([])

      await act(async () => { await chatInputProps.current?.onSend("text only") })
      rerender(<TaskConversationPanel mode="page" attachments={attachments} onSend={onSend} />)

      expect(sendMessageMock).toHaveBeenCalledWith("text only", undefined, [])
      expect(chatInputProps.current?.files).toEqual([a])
    })

    it.each([
      ["the conversation's own send", false],
      ["a caller's onSend", true],
    ])("keeps files added while %s is in flight when files are enabled", async (_kind, viaCaller) => {
      const { onSend, finish } = pendingSend()
      if (!viaCaller) sendMessageMock.mockImplementation(onSend)
      render(<TaskConversationPanel mode="page" onSend={viaCaller ? onSend : undefined} />)
      const [a, b] = [txt("a.txt"), txt("b.txt")]
      pick([a])
      let sending!: Promise<void> | void
      act(() => { sending = chatInputProps.current?.onSend("draft") })
      pick([a, b])

      await act(async () => { finish(); await sending })

      expect(onSend).toHaveBeenCalledWith("draft", undefined, [a])
      expect(chatInputProps.current?.files).toEqual([b])
    })

    it("shows the files the caller holds and reports every change to it", async () => {
      appControls.filesDisabled = true
      const { onSend, finish } = pendingSend()
      const onAttachmentFilesChange = vi.fn()
      const [a, b, c] = [txt("a.txt"), txt("b.txt"), txt("c.txt")]
      const panel = (held: File[]) => (
        <TaskConversationPanel
          mode="page"
          attachments={attachments}
          attachmentFiles={held}
          onAttachmentFilesChange={onAttachmentFilesChange}
          onSend={onSend}
        />
      )
      const { rerender } = render(panel([a]))
      expect(chatInputProps.current?.files).toEqual([a])
      pick([a, b])
      expect(onAttachmentFilesChange).toHaveBeenLastCalledWith([a, b])
      expect(chatInputProps.current?.files).toEqual([a])

      let sending!: Promise<void> | void
      act(() => { sending = chatInputProps.current?.onSend("draft") })
      rerender(panel([a, b, c]))
      await act(async () => { finish(); await sending })

      expect(onSend).toHaveBeenCalledWith("draft", undefined, [a])
      expect(onAttachmentFilesChange).toHaveBeenLastCalledWith([b, c])
    })

    it("reports the staged files to the caller as the visitor changes them", async () => {
      appControls.filesDisabled = true
      const onAttachmentFilesChange = vi.fn()
      render(
        <TaskConversationPanel
          mode="page"
          attachments={attachments}
          onAttachmentFilesChange={onAttachmentFilesChange}
          onSend={vi.fn().mockResolvedValue(undefined)}
        />,
      )

      fireEvent.click(screen.getByRole("button", { name: "stage file" }))
      expect(onAttachmentFilesChange).toHaveBeenLastCalledWith([expect.any(File)])
      await act(async () => {
        await chatInputProps.current?.onSend("send draft")
      })

      expect(onAttachmentFilesChange).toHaveBeenLastCalledWith([])
    })

    it("counts the caller's attachment work as a message in flight and passes the statuses through", () => {
      appControls.filesDisabled = true
      const statuses = new Map<File, ComposerAttachmentStatus>()
      const onRetryAttachment = vi.fn()
      const { rerender } = render(
        <TaskConversationPanel
          mode="page"
          attachments={attachments}
          attachmentStatuses={statuses}
          onRetryAttachment={onRetryAttachment}
        />,
      )
      expect(chatInputProps.current?.isLoading).toBe(false)
      expect(chatInputProps.current?.attachmentStatuses).toBe(statuses)
      expect(chatInputProps.current?.onRetryAttachment).toBe(onRetryAttachment)

      rerender(<TaskConversationPanel mode="page" attachments={attachments} attachmentsBusy />)

      expect(chatInputProps.current?.isLoading).toBe(true)
    })
  })
})
