import React from "react"
import { flushSync } from "react-dom"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { TaskConversationPanel } from "@/components/task/task-conversation-panel"

type TestWebSocketMessage = {
  type: string
  timestamp: string
  data?: unknown
  error_code?: unknown
  message?: string
  task_id?: number
  step_id?: string
  task?: Record<string, unknown>
  status?: string
  run_id?: string | null
  stream_run_id?: string | null
  stream_attempt_id?: string | null
  state_version?: number
  control_state?: string
  interruption_reason?: string
  request_id?: string
}

const webSocketOptions = vi.hoisted(() => ({
  current: null as null | {
    connection?: {
      identity: string
      url: string
      protocols?: string[]
      expectedProtocol?: string
      taskId?: number
      chatTaskIdMode: "required" | "omit"
      credentialOwner: { kind: "external" }
    } | null
    deliveryGeneration?: number
    legacyErrorProse?: "trusted" | "untrusted"
    onConnectionClose?: (event: CloseEvent) => "handled" | "default"
    onConnectionFailure?: (failure: {
      recoverable: boolean
      error: Error
    }) => void
    onSessionConnectionClose?: (
      event: CloseEvent,
      connectionIdentity: string,
    ) => "handled" | "default"
    onSessionConnectionFailure?: (failure: {
      recoverable: boolean
      error: Error
    }, connectionIdentity: string) => void
    onMessage?: (message: TestWebSocketMessage) => void
    onConnect?: (openedTaskId?: number) => void
    onConnectionCapabilities?: (capabilities: readonly string[]) => void
    uploadFiles?: unknown
    token?: string
  },
  all: [] as Array<{
    onMessage?: (message: TestWebSocketMessage) => void
    legacyErrorProse?: "trusted" | "untrusted"
    token?: string
  }>,
}))
const sendChatMessageMock = vi.hoisted(() => vi.fn())
const sendRawMessageMock = vi.hoisted(() => vi.fn())
const wsHarness = vi.hoisted(() => ({
  isConnected: true,
  connectionPhase: "connected" as string,
  loginIdentity: "auth:0" as string | null,
}))
const apiRequestMock = vi.hoisted(() => vi.fn())
const routerPushMock = vi.hoisted(() => vi.fn())
// Mutable so connector-runtime dialog tests (which render the real
// ConnectorRuntimeDialog, mounted inside AppProvider's own return tree) can
// simulate the viewed page without touching every other test in this file,
// which all rely on the "/" default.
const currentPathname = vi.hoisted(() => ({ current: "/" as string | null }))
// Signed-in user seen by the connector-runtime dialog provider; no user by default.
const authHarness = vi.hoisted(() => ({ user: undefined as { id: number } | undefined }))

vi.mock("@/lib/api-wrapper", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api-wrapper")>()
  return {
    ...actual,
    apiRequest: (...args: unknown[]) => apiRequestMock(...args),
  }
})

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: routerPushMock, replace: vi.fn(), refresh: vi.fn() }),
  usePathname: () => currentPathname.current,
}))

vi.mock("@/contexts/auth-context", () => ({
  useAuth: () => ({ token: "token", user: authHarness.user }),
}))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    t: (key: string, vars?: Record<string, string | number>) =>
      vars ? `${key}:${JSON.stringify(vars)}` : key,
  }),
}))

vi.mock("@/hooks/use-websocket", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/hooks/use-websocket")>(),
  useWebSocket: (options: {
    connection?: {
      identity: string
      url: string
      protocols?: string[]
      expectedProtocol?: string
      taskId?: number
      chatTaskIdMode: "required" | "omit"
      credentialOwner: { kind: "external" }
    } | null
    deliveryGeneration?: number
    legacyErrorProse?: "trusted" | "untrusted"
    onConnectionClose?: (event: CloseEvent) => "handled" | "default"
    onConnectionFailure?: (failure: {
      recoverable: boolean
      error: Error
    }) => void
    onSessionConnectionClose?: (
      event: CloseEvent,
      connectionIdentity: string,
    ) => "handled" | "default"
    onSessionConnectionFailure?: (failure: {
      recoverable: boolean
      error: Error
    }, connectionIdentity: string) => void
    onMessage?: (message: TestWebSocketMessage) => void
    onConnect?: (openedTaskId?: number) => void
    onConnectionCapabilities?: (capabilities: readonly string[]) => void
    uploadFiles?: unknown
    token?: string
  }) => {
    webSocketOptions.current = options
    webSocketOptions.all.push(options)
    return {
      isConnected: wsHarness.isConnected,
      connectionPhase: wsHarness.connectionPhase,
      getLoginIdentity: () => wsHarness.loginIdentity,
      connectionError: null,
      sendMessage: sendRawMessageMock,
      sendChatMessage: sendChatMessageMock,
      executeTask: vi.fn(),
      pauseTask: vi.fn(),
      resumeTask: vi.fn(),
      requestStatus: vi.fn(),
      connect: vi.fn(),
    }
  },
}))

vi.mock("sonner", () => ({
  toast: {
    error: vi.fn(),
    success: vi.fn(),
    info: vi.fn(),
    warning: vi.fn(),
  },
}))

import {
  AppProvider,
  VERSIONED_TASK_EVENT_TYPES,
  acceptTaskControlVersion,
  createInitialState,
  extractTaskControlEnvelope,
  initialSessionStop,
  isFrameForStopIntent,
  projectAppState,
  projectErrorFrameForDisplay,
  reduceSessionStop,
  type AppProviderTransportConfig,
  type SessionStop,
  useApp,
} from "./app-context-chat"
import { ChatStartScreen } from "@/components/chat/ChatStartScreen"
import { MessageDeliveryError } from "@/hooks/use-websocket"
import type { ClientErrorCode } from "@/lib/client-errors"
import { isAwaitingAnswer } from "./session-message-queue"
import {
  RESEND_RECONNECT_DEADLINE_MS,
  ResendWaiters,
  mayResend,
  sendWithResend,
  type ResendOwnership,
} from "./chat-delivery-resend"
import { MarkdownRenderer } from "@/components/ui/markdown-renderer"
import { TASK_ERROR_EVENT, type TaskErrorEventDetail } from "@/lib/task-error-events"
import type { Translate } from "@/contexts/i18n-context"
import {
  ConnectorRuntimeDialogProvider,
  useConnectorRuntimeDialog,
  useConnectorRuntimeDialogActions,
} from "@/contexts/connector-runtime-dialog-context"
import { CONNECTOR_RUNTIME_DIALOG_TRIGGER_CODES } from "@/lib/connector-runtime-api"
import { readdirSync, readFileSync } from "node:fs"
import path from "node:path"
import { toast } from "sonner"

type TaskControlMessage = Parameters<typeof extractTaskControlEnvelope>[0]

function StateProbe() {
  const { state, sessionConversationAttachment } = useApp()
  const allTraceEvents = [
    ...state.traceEvents,
    ...state.messages.flatMap((message) => message.traceEvents || []),
  ]
  return (
    <>
      <div data-testid="messages">
        {JSON.stringify(
          state.messages.map((message) => ({
            id: message.id,
            role: message.role,
            content:
              typeof message.content === "string" ? message.content : "react-node",
            isOptimistic: message.isOptimistic,
            isResult: message.isResult,
            isSystemNotice: message.isSystemNotice,
            interactionRequestId: message.interactionRequestId,
            resultCard: message.resultCard,
            visualization: message.visualization,
            status: message.status,
          }))
        )}
      </div>
      <div data-testid="staged-trace-events">{JSON.stringify(state.traceEvents.map(event => event.event_id))}</div>
      <div data-testid="message-statuses">{JSON.stringify(state.messages.map(message => message.status))}</div>
      <div data-testid="trace-events">
        {JSON.stringify(
          allTraceEvents.map((event) => {
            const data = event.data as { message?: string; error_code?: string; error?: string; error_message?: string } | undefined
            return {
              event_type: event.event_type,
              message: data?.message,
              error: data?.error,
              error_message: data?.error_message,
              error_code: data?.error_code,
            }
          })
        )}
      </div>
      <div data-testid="last-task-update">{state.lastTaskUpdate}</div>
      <div data-testid="conversation-storage-version">{state.currentTask?.conversationStorageVersion}</div>
      <div data-testid="task-status">{state.currentTask?.status || ""}</div>
      <div data-testid="task-outcome">{state.currentTask?.completionOutcome || ""}</div>
      <div data-testid="task-auto-recovery">{JSON.stringify(state.currentTask?.autoRecovery ?? null)}</div>
      <div data-testid="task-auto-resume">{JSON.stringify(state.currentTask?.autoResume ?? null)}</div>
      <div data-testid="task-state-version">{state.currentTask?.stateVersion ?? ""}</div>
      <div data-testid="waiting-request-id">{state.currentTask?.waitingRequestId || ""}</div>
      <div data-testid="waiting-interactions">{JSON.stringify(state.currentTask?.waitingInteractions || [])}</div>
      <div data-testid="task-dag-terminated-at">{state.currentTask?.dagTerminatedAt ?? ""}</div>
      <div data-testid="task-title">{state.currentTask?.title || ""}</div>
      <div data-testid="task-model-name">{state.currentTask?.modelName || ""}</div>
      <div data-testid="task-is-dag">{String(state.currentTask?.isDag ?? "")}</div>
      <div data-testid="task-id">{state.taskId ?? ""}</div>
      <div data-testid="task-runtime-extensions">
        {JSON.stringify(state.taskRuntimeExtensions)}
      </div>
      <div data-testid="task-runtime-extension-bindings">
        {JSON.stringify(state.currentTask?.runtimeExtensionBindings || [])}
      </div>
      <div data-testid="steps-count">{state.steps.length}</div>
      <div data-testid="steps">{JSON.stringify(state.steps.map((step) => ({
        id: step.id,
        status: step.status,
        dependencies: step.dependencies,
        started_at: step.started_at,
        completed_at: step.completed_at,
      })))}</div>
      <div data-testid="dag-phase">{state.dagExecution?.phase ?? ""}</div>
      <div data-testid="dag-created-at">{state.dagExecution?.created_at ?? ""}</div>
      <div data-testid="dag-turn-id">{state.dagExecution?.turn_id ?? ""}</div>
      <div data-testid="history-loading">{String(state.isHistoryLoading)}</div>
      <div data-testid="preview-open">{String(state.filePreview.isOpen)}</div>
      <div data-testid="processing">{String(state.isProcessing)}</div>
      <div data-testid="stream-recovery">{state.streamRecoveryTaskId ?? ""}</div>
      <div data-testid="session-conversation-attachment">{sessionConversationAttachment}</div>
    </>
  )
}

function MessageContentProbe() {
  const { state } = useApp()
  return (
    <div data-testid="message-content">
      {state.messages.map(message => (
        <React.Fragment key={message.id}>{message.content}</React.Fragment>
      ))}
    </div>
  )
}

function TaskRuntimeMetadataProbe() {
  const { dispatch, setTaskId } = useApp()
  return (
    <button type="button" onClick={() => {
      dispatch({
        type: "SET_CURRENT_TASK",
        payload: {
          id: "823",
          title: "Local browser task",
          status: "completed",
          description: "Inspect the selected window",
          createdAt: "2026-08-07T07:00:00Z",
          updatedAt: "2026-08-07T07:01:00Z",
          runtimeExtensionBindings: ["local_browser"],
        },
      })
      setTaskId(823, { navigate: false })
    }}>
      select task
    </button>
  )
}

function ScopedMessagesProbe({ testId }: { testId: string }) {
  const { state } = useApp()
  return <div data-testid={testId}>{JSON.stringify(state.messages.map(message => message.content))}</div>
}

type SessionControls = ReturnType<typeof useApp> & {
  startNewConversation: () => Promise<void>
  isConversationResetPending: boolean
  isMessageDeliveryPending: boolean
  sessionConversationState: string
}

let sessionControls: SessionControls | null = null

function SessionControlsProbe() {
  sessionControls = useApp() as SessionControls
  return (
    <>
      <div data-testid="reset-pending">
        {String(sessionControls.isConversationResetPending)}
      </div>
      <div data-testid="message-delivery-pending">
        {String(sessionControls.isMessageDeliveryPending)}
      </div>
      <div data-testid="session-conversation-state">
        {sessionControls.sessionConversationState}
      </div>
      <div data-testid="files-disabled">
        {String(sessionControls.filesDisabled)}
      </div>
      <div data-testid="voice-input-enabled">
        {String(sessionControls.voiceInputEnabled)}
      </div>
      <div data-testid="agent-cards-enabled">
        {String(sessionControls.agentCardsEnabled)}
      </div>
      <div data-testid="task-controls-enabled">
        {String(sessionControls.taskControlsEnabled)}
      </div>
      <div data-testid="can-stop-task">
        {String(sessionControls.canStopTask)}
      </div>
      <div data-testid="stop-state">{sessionControls.stopState}</div>
    </>
  )
}

function TransportCapabilityConsumerProbe() {
  const { filesDisabled, voiceInputEnabled } = useApp()
  return (
    <ChatStartScreen
      title="Public support"
      onSend={vi.fn()}
      hideConfig
      filesDisabled={filesDisabled}
      voiceInputEnabled={voiceInputEnabled}
    />
  )
}

function getSessionControls(): SessionControls {
  if (!sessionControls) {
    throw new Error("Session controls are not mounted")
  }
  return sessionControls
}

const makeSessionConnection = (identity = "session-one") => ({
  identity,
  url: `wss://au.cloud.xagent.co/v1/widget/sessions/${identity}/ws`,
  protocols: ["xagent-session", `credential-${identity}`],
  expectedProtocol: "xagent-session",
  chatTaskIdMode: "omit" as const,
  credentialOwner: { kind: "external" as const },
})

const makeSessionTransport = (
  connection: ReturnType<typeof makeSessionConnection> | null = makeSessionConnection(),
  capabilities?: { taskStop?: "enabled" | "disabled"; messageQueue?: "enabled" | "disabled" },
) => ({
  uploadFiles: vi.fn(),
  ...(capabilities ? { capabilities } : {}),
  session: {
    connection,
    onConnectionClose: () => "handled" as const,
    onConnectionFailure: vi.fn(),
    onConnectionOpen: vi.fn(),
    allowTasklessChat: true as const,
    supportsConversationReset: true as const,
    history: "none" as const,
    files: "disabled" as const,
    agentCards: "disabled" as const,
    voice: "disabled" as const,
    taskControls: "disabled" as const,
  },
})

const deferred = <T,>() => {
  let resolve!: (value: T) => void
  let reject!: (error: Error) => void
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })
  return { promise, reject, resolve }
}

const taskInfoMessage = (
  taskId: unknown,
  overrides: Record<string, unknown> = {},
): TestWebSocketMessage => ({
  type: "trace_event",
  timestamp: "2026-05-27T05:00:00Z",
  data: {
    event_id: `task-info-${String(taskId)}`,
    event_type: "task_info",
    data: {
      id: taskId,
      title: `Task ${String(taskId)}`,
      status: "running",
      description: "Session task",
      created_at: "2026-05-27T05:00:00Z",
      updated_at: "2026-05-27T05:00:00Z",
      ...overrides,
    },
  },
})

const taskErrorMessage = (
  taskId: number,
  message = "This response was interrupted.",
): TestWebSocketMessage => ({
  type: "task_error",
  timestamp: "2026-05-27T05:10:00Z",
  task_id: taskId,
  task: { id: taskId, status: "failed" },
  // message/error are read via an unsafe cast in production (see
  // getWebSocketErrorMessage), so TestWebSocketMessage does not declare them;
  // this cast mirrors the same pattern already used elsewhere in this file
  // for other ad-hoc fields on a mock frame.
  ...({ message, error: message } as Record<string, unknown>),
})

// The frame the external cancel core broadcasts once the turn it was asked to
// stop has ended: the same terminal frame, carrying the interruption code.
const interruptedTurnMessage = (
  taskId: number,
  extra: Record<string, unknown> = {},
): TestWebSocketMessage => ({
  ...taskErrorMessage(taskId),
  ...({ code: "external_turn_interrupted", ...extra } as Record<string, unknown>),
})

// The interruption code's sentence as this file's identity translator renders it.
const STOPPED_TURN_TEXT = "clientErrors.externalTurnInterrupted"

const taskCompletedMessage = (taskId: number): TestWebSocketMessage => ({
  type: "task_completed",
  timestamp: "2026-05-27T05:09:00Z",
  task_id: taskId,
  task: { id: taskId, status: "completed" },
  ...({ success: true } as Record<string, unknown>),
})

const assistantMessage = (
  content: string,
  taskId?: number,
): TestWebSocketMessage => ({
  type: "trace_event",
  timestamp: "2026-05-27T05:00:01Z",
  ...(taskId === undefined ? {} : { task_id: taskId }),
  data: {
    event_id: `assistant-${content}`,
    event_type: "agent_message",
    data: {
      message: content,
      content,
      role: "assistant",
    },
  },
})

const dagTraceMessage = (
  eventType: string,
  taskId: number,
  data: Record<string, unknown> = {},
): TestWebSocketMessage => ({
  type: "trace_event",
  timestamp: "2026-05-27T05:00:02Z",
  task_id: taskId,
  step_id: typeof data.step_id === "string" ? data.step_id : undefined,
  data: {
    event_id: `${eventType}-${taskId}-${String(data.step_id ?? "task")}`,
    event_type: eventType,
    data,
  },
})

const dagBurst = (taskId: number): TestWebSocketMessage[] => [
  dagTraceMessage("dag_plan_start", taskId, { phase: "planning" }),
  dagTraceMessage("dag_plan_end", taskId, {
    plan_id: `plan-${taskId}`,
    steps_count: 1,
    plan_data: {
      steps: [{
        id: "step-one",
        name: "Step one",
        dependencies: ["dependency-one"],
      }],
    },
  }),
  dagTraceMessage("dag_execute_start", taskId, { iteration: 1 }),
  dagTraceMessage("dag_step_start", taskId, {
    step_id: "step-one",
    step_name: "Step one",
    dependencies: ["dependency-one"],
    started_at: "2026-05-27T05:00:03Z",
  }),
  dagTraceMessage("dag_step_end", taskId, {
    step_id: "step-one",
    step_name: "Step one",
    completed_at: "2026-05-27T05:00:04Z",
  }),
  dagTraceMessage("dag_step_failed", taskId, {
    step_id: "step-one",
    step_name: "Step one",
    completed_at: "2026-05-27T05:00:05Z",
  }),
]

function SeedRunningTask() {
  const { dispatch } = useApp()

  React.useEffect(() => {
    // Real navigation always sets taskId alongside currentTask (setTaskId,
    // ADOPT_SESSION_TASK, and every builder/workforce dispatch site do both
    // together) - seed both here too, matching SeedExistingTask below, so
    // this fixture doesn't exercise a "viewing task 1 but taskId is null"
    // shape that never happens in production.
    dispatch({ type: "SET_TASK_ID", payload: 1 })
    dispatch({
      type: "SET_CURRENT_TASK",
      payload: {
        id: "1",
        title: "Test task",
        status: "running",
        description: "Test task",
        createdAt: "2026-05-27T05:00:00Z",
        updatedAt: "2026-05-27T05:00:00Z",
      },
    })
    dispatch({ type: "SET_PROCESSING", payload: true })
  }, [dispatch])

  return null
}

function SeedExistingTask() {
  const { dispatch } = useApp()

  React.useEffect(() => {
    dispatch({ type: "SET_TASK_ID", payload: 1 })
    dispatch({
      type: "SET_CURRENT_TASK",
      payload: {
        id: "1",
        title: "Test task",
        status: "running",
        description: "Test task",
        createdAt: "2026-05-27T05:00:00Z",
        updatedAt: "2026-05-27T05:00:00Z",
      },
    })
  }, [dispatch])

  return null
}

function SeedTaskWith({ fields }: { fields: Record<string, unknown> }) {
  const { dispatch } = useApp()

  React.useEffect(() => {
    dispatch({ type: "SET_TASK_ID", payload: 1 })
    dispatch({
      type: "SET_CURRENT_TASK",
      payload: {
        id: "1",
        title: "Test task",
        status: "running",
        description: "Test task",
        createdAt: "2026-05-27T05:00:00Z",
        updatedAt: "2026-05-27T05:00:00Z",
        ...fields,
      } as never,
    })
  }, [dispatch, fields])

  return null
}

function SendMessageProbe({
  label = "Send message",
  message = "Optimistic round trip",
  clientMessageId = "turn-optimistic",
}: {
  label?: string
  message?: string
  clientMessageId?: string
}) {
  const { sendMessage } = useApp()

  return (
    <button
      type="button"
      onClick={() => {
        void sendMessage(message, { clientMessageId })
      }}
    >
      {label}
    </button>
  )
}

describe("task control envelope parsing", () => {
  it("does not coerce null, boolean, or empty identifiers to integers", () => {
    const nullEnvelope = extractTaskControlEnvelope({
      type: "task_paused",
      timestamp: "2026-05-27T05:00:00Z",
      task_id: null,
      state_version: null,
    } as unknown as TaskControlMessage)
    const coercedEnvelope = extractTaskControlEnvelope({
      type: "task_paused",
      timestamp: "2026-05-27T05:00:00Z",
      task_id: true,
      state_version: "",
    } as unknown as TaskControlMessage)

    expect(nullEnvelope.taskId).toBeUndefined()
    expect(nullEnvelope.stateVersion).toBeUndefined()
    expect(coercedEnvelope.taskId).toBeUndefined()
    expect(coercedEnvelope.stateVersion).toBeUndefined()
  })

  it("accepts positive task IDs and non-negative versions", () => {
    const envelope = extractTaskControlEnvelope({
      type: "task_paused",
      timestamp: "2026-05-27T05:00:00Z",
      task_id: "12",
      state_version: "0",
    } as unknown as TaskControlMessage)

    expect(envelope.taskId).toBe(12)
    expect(envelope.stateVersion).toBe(0)
  })
})

describe("AppProvider websocket message routing", () => {
  beforeEach(() => {
    webSocketOptions.current = null
    webSocketOptions.all = []
    sessionControls = null
    wsHarness.isConnected = true
    wsHarness.connectionPhase = "connected"
    apiRequestMock.mockReset()
    routerPushMock.mockReset()
    sendRawMessageMock.mockReset()
    sendRawMessageMock.mockReturnValue("sent")
    sendChatMessageMock.mockReset()
    sendChatMessageMock.mockResolvedValue({
      client_message_id: "turn-optimistic",
      turn_id: "turn-optimistic",
    })
    localStorage.clear()
    ;(window as typeof window & { clearDuplicateMessageCache?: () => void })
      .clearDuplicateMessageCache?.()
  })

  afterEach(() => {
    cleanup()
    localStorage.clear()
  })

  it.each(["connected", "reconnecting", "lost"])("exposes the socket's connection phase (%s)", (phase) => {
    wsHarness.connectionPhase = phase
    let seen: string | undefined
    function PhaseProbe() { seen = useApp().connectionPhase; return null }
    render(<AppProvider token="token"><PhaseProbe /></AppProvider>)
    expect(seen).toBe(phase)
  })

  it.each([false, true])("clears pending connection callbacks on unmount (history expired: %s)", (expireHistory) => {
    const timeoutSpy = vi.spyOn(globalThis, "setTimeout")
    const clearSpy = vi.spyOn(globalThis, "clearTimeout")
    try {
      const { unmount } = render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
      timeoutSpy.mockClear()
      act(() => { webSocketOptions.current?.onConnect?.(1) })
      expect(screen.getByTestId("history-loading")).toHaveTextContent("true")
      const timers = timeoutSpy.mock.calls.flatMap(([callback, delay], index) =>
        delay === 1000 || delay === 2000
          ? [{ callback: callback as () => void, delay, handle: timeoutSpy.mock.results[index].value }]
          : [],
      )
      expect(timers.map(({ delay }) => delay).sort()).toEqual([1000, 2000])
      const historyTimer = timers.find(({ delay }) => delay === 2000)!
      if (expireHistory) {
        clearTimeout(historyTimer.handle)
        act(() => historyTimer.callback())
        expect(screen.getByTestId("history-loading")).toHaveTextContent("false")
      }
      clearSpy.mockClear()
      unmount()
      for (const timer of timers) {
        if (expireHistory && timer === historyTimer) {
          expect(clearSpy).not.toHaveBeenCalledWith(timer.handle)
        } else {
          expect(clearSpy).toHaveBeenCalledWith(timer.handle)
        }
      }
    } finally {
      cleanup()
      vi.restoreAllMocks()
    }
  })

  it("retains the conversation storage version from task history for child navigation", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    act(() => { webSocketOptions.current?.onMessage?.(taskInfoMessage(1, { conversation_storage_version: 2 })) })
    expect(screen.getByTestId("conversation-storage-version")).toHaveTextContent("2")
  })

  it.each(["failed", "completed", undefined])("preserves DAG end status %s and error for the conversation trace", (status) => {
    render(<AppProvider token="token"><SeedRunningTask /><SessionControlsProbe /></AppProvider>)
    const error = status === "failed" ? "Iteration limit reached" : undefined
    act(() => {
      webSocketOptions.current?.onMessage?.(dagTraceMessage("dag_step_end", 1, {
        step_id: "verify",
        step_name: "Verify remaining data",
        ...(status ? { status } : {}),
        error,
      }))
    })
    const { state } = getSessionControls()
    expect(state.steps.find(step => step.id === "verify")?.status).toBe(status ?? "completed")
    const trace = [
      ...state.traceEvents,
      ...state.messages.flatMap(message => message.traceEvents ?? []),
    ].find(event => event.step_id === "verify")
    expect(trace?.event_type).toBe(status === "failed" ? "dag_step_failed" : "dag_step_end")
    expect((trace?.data as Record<string, unknown>).error).toBe(error)
  })

  it.each(["paused", "waiting_for_user"])("keeps V2 child navigation metadata after partial %s task info", (status) => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    act(() => { webSocketOptions.current?.onMessage?.(taskInfoMessage(1, { conversation_storage_version: 2 })) })
    act(() => { webSocketOptions.current?.onMessage?.(taskInfoMessage(1, { status })) })
    expect(screen.getByTestId("task-status")).toHaveTextContent(status)
    expect(screen.getByTestId("conversation-storage-version")).toHaveTextContent("2")
  })

  it("keeps equal V2 assistant occurrences and reconciles their replay by identity", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (id: string) => act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "trace_event", event_type: "agent_message", event_id: `wire-${id}`,
        task_id: 1, timestamp: "2026-05-27T05:00:00Z",
        data: { message: "same answer", message_id: id, display: "chat", expect_response: false },
      } as never)
    })
    send("execution_message_first")
    send("execution_message_second")
    send("execution_message_first")
    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    expect(messages.map((message: { id: string }) => message.id)).toEqual([
      "execution_message_first", "execution_message_second",
    ])
  })

  it("uses the V2 settled message to update its stream while completion traces stay in the timeline", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: Record<string, unknown>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        task_id: 1, timestamp: "2026-05-27T05:00:00Z", ...message,
      } as never)
    })
    send({ type: "final_answer_start", message_id: "final_answer_v2" })
    send({ type: "final_answer_end", message_id: "final_answer_v2", content: "streamed answer" })
    send({ type: "trace_event", event_type: "task_completion", event_id: "completion", data: {
      display: "timeline", success: true, result: { content: "completion answer", stream_message_id: "final_answer_v2" },
    } })
    send({ type: "trace_event", event_type: "ai_message", event_id: "ai", data: {
      display: "timeline", content: "AI trace answer", stream_message_id: "final_answer_v2",
    } })
    send({ type: "trace_event", event_type: "agent_message", event_id: "execution_message_result", data: {
      display: "chat", message: "settled answer", message_id: "final_answer_v2", expect_response: false,
    } })
    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    expect(messages).toHaveLength(1)
    expect(messages[0]).toMatchObject({ id: "final_answer_v2", content: "settled answer" })
    expect(JSON.parse(screen.getByTestId("trace-events").textContent || "[]")).toEqual(expect.arrayContaining([
      expect.objectContaining({ event_type: "task_completion" }),
      expect.objectContaining({ event_type: "ai_message" }),
    ]))
  })

  it.each([
    { sequence: 13, streamed: true }, { sequence: 14, streamed: true },
    { sequence: 13, streamed: false }, { sequence: 14, streamed: false },
  ])("ignores settled replay $sequence (streamed=$streamed) without consuming the next turn traces", ({ sequence, streamed }) => {
    function PendingTrace() {
      const { dispatch } = useApp()
      return <button onClick={() => {
        dispatch({ type: "ADD_MESSAGE", payload: { id: "next-user", role: "user", content: "next turn", timestamp: "2026-05-27T05:00:01Z" } })
        dispatch({ type: "SET_TRACE_EVENTS", payload: [{ event_id: "pending-tool", event_type: "tool_execution_start", timestamp: "2026-05-27T05:00:00Z", data: { tool_name: "search" } }] })
      }}>Stage trace</button>
    }
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /><PendingTrace /></AppProvider>)
    const send = (message: Record<string, unknown>) => act(() => {
      webSocketOptions.current?.onMessage?.({ task_id: 1, timestamp: "2026-05-27T05:00:00Z", ...message } as never)
    })
    const messageId = streamed ? "final_answer_order" : "execution_message_order"
    if (streamed) {
      send({ type: "final_answer_start", message_id: messageId, execution_sequence: 10 })
      send({ type: "final_answer_end", message_id: messageId, content: "stream", execution_sequence: 12 })
    }
    const settled = (execution_sequence: number, message: string) => send({
      type: "trace_event", event_type: "agent_message", event_id: `answer-${execution_sequence}`,
      execution_sequence, data: { message_id: messageId, message, display: "chat", expect_response: false },
    })
    settled(14, "newest answer")
    fireEvent.click(screen.getByText("Stage trace"))
    const staged = screen.getByTestId("staged-trace-events").textContent
    expect(staged).toContain("pending-tool")
    settled(sequence, "stale answer")
    expect(screen.getByTestId("staged-trace-events").textContent).toBe(staged)
    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    expect(messages).toHaveLength(2)
    expect(messages[0]).toMatchObject({ content: "newest answer" })
    expect(messages[1]).toMatchObject({ id: "next-user", content: "next turn" })
  })

  it("keeps the newest V2 stream content across overlapping live and historical frames", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: Record<string, unknown>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        task_id: 1, timestamp: "2026-05-27T05:00:00Z", ...message,
      } as never)
    })
    send({ type: "stream_resync_required" })
    send({ type: "final_answer_end", message_id: "final_answer_order", content: "complete", execution_sequence: 12 })
    send({ type: "final_answer_start", message_id: "final_answer_order", execution_sequence: 10 })
    send({ type: "final_answer_delta", message_id: "final_answer_order", delta: "late token" })
    let messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    expect(messages[0]).toMatchObject({ content: "complete" })
    expect(JSON.parse(screen.getByTestId("message-statuses").textContent || "[]")).toEqual(["completed"])
    send({ type: "trace_event", event_type: "agent_message", execution_sequence: 14,
      event_id: "execution_message_owner", data: {
        message_id: "final_answer_order", message: "settled with file link", expect_response: false,
      },
    })
    send({ type: "final_answer_end", message_id: "final_answer_order", content: "complete", execution_sequence: 12 })
    send({ type: "final_answer_start", message_id: "final_answer_attempt2", execution_sequence: 16 })
    send({ type: "final_answer_end", message_id: "final_answer_attempt2", content: "second attempt", execution_sequence: 17 })
    messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    expect(messages).toHaveLength(2)
    expect(messages[0]).toMatchObject({ content: "settled with file link" })
    expect(messages[1]).toMatchObject({ content: "second attempt" })
  })

  it("refreshes preserved stream ownership on reconnect without reviving an interrupted attempt", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (status: string) => act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "final_answer_start", message_id: "final_answer_owner", execution_sequence: 10,
        task_id: 1, timestamp: "2026-05-27T05:00:00Z", status,
      } as never)
    })
    send("running")
    act(() => { webSocketOptions.current?.onConnect?.() })
    send("interrupted")
    send("running")
    expect(JSON.parse(screen.getByTestId("message-statuses").textContent || "[]")).toEqual(["interrupted"])
  })

  it.each([
    ["shared live frames", { stream_run_id: "run-1", stream_attempt_id: "attempt-1" }, (sequence: number) => ({ _sequence: sequence })],
    ["sequenced frames", {}, (sequence: number) => ({ execution_sequence: sequence })],
  ])("interrupted start keeps text and a second answer streams in the same run [%s]", (_path, envelope, sequenced) => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    let sequence = 10
    const send = (type: string, data: Record<string, unknown>) => act(() => {
      sequence += 1
      const extra = sequenced(sequence)
      delete (extra as { _sequence?: number })._sequence
      webSocketOptions.current?.onMessage?.({
        type, task_id: 1, timestamp: "2026-05-27T05:00:00Z", ...envelope, ...extra, ...data,
      } as never)
    })
    const bubbles = () => (JSON.parse(screen.getByTestId("messages").textContent || "[]") as
      Array<{ id: string; status: string; content: string }>).map(({ id, status, content }) => ({ id, status, content }))
    send("final_answer_start", { message_id: "final_answer_1" })
    send("final_answer_delta", { message_id: "final_answer_1", delta: "PARTIAL sydney" })
    send("final_answer_start", { message_id: "final_answer_1", status: "interrupted" })
    expect(bubbles()).toEqual([{ id: "final_answer_1", status: "interrupted", content: "PARTIAL sydney" }])

    send("final_answer_start", { message_id: "final_answer_2" })
    send("final_answer_delta", { message_id: "final_answer_2", delta: "NEW mel" })
    expect(bubbles()).toEqual([
      { id: "final_answer_1", status: "interrupted", content: "PARTIAL sydney" },
      { id: "final_answer_2", status: "running", content: "NEW mel" },
    ])
    send("final_answer_end", { message_id: "final_answer_2", content: "NEW melbourne answer" })
    expect(bubbles()).toEqual([
      { id: "final_answer_1", status: "interrupted", content: "PARTIAL sydney" },
      { id: "final_answer_2", status: "completed", content: "NEW melbourne answer" },
    ])
    expect(screen.getByTestId("stream-recovery").textContent).toBe("")
  })

  it("replayed interrupted empty answer keeps its tool steps", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: Record<string, unknown>) => act(() => {
      webSocketOptions.current?.onMessage?.({ task_id: 1, timestamp: "2026-05-27T05:00:00Z", ...message } as never)
    })
    const tool = (eventType: string, eventId: string, sequence: number) => send({
      type: "trace_event", execution_sequence: sequence, step_id: "step-1",
      data: { event_id: eventId, event_type: eventType, data: { tool_name: "search" } },
    })
    const staged = () => JSON.parse(screen.getByTestId("staged-trace-events").textContent || "[]") as string[]
    tool("tool_execution_start", "tool-start", 11)
    tool("tool_execution_end", "tool-end", 12)
    expect(staged()).toEqual([expect.stringMatching(/^trace-tool-start-/), expect.stringMatching(/^trace-tool-end-/)])

    send({ type: "final_answer_start", message_id: "final_answer_1", status: "interrupted", execution_sequence: 13 })
    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    expect(messages).toHaveLength(1)
    expect(messages[0]).toMatchObject({ id: "final_answer_1", status: "interrupted", content: "" })
    expect(staged()).toEqual([])
    expect(JSON.parse(screen.getByTestId("trace-events").textContent || "[]").map(
      (event: { event_type: string }) => event.event_type,
    )).toEqual(["tool_execution_start", "tool_execution_end"])
  })

  it("continues the current V2 attempt after an older history terminal arrives", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: Record<string, unknown>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        task_id: 1, timestamp: "2026-05-27T05:00:00Z", ...message,
      } as never)
    })
    send({ type: "final_answer_start", message_id: "final_answer_current", execution_sequence: 16, stream_run_id: "run" })
    send({ type: "final_answer_end", message_id: "final_answer_old", execution_sequence: 12, content: "old answer" })
    send({ type: "final_answer_delta", message_id: "final_answer_current", stream_run_id: "run", delta: "current prefix" })
    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    expect(messages.find((message: { id: string }) => message.id === "final_answer_current").content).toBe("current prefix")
    expect(messages.find((message: { id: string }) => message.id === "final_answer_old").content).toBe("old answer")
    send({ type: "final_answer_end", message_id: "final_answer_current", execution_sequence: 17, content: "current full" })
    send({ type: "final_answer_delta", message_id: "final_answer_missing_start", stream_run_id: "run", delta: "missing prefix suffix" })
    expect(screen.getByTestId("messages").textContent).not.toContain("missing prefix suffix")
    expect(screen.getByTestId("stream-recovery").textContent).toBe("1")
    send({ type: "final_answer_end", message_id: "final_answer_missing_start", execution_sequence: 20, content: "recovered full answer" })
    expect(screen.getByTestId("messages").textContent).toContain("recovered full answer")
    expect(screen.getByTestId("stream-recovery").textContent).toBe("")
  })

  it.each([
    ["a reconnect to the same task", (send: (m: Record<string, unknown>) => void) => {
      act(() => { webSocketOptions.current?.onConnect?.() })
    }],
    ["any other transcript clear", (send: (m: Record<string, unknown>) => void, clear: () => void) => {
      clear()
    }],
  ])("replays the answer bubble after %s", (_label, clearTranscript) => {
    let appDispatch: ((action: { type: string }) => void) | null = null
    function DispatchProbe() {
      appDispatch = useApp().dispatch as never
      return null
    }
    render(<AppProvider token="token"><SeedRunningTask /><DispatchProbe /><StateProbe /></AppProvider>)
    const raw = (message: Record<string, unknown>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        task_id: 1, timestamp: "2026-05-27T05:00:00Z", ...message,
      } as never)
    })
    // A turn whose final answer never opened a stream carries no
    // stream_message_id, so its replay has only content-identity to match on.
    const aiMessage = {
      type: "trace_event", event_type: "ai_message", stream_run_id: "run-1", stream_attempt_id: "a1",
      data: { event_id: "answer-1", data: { status: "completed", content: "PROD ANSWER", pattern: "react", execution_id: "x1" } },
    }
    act(() => { webSocketOptions.current?.onConnect?.() })
    raw({ type: "task_started", run_id: "run-1", state_version: 1, status: "running", control_state: "running" })
    raw(aiMessage)
    expect(screen.getByTestId("messages").textContent).toContain("PROD ANSWER")

    act(() => {
      clearTranscript(raw, () => appDispatch?.({ type: "CLEAR_MESSAGES" }))
    })
    expect(screen.getByTestId("messages").textContent).not.toContain("PROD ANSWER")

    raw(aiMessage)
    raw({ type: "trace_event", event_type: "historical_data_complete", data: { event_id: "h-done", data: {} } })
    expect(screen.getByTestId("messages").textContent).toContain("PROD ANSWER")
  })

  it.each([false, true])("rejects an initial shared delta and accepts a complete replacement (wrapped=%s)", (wrapped) => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (eventType: string, data: Record<string, unknown>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        task_id: 1, timestamp: "2026-05-27T05:00:00Z",
        stream_run_id: "run-1", stream_attempt_id: "attempt-1",
        ...(wrapped ? { type: "trace_event", event_type: eventType, data: { data } } : { type: eventType, data }),
      })
    })
    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_started", task_id: 1, run_id: "run-1", state_version: 1,
        status: "running", control_state: "running", timestamp: "2026-05-27T05:00:00Z",
      })
    })
    // Joining a known active run can deliver a delta before either start or snapshot.
    send("final_answer_delta", { message_id: "final_answer_1", delta: "WRONG SUFFIX" })
    expect(screen.getByTestId("messages").textContent).not.toContain("WRONG SUFFIX")
    expect(screen.getByTestId("stream-recovery").textContent).toBe("1")
    send("final_answer_delta", { message_id: "final_answer_1", delta: "MORE SUFFIX" })
    expect(screen.getByTestId("messages").textContent).not.toContain("MORE SUFFIX")
    send("final_answer_end", { message_id: "final_answer_1", content: "complete answer" })
    expect(screen.getByTestId("messages").textContent).toContain("complete answer")
    expect(screen.getByTestId("stream-recovery").textContent).toBe("")
    send("final_answer_delta", { message_id: "final_answer_1", delta: "LATE SUFFIX" })
    expect(screen.getByTestId("messages").textContent).not.toContain("LATE SUFFIX")
  })

  it.each([false, true])("handles task completion after a shared answer ends (wrapped=%s)", (wrapped) => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: Partial<TestWebSocketMessage> & Record<string, unknown>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_started", task_id: 1, timestamp: "2026-05-27T05:00:02Z",
        stream_run_id: "run-1", stream_attempt_id: "attempt-1", ...message,
      })
    })
    send({ run_id: "run-1", state_version: 1, status: "running", control_state: "running" })
    send({ type: "trace_event", data: {
      event_id: "dag-before-answer", event_type: "dag_execution",
      data: { phase: "executing", turn_id: "run-1" },
    } })
    expect(screen.getByTestId("dag-phase").textContent).toBe("executing")
    const answerFrame = (eventType: string, data: Record<string, unknown>) => send(
      wrapped ? { type: "trace_event", event_type: eventType, data: { data } } : { type: eventType, data },
    )
    answerFrame("final_answer_start", { message_id: "final_answer_1" })
    answerFrame("final_answer_end", { message_id: "final_answer_1", content: "complete answer" })
    const previousUpdate = screen.getByTestId("last-task-update").textContent
    send({ type: "task_completed", run_id: "run-1", state_version: 2,
      control_state: "completed", task: { id: 1, status: "completed" }, success: true,
    })
    expect(screen.getByTestId("task-status").textContent).toBe("completed")
    expect(screen.getByTestId("processing").textContent).toBe("false")
    expect(screen.getByTestId("dag-phase").textContent).toBe("completed")
    expect(screen.getByTestId("task-dag-terminated-at").textContent).not.toBe("")
    expect(screen.getByTestId("last-task-update").textContent).not.toBe(previousUpdate)
    answerFrame("final_answer_delta", { message_id: "final_answer_1", delta: "LATE SUFFIX" })
    expect(screen.getByTestId("messages").textContent).toContain("complete answer")
    expect(screen.getByTestId("messages").textContent).not.toContain("LATE SUFFIX")
    expect(screen.getByTestId("stream-recovery").textContent).toBe("")
  })

  it.each([false, true])("keeps recovery after a completed answer receives a late start (wrapped=%s)", (wrapped) => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: Partial<TestWebSocketMessage> & Record<string, unknown>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_started", task_id: 1, timestamp: "2026-05-27T05:00:02Z", ...message,
      })
    })
    const answerFrame = (type: string, data: Record<string, unknown>) => send({
      stream_run_id: "run-1", stream_attempt_id: "attempt-1",
      ...(wrapped ? { type: "trace_event", event_type: type, data: { data } } : { type, data }),
    })
    send({ run_id: "run-1", state_version: 1, status: "running", control_state: "running" })
    answerFrame("final_answer_start", { message_id: "final_answer_1" })
    answerFrame("final_answer_end", { message_id: "final_answer_1", content: "richer live answer" })
    const snapshot = {
      type: "task_stream_snapshot", run_id: "run-1", state_version: 2,
      status: "completed", control_state: "completed",
      data: { output: "durable answer", lease_attempt_id: "attempt-1" },
    }
    // Healthy completed output keeps its richer live presentation.
    send(snapshot)
    expect(screen.getByTestId("messages").textContent).toContain("richer live answer")
    send({ type: "stream_unavailable" })
    expect(screen.getByTestId("stream-recovery").textContent).toBe("1")
    answerFrame("final_answer_start", { message_id: "final_answer_1" })
    expect(screen.getByTestId("stream-recovery").textContent).toBe("1")
    answerFrame("final_answer_delta", { message_id: "final_answer_1", delta: "LATE SUFFIX" })
    expect(screen.getByTestId("messages").textContent).not.toContain("LATE SUFFIX")
    // An interruption lets durable output replace even an already-complete result.
    send(snapshot)
    expect(screen.getByTestId("messages").textContent).toContain("durable answer")
    expect(screen.getByTestId("messages").textContent).not.toContain("richer live answer")
    expect(screen.getByTestId("stream-recovery").textContent).toBe("")
  })

  it("resumes shared deltas when a start establishes the missing prefix", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (type: string, data: Record<string, unknown>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        type, task_id: 1, timestamp: "2026-05-27T05:00:00Z",
        stream_run_id: "run-1", stream_attempt_id: "attempt-1", data,
      })
    })
    send("final_answer_delta", { message_id: "final_answer_1", delta: "WRONG SUFFIX" })
    send("final_answer_start", { message_id: "final_answer_1" })
    send("final_answer_delta", { message_id: "final_answer_1", delta: "answer from its beginning" })
    expect(screen.getByTestId("messages").textContent).toContain("answer from its beginning")
    expect(screen.getByTestId("messages").textContent).not.toContain("WRONG SUFFIX")
    expect(screen.getByTestId("stream-recovery").textContent).toBe("")
  })

  it("streams a new answer whose prefix arrives after an active snapshot", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: Partial<TestWebSocketMessage>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_stream_snapshot", task_id: 1,
        timestamp: "2026-05-27T05:00:00Z", ...message,
      })
    })
    send({ run_id: "run-1", state_version: 1, control_state: "running", status: "running", data: {} })
    send({ type: "final_answer_start", stream_run_id: "run-1", data: { message_id: "final_answer_1" } })
    send({ type: "final_answer_delta", stream_run_id: "run-1", data: { message_id: "final_answer_1", delta: "first visible answer" } })
    expect(screen.getByTestId("messages").textContent).toContain("first visible answer")
    send({ type: "task_started", stream_run_id: "run-2", run_id: "run-2", state_version: 2, status: "running", control_state: "running" })
    send({ type: "final_answer_start", stream_run_id: "run-2", data: { message_id: "final_answer_2" } })
    send({ type: "final_answer_delta", stream_run_id: "run-2", data: { message_id: "final_answer_2", delta: "second visible answer" } })
    expect(screen.getByTestId("messages").textContent).toContain("second visible answer")
  })

  it("does not flag recovery for a running task that simply hasn't started streaming yet", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: Partial<TestWebSocketMessage>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_stream_snapshot", task_id: 1,
        timestamp: "2026-05-27T05:00:00Z", ...message,
      })
    })
    // The periodic reconciliation snapshot fires every few seconds for every
    // connected task regardless of stream health. A task still planning or
    // calling tools is legitimately "running" with no final-answer prefix
    // seen yet - several such pings in a row must not trip the recovery
    // banner, since nothing has actually been missed.
    send({ run_id: "run-1", state_version: 1, control_state: "running", status: "running", data: {} })
    expect(screen.getByTestId("stream-recovery").textContent).toBe("")
    send({ run_id: "run-1", state_version: 2, control_state: "running", status: "running", data: {} })
    expect(screen.getByTestId("stream-recovery").textContent).toBe("")
    send({ type: "final_answer_start", stream_run_id: "run-1", data: { message_id: "final_answer_1" } })
    send({ type: "final_answer_delta", stream_run_id: "run-1", data: { message_id: "final_answer_1", delta: "on time answer" } })
    expect(screen.getByTestId("messages").textContent).toContain("on time answer")
    expect(screen.getByTestId("stream-recovery").textContent).toBe("")
  })

  it("clears recovery once a new run's snapshot supersedes an interrupted one", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: Partial<TestWebSocketMessage>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_stream_snapshot", task_id: 1,
        timestamp: "2026-05-27T05:00:00Z", ...message,
      })
    })
    send({ run_id: "run-1", state_version: 1, control_state: "running", status: "running", data: {} })
    send({ type: "stream_unavailable" })
    expect(screen.getByTestId("stream-recovery").textContent).toBe("1")
    // A brand-new run cannot have inherited the previous run's interruption -
    // its very first snapshot must not carry the stale flag forward.
    send({ run_id: "run-2", state_version: 2, control_state: "running", status: "running", data: {} })
    expect(screen.getByTestId("stream-recovery").textContent).toBe("")
  })

  it("keeps recovery when the first-ever snapshot for a run arrives after an interruption with no run known yet", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: Partial<TestWebSocketMessage>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_stream_snapshot", task_id: 1,
        timestamp: "2026-05-27T05:00:00Z", ...message,
      })
    })
    // An explicit resync signal can arrive before this stream has ever seen
    // a snapshot, so stream.runId is still undefined here.
    send({ type: "stream_unavailable" })
    expect(screen.getByTestId("stream-recovery").textContent).toBe("1")
    // The first-ever snapshot for the CURRENT run is an undefined -> defined
    // transition, not a run change - it must not silently clear the
    // still-unresolved interruption before any real recovery happened.
    send({ run_id: "run-1", state_version: 1, control_state: "running", status: "running", data: {} })
    expect(screen.getByTestId("stream-recovery").textContent).toBe("1")
  })

  it("keeps recovery when a pending task's null run id transitions to its first real run", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: Partial<TestWebSocketMessage>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_stream_snapshot", task_id: 1,
        timestamp: "2026-05-27T05:00:00Z", ...message,
      })
    })
    // extractTaskControlEnvelope only resolves a literal `null` run id
    // through its innermost fallback (data.data.run_id) - a flat top-level
    // `run_id: null`, the shape a real pending-task snapshot actually sends,
    // collapses to `undefined` through the `??` chain instead. Exercise the
    // guard against an actual `null`, which stream.runId's `string | null`
    // type allows for.
    send({ state_version: 1, control_state: "idle", status: "pending", data: { data: { run_id: null } } })
    send({ type: "stream_unavailable" })
    expect(screen.getByTestId("stream-recovery").textContent).toBe("1")
    // A known-null run transitioning to the task's first real run is not a
    // change between two known runs - it must not silently clear the
    // still-unresolved interruption before anything confirms recovery.
    send({ run_id: "run-1", state_version: 2, control_state: "running", status: "running", data: {} })
    expect(screen.getByTestId("stream-recovery").textContent).toBe("1")
  })

  describe("a new run announced by task_started", () => {
    const runFrame = (eventType: string, runId: string, text: string) => {
      const data = eventType === "user_message"
        ? { message: text, turn_id: `turn-${runId}` }
        : eventType === "ai_message"
          ? { status: "completed", content: text, pattern: "react", execution_id: `x-${runId}` }
          : { success: true, result: { output: text, meta_marker: text } }
      return {
        type: "trace_event", event_type: eventType, stream_run_id: runId,
        data: { event_id: `${eventType}-${runId}`, data },
      }
    }
    const setup = () => {
      render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
      const send = (message: Record<string, unknown>) => act(() => {
        webSocketOptions.current?.onMessage?.({
          task_id: 1, timestamp: "2026-05-27T05:00:00Z", ...message,
        } as never)
      })
      send({ type: "task_started", run_id: "run-a", state_version: 1, status: "running", control_state: "running" })
      send({ type: "task_completed", run_id: "run-a", state_version: 2, status: "completed",
        control_state: "completed", task: { id: 1, status: "completed" }, success: true })
      return send
    }

    it.each(["user_message", "ai_message", "task_completion"])(
      "processes a later run's %s event after its task_started",
      (eventType) => {
        const send = setup()
        // task_started carries no stream_run_id (the lease context binds later).
        send({ type: "task_started", run_id: "run-b", state_version: 3, status: "running", control_state: "running" })
        expect(screen.getByTestId("task-status").textContent).toBe("running")
        send(runFrame(eventType, "run-b", "RUN B TEXT"))
        // A completion renders as non-string content, so assert a bubble exists.
        const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
        expect(messages.length).toBeGreaterThan(0)
        if (eventType !== "task_completion") {
          expect(JSON.stringify(messages)).toContain("RUN B TEXT")
        }
      },
    )

    it("drops the later run's events when no task_started announced it", () => {
      const send = setup()
      send(runFrame("ai_message", "run-b", "UNANNOUNCED"))
      expect(screen.getByTestId("messages").textContent).toBe("[]")
    })

    it("still drops a late event of the previous run", () => {
      const send = setup()
      send({ type: "task_started", run_id: "run-b", state_version: 3, status: "running", control_state: "running" })
      send(runFrame("ai_message", "run-a", "LATE RUN A"))
      expect(screen.getByTestId("messages").textContent).not.toContain("LATE RUN A")
    })
  })

  it("reconciles a gapped shared stream without appending later deltas or accepting an old run", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: Partial<TestWebSocketMessage>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_stream_snapshot", task_id: 1,
        timestamp: "2026-05-27T05:00:00Z", ...message,
      })
    })
    send({ type: "task_started", run_id: "run-2", state_version: 2, control_state: "running", status: "running" })
    send({ type: "final_answer_start", stream_run_id: "run-2", data: { message_id: "final_answer_2" } })
    send({ type: "final_answer_delta", stream_run_id: "run-2", data: { message_id: "final_answer_2", delta: "prefix" } })
    expect(screen.getByTestId("messages").textContent).toContain("prefix")
    send({ type: "stream_unavailable" })
    send({ type: "final_answer_delta", stream_run_id: "run-2", data: { message_id: "final_answer_2", delta: "WRONG SUFFIX" } })
    expect(screen.getByTestId("messages").textContent).not.toContain("WRONG SUFFIX")
    send({ run_id: "run-1", state_version: 1, status: "completed", control_state: "completed", data: { output: "OLD RESULT" } })
    expect(screen.getByTestId("messages").textContent).not.toContain("OLD RESULT")
    send({ run_id: "run-2", state_version: 3, status: "completed", control_state: "completed", data: { output: "complete persisted result" } })
    expect(screen.getByTestId("messages").textContent).toContain("complete persisted result")
    expect(screen.getByTestId("messages").textContent).not.toContain("prefix")
    send({ type: "final_answer_delta", stream_run_id: "run-2", data: { message_id: "final_answer_2", delta: "LATE" } })
    expect(screen.getByTestId("messages").textContent).not.toContain("LATE")
  })

  it("routes historical assistant transcript rows to chat and progress events to trace", async () => {
    render(
      <AppProvider token="token">
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:00Z",
        data: {
          event_id: "chat-message-1",
          event_type: "agent_message",
          data: {
            message: "Final answer",
            content: "Final answer",
            role: "assistant",
            expect_response: false,
          },
        },
      })
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "Final answer"
      )
    })
    expect(screen.getByTestId("trace-events").textContent).not.toContain(
      "Final answer"
    )

    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:01Z",
        data: {
          event_id: "progress-1",
          event_type: "agent_progress",
          step_id: "react",
          data: {
            message: "Searching",
            display: "timeline",
          },
        },
      })
    })

    await waitFor(() => {
      expect(screen.getByTestId("trace-events").textContent).toContain(
        "agent_progress"
      )
    })
    expect(screen.getByTestId("messages").textContent).not.toContain("Searching")
  })

  it("preserves workforce delegation event types for agent execution links", async () => {
    render(
      <AppProvider token="token">
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:02Z",
        data: {
          event_id: "delegation-1",
          event_type: "workforce_delegation_start",
          data: {
            worker_task_id: "agent_20_564c4340",
            agent_name: "Editor Agent",
          },
        },
      })
    })

    await waitFor(() => {
      expect(screen.getByTestId("trace-events").textContent).toContain(
        "workforce_delegation_start"
      )
    })
  })

  it("keeps delegated child prompts and answers out of the parent chat", async () => {
    render(
      <AppProvider token="token">
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    for (const [eventType, content] of [
      ["user_message", "Delegated task instructions"],
      ["agent_message", "Child Agent clarification"],
      ["ai_message", "Child Agent final answer"],
    ] as const) {
      act(() => {
        onMessage?.({
          type: "trace_event",
          timestamp: "2026-05-27T05:00:03Z",
          data: {
            event_id: `child-${eventType}`,
            event_type: eventType,
            data: {
              source: "xagent-agent-tool-child",
              worker_task_id: "agent_20_run",
              message: content,
              content,
              role: eventType === "user_message" ? "user" : "assistant",
              display: "chat",
            },
          },
        })
      })
    }

    await waitFor(() => {
      const traceText = screen.getByTestId("trace-events").textContent || ""
      expect(traceText).toContain("user_message")
      expect(traceText).toContain("agent_message")
      expect(traceText).toContain("ai_message")
    })
    const messageText = screen.getByTestId("messages").textContent || ""
    expect(messageText).not.toContain("Delegated task instructions")
    expect(messageText).not.toContain("Child Agent clarification")
    expect(messageText).not.toContain("Child Agent final answer")
  })

  it("deduplicates the same user turn when history is replayed after reconnect", async () => {
    render(
      <AppProvider token="token">
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()
    const userTurn = {
      type: "trace_event",
      timestamp: "2026-05-27T05:00:00Z",
      data: {
        event_id: "user-event-1",
        event_type: "user_message",
        data: {
          message: "Repeated after reconnect",
          turn_id: "turn-1",
        },
      },
    }

    act(() => {
      onMessage?.(userTurn)
    })
    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "Repeated after reconnect"
      )
    })

    // A hot reload can reset the old content cache before the socket replays
    // the same persisted turn.
    act(() => {
      ;(window as typeof window & { clearDuplicateMessageCache?: () => void })
        .clearDuplicateMessageCache?.()
      onMessage?.(userTurn)
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ content: string }>
      expect(messages.filter(message => message.content === "Repeated after reconnect"))
        .toHaveLength(1)
    })
  })

  it("collapses one assistant question replayed after a reconnect", async () => {
    render(
      <AppProvider token="token">
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()
    const interactions = [{ type: "confirm", label: "Proceed?" }]

    // Live delivery: the raw prompt, carrying the form.
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:00Z",
        data: {
          event_id: "question-1",
          event_type: "agent_message",
          data: {
            message: "Round 1: please confirm",
            expect_response: true,
            request_id: "req-1",
            metadata: { interactions },
          },
        },
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "Round 1: please confirm"
      )
    })

    // Reconnect replay: same question, same event identity, but the
    // transcript copy has the rendered interaction list appended, so no
    // content comparison could pair the two.
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:05Z",
        data: {
          event_id: "question-1",
          event_type: "agent_message",
          data: {
            message:
              "Round 1: please confirm\n\nPlease answer the following questions:\n- Proceed?",
            role: "assistant",
            source: "chat_history",
            display: "chat",
            expect_response: false,
            visible: true,
            metadata: { interactions },
          },
        },
      })
    })

    // A second reconnect replays it again. The issue reported three copies on
    // screen at this point; the widget session page never clears messages on
    // reconnect, so nothing but identity stops them accumulating.
    act(() => {
      ;(window as typeof window & { clearDuplicateMessageCache?: () => void })
        .clearDuplicateMessageCache?.()
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:09Z",
        data: {
          event_id: "question-1",
          event_type: "agent_message",
          data: {
            message:
              "Round 1: please confirm\n\nPlease answer the following questions:\n- Proceed?",
            role: "assistant",
            source: "chat_history",
            display: "chat",
            expect_response: false,
            visible: true,
            metadata: { interactions },
          },
        },
      })
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ id: string; role: string; content: string }>
      const assistant = messages.filter(message => message.role === "assistant")
      expect(assistant).toHaveLength(1)
      expect(assistant[0].id).toBe("msg-agent-event-question-1")
      expect(assistant[0].content).toBe("Round 1: please confirm")
    })
  })

  it.each([
    ["task_failure", "failed"],
    [undefined, "running"],
  ])("marks a legacy chat_history row failed only for task_failure provenance (%s)", async (messageType, expectedStatus) => {
    render(
      <AppProvider token="token">
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:00Z",
        data: {
          event_id: "chat_message_7",
          event_type: "agent_message",
          data: {
            message: "Task execution failed.",
            content: "Task execution failed.",
            role: "assistant",
            source: "chat_history",
            display: "chat",
            expect_response: false,
            visible: true,
            ...(messageType ? { message_type: messageType } : {}),
          },
        },
      })
    })

    await waitFor(() => {
      expect(JSON.parse(screen.getByTestId("message-statuses").textContent || "[]"))
        .toEqual([expectedStatus])
    })
  })

  it.each([
    "Round 1: please confirm",
    "Round 1: please confirm\n\nPlease answer the following questions:\n- Proceed?",
  ])("does not re-print the question when replay is followed by the waiting re-assert (%#)", async (transcriptText) => {
    // After the snapshot, the server re-asserts WAITING_FOR_USER with the
    // same public display text as the replayed row. Both the clean projection
    // and older servers' expanded transcript must yield only one bubble.
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })
    const interactions = [{ type: "confirm", label: "Proceed?" }]

    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:00Z",
        data: {
          event_id: "question-1",
          event_type: "agent_message",
          data: {
            message: transcriptText,
            role: "assistant",
            source: "chat_history",
            display: "chat",
            expect_response: false,
            visible: true,
            metadata: { interactions },
          },
        },
      })
      onMessage?.({
        type: "task_waiting_for_user",
        timestamp: "2026-05-27T05:00:01Z",
        question: transcriptText,
        message: transcriptText,
        interactions,
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("waiting_for_user")
    })
    const messages = JSON.parse(
      screen.getByTestId("messages").textContent || "[]"
    ) as Array<{ role: string; content: string }>
    expect(messages.filter(message => message.role === "assistant")).toHaveLength(1)
  })

  it("keeps two rounds that ask the same question verbatim", async () => {
    render(
      <AppProvider token="token">
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:00Z",
        data: {
          event_id: "question-1",
          event_type: "agent_message",
          data: {
            message: "Please confirm",
            expect_response: true,
            request_id: "req-1",
          },
        },
      })
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:01Z",
        data: {
          event_id: "question-2",
          event_type: "agent_message",
          data: {
            message: "Please confirm",
            expect_response: true,
            request_id: "req-2",
          },
        },
      })
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ id: string; role: string; content: string }>
      expect(messages.filter(message => message.content === "Please confirm"))
        .toHaveLength(2)
    })
  })

  it("keeps identical text from distinct user turns", async () => {
    render(
      <AppProvider token="token">
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:00Z",
        data: {
          event_id: "user-event-1",
          event_type: "user_message",
          data: { message: "Send it again", turn_id: "turn-1" },
        },
      })
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:01Z",
        data: {
          event_id: "user-event-2",
          event_type: "user_message",
          data: { message: "Send it again", turn_id: "turn-2" },
        },
      })
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ content: string }>
      expect(messages.filter(message => message.content === "Send it again"))
        .toHaveLength(2)
    })
  })

  it("reconciles an optimistic send with its persisted user turn", async () => {
    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <SendMessageProbe />
        <StateProbe />
      </AppProvider>
    )

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })

    fireEvent.click(screen.getByRole("button", { name: "Send message" }))

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ content: string; isOptimistic?: boolean }>
      expect(messages).toEqual([
        expect.objectContaining({
          content: "Optimistic round trip",
          isOptimistic: true,
        }),
      ])
    })

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:02Z",
        data: {
          event_id: "user-event-optimistic",
          event_type: "user_message",
          data: {
            message: "Optimistic round trip",
            turn_id: "turn-optimistic",
          },
        },
      })
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ content: string; isOptimistic?: boolean }>
      expect(messages).toEqual([
        expect.objectContaining({
          content: "Optimistic round trip",
          isOptimistic: false,
        }),
      ])
    })
  })

  it("never stores a user turn the server marks display none, live or on history replay", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (event_id: string, data: Record<string, unknown>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "trace_event", task_id: 1, timestamp: "2026-05-27T05:00:00Z",
        data: { event_id, event_type: "user_message", data },
      } as never)
    })
    send("u1", { message: "Check the customer data", turn_id: "t1" })
    // Live, then the same turn again as a history replay.
    const hidden = { message: "[connector settled]", metadata: { display: "none", kind: "connector_settled", interaction_id: "i-1" } }
    send("u2", { ...hidden, turn_id: "t2" })
    send("u2", { ...hidden, turn_id: "t2", source: "chat_history" })
    // Only the literal "none" hides; the old hidden flag does not.
    send("u3", { message: "visible", turn_id: "t3", metadata: { display: "chat", hidden: true } })
    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    expect(messages.map((m: { content: string }) => m.content)).toEqual(["Check the customer data", "visible"])
  })

  it("turns a result_card agent_message into an assistant message carrying the card", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const card = {
      title: "Query · top customers by revenue",
      source: { name: "Azure Cosmos DB", app_id: "cosmos", logo: { mark: "◎", bg: "#0078D4", fg: "#fff", icon_url: null } },
      items: ["Contoso Ltd · $182,400"], footnote: "1 of 1,284 customers", created_at: "2026-11-17T06:00:00Z",
    }
    const send = (event_id: string) => act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "trace_event", event_type: "agent_message", event_id, task_id: 1, timestamp: "2026-05-27T05:00:00Z",
        data: {
          message: card.title, display: "chat", message_type: "result_card", expect_response: false,
          metadata: { display: "result_card", result_card: card },
        },
      } as never)
    })
    // Two cards with the same title are two messages; a replay of one is not a third.
    send("rc-1")
    send("rc-2")
    send("rc-1")
    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    expect(messages).toHaveLength(2)
    expect(messages[0]).toMatchObject({ role: "assistant", content: card.title, isResult: true })
    expect(messages[0].resultCard).toMatchObject({ title: card.title, items: card.items, footnote: card.footnote })
    expect(messages[0].resultCard.source.name).toBe("Azure Cosmos DB")
  })

  it("keeps a second user turn whose text repeats an unreconciled optimistic turn", async () => {
    // Two replies to the same fixed-string form: same text, different turns.
    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <SendMessageProbe
          label="Send repeated turn"
          message="Confirmed"
          clientMessageId="turn-first"
        />
        <StateProbe />
      </AppProvider>
    )

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })

    // The first turn's live user_message never arrives - a run refused before
    // it starts emits none (see sendMessage's own note on the quota gate) -
    // so its bubble stays optimistic and remains a merge candidate.
    fireEvent.click(screen.getByRole("button", { name: "Send repeated turn" }))

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ content: string; isOptimistic?: boolean }>
      expect(messages).toEqual([
        expect.objectContaining({ content: "Confirmed", isOptimistic: true }),
      ])
    })

    // Inside USER_MESSAGE_REPLACE_WINDOW_MS of the optimistic bubble, which
    // is what makes the two turns candidates for a content merge at all.
    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "trace_event",
        timestamp: new Date().toISOString(),
        data: {
          event_id: "user-event-second",
          event_type: "user_message",
          data: { message: "Confirmed", turn_id: "turn-second" },
        },
      })
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ id: string; content: string; isOptimistic?: boolean }>
      expect(messages).toEqual([
        expect.objectContaining({
          id: "msg-user-turn-turn-first",
          content: "Confirmed",
          isOptimistic: true,
        }),
        expect.objectContaining({
          id: "msg-user-turn-turn-second",
          content: "Confirmed",
          isOptimistic: false,
        }),
      ])
    })
  })

  it("keeps two optimistic sends that repeat the same text", async () => {
    // Both ids come from a client_message_id, so neither has been near the wire.
    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <SendMessageProbe
          label="Send first"
          message="Confirmed"
          clientMessageId="turn-first"
        />
        <SendMessageProbe
          label="Send second"
          message="Confirmed"
          clientMessageId="turn-second"
        />
        <StateProbe />
      </AppProvider>
    )

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })

    fireEvent.click(screen.getByRole("button", { name: "Send first" }))
    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<unknown>
      expect(messages).toHaveLength(1)
    })
    fireEvent.click(screen.getByRole("button", { name: "Send second" }))

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ id: string; isOptimistic?: boolean }>
      expect(messages).toEqual([
        expect.objectContaining({
          id: "msg-user-turn-turn-first",
          content: "Confirmed",
          isOptimistic: true,
        }),
        expect.objectContaining({
          id: "msg-user-turn-turn-second",
          content: "Confirmed",
          isOptimistic: true,
        }),
      ])
    })
  })

  it("renders both repeated clarification replies on a Session transport", async () => {
    // The incident surface: history is "none", so a collapsed turn never returns.
    const transport = makeSessionTransport()
    render(
      <AppProvider token="token" transport={transport}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )

    act(() => webSocketOptions.current?.onConnect?.())
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(1))
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-id").textContent).toBe("1")
    })

    // First reply: its live user_message never arrives, so the bubble stays
    // optimistic and remains a merge candidate.
    await act(async () => {
      await getSessionControls().sendMessage("Confirmed", {
        clientMessageId: "session-turn-1",
      })
    })

    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "trace_event",
        timestamp: new Date().toISOString(),
        task_id: 1,
        data: {
          event_id: "session-user-event-2",
          event_type: "user_message",
          data: { message: "Confirmed", turn_id: "session-turn-2" },
        },
      })
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ id: string; content: string; isOptimistic?: boolean }>
      expect(messages).toEqual([
        expect.objectContaining({
          id: "msg-user-turn-session-turn-1",
          content: "Confirmed",
          isOptimistic: true,
        }),
        expect.objectContaining({
          id: "msg-user-turn-session-turn-2",
          content: "Confirmed",
          isOptimistic: false,
        }),
      ])
    })
  })

  it("shows one turn twice when its persisted id disagrees with the sender's", async () => {
    // The accepted cost of reconciling by identity alone; see the commit.
    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <SendMessageProbe
          label="Send repeated turn"
          message="Confirmed"
          clientMessageId="turn-first"
        />
        <StateProbe />
      </AppProvider>
    )

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })

    fireEvent.click(screen.getByRole("button", { name: "Send repeated turn" }))
    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<unknown>
      expect(messages).toHaveLength(1)
    })

    // Same turn, server-minted id.
    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "trace_event",
        timestamp: new Date().toISOString(),
        data: {
          event_id: "user-event-server-minted",
          event_type: "user_message",
          data: { message: "Confirmed", turn_id: "server-minted-uuid" },
        },
      })
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ id: string }>
      expect(messages).toEqual([
        expect.objectContaining({ id: "msg-user-turn-turn-first" }),
        expect.objectContaining({ id: "msg-user-turn-server-minted-uuid" }),
      ])
    })
  })

  it("keeps a repeated turn identified only by event_id", async () => {
    // The msg-user-event- half of the identity test: a row whose turn_id is
    // NULL replays carrying only an event_id, and is still its own turn.
    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <SendMessageProbe
          label="Send repeated turn"
          message="Confirmed"
          clientMessageId="turn-first"
        />
        <StateProbe />
      </AppProvider>
    )

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })

    fireEvent.click(screen.getByRole("button", { name: "Send repeated turn" }))
    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<unknown>
      expect(messages).toHaveLength(1)
    })

    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "trace_event",
        timestamp: new Date().toISOString(),
        data: {
          event_id: "user-event-no-turn",
          event_type: "user_message",
          data: { message: "Confirmed" },
        },
      })
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ id: string; isOptimistic?: boolean }>
      expect(messages).toEqual([
        expect.objectContaining({
          id: "msg-user-turn-turn-first",
          isOptimistic: true,
        }),
        expect.objectContaining({
          id: "msg-user-event-user-event-no-turn",
          isOptimistic: false,
        }),
      ])
    })
  })

  it("does not let blank client message ids collide into one bubble", async () => {
    // `config` is untyped, so a blank id would otherwise mint a bare
    // `msg-user-turn-` that every other blank-id turn reconciles onto.
    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <SendMessageProbe label="Send blank one" message="First" clientMessageId="  " />
        <SendMessageProbe label="Send blank two" message="Second" clientMessageId="  " />
        <StateProbe />
      </AppProvider>
    )

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })

    fireEvent.click(screen.getByRole("button", { name: "Send blank one" }))
    fireEvent.click(screen.getByRole("button", { name: "Send blank two" }))

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ id: string; content: string }>
      expect(messages.map((message) => message.content)).toEqual(["First", "Second"])
      expect(messages[0].id).not.toBe(messages[1].id)
      expect(messages.some((message) => message.id === "msg-user-turn-")).toBe(false)
    })
  })

  it("still reconciles a repeated user turn that carries no stable identity", async () => {
    // No turn_id and no event_id: text is the only reconciliation available.
    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <SendMessageProbe
          label="Send repeated turn"
          message="Confirmed"
          clientMessageId="turn-first"
        />
        <StateProbe />
      </AppProvider>
    )

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })

    fireEvent.click(screen.getByRole("button", { name: "Send repeated turn" }))

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ content: string; isOptimistic?: boolean }>
      expect(messages).toEqual([
        expect.objectContaining({ content: "Confirmed", isOptimistic: true }),
      ])
    })

    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "trace_event",
        timestamp: new Date().toISOString(),
        data: {
          event_type: "user_message",
          data: { message: "Confirmed" },
        },
      })
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ content: string; isOptimistic?: boolean }>
      expect(messages).toEqual([
        expect.objectContaining({ content: "Confirmed", isOptimistic: false }),
      ])
    })
  })

  it("does not append an acknowledged optimistic message after switching tasks", async () => {
    let acknowledgeDelivery: (() => void) | undefined
    sendChatMessageMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          acknowledgeDelivery = () =>
            resolve({
              client_message_id: "turn-switch",
              turn_id: "turn-switch",
            })
        })
    )

    let send: (() => Promise<void>) | undefined
    let switchTask: (() => void) | undefined
    function SwitchingTaskProbe() {
      const { sendMessage, setTaskId } = useApp()
      send = () =>
        sendMessage("Message for task one", {
          clientMessageId: "turn-switch",
        })
      switchTask = () => setTaskId(2, { navigate: false })
      return null
    }

    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <SwitchingTaskProbe />
        <StateProbe />
      </AppProvider>
    )

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })

    let delivery: Promise<void> | undefined
    await act(async () => {
      delivery = send?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(sendChatMessageMock).toHaveBeenCalledOnce()

    act(() => {
      switchTask?.()
    })
    await act(async () => {
      acknowledgeDelivery?.()
      await delivery
    })

    const messages = JSON.parse(
      screen.getByTestId("messages").textContent || "[]"
    ) as Array<{ content: string }>
    expect(messages).toEqual([])
  })

  describe("connection notice", () => {
    let setTask: ((id: number) => void) | undefined
    function NoticeProbe() {
      const { connectionNotice, setTaskId } = useApp()
      setTask = (id) => setTaskId(id, { navigate: false })
      return <span data-testid="notice">{connectionNotice ?? "none"}</span>
    }

    it("shows the reconnecting notice only for a task the socket opened earlier in this mount", () => {
      render(
        <AppProvider token="token">
          <NoticeProbe />
        </AppProvider>
      )
      for (const id of [1, 2]) {
        act(() => setTask?.(id))
        act(() => webSocketOptions.current?.onConnect?.(id))
      }
      wsHarness.connectionPhase = "reconnecting"
      act(() => setTask?.(1))
      expect(screen.getByTestId("notice").textContent).toBe("reconnecting")
      act(() => setTask?.(3))
      expect(screen.getByTestId("notice").textContent).toBe("none")
    })

    it("credits an open that lands mid-switch to the socket's own task", () => {
      const view = render(
        <AppProvider token="token">
          <NoticeProbe />
        </AppProvider>
      )
      act(() => setTask?.(1))
      // State already names task 2 when task 1's socket reports its open.
      act(() => {
        setTask?.(2)
        webSocketOptions.current?.onConnect?.(1)
      })
      wsHarness.connectionPhase = "lost"
      view.rerender(
        <AppProvider token="token">
          <NoticeProbe />
        </AppProvider>
      )
      expect(screen.getByTestId("notice").textContent).toBe("none")
      act(() => setTask?.(1))
      expect(screen.getByTestId("notice").textContent).toBe("lost")
    })

    it("shows reconnecting on the Session transport after any open, even once a task is adopted", async () => {
      const transport = makeSessionTransport()
      wsHarness.isConnected = false
      const view = render(
        <AppProvider token="token" transport={transport}>
          <NoticeProbe />
          <StateProbe />
        </AppProvider>
      )
      expect(screen.getByTestId("notice").textContent).toBe("none")

      wsHarness.isConnected = true
      act(() => webSocketOptions.current?.onConnect?.(undefined))
      act(() => {
        webSocketOptions.current?.onMessage?.(taskInfoMessage(1))
      })
      await waitFor(() => {
        expect(screen.getByTestId("task-id").textContent).toBe("1")
      })
      expect(screen.getByTestId("notice").textContent).toBe("none")

      wsHarness.isConnected = false
      view.rerender(
        <AppProvider token="token" transport={transport}>
          <NoticeProbe />
          <StateProbe />
        </AppProvider>
      )
      expect(screen.getByTestId("notice").textContent).toBe("reconnecting")
    })
  })

  it("does not retarget a different task's status when a failed-retry ack arrives after switching away", async () => {
    let acknowledgeDelivery: (() => void) | undefined
    sendChatMessageMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          acknowledgeDelivery = () =>
            resolve({ client_message_id: "turn-retry", turn_id: "turn-retry" })
        })
    )

    let retry: (() => Promise<void>) | undefined
    let markTaskOneFailed: (() => void) | undefined
    let switchToTaskTwo: (() => void) | undefined
    function RetryAckProbe() {
      const { sendMessage, dispatch, setTaskId } = useApp()
      retry = () => sendMessage("Retry the failed turn", { clientMessageId: "turn-retry" })
      markTaskOneFailed = () => {
        dispatch({
          type: "SET_CURRENT_TASK",
          payload: {
            id: "1",
            title: "Test task",
            status: "failed",
            description: "Test task",
            createdAt: "2026-05-27T05:00:00Z",
            updatedAt: "2026-05-27T05:00:00Z",
          },
        })
      }
      switchToTaskTwo = () => {
        setTaskId(2, { navigate: false })
        dispatch({
          type: "SET_CURRENT_TASK",
          payload: {
            id: "2",
            title: "Task two",
            status: "completed",
            description: "Task two",
            createdAt: "2026-05-27T05:00:00Z",
            updatedAt: "2026-05-27T05:00:00Z",
          },
        })
      }
      return null
    }

    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <RetryAckProbe />
        <StateProbe />
      </AppProvider>
    )

    // SeedExistingTask starts task 1 as "running" - flip it to "failed" so
    // the retry's optimistic completed/failed -> running branch is armed.
    act(() => {
      markTaskOneFailed?.()
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("failed")
    })

    let delivery: Promise<void> | undefined
    await act(async () => {
      delivery = retry?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(sendChatMessageMock).toHaveBeenCalledOnce()

    // The user navigates to task 2 (already completed) while task 1's retry
    // is still in flight.
    act(() => {
      switchToTaskTwo?.()
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-id").textContent).toBe("2")
      expect(screen.getByTestId("task-status").textContent).toBe("completed")
    })

    // Task 1's delayed ack now resolves - it must not flip task 2 (the task
    // actually being viewed) to "running".
    await act(async () => {
      acknowledgeDelivery?.()
      await delivery
    })
    expect(screen.getByTestId("task-status").textContent).toBe("completed")
  })

  it.each(["completed", "partial", "blocked"])("preserves %s through live, history, and snapshot paths and clears it for a new run", (outcome) => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: TestWebSocketMessage) => act(() => webSocketOptions.current?.onMessage?.(message))
    send({ type: "task_completed", task_id: 1, timestamp: "2026-05-27T05:00:02Z", data: {
      task: { id: 1, status: "completed" }, success: true, completion_outcome: outcome,
    } })
    expect(screen.getByTestId("task-outcome")).toHaveTextContent(outcome)
    expect(screen.getByTestId("task-status")).toHaveTextContent("completed")
    send(taskInfoMessage(1, { status: "running" }))
    expect(screen.getByTestId("task-outcome").textContent).toBe("")
    send(taskInfoMessage(1, { status: "completed", completion_outcome: outcome }))
    expect(screen.getByTestId("task-outcome")).toHaveTextContent(outcome)
    send({ type: "task_stream_snapshot", task_id: 1, timestamp: "2026-05-27T05:00:03Z", run_id: "run-2", state_version: 4, status: "completed", control_state: "completed", data: { completion_outcome: "completed" } } as TestWebSocketMessage)
    expect(screen.getByTestId("task-outcome")).toHaveTextContent("completed")
    send({ type: "task_completed", task_id: 1, timestamp: "2026-05-27T05:00:02Z", run_id: "run-1", state_version: 2, status: "completed", control_state: "completed", data: { success: true, completion_outcome: "blocked" } } as TestWebSocketMessage)
    expect(screen.getByTestId("task-outcome")).toHaveTextContent("completed")
  })

  it.each([
    ["partial", "ai_message"],
    ["blocked", "ai_message"],
    ["partial", "task_completion"],
    ["blocked", "task_completion"],
  ])("keeps %s during historical questions followed by %s", (outcome, finalEvent) => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    const send = (message: TestWebSocketMessage) => act(() => webSocketOptions.current?.onMessage?.(message))
    act(() => webSocketOptions.current?.onConnect?.())
    send(taskInfoMessage(1, { status: "completed", completion_outcome: outcome }))
    const question = (requestId: string): TestWebSocketMessage => ({
      type: "trace_event", task_id: 1, timestamp: "2026-05-27T05:00:01Z",
      data: { event_type: "agent_message", event_id: requestId, data: {
        message: "Which file?", expect_response: true, request_id: requestId, role: "assistant",
      } },
    })
    send(question("historical-question"))
    expect(screen.getByTestId("messages").textContent).toContain("Which file?")
    expect(screen.getByTestId("task-status")).toHaveTextContent("completed")
    expect(screen.getByTestId("task-outcome")).toHaveTextContent(outcome)
    send({ type: "trace_event", task_id: 1, timestamp: "2026-05-27T05:00:02Z", data: {
      event_type: finalEvent, data: finalEvent === "ai_message"
        ? { message: "Delivered answer", status: "completed" }
        : { result: { content: "Delivered answer" }, success: true },
    } })
    send({ type: "historical_data_complete", task_id: 1, timestamp: "2026-05-27T05:00:03Z" })
    expect(screen.getByTestId("task-status")).toHaveTextContent("completed")
    expect(screen.getByTestId("task-outcome")).toHaveTextContent(outcome)

    // A live question must still clear the old outcome and request a response.
    send(question("live-question"))
    expect(screen.getByTestId("task-status")).toHaveTextContent("waiting_for_user")
    expect(screen.getByTestId("task-outcome").textContent).toBe("")
    expect(screen.getByTestId("waiting-request-id")).toHaveTextContent("live-question")
  })

  it("clears a stale dagTerminatedAt once a rerun's task_info reports running again", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    // Run 1 completes via UPDATE_TASK_STATUS, which stamps dagTerminatedAt.
    act(() => {
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "completed" },
        success: true,
      } as TestWebSocketMessage)
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("completed")
    })
    expect(screen.getByTestId("task-dag-terminated-at").textContent).not.toBe("")

    // Run 2 starts, observed only via a task_info event (SET_CURRENT_TASK,
    // not UPDATE_TASK_STATUS) - the stale run-1 timestamp must not survive.
    act(() => {
      onMessage?.(taskInfoMessage(1, { status: "running" }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })
    expect(screen.getByTestId("task-dag-terminated-at").textContent).toBe("")
  })

  it.each([
    ["clears processing on setTaskId(null)", null, "false"],
    ["keeps processing on a task switch", 2, "true"],
  ] as const)("%s", (_label, next, processing) => {
    let setTask: ((taskId: number | null) => void) | undefined
    function SetTaskProbe() {
      const { setTaskId } = useApp()
      setTask = (taskId) => setTaskId(taskId, { navigate: false })
      return null
    }
    render(<AppProvider token="token"><SeedRunningTask /><SetTaskProbe /><StateProbe /></AppProvider>)
    expect(screen.getByTestId("processing").textContent).toBe("true")

    act(() => { setTask?.(next) })

    expect(screen.getByTestId("processing").textContent).toBe(processing)
  })

  it("rejects a queued message once the conversation is reset before delivery", async () => {
    let send: (() => Promise<void> | undefined) | undefined
    let reset: (() => void) | undefined
    function ResetProbe() {
      const { sendMessage, setTaskId } = useApp()
      send = () => {
        // Mirrors the widget's bootstrap: taskId is set in the same tick the
        // opening message is queued for it.
        setTaskId(9, { navigate: false })
        return sendMessage("hello there", {
          clientMessageId: "turn-reset",
          targetTaskId: 9,
        })
      }
      reset = () => setTaskId(null, { navigate: false })
      return null
    }

    // The new task's socket never connects, so the message stays queued.
    wsHarness.isConnected = false
    render(
      <AppProvider token="token">
        <ResetProbe />
      </AppProvider>
    )

    let deliveryError: Error | undefined
    let delivery: Promise<void | undefined> | undefined
    await act(async () => {
      delivery = Promise.resolve(send?.()).catch((error: Error) => {
        deliveryError = error
        return undefined
      })
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(sendChatMessageMock).not.toHaveBeenCalled()
    expect(deliveryError).toBeUndefined()

    // "New conversation" nulls the taskId: the queued message must fail now,
    // not sit out the 30s timeout as an unhandled rejection.
    await act(async () => {
      reset?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    await act(async () => {
      await delivery
    })

    expect(deliveryError?.message).toMatch(/reset/)
    expect(deliveryError).toMatchObject({ disposition: "not_sent" })
    expect(sendChatMessageMock).not.toHaveBeenCalled()
  })

  it("rejects a queued send if the task changes while the old socket is still connected", async () => {
    let selectTask!: (taskId: number) => void
    let queue!: () => Promise<void>
    function ConnectedSwitchProbe() {
      const { setTaskId, setPendingMessage } = useApp()
      selectTask = taskId => setTaskId(taskId, { navigate: false })
      queue = () => new Promise<void>((resolve, reject) => setPendingMessage({
        message: "old task message", targetTaskId: 9, resolve, reject,
      }))
      return null
    }
    render(<AppProvider token="token"><ConnectedSwitchProbe /></AppProvider>)
    act(() => selectTask(9))
    act(() => webSocketOptions.current?.onConnect?.())
    let deliveryError: unknown
    await act(async () => {
      // Queue and switch in the same tick: socket 9 is still connected when
      // effects run, but the current conversation already belongs to task 10.
      void queue().catch(error => { deliveryError = error })
      selectTask(10)
    })
    expect(deliveryError).toMatchObject({ disposition: "not_sent" })
    expect(sendChatMessageMock).not.toHaveBeenCalled()
  })

  it.each(["waiting", "slow-upload", "legacy-caller"])("limits only the connection wait, not the active send (%s)", async scenario => {
    const connected = scenario !== "waiting"
    vi.useFakeTimers()
    let send!: () => Promise<void>
    let finish!: () => void
    let result: unknown = "pending"
    sendChatMessageMock.mockReturnValueOnce(new Promise<void>(resolve => { finish = resolve }))
    function QueuedSendProbe() {
      const { sendMessage, setTaskId, setPendingMessage } = useApp()
      send = () => {
        setTaskId(9, { navigate: false })
        if (scenario === "legacy-caller") {
          return new Promise<void>((resolve, reject) => setPendingMessage({
            message: "legacy prompt", targetTaskId: 9, resolve, reject,
          }))
        }
        return sendMessage("slow attachment", { targetTaskId: 9, clientMessageId: "slow-upload" }, [new File(["data"], "sample.csv")])
      }
      return null
    }
    wsHarness.isConnected = false
    try {
      const view = render(<AppProvider token="token"><QueuedSendProbe /></AppProvider>)
      await act(async () => { void send().then(() => { result = "accepted" }, error => { result = error }) })
      if (connected) {
        await act(async () => {
          wsHarness.isConnected = true
          webSocketOptions.current?.onConnect?.()
        })
        expect(sendChatMessageMock).toHaveBeenCalledOnce()
      }
      await act(async () => { await vi.advanceTimersByTimeAsync(31_000) })
      if (connected) {
        expect(result).toBe("pending")
        await act(async () => { finish() })
        expect(result).toBe("accepted")
        expect(sendChatMessageMock).toHaveBeenCalledOnce()
      } else {
        expect(result).toMatchObject({ disposition: "not_sent" })
        await act(async () => {
          wsHarness.isConnected = true
          webSocketOptions.current?.onConnect?.()
        })
        expect(sendChatMessageMock).not.toHaveBeenCalled()
      }
      view.unmount()
    } finally {
      vi.useRealTimers()
    }
  })

  it("shows the sender's message live when a new task's run dies before tracing", async () => {
    // A run refused at the quota gate returns before agent tracing starts, so
    // the live user_message trace event is never emitted. The sender's bubble
    // must come from the optimistic copy added once delivery is acknowledged —
    // without it the message only appears after a reload replays the transcript.
    apiRequestMock.mockResolvedValue({
      ok: true,
      json: async () => ({
        task_id: 7,
        title: "hello quota",
        description: "hello quota",
        status: "pending",
      }),
    })

    let send: ((message: string) => Promise<void>) | undefined
    function CreateTaskProbe() {
      const { sendMessage } = useApp()
      send = (message: string) =>
        sendMessage(message, { clientMessageId: "turn-create" })
      return null
    }

    // The freshly created task's socket has not connected yet.
    wsHarness.isConnected = false
    render(
      <AppProvider token="token">
        <CreateTaskProbe />
        <StateProbe />
      </AppProvider>
    )

    let delivery: Promise<void> | undefined
    await act(async () => {
      delivery = send?.("hello quota")
      await new Promise((resolve) => setTimeout(resolve, 0))
    })

    // The socket for task 7 connects; the queued message is delivered and acked.
    await act(async () => {
      wsHarness.isConnected = true
      webSocketOptions.current?.onConnect?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    await act(async () => {
      await delivery
    })

    const messages = JSON.parse(
      screen.getByTestId("messages").textContent || "[]"
    ) as Array<{ role: string; content: string; isOptimistic?: boolean }>
    expect(messages).toEqual([
      expect.objectContaining({
        role: "user",
        content: "hello quota",
        isOptimistic: true,
      }),
    ])
  })

  it("rejects an unsuccessful 2xx pre-task upload instead of dropping files", async () => {
    apiRequestMock.mockResolvedValue(new Response(JSON.stringify({
      success: false,
      error_code: "upload_too_large",
      detail: "private storage detail",
    }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }))

    let send: (() => Promise<void>) | undefined
    function CreateTaskWithFileProbe() {
      const { sendMessage } = useApp()
      send = () => sendMessage(
        "analyze attachment",
        { clientMessageId: "turn-upload-failure" },
        [new File(["data"], "data.txt")],
      )
      return null
    }

    render(
      <AppProvider token="token">
        <CreateTaskWithFileProbe />
      </AppProvider>
    )

    await expect(send?.()).rejects.toThrow("clientErrors.uploadTooLarge")
    expect(apiRequestMock).toHaveBeenCalledOnce()
    expect(sendChatMessageMock).not.toHaveBeenCalled()
  })

  it.each([
    {
      name: "blank",
      files: [{ file_id: "   " }, { file_id: "file-2" }],
    },
    {
      name: "duplicate",
      files: [{ file_id: "file-1" }, { file_id: " file-1 " }],
    },
  ])("rejects $name pre-task upload identifiers before task creation", async ({ files }) => {
    apiRequestMock.mockResolvedValue(new Response(JSON.stringify({
      success: true,
      files,
    }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }))

    let send: (() => Promise<void>) | undefined
    function CreateTaskWithMalformedFilesProbe() {
      const { sendMessage } = useApp()
      send = () => sendMessage(
        "analyze attachments",
        { clientMessageId: "turn-malformed-upload" },
        [
          new File(["first"], "first.txt"),
          new File(["second"], "second.txt"),
        ],
      )
      return null
    }

    render(
      <AppProvider token="token">
        <CreateTaskWithMalformedFilesProbe />
      </AppProvider>
    )

    await expect(send?.()).rejects.toThrow("clientErrors.uploadFailed")
    expect(apiRequestMock).toHaveBeenCalledOnce()
    expect(sendChatMessageMock).not.toHaveBeenCalled()
  })

  it.each(["response", "body", "failure", "upload"])("does not adopt or deliver a superseded draft after deferred %s", async (phase) => {
    const onCreatedTask = vi.fn()
    let release!: (value: Response) => void
    const pending = new Promise<Response>((resolve) => { release = resolve })
    let releaseBody!: (value: unknown) => void
    const body = new Promise((resolve) => { releaseBody = resolve })
    apiRequestMock.mockImplementation(async (url: string) => {
      if (url.endsWith("/api/files/upload")) return pending
      if (url.endsWith("/api/chat/task/create")) {
        return phase === "body" ? { ok: true, json: () => body } : pending
      }
      return jsonResponse({})
    })
    let owned = true
    let send!: () => Promise<void>
    function DraftProbe() {
      const { sendMessage } = useApp()
      send = () => sendMessage("draft A", undefined,
        phase === "upload" ? [new File(["data"], "a.txt")] : [],
        { canAdoptCreatedTask: () => owned, onCreatedTask })
      return null
    }
    render(<AppProvider token="token"><DraftProbe /><StateProbe /></AppProvider>)
    let delivery!: Promise<void>
    await act(async () => { delivery = send() })
    owned = false
    await act(async () => {
      if (phase === "body") releaseBody({ task_id: 101, title: "draft A", status: "pending" })
      else if (phase === "upload") release(jsonResponse({ success: true, files: [{ file_id: "file-a" }] }))
      else release(new Response(JSON.stringify({ task_id: 101, title: "draft A", status: "pending" }), { status: phase === "failure" ? 500 : 200, headers: { "Content-Type": "application/json" } }))
      await delivery
    })
    expect(screen.getByTestId("task-id")).toHaveTextContent(/^$/)
    expect(screen.getByTestId("task-title")).toHaveTextContent(/^$/)
    expect(routerPushMock).not.toHaveBeenCalled()
    expect(sendChatMessageMock).not.toHaveBeenCalled()
    expect(onCreatedTask).not.toHaveBeenCalled()
    if (phase === "upload") {
      expect(apiRequestMock.mock.calls.some(([url]) => url.endsWith("/api/chat/task/create"))).toBe(false)
    }
  })

  it("sends selected task runtime extensions in the create request", async () => {
    const onCreatedTask = vi.fn((id: number) => {
      expect(id).toBe(8)
      expect(routerPushMock).not.toHaveBeenCalled()
    })
    let createBody: Record<string, unknown> | undefined
    apiRequestMock.mockImplementation(
      async (url: string, options?: RequestInit) => {
        if (url.endsWith("/api/chat/task/create")) {
          createBody = JSON.parse(String(options?.body || "{}"))
          return {
            ok: true,
            json: async () => ({
              task_id: 8,
              title: "inspect browser",
              description: "inspect browser",
              status: "pending",
            }),
          }
        }
        return { ok: true, json: async () => ({}) }
      },
    )

    let send: (() => Promise<void>) | undefined
    let ownsDraft = true
    function RuntimeExtensionProbe() {
      const { sendMessage, state } = useApp()
      React.useLayoutEffect(() => {
        // Simulate leaving /task for /task/id after successful adoption.
        if (state.taskId !== null) ownsDraft = false
      }, [state.taskId])
      send = () => sendMessage("inspect browser", {
        clientMessageId: "turn-local-browser",
        runtimeExtensions: { local_browser: {} },
      }, [], { canAdoptCreatedTask: () => ownsDraft, onCreatedTask })
      return null
    }

    wsHarness.isConnected = false
    render(
      <AppProvider token="token">
        <RuntimeExtensionProbe />
      </AppProvider>
    )

    let delivery: Promise<void> | undefined
    await act(async () => {
      delivery = send?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })

    expect(createBody).toEqual(
      expect.objectContaining({
        runtime_extensions: { local_browser: {} },
      })
    )
    expect(onCreatedTask).toHaveBeenCalledWith(8)
    expect(ownsDraft).toBe(false)

    await act(async () => {
      wsHarness.isConnected = true
      webSocketOptions.current?.onConnect?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    await act(async () => {
      await delivery
    })
    expect(sendChatMessageMock).toHaveBeenCalledOnce()
  })

  it("loads task runtime metadata for history replay", async () => {
    apiRequestMock.mockImplementation(async (url: string) => {
      if (url.endsWith("/api/chat/task/823/runtime-extensions")) {
        return {
          ok: true,
          json: async () => ({
            task_id: 823,
            runtime_extensions: {
              local_browser: { kind: "local_browser" },
            },
          }),
        }
      }
      return { ok: true, json: async () => ({}) }
    })

    render(
      <AppProvider token="token">
        <TaskRuntimeMetadataProbe />
        <StateProbe />
      </AppProvider>,
    )

    fireEvent.click(screen.getByRole("button", { name: "select task" }))

    await waitFor(() => {
      expect(screen.getByTestId("task-runtime-extensions")).toHaveTextContent(
        JSON.stringify({ local_browser: { kind: "local_browser" } }),
      )
    })
  })

  it("does not crash on a trace event without data", () => {
    render(
      <AppProvider token="token">
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    expect(() => {
      act(() => {
        onMessage?.({
          type: "trace_event",
          event_type: "unknown_event",
          timestamp: "2026-05-27T05:00:02Z",
        } as TestWebSocketMessage)
      })
    }).not.toThrow()
  })

  it("handles top-level failed task completion payloads", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
      expect(screen.getByTestId("processing").textContent).toBe("true")
    })

    act(() => {
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:02Z",
        task: {
          id: 1,
          status: "failed",
        },
        success: false,
        result: "Task failed",
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("failed")
      expect(screen.getByTestId("processing").textContent).toBe("false")
    })
    // This task never entered DAG mode (no dagExecution was ever seeded) -
    // a failed non-DAG task completion must not fabricate one just because
    // the completion payload includes a status.
    expect(screen.getByTestId("dag-phase").textContent).toBe("")
  })

  it.each([
    ["authentication_failed", 401, "common.errors.modelAccess"],
    ["server_error", 503, "common.errors.modelUnavailable"],
  ])("keeps the %s provider failure safe in the chat transcript", async (kind, status, key) => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    await waitFor(() => expect(screen.getByTestId("task-status")).toHaveTextContent("running"))
    act(() => webSocketOptions.current?.onMessage?.({
      type: "task_completed",
      task: { id: 1, status: "failed" },
      timestamp: "2026-05-27T05:00:02Z",
      success: false,
      error_code: "model_error",
      error_details: { kind, status_code: status },
      output: "Model provider call failed: private diagnostics",
    } as TestWebSocketMessage))
    const transcript = screen.getByTestId("messages")
    expect(transcript).not.toHaveTextContent("private diagnostics")
    expect(transcript).toHaveTextContent(key)
  })

  it("merges a wrapped provider completion into its persisted failure row", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe />
      <TaskConversationPanel mode="embedded-preview" showProcessView={false} />
    </AppProvider>)
    const send = webSocketOptions.current!.onMessage!
    const message_id = "execution_message_123"
    const frame = { task_id: 1, timestamp: "2026-05-27T05:00:02Z" }
    act(() => send({ ...frame, type: "trace_event", data: {
      event_type: "agent_message", event_id: message_id,
      data: { message_id, message_type: "task_failure", message: "Task execution failed.", display: "chat" },
    } }))
    act(() => send({ ...frame, type: "task_completed", data: {
      ...frame, type: "task_completed", message_id, success: false,
      error_code: "model_error", error_details: { status_code: 503 }, output: "private",
    } }))
    expect(JSON.parse(screen.getByTestId("messages").textContent || "[]")).toEqual([
      expect.objectContaining({ id: message_id, status: "failed" }),
    ])
    expect(screen.getByText("common.errors.modelUnavailable")).toBeTruthy()
    expect(screen.getAllByTestId("task-failure-reference")).toHaveLength(1)
  })

  it("preserves provider failure classification on replay without settling an active turn", async () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)
    await waitFor(() => expect(screen.getByTestId("task-status")).toHaveTextContent("running"))
    act(() => webSocketOptions.current?.onMessage?.({
      type: "trace_event",
      task_id: 1,
      timestamp: "2026-05-27T05:00:01Z",
      data: { event_id: "t", event_type: "trace_error", data: {
        error_code: "model_error", kind: "server_error", error_message: "503 private",
      } },
    }))
    expect(screen.getByTestId("trace-events")).toHaveTextContent("model_error")
    expect(screen.getByTestId("trace-events")).not.toHaveTextContent(/"(error|error_message|message)":|503 private/)
    expect(screen.getByTestId("task-status")).toHaveTextContent("running")
  })

  it.each([true, false])("keeps untyped failures generic on replay after a provider attempt (process view %s)", (showProcessView) => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <TaskConversationPanel mode="embedded-preview" showProcessView={showProcessView} />
      </AppProvider>
    )
    const send = webSocketOptions.current!.onMessage!
    act(() => {
      send(taskInfoMessage(1, { status: "failed" }))
      for (const offset of [0, 3]) {
        const replay = (n: number, event_type: string, data: Record<string, unknown>) => send({
          type: "trace_event", task_id: 1, timestamp: `2026-05-27T05:00:0${n + offset}Z`,
          data: { event_id: `chat_message_${n + offset}`, event_type, data },
        })
        replay(1, "user_message", { message: `Request ${offset}`, source: "chat_history" })
        replay(2, "trace_error", { error_code: "model_error", kind: "server_error", error_message: "503 private" })
        // A resumed run can end on quota_exceeded without a later trace_error.
        // The persisted row carries no terminal code, even for that refusal.
        replay(3, "agent_message", {
          role: "assistant", message: "Task execution failed.", display: "chat",
          message_type: "task_failure", source: "chat_history",
        })
      }
    })
    expect(screen.getAllByText("common.errors.taskFailed")).toHaveLength(2)
    expect(screen.getAllByTestId("task-failure-reference")).toHaveLength(2)
    expect(screen.queryByText(/503 private|common.errors.modelUnavailable|common.errors.unknown/)).toBeNull()
  })

  it("keeps a quota refusal after a recoverable provider failure", () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <TaskConversationPanel mode="embedded-preview" showProcessView />
      </AppProvider>
    )
    const send = webSocketOptions.current!.onMessage!
    act(() => {
      send({
        type: "trace_event", task_id: 1, timestamp: "2026-05-27T05:00:01Z",
        data: { event_id: "attempt", event_type: "trace_error",
          data: { error_code: "model_error", kind: "timeout", error_message: "private timeout" } },
      })
      send({
        type: "task_completed", task_id: 1, timestamp: "2026-05-27T05:00:02Z",
        data: { success: false, error_code: "quota_exceeded", output: "Quota exhausted." },
      })
    })
    expect(screen.queryByText("common.errors.modelUnavailable")).toBeNull()
    expect(screen.getByText("Quota exhausted.")).toBeTruthy()
  })

  it("surfaces the failure reason from a failed task_completed payload", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })

    // Quota-gate refusals never stream a message; the reason arrives only in the
    // terminal event's output. It must render live, not just after a reload.
    const quotaReason =
      "Team quota exhausted for this billing period."
    act(() => {
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:02Z",
        task: {
          id: 1,
          status: "failed",
        },
        success: false,
        output: quotaReason,
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("failed")
      expect(screen.getByTestId("messages").textContent).toContain(quotaReason)
    })
    // The bubble must be flagged as the turn's result; the conversation panel
    // filters out assistant messages without it, so an unflagged reason never
    // renders and the UI degrades to a generic "unknown error" until reload.
    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    const failureBubble = messages.find((m: { content: string }) =>
      m.content.includes(quotaReason)
    )
    expect(failureBubble?.isResult).toBe(true)
    // Verbatim, no live-only prefix: reload replays the persisted transcript
    // row with this exact text, and the two views must match.
    expect(failureBubble?.content).toBe(quotaReason)
  })

  it("does not suppress a failure reason contained within the user's message", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })

    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:01Z",
        data: {
          event_id: "user-event-with-reason",
          event_type: "user_message",
          data: {
            message: "Why did this quota failure happen?",
            turn_id: "turn-with-reason",
          },
        },
      })
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "Why did this quota failure happen?"
      )
    })

    act(() => {
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:02Z",
        task: { id: 1, status: "failed" },
        success: false,
        output: "quota failure",
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      ) as Array<{ role: string; content: string; isResult?: boolean }>
      expect(messages).toEqual(
        expect.arrayContaining([
          expect.objectContaining({
            role: "assistant",
            content: "quota failure",
            isResult: true,
          }),
        ])
      )
    })
  })

  it("emits a coded-error event for the app layer and still shows the reason", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })

    const events: TaskErrorEventDetail[] = []
    const listener = (e: Event) => events.push((e as CustomEvent<TaskErrorEventDetail>).detail)
    window.addEventListener(TASK_ERROR_EVENT, listener)

    // Real coded-gate terminal events omit output/result; the reason rides in
    // error_details.message.
    const details = {
      code: "quota_exceeded",
      metric: "runs_per_month",
      limit: 0,
      message: "Team quota exhausted.",
    }
    act(() => {
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:02Z",
        task: { id: 1, status: "failed" },
        success: false,
        error_code: "quota_exceeded",
        error_details: details,
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("failed")
      // The code is handed to the app layer via the event (drives the dialog)...
      expect(events).toHaveLength(1)
    })
    expect(events[0].code).toBe("quota_exceeded")
    expect(events[0].details).toEqual(details)
    // ...and the reason (from error_details.message) still shows live in chat,
    // matching a page reload, instead of an empty "unknown error" turn.
    expect(screen.getByTestId("messages").textContent).toContain(
      "Team quota exhausted."
    )
    const codedMessages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    const codedBubble = codedMessages.find((m: { content: string }) =>
      m.content.includes("Team quota exhausted.")
    )
    expect(codedBubble?.isResult).toBe(true)
    expect(codedBubble?.content).toBe("Team quota exhausted.")

    window.removeEventListener(TASK_ERROR_EVENT, listener)
  })

  it("tags the coded-error event with the event's own task id, not the viewed one", async () => {
    // SeedExistingTask puts the viewer on task 1. A terminal event for a
    // different task (99) must attribute its dialog to 99 — using the
    // currently-viewed id would pop the dialog against the wrong task under a
    // reconnect/task-switch race.
    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    const events: TaskErrorEventDetail[] = []
    const listener = (e: Event) => events.push((e as CustomEvent<TaskErrorEventDetail>).detail)
    window.addEventListener(TASK_ERROR_EVENT, listener)

    act(() => {
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:02Z",
        task: { id: 99, status: "failed" },
        success: false,
        error_code: "quota_exceeded",
        error_details: { code: "quota_exceeded", limit: 0 },
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(events).toHaveLength(1)
    })
    expect(events[0].taskId).toBe(99)

    window.removeEventListener(TASK_ERROR_EVENT, listener)
  })

  it("ignores out-of-order and semantically stale task state events", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:01Z",
        task_id: 1,
        status: "paused",
        run_id: "run-1",
        state_version: 4,
        control_state: "paused",
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("paused")
    })

    act(() => {
      onMessage?.({
        type: "task_resumed",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        status: "running",
        run_id: "run-1",
        state_version: 5,
        control_state: "running",
      })
      onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:03Z",
        task_id: 1,
        status: "paused",
        run_id: "run-1",
        state_version: 4,
        control_state: "paused",
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })

    act(() => {
      onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:04Z",
        task_id: 1,
        status: "running",
        run_id: "run-1",
        state_version: 6,
        control_state: "running",
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })
  })

  it.each([
    [
      "a finished task with no known version",
      { status: "completed" },
      { stateVersion: 4, view: { status: "resuming" } },
      "completed",
      null,
    ],
    [
      "an older notice for a task seeded at v6 (no versioned event seen)",
      { status: "paused", stateVersion: 6, runId: "run-1", controlState: "paused" },
      { stateVersion: 5, view: { status: "stopped", stop_reason: "expired" } },
      "paused",
      null,
    ],
    [
      "a same-fence notice while the task runs",
      { status: "running", stateVersion: 4, runId: "run-1", controlState: "running" },
      { stateVersion: 4, view: { status: "scheduled" } },
      "running",
      null,
    ],
    [
      "a paused task with no known version",
      { status: "paused", runId: "run-1" },
      { stateVersion: 4, view: { status: "scheduled" } },
      "paused",
      "scheduled",
    ],
  ])("orders task_recovery_update against what it knows: %s", async (
    _label,
    fields,
    notice,
    expectedStatus,
    expectedAutoResume,
  ) => {
    render(
      <AppProvider token="token">
        <SeedTaskWith fields={fields} />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe(fields.status)
    })

    act(() => {
      onMessage?.({
        type: "task_recovery_update",
        timestamp: "2026-05-27T05:00:01Z",
        task_id: 1,
        run_id: "run-1",
        state_version: notice.stateVersion,
        data: {
          auto_resume: { stop_reason: null, reason: "lease_expired", attempt: 1, next_attempt_at: null, ...notice.view },
        },
      } as unknown as TestWebSocketMessage)
    })

    expect(screen.getByTestId("task-status").textContent).toBe(expectedStatus)
    const autoResume = JSON.parse(screen.getByTestId("task-auto-resume").textContent || "null")
    expect(autoResume?.status ?? null).toBe(expectedAutoResume)
  })

  it("tracks task_recovery_update at its fence and drops it once the task moves on", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    const autoResume = () => JSON.parse(screen.getByTestId("task-auto-resume").textContent || "null")
    const autoRecovery = () => JSON.parse(screen.getByTestId("task-auto-recovery").textContent || "null")
    const update = (
      stateVersion: number,
      view: Record<string, unknown>,
      runId = "run-1",
    ) => act(() => {
      // The shape useWebSocket hands over: body in ``data``, envelope at
      // the root.
      onMessage?.({
        type: "task_recovery_update",
        timestamp: "2026-05-27T05:00:01Z",
        task_id: 1,
        run_id: runId,
        state_version: stateVersion,
        data: {
          type: "task_recovery_update",
          task_id: 1,
          run_id: runId,
          state_version: stateVersion,
          auto_resume: { stop_reason: null, reason: "lease_expired", attempt: 1, next_attempt_at: null, ...view },
        },
      } as unknown as TestWebSocketMessage)
    })

    act(() => {
      onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:01Z",
        task_id: 1,
        status: "paused",
        run_id: "run-1",
        state_version: 4,
        control_state: "paused",
        interruption_reason: "llm_unavailable",
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("paused")
    })

    update(4, { status: "scheduled", next_attempt_at: "2026-05-27T05:00:15+00:00" })
    expect(autoResume()).toEqual({
      status: "scheduled",
      nextAttemptAt: "2026-05-27T05:00:15+00:00",
      attempt: 1,
      runId: "run-1",
      stateVersion: 4,
    })
    // A notice for an older fence, or another run at this one, is stale.
    update(3, { status: "stopped", stop_reason: "expired" })
    update(4, { status: "stopped", stop_reason: "expired" }, "run-0")
    expect(autoResume()).toMatchObject({ status: "scheduled" })

    update(4, { status: "resuming" })
    expect(autoResume()).toMatchObject({ status: "resuming" })
    expect(autoRecovery()).toMatchObject({ reason: "llm_unavailable", runId: "run-1", stateVersion: 4 })

    act(() => {
      onMessage?.({
        type: "task_resumed",
        timestamp: "2026-05-27T05:00:03Z",
        task_id: 1,
        status: "running",
        run_id: "run-1",
        state_version: 5,
        control_state: "running",
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })
    expect(autoResume()).toBeNull()
    // The "resuming" notice for the old fence arriving late changes nothing.
    update(4, { status: "resuming" })
    expect(screen.getByTestId("task-status").textContent).toBe("running")
    expect(autoResume()).toBeNull()

    // Lease-expiry recovery announces only this: the task rests paused at
    // the newer fence.
    update(7, { status: "scheduled" })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("paused")
    })
    expect(screen.getByTestId("task-state-version").textContent).toBe("7")
    expect(autoRecovery()).toMatchObject({ reason: "lease_expired", runId: "run-1", stateVersion: 7 })
    expect(autoResume()).toMatchObject({ status: "scheduled", stateVersion: 7 })

    update(7, { status: "stopped", stop_reason: "limit_reached" })
    expect(autoResume()).toMatchObject({ status: "stopped", stopReason: "limit_reached" })
    // A terminal phase wins over late non-terminal phases from the same
    // attempt, including a legacy notice with no comparable attempt number.
    update(7, { status: "scheduled" })
    update(7, { status: "resuming" })
    update(7, { status: "scheduled", attempt: undefined })
    expect(autoResume()).toMatchObject({ status: "stopped", stopReason: "limit_reached" })

    // A held legacy notice with no attempt number must not block a newer,
    // orderable phase at that fence.
    update(8, { status: "scheduled", attempt: undefined })
    expect(autoResume()).toMatchObject({ status: "scheduled", stateVersion: 8 })
    expect(autoResume()).not.toHaveProperty("attempt")
    update(8, { status: "resuming", attempt: 1 })
    expect(autoResume()).toMatchObject({ status: "resuming", attempt: 1, stateVersion: 8 })

    // A new pause at a later fence starts without a notice.
    act(() => {
      onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:05Z",
        task_id: 1,
        status: "paused",
        run_id: "run-1",
        state_version: 9,
        control_state: "paused",
        interruption_reason: "user_pause",
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-state-version").textContent).toBe("9")
    })
    expect(autoResume()).toBeNull()
  })

  it("ignores a malformed task_recovery_update", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })
    act(() => {
      onMessage?.({
        type: "task_recovery_update",
        timestamp: "2026-05-27T05:00:01Z",
        task_id: 1,
        run_id: "run-1",
        state_version: 4,
        auto_resume: { status: "unknown" },
      } as unknown as TestWebSocketMessage)
    })
    expect(screen.getByTestId("task-status").textContent).toBe("running")
    expect(screen.getByTestId("task-auto-resume").textContent).toBe("null")
  })

  it("keeps a task_paused event's interruption reason only at its fence", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    const autoRecovery = () => JSON.parse(screen.getByTestId("task-auto-recovery").textContent || "null")

    act(() => {
      onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:01Z",
        task_id: 1,
        status: "paused",
        run_id: "run-1",
        state_version: 4,
        control_state: "paused",
        interruption_reason: "llm_unavailable",
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("paused")
    })
    expect(autoRecovery()).toMatchObject({ reason: "llm_unavailable", runId: "run-1", stateVersion: 4 })

    // History replay re-announces the pause without a reason: keep it.
    act(() => {
      onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        status: "paused",
        run_id: "run-1",
        state_version: 4,
        control_state: "paused",
      })
    })
    expect(autoRecovery()).toMatchObject({ reason: "llm_unavailable", runId: "run-1", stateVersion: 4 })

    act(() => {
      onMessage?.({
        type: "task_resumed",
        timestamp: "2026-05-27T05:00:03Z",
        task_id: 1,
        status: "running",
        run_id: "run-1",
        state_version: 5,
        control_state: "running",
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })
    expect(autoRecovery()).toBeNull()

    act(() => {
      onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:04Z",
        task_id: 1,
        status: "paused",
        run_id: "run-1",
        state_version: 6,
        control_state: "paused",
        interruption_reason: "user_pause",
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("paused")
    })
    expect(autoRecovery()).toMatchObject({ reason: "user_pause", runId: "run-1", stateVersion: 6 })
  })

  it("loads a paused task's interruption from task_info and clears it when the fence changes", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    const autoRecovery = () => JSON.parse(screen.getByTestId("task-auto-recovery").textContent || "null")

    act(() => {
      onMessage?.(taskInfoMessage(1, {
        status: "paused",
        run_id: "run-1",
        state_version: 4,
        control_state: "paused",
        auto_recovery: {
          reason: "lease_expired",
          interrupted_at: "2026-05-27T04:59:00+00:00",
          run_id: "run-1",
          state_version: 4,
        },
      }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("paused")
    })
    expect(autoRecovery()).toMatchObject({ reason: "lease_expired", runId: "run-1", stateVersion: 4 })

    // A live task_info frame does not carry the view: keep the known one.
    act(() => {
      onMessage?.(taskInfoMessage(1, {
        status: "paused",
        run_id: "run-1",
        state_version: 4,
        control_state: "paused",
      }))
    })
    expect(autoRecovery()).toMatchObject({ reason: "lease_expired", runId: "run-1", stateVersion: 4 })

    // A later paused fence with no recovery row must not inherit the old
    // fence's reason.
    act(() => {
      onMessage?.(taskInfoMessage(1, {
        status: "paused",
        run_id: "run-1",
        state_version: 6,
        control_state: "paused",
      }))
    })
    expect(autoRecovery()).toBeNull()

    // A new run's task_info (``task_started`` itself carries no status
    // update) moves the task off paused.
    act(() => {
      onMessage?.(taskInfoMessage(1, {
        status: "running",
        run_id: "run-2",
        state_version: 7,
        control_state: "running",
      }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })
    expect(autoRecovery()).toBeNull()
  })

  it("keeps the model and the pending interaction when a settled pause's task_info leaves them out", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    const waitingInteractions = () => JSON.parse(screen.getByTestId("waiting-interactions").textContent || "[]")
    const modelName = () => screen.getByTestId("task-model-name").textContent
    const isDag = () => screen.getByTestId("task-is-dag").textContent
    const bindings = () => JSON.parse(screen.getByTestId("task-runtime-extension-bindings").textContent || "[]")

    act(() => {
      onMessage?.(taskInfoMessage(1, {
        run_id: "run-1",
        state_version: 2,
        control_state: "running",
        model_name: "test-model",
        is_dag: true,
        runtime_extension_bindings: ["local_browser"],
      }))
    })
    await waitFor(() => {
      expect(modelName()).toBe("test-model")
    })
    expect(isDag()).toBe("true")
    expect(bindings()).toEqual(["local_browser"])

    // The run asks to connect an app: the live question carries the card.
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:01Z",
        data: {
          event_id: "connect-question-1",
          event_type: "agent_message",
          data: {
            message: "Connect Gmail to continue",
            expect_response: true,
            metadata: {
              interactions: [{
                type: "connect_connector",
                field: "connect",
                interaction_id: "connect-1",
              }],
            },
          },
        },
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("waiting_for_user")
    })
    expect(waitingInteractions()).toMatchObject([{ interaction_id: "connect-1" }])

    // The settled pause's frame, from a backend that sends neither the models
    // nor the waiting fields, and never is_dag or the extension bindings: none
    // of them may be erased.
    act(() => {
      onMessage?.(taskInfoMessage(1, {
        status: "waiting_for_user",
        run_id: "run-1",
        state_version: 3,
        control_state: "waiting_for_user",
      }))
    })
    expect(screen.getByTestId("task-status").textContent).toBe("waiting_for_user")
    expect(modelName()).toBe("test-model")
    expect(isDag()).toBe("true")
    expect(bindings()).toEqual(["local_browser"])
    expect(waitingInteractions()).toMatchObject([{ interaction_id: "connect-1" }])

    // A waiting frame that carries the interactions replaces the held ones.
    act(() => {
      onMessage?.(taskInfoMessage(1, {
        status: "waiting_for_user",
        run_id: "run-1",
        state_version: 3,
        control_state: "waiting_for_user",
        waiting_question: "Connect Slack to continue",
        waiting_interactions: [{
          type: "connect_connector",
          field: "connect",
          interaction_id: "connect-2",
        }],
      }))
    })
    expect(waitingInteractions()).toMatchObject([{ interaction_id: "connect-2" }])

    // A frame for a task that no longer waits clears the wait, not the model.
    act(() => {
      onMessage?.(taskInfoMessage(1, {
        status: "running",
        run_id: "run-2",
        state_version: 4,
        control_state: "running",
      }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })
    expect(waitingInteractions()).toEqual([])
    expect(modelName()).toBe("test-model")

    // An explicit null is a value: it clears the held model.
    act(() => {
      onMessage?.(taskInfoMessage(1, {
        status: "running",
        run_id: "run-2",
        state_version: 5,
        control_state: "running",
        model_name: null,
      }))
    })
    expect(modelName()).toBe("")
  })

  it("restores automatic resume from task_info without letting a stale snapshot replace a live notice", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    const autoResume = () => JSON.parse(screen.getByTestId("task-auto-resume").textContent || "null")
    const pausedInfo = (autoRecovery: unknown) => taskInfoMessage(1, {
      status: "paused",
      run_id: "run-1",
      state_version: 4,
      control_state: "paused",
      auto_recovery: autoRecovery,
    })

    act(() => {
      onMessage?.(pausedInfo({
        reason: "llm_unavailable",
        run_id: "run-1",
        state_version: 4,
        auto_resume: {
          status: "scheduled",
          stop_reason: null,
          reason: "llm_unavailable",
          attempt: 1,
          next_attempt_at: "2026-05-27T05:00:15+00:00",
        },
      }))
    })
    await waitFor(() => {
      expect(autoResume()).toEqual({
        status: "scheduled",
        nextAttemptAt: "2026-05-27T05:00:15+00:00",
        attempt: 1,
        runId: "run-1",
        stateVersion: 4,
      })
    })

    act(() => {
      onMessage?.({
        type: "task_recovery_update",
        timestamp: "2026-05-27T05:00:16Z",
        task_id: 1,
        run_id: "run-1",
        state_version: 4,
        data: {
          auto_resume: {
            status: "resuming",
            stop_reason: null,
            reason: "llm_unavailable",
            attempt: 1,
            next_attempt_at: null,
          },
        },
      } as unknown as TestWebSocketMessage)
    })
    expect(autoResume()).toMatchObject({ status: "resuming", attempt: 1 })

    // A slower task read still describing the scheduled phase must not move
    // the same attempt backwards from resuming to scheduled.
    act(() => {
      onMessage?.(pausedInfo({
        reason: "llm_unavailable",
        run_id: "run-1",
        state_version: 4,
        auto_resume: {
          status: "scheduled",
          attempt: 1,
          next_attempt_at: "2026-05-27T05:00:15+00:00",
        },
      }))
    })
    expect(autoResume()).toMatchObject({ status: "resuming", attempt: 1 })

    act(() => {
      onMessage?.({
        type: "task_recovery_update",
        timestamp: "2026-05-27T05:00:17Z",
        task_id: 1,
        run_id: "run-1",
        state_version: 4,
        data: {
          auto_resume: {
            status: "scheduled",
            reason: "llm_unavailable",
            attempt: 2,
            next_attempt_at: "2026-05-27T05:00:30+00:00",
          },
        },
      } as unknown as TestWebSocketMessage)
      // A late phase from the prior attempt is older than attempt 2's
      // scheduled state under the backend's ordering contract.
      onMessage?.({
        type: "task_recovery_update",
        timestamp: "2026-05-27T05:00:18Z",
        task_id: 1,
        run_id: "run-1",
        state_version: 4,
        data: {
          auto_resume: {
            status: "resuming",
            reason: "llm_unavailable",
            attempt: 1,
          },
        },
      } as unknown as TestWebSocketMessage)
    })
    expect(autoResume()).toMatchObject({ status: "scheduled", attempt: 2 })

    // A recovery view for another fence and a transient null read are both
    // non-authoritative for the live notice already held.
    act(() => {
      onMessage?.(pausedInfo({
        reason: "lease_expired",
        run_id: "run-0",
        state_version: 3,
        auto_resume: { status: "stopped", stop_reason: "expired", attempt: 1 },
      }))
      onMessage?.(pausedInfo(null))
    })
    expect(autoResume()).toMatchObject({ status: "scheduled", attempt: 2 })

    // Unlike an unavailable whole recovery view, an explicit same-fence
    // null ends the held notice.
    act(() => {
      onMessage?.(pausedInfo({
        reason: "llm_unavailable",
        run_id: "run-1",
        state_version: 4,
        auto_resume: null,
      }))
    })
    expect(autoResume()).toBeNull()

    // The null view is terminal for this fence, so a delayed notice cannot
    // resurrect it. Moving to a newer fence releases the marker.
    act(() => {
      onMessage?.({
        type: "task_recovery_update",
        timestamp: "2026-05-27T05:00:19Z",
        task_id: 1,
        run_id: "run-1",
        state_version: 4,
        data: { auto_resume: { status: "resuming", attempt: 3 } },
      } as unknown as TestWebSocketMessage)
    })
    expect(autoResume()).toBeNull()
    act(() => {
      onMessage?.(pausedInfo({
        reason: "llm_unavailable",
        run_id: "run-1",
        state_version: 4,
        auto_resume: { status: "scheduled", attempt: 4 },
      }))
    })
    expect(autoResume()).toBeNull()
    act(() => {
      onMessage?.({
        type: "task_recovery_update",
        timestamp: "2026-05-27T05:00:20Z",
        task_id: 1,
        run_id: "run-1",
        state_version: 5,
        data: { auto_resume: { status: "scheduled", attempt: 1 } },
      } as unknown as TestWebSocketMessage)
    })
    expect(autoResume()).toMatchObject({ status: "scheduled", stateVersion: 5 })
  })

  it("merges a same-task session adoption without regressing its recovery notice", () => {
    const baseTask = {
      id: "1",
      title: "Test task",
      status: "paused" as const,
      description: "Test task",
      createdAt: "2026-05-27T05:00:00Z",
      updatedAt: "2026-05-27T05:00:01Z",
      runId: "run-1",
      stateVersion: 4,
    }
    const task = {
      ...baseTask,
      waitingRequestId: "stale-request",
      autoResume: {
        status: "resuming" as const,
        attempt: 1,
        runId: "run-1",
        stateVersion: 4,
      },
    }
    let state = projectAppState(createInitialState(), {
      type: "SET_CURRENT_TASK",
      payload: task,
    })
    state = projectAppState(state, {
      type: "ADOPT_SESSION_TASK",
      payload: {
        taskId: 1,
        task: {
          ...baseTask,
          title: "Fresh task record",
          updatedAt: "2026-05-27T05:00:02Z",
        },
      },
    })
    expect(state.currentTask?.autoResume).toMatchObject({ status: "resuming", attempt: 1 })
    expect(state.currentTask?.waitingRequestId).toBeUndefined()
    expect(state.currentTask?.title).toBe("Fresh task record")
  })

  it("does not carry non-recovery fields into a same-task session adoption", () => {
    const currentTask = {
      id: "1",
      title: "Old task record",
      status: "completed" as const,
      description: "Test task",
      createdAt: "2026-05-27T05:00:00Z",
      updatedAt: "2026-05-27T05:00:01Z",
      waitingRequestId: "stale-request",
      dagTerminatedAt: "2026-05-27T05:00:01Z",
    }
    const state = projectAppState({
      ...createInitialState(),
      taskId: 1,
      currentTask,
    }, {
      type: "ADOPT_SESSION_TASK",
      payload: {
        taskId: 1,
        task: {
          id: "1",
          title: "Fresh task record",
          status: "completed",
          description: "Test task",
          createdAt: "2026-05-27T05:00:00Z",
          updatedAt: "2026-05-27T05:00:05Z",
        },
      },
    })

    expect(state.currentTask?.waitingRequestId).toBeUndefined()
    expect(state.currentTask?.dagTerminatedAt).toBe("2026-05-27T05:00:05Z")
    expect(state.currentTask?.dagTerminatedAtProvisional).toBe(true)
  })

  it("reconciles an automatic-resume cancellation from the endpoint snapshot", () => {
    const state = projectAppState({
      ...createInitialState(),
      taskId: 1,
      currentTask: {
        id: "1",
        title: "Test task",
        status: "paused",
        description: "Test task",
        createdAt: "2026-05-27T05:00:00Z",
        updatedAt: "2026-05-27T05:00:01Z",
        runId: "run-1",
        stateVersion: 4,
        controlState: "paused",
        autoResume: {
          status: "scheduled",
          attempt: 1,
          runId: "run-1",
          stateVersion: 4,
        },
      },
    }, {
      type: "RECONCILE_AUTO_RESUME_CANCEL",
      payload: {
        taskId: 1,
        outcome: "cancelled",
        status: "paused",
        controlState: "paused",
        runId: "run-1",
        stateVersion: 5,
        autoRecovery: {
          reason: "lease_expired",
          auto_resume: { status: "stopped", stop_reason: "cancelled", attempt: 1 },
        },
        notice: null,
      },
    })

    expect(state.currentTask).toMatchObject({
      status: "paused",
      runId: "run-1",
      stateVersion: 5,
      controlState: "paused",
      autoRecovery: { reason: "lease_expired", runId: "run-1", stateVersion: 5 },
      autoResume: {
        status: "stopped",
        stopReason: "cancelled",
        runId: "run-1",
        stateVersion: 5,
      },
    })
  })

  it("clears a scheduled notice when resume already started, without a status replay", () => {
    const currentTask = {
      id: "1",
      title: "Test task",
      status: "paused" as const,
      description: "Test task",
      createdAt: "2026-05-27T05:00:00Z",
      updatedAt: "2026-05-27T05:00:01Z",
      runId: "run-1",
      stateVersion: 4,
      controlState: "paused" as const,
      autoResume: {
        status: "scheduled" as const,
        runId: "run-1",
        stateVersion: 4,
      },
    }
    const state = projectAppState({
      ...createInitialState(), taskId: 1, currentTask,
    }, {
      type: "RECONCILE_AUTO_RESUME_CANCEL",
      payload: {
        taskId: 1,
        outcome: "resume_in_progress",
        status: "paused",
        controlState: "resume_requested",
        runId: "run-1",
        stateVersion: 5,
        autoRecovery: null,
        notice: null,
      },
    })

    expect(state.currentTask?.autoResume).toBeUndefined()
    expect(state.currentTask?.autoResumeEndedAt).toEqual({ runId: "run-1", stateVersion: 5 })
    expect(state.currentTask?.controlState).toBe("resume_requested")
  })

  it("keeps a same-fence schedule when a not-pending snapshot cannot read recovery", () => {
    const currentTask = {
      id: "1",
      title: "Test task",
      status: "paused" as const,
      description: "Test task",
      createdAt: "2026-05-27T05:00:00Z",
      updatedAt: "2026-05-27T05:00:01Z",
      runId: "run-1",
      stateVersion: 5,
      controlState: "paused" as const,
      autoResume: {
        status: "scheduled" as const,
        attempt: 1,
        runId: "run-1",
        stateVersion: 5,
      },
    }
    const reconciled = projectAppState({
      ...createInitialState(), taskId: 1, currentTask,
    }, {
      type: "RECONCILE_AUTO_RESUME_CANCEL",
      payload: {
        taskId: 1,
        outcome: "not_pending",
        status: "paused",
        controlState: "paused",
        runId: "run-1",
        stateVersion: 5,
        autoRecovery: null,
        notice: null,
      },
    })

    expect(reconciled.currentTask?.autoResume).toEqual(currentTask.autoResume)
    expect(reconciled.currentTask?.autoResumeEndedAt).toBeUndefined()

    const updated = projectAppState(reconciled, {
      type: "APPLY_AUTO_RESUME_NOTICE",
      payload: {
        taskId: 1,
        reason: "lease_expired",
        notice: {
          status: "scheduled",
          attempt: 2,
          runId: "run-1",
          stateVersion: 5,
        },
      },
    })
    expect(updated.currentTask?.autoResume).toMatchObject({ status: "scheduled", attempt: 2 })
  })

  it("ignores a stale automatic-resume cancellation snapshot", () => {
    const currentTask = {
      id: "1",
      title: "Test task",
      status: "running" as const,
      description: "Test task",
      createdAt: "2026-05-27T05:00:00Z",
      updatedAt: "2026-05-27T05:00:01Z",
      runId: "run-2",
      stateVersion: 6,
      controlState: "running" as const,
    }
    const initial = { ...createInitialState(), taskId: 1, currentTask }
    const state = projectAppState(initial, {
      type: "RECONCILE_AUTO_RESUME_CANCEL",
      payload: {
        taskId: 1,
        outcome: "already_cancelled",
        status: "paused",
        controlState: "paused",
        runId: "run-1",
        stateVersion: 5,
        autoRecovery: null,
        notice: null,
      },
    })

    expect(state).toBe(initial)
  })

  it("restores a reloaded pause's reason from history's reasserted task_paused", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    const autoRecovery = () => JSON.parse(screen.getByTestId("task-auto-recovery").textContent || "null")
    const pausedState = { run_id: "run-1", state_version: 4, control_state: "paused" }

    act(() => {
      onMessage?.(taskInfoMessage(1, {
        status: "paused",
        ...pausedState,
        auto_recovery: {
          reason: "llm_unavailable",
          interrupted_at: "2026-05-27T04:59:00+00:00",
          run_id: "run-1",
          state_version: 4,
        },
      }))
    })
    await waitFor(() => {
      expect(autoRecovery()).toMatchObject({ reason: "llm_unavailable", runId: "run-1", stateVersion: 4 })
    })

    // Replayed activity infers running, but must not erase the fenced reason
    // before the reasserted pause arrives.
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:01Z",
        data: {
          event_id: "replayed-dag-start",
          event_type: "dag_execute_start",
          data: { iteration: 1 },
        },
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })
    expect(autoRecovery()).toMatchObject({ reason: "llm_unavailable", runId: "run-1", stateVersion: 4 })

    // The pause history reassertion leaves the held reason intact.
    act(() => {
      onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        status: "paused",
        ...pausedState,
        interruption_reason: "llm_unavailable",
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("paused")
    })
    expect(autoRecovery()).toMatchObject({ reason: "llm_unavailable", runId: "run-1", stateVersion: 4 })
  })

  it("keeps a restored auto-resume notice through replayed activity and the reasserted pause", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    const autoResume = () => JSON.parse(screen.getByTestId("task-auto-resume").textContent || "null")
    const pausedState = { run_id: "run-1", state_version: 4, control_state: "paused" }

    act(() => {
      webSocketOptions.current?.onConnect?.()
      onMessage?.(taskInfoMessage(1, {
        status: "paused",
        ...pausedState,
        auto_recovery: {
          reason: "llm_unavailable",
          run_id: "run-1",
          state_version: 4,
          auto_resume: {
            status: "scheduled",
            stop_reason: null,
            reason: "llm_unavailable",
            attempt: 1,
            next_attempt_at: "2026-05-27T05:00:15+00:00",
          },
        },
      }))
    })
    await waitFor(() => {
      expect(autoResume()).toMatchObject({ status: "scheduled", attempt: 1 })
    })

    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:01Z",
        task_id: 1,
        data: {
          event_id: "replayed-dag-start",
          event_type: "dag_execute_start",
          data: { iteration: 1 },
        },
      })
    })
    expect(screen.getByTestId("task-status").textContent).toBe("paused")
    expect(autoResume()).toMatchObject({ status: "scheduled", attempt: 1 })

    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        data: {
          event_id: "history-done",
          event_type: "historical_data_complete",
          data: {},
        },
      })
      onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:03Z",
        task_id: 1,
        status: "paused",
        ...pausedState,
      })
    })
    expect(screen.getByTestId("task-status").textContent).toBe("paused")
    expect(autoResume()).toMatchObject({ status: "scheduled", attempt: 1 })

    // Once replay is complete, the same trace kind is live and may infer
    // running. The notice stays fenced so a later pause at this fence can
    // show it again.
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:04Z",
        task_id: 1,
        data: {
          event_id: "live-dag-start",
          event_type: "dag_execute_start",
          data: { iteration: 2 },
        },
      })
    })
    expect(screen.getByTestId("task-status").textContent).toBe("running")
    expect(autoResume()).toMatchObject({ status: "scheduled", attempt: 1 })
  })

  it("keeps the known interruption when task_info temporarily reports auto_recovery as null", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    const pausedInfo = (autoRecoveryValue: unknown) => taskInfoMessage(1, {
      status: "paused",
      run_id: "run-1",
      state_version: 4,
      control_state: "paused",
      auto_recovery: autoRecoveryValue,
    })

    act(() => {
      onMessage?.(pausedInfo({
        reason: "persistence_failure",
        run_id: "run-1",
        state_version: 4,
      }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-auto-recovery").textContent).toContain("persistence_failure")
    })
    act(() => {
      onMessage?.(pausedInfo(null))
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-auto-recovery").textContent).toContain("persistence_failure")
    })
  })

  it("drops DAG/chat/task events for a background task while viewing a different one", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    // A background task (2) is still running while the viewer stays on task
    // 1 (seeded by SeedRunningTask) - its DAG burst, chat reply, and task_info
    // must not repaint task 1's view.
    act(() => {
      dagBurst(2).forEach((message) => onMessage?.(message))
      onMessage?.(assistantMessage("Stray reply from task 2", 2))
      // Unlike the shared taskInfoMessage() helper (which several
      // session-adoption tests rely on omitting), a real task_info frame for
      // task 2 also carries a top-level task_id (see
      // ws_trace_handlers.py's create_stream_event) - set it explicitly here
      // so this exercises the same envelope shape the guard actually checks.
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 2,
        data: {
          event_id: "task-info-2",
          event_type: "task_info",
          data: {
            id: 2,
            title: "Task 2",
            status: "completed",
            description: "Session task",
            created_at: "2026-05-27T05:00:00Z",
            updated_at: "2026-05-27T05:00:00Z",
          },
        },
      })
      // A real task_completed broadcast nests the task id at task.id, and
      // useWebSocket's normalizer (use-websocket.ts) lifts it into a
      // top-level task_id - exercise that exact shape too, not just the
      // trace_event envelope above. Also carries a file output that would
      // auto-open the file preview (dispatchAutoOpenPreview) if the stray
      // dispatch weren't dropped - OPEN_FILE_PREVIEW must be task-scoped too.
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:03Z",
        task_id: 2,
        task: { id: 2, status: "completed" },
        success: true,
        // Must be object-shaped ({file_id, filename}), matching what the
        // real backend broadcast sends (websocket.py's normalized_outputs) -
        // normalizeGeneratedPreviewFiles filters out any entry without a
        // file_id, so a bare string here would silently never reach
        // dispatchAutoOpenPreview at all, making the assertion below pass
        // even if the OPEN_FILE_PREVIEW guard were broken.
        file_outputs: [{ file_id: "task-2-report", filename: "report.pdf" }],
      } as TestWebSocketMessage)
    })
    await waitFor(() => {
      // dagBurst's dag_step_failed would otherwise flip this to "failed".
      expect(screen.getByTestId("dag-phase").textContent).toBe("")
    })
    expect(screen.getByTestId("steps-count").textContent).toBe("0")
    expect(screen.getByTestId("task-status").textContent).toBe("running")
    expect(screen.getByTestId("task-title").textContent).toBe("Test task")
    expect(screen.getByTestId("messages").textContent).not.toContain("Stray reply from task 2")
    expect(screen.getByTestId("preview-open").textContent).toBe("false")

    // The viewed task's own events must still apply normally - the guard
    // isn't blanket-dropping DAG/chat state, only cross-task events.
    act(() => {
      dagBurst(1).forEach((message) => onMessage?.(message))
    })
    await waitFor(() => {
      expect(screen.getByTestId("dag-phase").textContent).toBe("failed")
    })
    expect(screen.getByTestId("steps-count").textContent).toBe("1")
  })

  it("drops a foreign task_completed sent in the real production wire shape, not just the flat test shape", async () => {
    // use-websocket.ts's own normalizer (the "type": "task_completed" branch)
    // never hands handleMessage a flat message - it wraps the ENTIRE raw
    // frame under `.data` and lifts only `task_id` (from `data.task.id ??
    // data.task_id`) to the top level. The flat shape used elsewhere in this
    // file happens to also work (normalizeTaskCompletedMessage falls back to
    // the root object when `.data` is absent), but it never actually
    // exercises that `.data` fallback branch, or proves the top-level
    // ownership guard (which only ever reads the top-level task_id) still
    // works once task/success/file_outputs move under `.data` instead of
    // sitting next to it.
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:03Z",
        task_id: 2,
        data: {
          type: "task_completed",
          timestamp: "2026-05-27T05:00:03Z",
          task: { id: 2, status: "completed" },
          success: true,
          file_outputs: [{ file_id: "task-2-report", filename: "report.pdf" }],
        },
      } as unknown as TestWebSocketMessage)
    })
    // Give the (would-be, if the guard failed) dispatches a tick to land.
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(screen.getByTestId("task-status").textContent).toBe("running")
    expect(screen.getByTestId("preview-open").textContent).toBe("false")

    // The viewed task's own production-shaped completion must still apply.
    act(() => {
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:04Z",
        task_id: 1,
        data: {
          type: "task_completed",
          timestamp: "2026-05-27T05:00:04Z",
          task: { id: 1, status: "completed" },
          success: true,
        },
      } as unknown as TestWebSocketMessage)
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("completed")
    })
  })

  it("resets created_at/steps for a new turn_id instead of inheriting the prior run's", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    const dagExecutionMessage = (
      timestamp: string,
      data: Record<string, unknown>,
    ): TestWebSocketMessage => ({
      type: "trace_event",
      timestamp,
      task_id: 1,
      data: {
        event_id: `dag-execution-${timestamp}`,
        event_type: "dag_execution",
        data,
      },
    })

    // Run A: planning, then executing with one step.
    act(() => {
      onMessage?.(dagExecutionMessage("2026-05-27T05:00:02Z", { phase: "planning", turn_id: "turn-A" }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("dag-turn-id").textContent).toBe("turn-A")
    })
    expect(screen.getByTestId("dag-created-at").textContent).toBe("2026-05-27T05:00:02Z")

    act(() => {
      onMessage?.(dagExecutionMessage("2026-05-27T05:00:03Z", {
        phase: "executing",
        turn_id: "turn-A",
        steps: [{ id: "step-one", name: "Step one", dependencies: [] }],
      }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("steps-count").textContent).toBe("1")
    })
    // Later events for the SAME run must not reset created_at, even though
    // this event's own timestamp differs from run A's first event.
    expect(screen.getByTestId("dag-created-at").textContent).toBe("2026-05-27T05:00:02Z")

    // Run B starts (e.g. sendMessage's RESET_DAG_STATE guard raced and lost,
    // so the reducer never got to clear run A's dagExecution/steps first) -
    // a DIFFERENT turn_id must reset created_at to this event's own timestamp
    // and clear run A's steps, not inherit either.
    act(() => {
      onMessage?.(dagExecutionMessage("2026-05-27T05:00:04Z", { phase: "planning", turn_id: "turn-B" }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("dag-turn-id").textContent).toBe("turn-B")
    })
    expect(screen.getByTestId("dag-created-at").textContent).toBe("2026-05-27T05:00:04Z")
    expect(screen.getByTestId("steps-count").textContent).toBe("0")
  })

  it("does not treat a one-sided missing turn_id as a new run, in either direction", async () => {
    // A turn_id present on only one side (a legacy/history event that
    // predates this field, mixed with a modern one) can't be reliably
    // compared - both directions must fall back to "not a new run" rather
    // than guessing, or a legacy event arriving mid-run would wipe live
    // steps out from under it.
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    const dagExecutionMessage = (
      timestamp: string,
      data: Record<string, unknown>,
    ): TestWebSocketMessage => ({
      type: "trace_event",
      timestamp,
      task_id: 1,
      data: {
        event_id: `dag-execution-${timestamp}`,
        event_type: "dag_execution",
        data,
      },
    })

    // Tracked turn_id present ("turn-A"), incoming event has none (legacy
    // shape) - must not reset, AND must not wipe the tracked turn_id either
    // (SET_DAG_EXECUTION replaces the whole object, so without an explicit
    // carry-forward the legacy event would silently erase the run's
    // identity, blinding the new-run detection for the rest of the run).
    act(() => {
      onMessage?.(dagExecutionMessage("2026-05-27T05:00:02Z", {
        phase: "executing",
        turn_id: "turn-A",
        steps: [{ id: "step-one", name: "Step one", dependencies: [] }],
      }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("steps-count").textContent).toBe("1")
    })
    act(() => {
      onMessage?.(dagExecutionMessage("2026-05-27T05:00:03Z", { phase: "executing" }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("dag-created-at").textContent).toBe("2026-05-27T05:00:02Z")
    })
    expect(screen.getByTestId("steps-count").textContent).toBe("1")
    expect(screen.getByTestId("dag-turn-id").textContent).toBe("turn-A")

    // The tracked identity survived the legacy event above, so a further
    // same-run event must still read as a continuation...
    act(() => {
      onMessage?.(dagExecutionMessage("2026-05-27T05:00:04Z", { phase: "executing", turn_id: "turn-A" }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("dag-turn-id").textContent).toBe("turn-A")
    })
    expect(screen.getByTestId("dag-created-at").textContent).toBe("2026-05-27T05:00:02Z")
    expect(screen.getByTestId("steps-count").textContent).toBe("1")

    // ...and a genuinely NEW run must still be detected as new - the exact
    // regression the carry-forward exists to prevent: had the legacy event
    // wiped the tracked turn_id, this differing id would compare against
    // undefined and fall back to "not a new run", inheriting turn-A's
    // created_at (a wildly wrong elapsed time) and stale steps.
    act(() => {
      onMessage?.(dagExecutionMessage("2026-05-27T05:00:05Z", { phase: "planning", turn_id: "turn-B" }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("dag-turn-id").textContent).toBe("turn-B")
    })
    expect(screen.getByTestId("dag-created-at").textContent).toBe("2026-05-27T05:00:05Z")
    expect(screen.getByTestId("steps-count").textContent).toBe("0")
  })

  it("resets created_at/steps for a new turn_id via the bare dag_execution message type too", async () => {
    // The trace_event-wrapped shape above and this bare-message-type shape
    // are handled by two SEPARATE branches in handleMessage (this one is
    // what a live single-connection tracer actually sends while a task is
    // running) - a past version of this fix updated only the trace_event
    // branch and missed this one, so this exercises it directly.
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    const bareDagExecutionMessage = (
      timestamp: string,
      data: Record<string, unknown>,
    ): TestWebSocketMessage => ({
      type: "dag_execution",
      timestamp,
      task_id: 1,
      data,
    })

    act(() => {
      onMessage?.(bareDagExecutionMessage("2026-05-27T05:00:02Z", {
        phase: "executing",
        turn_id: "turn-A",
        steps: [{ id: "step-one", name: "Step one", dependencies: [] }],
      }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("steps-count").textContent).toBe("1")
    })
    expect(screen.getByTestId("dag-turn-id").textContent).toBe("turn-A")
    expect(screen.getByTestId("dag-created-at").textContent).toBe("2026-05-27T05:00:02Z")

    act(() => {
      onMessage?.(bareDagExecutionMessage("2026-05-27T05:00:05Z", { phase: "planning", turn_id: "turn-B" }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("dag-turn-id").textContent).toBe("turn-B")
    })
    expect(screen.getByTestId("dag-created-at").textContent).toBe("2026-05-27T05:00:05Z")
    expect(screen.getByTestId("steps-count").textContent).toBe("0")
  })

  it("resets dagExecution/steps once an ordinary new send's ack resolves on an existing DAG task", async () => {
    // The plain-path counterpart to the race-condition test below: no
    // task_completed clone in the middle, just an existing task with a
    // finished DAG plan and a normal new message sent into it - the ack
    // resolving alone must be enough to clear the stale run.
    let acknowledgeDelivery: (() => void) | undefined
    sendChatMessageMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          acknowledgeDelivery = () =>
            resolve({ client_message_id: "turn-2", turn_id: "turn-2" })
        })
    )

    let sendTurnTwo: (() => Promise<void> | undefined) | undefined
    let markTaskOneCompleted: (() => void) | undefined
    function OrdinaryResetProbe() {
      const { sendMessage, dispatch } = useApp()
      sendTurnTwo = () => sendMessage("A plain follow-up", { clientMessageId: "turn-2" })
      markTaskOneCompleted = () => {
        dispatch({
          type: "SET_CURRENT_TASK",
          payload: {
            id: "1",
            title: "Test task",
            status: "completed",
            description: "Test task",
            createdAt: "2026-05-27T05:00:00Z",
            updatedAt: "2026-05-27T05:00:00Z",
          },
        })
      }
      return null
    }

    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <OrdinaryResetProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      markTaskOneCompleted?.()
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        data: {
          event_id: "dag-execution-1",
          event_type: "dag_execution",
          data: {
            phase: "completed",
            turn_id: "turn-1",
            steps: [{ id: "step-one", name: "Step one", dependencies: [] }],
          },
        },
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("dag-turn-id").textContent).toBe("turn-1")
    })
    expect(screen.getByTestId("steps-count").textContent).toBe("1")

    let delivery: Promise<void> | undefined
    await act(async () => {
      delivery = sendTurnTwo?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(sendChatMessageMock).toHaveBeenCalledOnce()

    await act(async () => {
      acknowledgeDelivery?.()
      await delivery
    })
    expect(screen.getByTestId("dag-turn-id").textContent).toBe("")
    expect(screen.getByTestId("steps-count").textContent).toBe("0")
  })

  it("does not wipe a turn_id-less DAG run that arrives before the ack of the send that started it", async () => {
    // turn_id is optional (older backends/patterns never set it), and with
    // no dagExecution at all before the send, both the pre-send capture and
    // the post-ack read of `?.turn_id` are undefined - "undefined ===
    // undefined" can't tell "nothing happened" apart from "a genuinely new,
    // turn_id-less run just arrived". The guard must fall back to object
    // reference equality for that case (the pre-turn_id behavior), which
    // correctly sees the newly-arrived object as new and skips the reset.
    let acknowledgeDelivery: (() => void) | undefined
    sendChatMessageMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          acknowledgeDelivery = () =>
            resolve({ client_message_id: "turn-legacy", turn_id: "turn-legacy" })
        })
    )

    let sendTurn: (() => Promise<void> | undefined) | undefined
    let markTaskOneCompleted: (() => void) | undefined
    function LegacyRunProbe() {
      const { sendMessage, dispatch } = useApp()
      sendTurn = () => sendMessage("Start a DAG task", { clientMessageId: "turn-legacy" })
      markTaskOneCompleted = () => {
        dispatch({
          type: "SET_CURRENT_TASK",
          payload: {
            id: "1",
            title: "Test task",
            status: "completed",
            description: "Test task",
            createdAt: "2026-05-27T05:00:00Z",
            updatedAt: "2026-05-27T05:00:00Z",
          },
        })
      }
      return null
    }

    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <LegacyRunProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    // Terminal status so the send exercises the reset path (a running/paused
    // task short-circuits it as a continuation), and NO dagExecution at all.
    act(() => {
      markTaskOneCompleted?.()
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("completed")
    })
    expect(screen.getByTestId("dag-phase").textContent).toBe("")

    let delivery: Promise<void> | undefined
    await act(async () => {
      delivery = sendTurn?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(sendChatMessageMock).toHaveBeenCalledOnce()

    // The new turn's own DAG run starts broadcasting before the ack resolves,
    // from a backend that doesn't set turn_id.
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        data: {
          event_id: "dag-execution-legacy-1",
          event_type: "dag_execution",
          data: {
            phase: "executing",
            steps: [{ id: "step-one", name: "Step one", dependencies: [] }],
          },
        },
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("steps-count").textContent).toBe("1")
    })

    await act(async () => {
      acknowledgeDelivery?.()
      await delivery
    })
    // The freshly-arrived run survives the ack's reset attempt.
    expect(screen.getByTestId("dag-phase").textContent).toBe("executing")
    expect(screen.getByTestId("steps-count").textContent).toBe("1")
  })

  it("still resets stale dagExecution when a task_completed clone races ahead of a new turn's ack", async () => {
    // Regression coverage for the sendMessage reset guard: it used to compare
    // dagExecution by OBJECT REFERENCE, which the (unrelated, unmodified)
    // task_completed handler defeats - that handler unconditionally clones
    // currentState.dagExecution into a NEW object whenever it's truthy, even
    // for a turn that isn't a DAG turn at all. If that clone lands before this
    // send's own ack resolves, reference equality would wrongly read as
    // "something new arrived" and skip the reset, leaving turn 1's stale
    // plan/steps stuck in view. Comparing turn_id instead of the object
    // itself isn't fooled by the clone, since the id doesn't change.
    let acknowledgeDelivery: (() => void) | undefined
    sendChatMessageMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          acknowledgeDelivery = () =>
            resolve({ client_message_id: "turn-2", turn_id: "turn-2" })
        })
    )

    let sendTurnTwo: (() => Promise<void> | undefined) | undefined
    let markTaskOneCompleted: (() => void) | undefined
    function StaleCloneProbe() {
      const { sendMessage, dispatch } = useApp()
      sendTurnTwo = () => sendMessage("A plain follow-up", { clientMessageId: "turn-2" })
      markTaskOneCompleted = () => {
        dispatch({
          type: "SET_CURRENT_TASK",
          payload: {
            id: "1",
            title: "Test task",
            status: "completed",
            description: "Test task",
            createdAt: "2026-05-27T05:00:00Z",
            updatedAt: "2026-05-27T05:00:00Z",
          },
        })
      }
      return null
    }

    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <StaleCloneProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    // Turn 1's DAG run finished, and the task is now done - the state a
    // second, unrelated turn would be sent into.
    act(() => {
      markTaskOneCompleted?.()
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        data: {
          event_id: "dag-execution-1",
          event_type: "dag_execution",
          data: {
            phase: "completed",
            turn_id: "turn-1",
            steps: [{ id: "step-one", name: "Step one", dependencies: [] }],
          },
        },
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("dag-turn-id").textContent).toBe("turn-1")
    })
    expect(screen.getByTestId("steps-count").textContent).toBe("1")

    let delivery: Promise<void> | undefined
    await act(async () => {
      delivery = sendTurnTwo?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(sendChatMessageMock).toHaveBeenCalledOnce()

    // Before turn 2's ack resolves, a task_completed broadcast for task 1
    // arrives (e.g. a duplicate/replayed completion notice) - the existing
    // task_completed handler clones the still-turn-1 dagExecution into a new
    // object purely to sync its phase, without changing its turn_id.
    act(() => {
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:03Z",
        task_id: 1,
        task: { id: 1, status: "completed" },
        success: true,
      } as TestWebSocketMessage)
    })
    await waitFor(() => {
      expect(screen.getByTestId("dag-phase").textContent).toBe("completed")
    })
    // Still turn 1's data - the clone didn't introduce a new run.
    expect(screen.getByTestId("dag-turn-id").textContent).toBe("turn-1")
    expect(screen.getByTestId("steps-count").textContent).toBe("1")

    // Turn 2's ack now resolves - since nothing turn-2-specific arrived (no
    // new turn_id), the guard must still recognize turn 1's data as stale and
    // reset it, despite the object having been recloned in between.
    await act(async () => {
      acknowledgeDelivery?.()
      await delivery
    })
    expect(screen.getByTestId("dag-turn-id").textContent).toBe("")
    expect(screen.getByTestId("steps-count").textContent).toBe("0")
  })

  it("still resets a turn_id-LESS stale dagExecution when a task_completed clone races ahead of the ack", async () => {
    // The no-turn_id twin of the clone-race test above: with no turn_id on
    // either side, the reset guard falls back to comparing created_at (NOT
    // object reference - the clone changes the reference while keeping
    // created_at, which is exactly how a reference fallback wrongly read the
    // clone as "something new arrived" and skipped the reset).
    let acknowledgeDelivery: (() => void) | undefined
    sendChatMessageMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          acknowledgeDelivery = () =>
            resolve({ client_message_id: "turn-2", turn_id: "turn-2" })
        })
    )

    let sendTurnTwo: (() => Promise<void> | undefined) | undefined
    let markTaskOneCompleted: (() => void) | undefined
    function LegacyStaleCloneProbe() {
      const { sendMessage, dispatch } = useApp()
      sendTurnTwo = () => sendMessage("A plain follow-up", { clientMessageId: "turn-2" })
      markTaskOneCompleted = () => {
        dispatch({
          type: "SET_CURRENT_TASK",
          payload: {
            id: "1",
            title: "Test task",
            status: "completed",
            description: "Test task",
            createdAt: "2026-05-27T05:00:00Z",
            updatedAt: "2026-05-27T05:00:00Z",
          },
        })
      }
      return null
    }

    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <LegacyStaleCloneProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    // Turn 1's DAG finished - as a legacy event with NO turn_id.
    act(() => {
      markTaskOneCompleted?.()
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        data: {
          event_id: "dag-execution-1",
          event_type: "dag_execution",
          data: {
            phase: "completed",
            steps: [{ id: "step-one", name: "Step one", dependencies: [] }],
          },
        },
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("steps-count").textContent).toBe("1")
    })
    expect(screen.getByTestId("dag-turn-id").textContent).toBe("")

    let delivery: Promise<void> | undefined
    await act(async () => {
      delivery = sendTurnTwo?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(sendChatMessageMock).toHaveBeenCalledOnce()

    // The racing task_completed clones the (no-id) dagExecution into a new
    // object before the ack resolves.
    act(() => {
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:03Z",
        task_id: 1,
        task: { id: 1, status: "completed" },
        success: true,
      } as TestWebSocketMessage)
    })
    await waitFor(() => {
      expect(screen.getByTestId("dag-phase").textContent).toBe("completed")
    })
    expect(screen.getByTestId("steps-count").textContent).toBe("1")

    await act(async () => {
      acknowledgeDelivery?.()
      await delivery
    })
    expect(screen.getByTestId("dag-phase").textContent).toBe("")
    expect(screen.getByTestId("steps-count").textContent).toBe("0")
  })

  it("does not wipe a turn_id-less dagExecution that newly arrived from nothing during the ack await", async () => {
    // The case the no-turn_id fallback exists to protect: nothing was in
    // state when the send began, and the new turn's own (legacy, no-id) DAG
    // events land before the ack resolves. created_at going from undefined
    // to a value reads as "something new arrived" - the reset must skip.
    let acknowledgeDelivery: (() => void) | undefined
    sendChatMessageMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          acknowledgeDelivery = () =>
            resolve({ client_message_id: "turn-2", turn_id: "turn-2" })
        })
    )

    let sendTurnTwo: (() => Promise<void> | undefined) | undefined
    let markTaskOneCompleted: (() => void) | undefined
    function FreshArrivalProbe() {
      const { sendMessage, dispatch } = useApp()
      sendTurnTwo = () => sendMessage("Kick off a new run", { clientMessageId: "turn-2" })
      markTaskOneCompleted = () => {
        dispatch({
          type: "SET_CURRENT_TASK",
          payload: {
            id: "1",
            title: "Test task",
            status: "completed",
            description: "Test task",
            createdAt: "2026-05-27T05:00:00Z",
            updatedAt: "2026-05-27T05:00:00Z",
          },
        })
      }
      return null
    }

    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <FreshArrivalProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      markTaskOneCompleted?.()
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("completed")
    })
    expect(screen.getByTestId("dag-phase").textContent).toBe("")

    let delivery: Promise<void> | undefined
    await act(async () => {
      delivery = sendTurnTwo?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(sendChatMessageMock).toHaveBeenCalledOnce()

    // The new turn's own DAG starts broadcasting (legacy shape, no turn_id)
    // before the ack resolves.
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:05Z",
        task_id: 1,
        data: {
          event_id: "dag-execution-new",
          event_type: "dag_execution",
          data: {
            phase: "planning",
          },
        },
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("dag-phase").textContent).toBe("planning")
    })

    await act(async () => {
      acknowledgeDelivery?.()
      await delivery
    })
    // The freshly-arrived run survived the ack's reset attempt.
    expect(screen.getByTestId("dag-phase").textContent).toBe("planning")
    expect(screen.getByTestId("dag-created-at").textContent).toBe("2026-05-27T05:00:05Z")
  })

  it("does not flip a task back to running when its own terminal event landed during the ack await", async () => {
    // The optimistic terminal->running flip is a pre-send GUESS - a terminal
    // event accepted during the await (a fast non-DAG turn completing before
    // the ack resolves) is newer truth. Flipping over it would mark the
    // finished run as running again and clear the dagTerminatedAt the
    // reducer just stamped, unfreezing the Progress panel's elapsed clock.
    let acknowledgeDelivery: (() => void) | undefined
    sendChatMessageMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          acknowledgeDelivery = () =>
            resolve({ client_message_id: "turn-2", turn_id: "turn-2" })
        })
    )

    let sendTurnTwo: (() => Promise<void> | undefined) | undefined
    let markTaskOneFailed: (() => void) | undefined
    function TerminalDuringAwaitProbe() {
      const { sendMessage, dispatch } = useApp()
      sendTurnTwo = () => sendMessage("Run it again", { clientMessageId: "turn-2" })
      markTaskOneFailed = () => {
        dispatch({
          type: "SET_CURRENT_TASK",
          payload: {
            id: "1",
            title: "Test task",
            status: "failed",
            description: "Test task",
            createdAt: "2026-05-27T05:00:00Z",
            updatedAt: "2026-05-27T05:00:00Z",
          },
        })
      }
      return null
    }

    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <TerminalDuringAwaitProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      markTaskOneFailed?.()
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("failed")
    })

    let delivery: Promise<void> | undefined
    await act(async () => {
      delivery = sendTurnTwo?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(sendChatMessageMock).toHaveBeenCalledOnce()

    // The new turn completes (fast non-DAG run) BEFORE the ack resolves.
    act(() => {
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:07Z",
        task_id: 1,
        task: { id: 1, status: "completed" },
        success: true,
      } as TestWebSocketMessage)
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("completed")
    })
    expect(screen.getByTestId("task-dag-terminated-at").textContent).toBe("2026-05-27T05:00:07Z")

    await act(async () => {
      acknowledgeDelivery?.()
      await delivery
    })
    // The ack must NOT override the newer terminal truth.
    expect(screen.getByTestId("task-status").textContent).toBe("completed")
    expect(screen.getByTestId("task-dag-terminated-at").textContent).toBe("2026-05-27T05:00:07Z")
  })

  it("lets a terminal event's own timestamp replace a provisional task-metadata dagTerminatedAt", async () => {
    // Cold history load: the Task row arrives first, already terminal, and
    // dagTerminatedAt gets backfilled from mutable updatedAt (which may by
    // then reflect a post-execution title edit, NOT the real end time). The
    // replayed terminal event knows the real end time - it must replace the
    // provisional guess, while a second terminal delivery afterwards must
    // NOT push the now-authoritative value forward (first-write-wins).
    let seedColdCompletedTask: (() => void) | undefined
    function ColdHistoryProbe() {
      const { dispatch } = useApp()
      seedColdCompletedTask = () => {
        dispatch({
          type: "SET_CURRENT_TASK",
          payload: {
            id: "1",
            title: "Test task (renamed after completion)",
            status: "completed",
            description: "Test task",
            createdAt: "2026-05-27T05:00:00Z",
            // A post-execution title edit bumped this well past the run's
            // actual 05:01:00 end.
            updatedAt: "2026-05-27T09:00:00Z",
          },
        })
      }
      return null
    }

    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <ColdHistoryProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      seedColdCompletedTask?.()
    })
    // Backfilled (provisionally) from updatedAt - the only value available
    // before any terminal event replays.
    await waitFor(() => {
      expect(screen.getByTestId("task-dag-terminated-at").textContent).toBe("2026-05-27T09:00:00Z")
    })

    // The terminal event replays with the run's REAL end time.
    act(() => {
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:01:00Z",
        task_id: 1,
        task: { id: 1, status: "completed" },
        success: true,
      } as TestWebSocketMessage)
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-dag-terminated-at").textContent).toBe("2026-05-27T05:01:00Z")
    })

    // A duplicate terminal delivery must not move it again.
    act(() => {
      onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:02:30Z",
        task_id: 1,
        task: { id: 1, status: "completed" },
        success: true,
      } as TestWebSocketMessage)
    })
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(screen.getByTestId("task-dag-terminated-at").textContent).toBe("2026-05-27T05:01:00Z")
  })

  it("lets a task-level trace_error replace a provisional dagTerminatedAt on an ALREADY-failed task, but never decides the outcome itself", async () => {
    // trace_error alone must never be what marks a task failed (a global
    // trace_error can be logged without the task actually stopping) - it
    // only backstops the TIMESTAMP once the task is independently already
    // known failed (task_info established that on cold history load,
    // backfilling dagTerminatedAt from mutable updatedAt as a provisional
    // guess) and no proper terminal broadcast ever arrived to replace it.
    let seedColdFailedTask: (() => void) | undefined
    let seedColdRunningTask: (() => void) | undefined
    function ColdTraceErrorProbe() {
      const { dispatch } = useApp()
      seedColdFailedTask = () => {
        dispatch({
          type: "SET_CURRENT_TASK",
          payload: {
            id: "1",
            title: "Test task",
            status: "failed",
            description: "Test task",
            createdAt: "2026-05-27T05:00:00Z",
            updatedAt: "2026-05-27T09:00:00Z",
          },
        })
      }
      seedColdRunningTask = () => {
        dispatch({
          type: "SET_CURRENT_TASK",
          payload: {
            id: "1",
            title: "Test task",
            status: "running",
            description: "Test task",
            createdAt: "2026-05-27T05:00:00Z",
            updatedAt: "2026-05-27T05:00:00Z",
          },
        })
      }
      return null
    }

    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <ColdTraceErrorProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    // A task-level trace_error arriving while the task is still RUNNING must
    // not flip it to failed - some other event decides that, not this one.
    act(() => {
      seedColdRunningTask?.()
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:30Z",
        task_id: 1,
        data: {
          event_id: "trace-error-recoverable",
          event_type: "trace_error",
          data: { error_message: "a recoverable hiccup" },
        },
      })
    })
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(screen.getByTestId("task-status").textContent).toBe("running")
    expect(screen.getByTestId("task-dag-terminated-at").textContent).toBe("")

    // Now the task is independently known failed (cold history's task_info),
    // with a provisional dagTerminatedAt backfilled from mutable updatedAt.
    act(() => {
      seedColdFailedTask?.()
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-dag-terminated-at").textContent).toBe("2026-05-27T09:00:00Z")
    })

    // The replayed global trace_error carries the REAL failure timestamp -
    // it must replace the provisional backfill.
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:01:15Z",
        task_id: 1,
        data: {
          event_id: "trace-error-global",
          event_type: "trace_error",
          data: { error_message: "fatal error" },
        },
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-dag-terminated-at").textContent).toBe("2026-05-27T05:01:15Z")
    })

    // A second trace_error afterward must not push the now-authoritative
    // value forward (first-write-wins).
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:03:00Z",
        task_id: 1,
        data: {
          event_id: "trace-error-duplicate",
          event_type: "trace_error",
          data: { error_message: "fatal error" },
        },
      })
    })
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(screen.getByTestId("task-dag-terminated-at").textContent).toBe("2026-05-27T05:01:15Z")
  })

  it("does not let replayed liveness events flip a terminal task back to running during a history load", async () => {
    // Replayed activity events (llm_call_start & co) optimistically infer
    // "running" from the fact that work is happening - but during a history
    // load that work already finished. Flipping the authoritative terminal
    // status would clear dagTerminatedAt and let the Progress panel auto-open
    // for a task that is merely being VIEWED.
    let seedCompletedTask: (() => void) | undefined
    function TerminalHistoryProbe() {
      const { dispatch } = useApp()
      seedCompletedTask = () => {
        dispatch({
          type: "SET_CURRENT_TASK",
          payload: {
            id: "1",
            title: "Test task",
            status: "completed",
            description: "Test task",
            createdAt: "2026-05-27T05:00:00Z",
            updatedAt: "2026-05-27T05:01:00Z",
          },
        })
      }
      return null
    }

    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <TerminalHistoryProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      seedCompletedTask?.()
      // Connecting is what arms the history load (isHistoricalDataLoadingRef).
      webSocketOptions.current?.onConnect?.()
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("completed")
    })

    // A replayed llm_call_start lands mid-history-load.
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:30Z",
        task_id: 1,
        data: {
          event_id: "llm-start-replayed",
          event_type: "llm_call_start",
          data: { model_name: "test-model" },
        },
      })
    })
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(screen.getByTestId("task-status").textContent).toBe("completed")
    expect(screen.getByTestId("task-dag-terminated-at").textContent).toBe("2026-05-27T05:01:00Z")

    // Once the history load actually completes, LIVE activity events must
    // still be able to flip a (genuinely re-run) terminal task to running -
    // the gate is scoped to the load, not to terminal tasks forever.
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:02:00Z",
        task_id: 1,
        data: {
          event_id: "history-done",
          event_type: "historical_data_complete",
          data: {},
        },
      })
    })
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:02:01Z",
        task_id: 1,
        data: {
          event_id: "llm-start-live",
          event_type: "llm_call_start",
          data: { model_name: "test-model" },
        },
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })
  })

  it("drops a dag_execution update whose phase is absent or unknown instead of synthesizing an active run", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    // A bare legacy dag_execution frame with an EMPTY payload - an earlier
    // version normalized this to phase "executing", conjuring a blank
    // in-progress DAG (and an auto-opened Progress panel) out of nothing.
    act(() => {
      onMessage?.({
        type: "dag_execution",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        data: {},
      } as TestWebSocketMessage)
    })
    // An unknown future/malformed phase string must be dropped too.
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:03Z",
        task_id: 1,
        data: {
          event_id: "dag-execution-mystery",
          event_type: "dag_execution",
          data: { phase: "mystery_phase", steps: [{ id: "s1", name: "Step", dependencies: [] }] },
        },
      })
    })
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(screen.getByTestId("dag-phase").textContent).toBe("")
    expect(screen.getByTestId("steps-count").textContent).toBe("0")

    // A well-formed update right after still applies - the drop is per-frame,
    // not sticky.
    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:04Z",
        task_id: 1,
        data: {
          event_id: "dag-execution-valid",
          event_type: "dag_execution",
          data: { phase: "executing", turn_id: "turn-A" },
        },
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("dag-phase").textContent).toBe("executing")
    })
  })

  it("clears dagExecution/steps when switching to a different task", async () => {
    let switchTask: (() => void) | undefined
    function SwitchingTaskProbe() {
      const { setTaskId } = useApp()
      switchTask = () => setTaskId(2, { navigate: false })
      return null
    }

    render(
      <AppProvider token="token">
        <SeedExistingTask />
        <SwitchingTaskProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      dagBurst(1).forEach((message) => onMessage?.(message))
    })
    await waitFor(() => {
      expect(screen.getByTestId("steps-count").textContent).toBe("1")
    })
    expect(screen.getByTestId("dag-phase").textContent).toBe("failed")

    act(() => {
      switchTask?.()
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-id").textContent).toBe("2")
    })
    expect(screen.getByTestId("dag-phase").textContent).toBe("")
    expect(screen.getByTestId("steps-count").textContent).toBe("0")
  })

  it("normalizes uppercase task info status before syncing processing state", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
      expect(screen.getByTestId("processing").textContent).toBe("true")
    })

    act(() => {
      onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:02Z",
        data: {
          event_id: "task-info-1",
          event_type: "task_info",
          data: {
            id: 1,
            title: "Test task",
            description: "Test task",
            status: "FAILED",
            created_at: "2026-05-27T05:00:00Z",
            updated_at: "2026-05-27T05:00:02Z",
          },
        },
      })
    })

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("failed")
      expect(screen.getByTestId("processing").textContent).toBe("false")
    })
  })

  it("retains persisted runtime-extension bindings from task info", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:02Z",
        data: {
          event_id: "task-info-runtime-1",
          event_type: "task_info",
          data: {
            id: 1,
            title: "Test task",
            description: "Test task",
            status: "COMPLETED",
            created_at: "2026-05-27T05:00:00Z",
            updated_at: "2026-05-27T05:00:02Z",
            runtime_extension_bindings: ["local_browser"],
          },
        },
      })
    })

    await waitFor(() => {
      expect(
        screen.getByTestId("task-runtime-extension-bindings"),
      ).toHaveTextContent(JSON.stringify(["local_browser"]))
    })
  })

  it("shows websocket error payloads and syncs task status when provided", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
      expect(screen.getByTestId("processing").textContent).toBe("true")
    })

    act(() => {
      onMessage?.({
        type: "task_started",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        status: "running",
        run_id: "run-1",
        state_version: 4,
        control_state: "running",
      })
      onMessage?.({
        type: "error",
        timestamp: "2026-05-27T05:00:03Z",
        message: "No live execution found to pause",
        task: {
          id: 1,
          status: "failed",
        },
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("failed")
      expect(screen.getByTestId("processing").textContent).toBe("false")
      expect(screen.getByTestId("messages").textContent).toContain(
        "No live execution found to pause"
      )
    })
  })

  it("keeps running state for non-terminal agent errors without task status", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
      expect(screen.getByTestId("processing").textContent).toBe("true")
    })

    act(() => {
      onMessage?.({
        type: "agent_error",
        timestamp: "2026-05-27T05:00:04Z",
        data: {
          type: "agent_error",
          message:
            "Task is currently busy; please wait for the previous turn to finish before sending another message.",
        },
      })
    })

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
      expect(screen.getByTestId("processing").textContent).toBe("true")
      expect(screen.getByTestId("messages").textContent).toContain(
        "Task is currently busy"
      )
    })
  })

  it("syncs terminal agent errors when task status is provided", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
      expect(screen.getByTestId("processing").textContent).toBe("true")
    })

    act(() => {
      onMessage?.({
        type: "agent_error",
        timestamp: "2026-05-27T05:00:05Z",
        data: {
          type: "agent_error",
          error_code: "task_execution_failed",
          message: "provider token=secret",
          task: {
            id: 1,
            status: "failed",
          },
        },
      })
    })

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("failed")
      expect(screen.getByTestId("processing").textContent).toBe("false")
      expect(screen.getByTestId("messages").textContent).toContain(
        "clientErrors.taskExecutionFailed"
      )
      expect(screen.getByTestId("messages").textContent).not.toContain("token=secret")
    })
  })

  it.each(
    [
      { name: "object", value: { code: "task_execution_failed" } },
      { name: "number", value: 42 },
      { name: "array", value: ["task_execution_failed"] },
      { name: "boolean", value: true },
      { name: "null", value: null },
    ].flatMap(({ name, value }) => [
      { location: "nested", name, value },
      { location: "root", name, value },
    ]),
  )("fails closed for a $location $name WebSocket error code", async ({ location, value }) => {
    render(
      <AppProvider token="token">
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.(location === "nested"
        ? {
            type: "agent_error",
            timestamp: "2026-05-27T05:00:05Z",
            data: {
              type: "agent_error",
              error_code: value,
              message: "provider token=secret",
            },
          }
        : {
            type: "agent_error",
            timestamp: "2026-05-27T05:00:05Z",
            error_code: value,
            message: "provider token=secret",
          })
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain("Unknown error")
    })
    expect(screen.getByTestId("messages").textContent).not.toContain("token=secret")
  })

  it.each(
    (["error", "agent_error", "task_error"] as const).flatMap((eventType) => [
      { eventType, location: "nested" as const },
      { eventType, location: "root" as const },
    ]),
  )("hides absent-code $eventType prose at the untrusted $location boundary", async ({ eventType, location }) => {
    render(
      <AppProvider
        token="public-token"
        transport={{ legacyErrorProse: "untrusted" }}
      >
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()
    expect(webSocketOptions.current?.legacyErrorProse).toBe("untrusted")
    const secret = "provider=openai path=/srv/private token=secret"

    act(() => {
      onMessage?.(location === "nested"
        ? {
            type: eventType,
            timestamp: "2026-05-27T05:00:05Z",
            data: { type: eventType, message: secret },
          }
        : {
            type: eventType,
            timestamp: "2026-05-27T05:00:05Z",
            message: secret,
          } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain("Unknown error")
    })
    expect(screen.getByTestId("messages").textContent).not.toContain(secret)
  })

  it("preserves absent-code legacy prose for the authenticated default transport", async () => {
    render(
      <AppProvider token="authenticated-token">
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()
    expect(webSocketOptions.current?.legacyErrorProse).toBe("trusted")

    act(() => {
      onMessage?.({
        type: "agent_error",
        timestamp: "2026-05-27T05:00:05Z",
        data: {
          type: "agent_error",
          message: "Legacy actionable authenticated error",
        },
      })
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "Legacy actionable authenticated error",
      )
    })
  })

  it.each(
    (["error", "agent_error", "task_error"] as const).flatMap((eventType) => [
      { eventType, location: "nested" as const },
      { eventType, location: "root" as const },
    ]),
  )("localizes recognized $location codes for untrusted $eventType events", async ({ eventType, location }) => {
    render(
      <AppProvider
        token="public-token"
        transport={{ legacyErrorProse: "untrusted" }}
      >
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.(location === "nested"
        ? {
            type: eventType,
            timestamp: "2026-05-27T05:00:05Z",
            data: {
              type: eventType,
              error_code: "task_execution_failed",
              message: "provider token=secret",
            },
          }
        : {
            type: eventType,
            timestamp: "2026-05-27T05:00:05Z",
            error_code: "task_execution_failed",
            message: "provider token=secret",
          } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "clientErrors.taskExecutionFailed",
      )
    })
    expect(screen.getByTestId("messages").textContent).not.toContain("token=secret")
  })

  it("stops processing when a task waits for user input", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
      expect(screen.getByTestId("processing").textContent).toBe("true")
    })

    act(() => {
      onMessage?.({
        type: "task_waiting_for_user",
        timestamp: "2026-05-27T05:00:06Z",
        question: "Which file should I use?",
        interactions: [],
        request_id: "inputreq_0011223344556677889900aabbccddee",
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe(
        "waiting_for_user"
      )
      expect(screen.getByTestId("processing").textContent).toBe("false")
      expect(screen.getByTestId("messages").textContent).toContain(
        "Which file should I use?"
      )
      expect(screen.getByTestId("messages").textContent).toContain(
        "inputreq_0011223344556677889900aabbccddee"
      )
      expect(screen.getByTestId("waiting-request-id").textContent).toBe(
        "inputreq_0011223344556677889900aabbccddee"
      )
    })
  })

  it("keeps the request identity when paired waiting producers publish the same prompt", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("running")
    })

    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:05Z",
        task_id: 1,
        data: {
          event_id: "agent-r1",
          event_type: "agent_message",
          data: {
            message: "Which file should I use?",
            content: "Which file should I use?",
            role: "assistant",
            expect_response: true,
            request_id: "inputreq_r1",
          },
        },
      })
      webSocketOptions.current?.onMessage?.({
        type: "task_waiting_for_user",
        timestamp: "2026-05-27T05:00:06Z",
        task_id: 1,
        question: "Which file should I use?",
        interactions: [],
        request_id: "inputreq_r1",
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      const rendered = JSON.parse(
        screen.getByTestId("messages").textContent || "[]",
      ) as Array<{
        role: string
        content: string
        interactionRequestId?: string
      }>
      const matchingAssistantMessages = rendered.filter(
        (message) =>
          message.role === "assistant" &&
          message.content === "Which file should I use?",
      )
      expect(matchingAssistantMessages).toEqual([expect.objectContaining({
        interactionRequestId: "inputreq_r1",
      })])
    })
  })

  const renderRunningTaskProbe = async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )
    await waitFor(() => expect(screen.getByTestId("task-status").textContent).toBe("running"))
  }

  const publishTraceEvent = (
    event_type: string,
    data: Record<string, unknown>,
    timestamp = "2026-05-27T05:00:05Z",
  ) => webSocketOptions.current?.onMessage?.({
    type: "trace_event",
    timestamp,
    task_id: 1,
    data: { event_type, data },
  })

  const publishWaitingOccurrence = (
    prompt: string,
    requestId?: string,
    timestamp = "2026-05-27T05:00:05Z",
  ) => {
    publishTraceEvent("agent_message", {
      message: prompt, role: "assistant", expect_response: true, request_id: requestId,
    }, timestamp)
    webSocketOptions.current?.onMessage?.({
      type: "task_waiting_for_user",
      timestamp,
      task_id: 1,
      question: prompt,
      interactions: [],
      request_id: requestId,
    } as TestWebSocketMessage)
  }

  const assistantMessagesFor = (prompt: string) => (
    JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
      role: string
      content: string
      interactionRequestId?: string
    }>
  ).filter((message) => message.role === "assistant" && message.content === prompt)

  it("keeps identical prompts from different waiting occurrences separate", async () => {
    await renderRunningTaskProbe()
    act(() => {
      publishWaitingOccurrence("Which file should I use?", "inputreq_r1")
      publishWaitingOccurrence("Which file should I use?", "inputreq_r2", "2026-05-27T05:00:07Z")
    })

    await waitFor(() => {
      expect(assistantMessagesFor("Which file should I use?")).toEqual([
        expect.objectContaining({ interactionRequestId: "inputreq_r1" }),
        expect.objectContaining({ interactionRequestId: "inputreq_r2" }),
      ])
      expect(screen.getByTestId("waiting-request-id").textContent).toBe(
        "inputreq_r2",
      )
    })
  })

  it("keeps ai_message dedupe independent of request identity", async () => {
    await renderRunningTaskProbe()
    act(() => {
      for (const request_id of ["inputreq_r1", "inputreq_r2"]) {
        publishTraceEvent("ai_message", {
          message: "Same final answer", role: "assistant", request_id,
        })
      }
    })
    expect(assistantMessagesFor("Same final answer")).toHaveLength(1)
  })

  it("keeps delimiter-like legacy content distinct from an identified occurrence", async () => {
    await renderRunningTaskProbe()
    act(() => {
      publishTraceEvent("agent_message", {
        message: "Choose file:occurrence:inputreq_r2", role: "assistant",
      })
      publishWaitingOccurrence("Choose file", "inputreq_r2")
    })
    expect(assistantMessagesFor("Choose file:occurrence:inputreq_r2")).toHaveLength(1)
    expect(assistantMessagesFor("Choose file")).toEqual([
      expect.objectContaining({ interactionRequestId: "inputreq_r2" }),
    ])
  })

  it("continues to content-dedupe id-less legacy waiting siblings", async () => {
    await renderRunningTaskProbe()
    act(() => publishWaitingOccurrence("Which legacy file should I use?"))
    await waitFor(() => expect(
      assistantMessagesFor("Which legacy file should I use?"),
    ).toHaveLength(1))
  })

  it("lets the latest identified occurrence suppress an id-less legacy sibling for 30 seconds", async () => {
    await renderRunningTaskProbe()
    const prompt = "Which compatibility file should I use?"
    vi.useFakeTimers()
    try {
      act(() => {
        publishWaitingOccurrence(prompt, "inputreq_r1")
        vi.advanceTimersByTime(20_000)
        publishWaitingOccurrence(prompt, "inputreq_r2")
        vi.advanceTimersByTime(11_000)
        publishTraceEvent("react_task_end", {
          result: { status: "waiting_for_user", message: prompt },
        })
      })

      expect(assistantMessagesFor(prompt)).toEqual([
        expect.objectContaining({ interactionRequestId: "inputreq_r1" }),
        expect.objectContaining({ interactionRequestId: "inputreq_r2" }),
      ])
    } finally {
      vi.useRealTimers()
    }
  })

  it("keeps a projected waiting occurrence together over stale nested legacy fields", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    await waitFor(() => expect(screen.getByTestId("task-status").textContent).toBe("running"))

    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_waiting_for_user",
        timestamp: "2026-05-27T05:00:06Z",
        question: "Which projected hotel should I use?",
        interactions: [{ type: "text_input", field: "hotel", label: "Hotel" }],
        request_id: "inputreq_0011223344556677889900aabbccddee",
        data: {
          question: "Which stale city should I use?",
          interactions: [{ type: "text_input", field: "city", label: "City" }],
        },
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain("Which projected hotel should I use?")
      expect(screen.getByTestId("messages").textContent).not.toContain("Which stale city should I use?")
      expect(screen.getByTestId("waiting-interactions").textContent).toContain("hotel")
      expect(screen.getByTestId("waiting-interactions").textContent).not.toContain("city")
      expect(screen.getByTestId("waiting-request-id").textContent).toBe(
        "inputreq_0011223344556677889900aabbccddee"
      )
    })
  })

  it("replaces structured interactions when a concurrent wait becomes text-only", async () => {
    await renderRunningTaskProbe()

    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_waiting_for_user",
        timestamp: "2026-05-27T05:00:06Z",
        task_id: 1,
        question: "Which city should I use?",
        interactions: [{ type: "text_input", field: "city", label: "City" }],
        request_id: "inputreq_r1",
      } as TestWebSocketMessage)
      webSocketOptions.current?.onMessage?.({
        type: "task_waiting_for_user",
        timestamp: "2026-05-27T05:00:07Z",
        task_id: 1,
        question: "Anything else I should know?",
        interactions: [],
        request_id: "inputreq_r2",
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("waiting-request-id").textContent).toBe(
        "inputreq_r2"
      )
      expect(screen.getByTestId("waiting-interactions").textContent).toBe("[]")
      expect(assistantMessagesFor("Anything else I should know?")).toEqual([
        expect.objectContaining({ interactionRequestId: "inputreq_r2" }),
      ])
    })
  })

  it("passes the persistent Session transport contract and sends the first taskless turn only through the socket", async () => {
    const transport = makeSessionTransport()
    const acknowledgement = deferred<{
      client_message_id: string
      turn_id: string
    }>()
    sendChatMessageMock.mockReturnValueOnce(acknowledgement.promise)

    render(
      <AppProvider token="token" transport={transport}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )

    expect(webSocketOptions.current?.connection).toEqual(
      transport.session.connection
    )
    expect(webSocketOptions.current?.deliveryGeneration).toBe(0)
    expect(webSocketOptions.current?.onSessionConnectionClose).toBe(
      transport.session.onConnectionClose
    )
    expect(webSocketOptions.current?.onSessionConnectionFailure).toBe(
      transport.session.onConnectionFailure
    )
    act(() => webSocketOptions.current?.onConnect?.())
    expect(transport.session.onConnectionOpen).toHaveBeenCalledWith(
      transport.session.connection?.identity,
    )
    expect(webSocketOptions.current?.uploadFiles).toEqual(expect.any(Function))

    let delivery!: Promise<void>
    act(() => {
      delivery = getSessionControls().sendMessage("First Session turn", {
        clientMessageId: "session-turn-1",
      })
    })

    expect(apiRequestMock).not.toHaveBeenCalled()
    expect(sendChatMessageMock).toHaveBeenCalledWith(
      "First Session turn",
      undefined,
      undefined,
      "session-turn-1",
      undefined,
    )
    expect(screen.getByTestId("messages").textContent).not.toContain(
      "First Session turn"
    )

    await act(async () => {
      acknowledgement.resolve({
        client_message_id: "session-turn-1",
        turn_id: "session-turn-1",
      })
      await delivery
    })

    expect(screen.getByTestId("messages").textContent).toContain(
      "First Session turn"
    )
    expect(apiRequestMock).not.toHaveBeenCalled()
  })

  it("forwards the rendered interaction request id to the Session socket", async () => {
    const transport = makeSessionTransport()
    render(
      <AppProvider token="token" transport={transport}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onConnect?.())
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(42)))
    await waitFor(() => expect(screen.getByTestId("task-id").textContent).toBe("42"))

    await act(async () => {
      await getSessionControls().sendMessage("City: Sydney", {
        clientMessageId: "answer-q1",
        metadata: {
          request_id: "inputreq_0011223344556677889900aabbccddee",
        },
      })
    })

    expect(sendChatMessageMock).toHaveBeenLastCalledWith(
      "City: Sydney",
      undefined,
      undefined,
      "answer-q1",
      "inputreq_0011223344556677889900aabbccddee",
    )
  })

  describe("Session upload-only attachments", () => {
    function RenderedMessagesProbe() {
      const { state } = useApp()
      return (
        <div data-testid="rendered-messages">
          {state.messages.map((message) => <div key={message.id}>{message.content}</div>)}
        </div>
      )
    }

    const attachments = { accept: ".pdf,.png", maxFiles: 3, maxFileBytes: 1024 }
    const uploaded = [
      {
        kind: "uploaded" as const,
        fileId: "0b1e5c9e-3f1a-4a63-9b0e-6c1d2f3a4b5c",
        name: "report.pdf",
        size: 11,
        type: "application/pdf",
      },
      {
        kind: "uploaded" as const,
        fileId: "7d2f0c1a-8b3e-4c55-a1f0-2e9d4b6c8a10",
        name: "chart.png",
        size: 22,
        type: "image/png",
      },
    ]
    const withAttachments = () => {
      const transport = makeSessionTransport()
      return {
        ...transport,
        session: { ...transport.session, attachments },
      }
    }

    it("keeps files disabled and previews closed with the attachments option", () => {
      render(
        <AppProvider token="token" transport={withAttachments()}>
          <SessionControlsProbe />
        </AppProvider>
      )

      expect(screen.getByTestId("files-disabled").textContent).toBe("true")
      expect(() => getSessionControls().getFilePreviewUrl("manual-file")).toThrow(
        "Files are disabled for this conversation.",
      )
      expect(() => getSessionControls().getFileDownloadUrl("manual-file")).toThrow()
    })

    it("sends the uploaded file ids and the per-message limit and shows the file names in the bubble", async () => {
      render(
        <AppProvider token="token" transport={withAttachments()}>
          <SessionControlsProbe />
          <RenderedMessagesProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onConnect?.())

      await act(async () => {
        await getSessionControls().sendMessage(
          "see attached",
          { clientMessageId: "with-files" },
          [],
          { uploadedFiles: uploaded },
        )
      })

      expect(sendChatMessageMock).toHaveBeenLastCalledWith(
        "see attached",
        [],
        undefined,
        "with-files",
        undefined,
        { fileIds: uploaded.map((file) => file.fileId), maxFileIds: 3 },
      )
      const bubbles = screen.getByTestId("rendered-messages").textContent ?? ""
      expect(bubbles).toContain("report.pdf")
      expect(bubbles).toContain("chart.png")
    })

    it("sends a plain Session turn without a sixth argument when nothing was uploaded", async () => {
      render(
        <AppProvider token="token" transport={withAttachments()}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onConnect?.())

      await act(async () => {
        await getSessionControls().sendMessage("plain", { clientMessageId: "plain-1" }, [], { uploadedFiles: [] })
      })

      expect(sendChatMessageMock.mock.calls.at(-1)).toHaveLength(5)
    })

    it("still rejects File objects while files are disabled", async () => {
      render(
        <AppProvider token="token" transport={withAttachments()}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onConnect?.())
      const file = new File(["x"], "x.pdf", { type: "application/pdf" })

      await expect(getSessionControls().sendMessage("with file", {}, [file])).rejects.toThrow(
        "Files are disabled for this conversation.",
      )
      expect(sendChatMessageMock).not.toHaveBeenCalled()
    })

    it("refuses uploaded files from a send made before the transport withdrew attachments", async () => {
      const { rerender } = render(
        <AppProvider token="token" transport={withAttachments()}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onConnect?.())
      const sendFromEarlierRender = getSessionControls().sendMessage

      rerender(
        <AppProvider token="token" transport={makeSessionTransport()}>
          <SessionControlsProbe />
        </AppProvider>
      )

      await expect(sendFromEarlierRender(
        "late", { clientMessageId: "late-1" }, [], { uploadedFiles: uploaded },
      )).rejects.toThrow("Attachments are not available")
      expect(sendChatMessageMock).not.toHaveBeenCalled()
    })

    it.each([
      ["lowers the per-message limit", { ...attachments, maxFiles: 1 }, 1],
      ["withdraws attachments", undefined, undefined],
    ])("checks a resent frame against the attachments current at the resend when the new session %s", async (_name, next, limitAtResend) => {
      sendChatMessageMock.mockRejectedValueOnce(
        new MessageDeliveryError("lost", "outcome_unknown", { connectionLost: true }),
      )
      const tree = (identity: string, current?: typeof attachments) => {
        const transport = makeSessionTransport(makeSessionConnection(identity))
        return (
          <AppProvider
            token="token"
            transport={{ ...transport, session: { ...transport.session, ...(current ? { attachments: current } : {}) } }}
          >
            <SessionControlsProbe />
          </AppProvider>
        )
      }
      const { rerender } = render(tree("session-one", attachments))
      act(() => webSocketOptions.current?.onConnect?.())
      const outcome = getSessionControls().sendMessage(
        "see attached", { clientMessageId: "resent" }, [], { uploadedFiles: uploaded },
      ).then(() => "ok", (error: Error) => error)
      await act(async () => {})

      rerender(tree("session-two", next))
      act(() => webSocketOptions.current?.onConnect?.())
      await act(async () => { await outcome })

      const fileIds = uploaded.map((file) => file.fileId)
      expect(sendChatMessageMock.mock.calls.map((call) => call[5])).toEqual([
        { fileIds, maxFileIds: 3 },
        { fileIds, maxFileIds: limitAtResend },
      ])
    })

    it("rejects uploaded files when the transport does not offer attachments", async () => {
      render(
        <AppProvider token="token" transport={makeSessionTransport()}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onConnect?.())

      await expect(getSessionControls().sendMessage(
        "sneaky", { clientMessageId: "no-cap" }, [], { uploadedFiles: uploaded },
      )).rejects.toThrow("Attachments are not available")
      expect(sendChatMessageMock).not.toHaveBeenCalled()
    })
  })

  describe("a delivery declaration on a send", () => {
    const mount = (transport: "session" | "task") => {
      render(transport === "session"
        ? <AppProvider token="token" transport={makeSessionTransport()}><SessionControlsProbe /></AppProvider>
        : <AppProvider token="token"><SeedRunningTask /><SessionControlsProbe /></AppProvider>)
      act(() => webSocketOptions.current?.onConnect?.())
    }
    const send = (config: Record<string, unknown>) => act(async () => getSessionControls()
      .sendMessage("continue", config)
      .then(() => "ok", (error: unknown) => error))

    const announce = (capabilities: readonly string[]) =>
      act(() => webSocketOptions.current?.onConnectionCapabilities?.(capabilities))
    const NEW_TURN_CAPABILITIES = ["heartbeat", "conversation_attached", "delivery_new_turn"]

    it("passes a new-turn declaration to the chat frame on the Session transport", async () => {
      mount("session")
      announce(NEW_TURN_CAPABILITIES)

      expect(await send({ clientMessageId: "declared", delivery: "new_turn" })).toBe("ok")
      expect(await send({ clientMessageId: "declared-source", delivery: "new_turn", sourceTaskId: 101 })).toBe("ok")

      expect(sendChatMessageMock.mock.calls).toEqual([
        ["continue", undefined, undefined, "declared", undefined, undefined, undefined, "new_turn"],
        ["continue", undefined, undefined, "declared-source", undefined, undefined, 101, "new_turn"],
      ])
    })

    it("passes a spoken send to the chat frame with the voice marker as the ninth argument", async () => {
      mount("session")

      expect(await send({ clientMessageId: "spoken", inputMode: "voice" })).toBe("ok")

      expect(sendChatMessageMock.mock.calls).toEqual([
        ["continue", undefined, undefined, "spoken", undefined, undefined, undefined, undefined, "voice"],
      ])
    })

    it.each([
      ["a new-turn declaration", { delivery: "new_turn" }],
      ["a send-now declaration", { delivery: "send_now" }],
      ["a conversation source", { sourceTaskId: 101 }],
    ] as const)("a spoken send refuses %s", async (_label, extra) => {
      mount("session")
      announce(NEW_TURN_CAPABILITIES)

      const outcome = await send({ clientMessageId: "spoken-both", inputMode: "voice", ...extra })

      expect(outcome).toBeInstanceOf(MessageDeliveryError)
      expect(outcome).toMatchObject({
        message: "A spoken message cannot carry a delivery declaration or a source.",
        disposition: "not_sent",
      })
      expect(sendChatMessageMock).not.toHaveBeenCalled()
    })

    it("passes a declaration together with uploaded files", async () => {
      const transport = makeSessionTransport()
      const fileId = "0b1e5c9e-3f1a-4a63-9b0e-6c1d2f3a4b5c"
      render(
        <AppProvider
          token="token"
          transport={{ ...transport, session: { ...transport.session, attachments: { accept: ".pdf", maxFiles: 3, maxFileBytes: 1024 } } }}
        >
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onConnect?.())
      announce(NEW_TURN_CAPABILITIES)

      await act(async () => {
        await getSessionControls().sendMessage(
          "continue",
          { clientMessageId: "both", delivery: "new_turn" },
          [],
          { uploadedFiles: [{ kind: "uploaded", fileId, name: "a.pdf", size: 1, type: "application/pdf" }] },
        )
      })

      expect(sendChatMessageMock).toHaveBeenLastCalledWith(
        "continue", [], undefined, "both", undefined, { fileIds: [fileId], maxFileIds: 3 }, undefined, "new_turn",
      )
    })

    it("treats an empty request id as no request id", async () => {
      mount("session")
      announce(NEW_TURN_CAPABILITIES)

      expect(await send({
        clientMessageId: "blank", delivery: "new_turn", metadata: { request_id: "" },
      })).toBe("ok")

      expect(sendChatMessageMock.mock.calls.at(-1)?.[4]).toBeUndefined()
      expect(sendChatMessageMock.mock.calls.at(-1)?.[7]).toBe("new_turn")
    })

    it.each([
      ["no capabilities frame has arrived", null],
      ["the capabilities frame does not list the capability", ["heartbeat", "conversation_attached"]],
    ])("refuses a declaration when %s", async (_name, capabilities) => {
      mount("session")
      if (capabilities) announce(capabilities)

      expect(await send({ clientMessageId: "undeclared", delivery: "new_turn" })).toMatchObject({
        message: "Message not sent: this connection does not take a delivery declaration.",
        disposition: "not_sent",
      })
      expect(sendChatMessageMock).not.toHaveBeenCalled()
    })

    it("refuses a declaration on a new connection until its own capabilities frame arrives, though the previous one announced it", async () => {
      const tree = (identity: string) => (
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(identity))}>
          <SessionControlsProbe />
        </AppProvider>
      )
      const { rerender } = render(tree("session-one"))
      act(() => webSocketOptions.current?.onConnect?.())
      announce(NEW_TURN_CAPABILITIES)
      expect(getSessionControls().newTurnDelivery).toBe("supported")

      rerender(tree("session-two"))
      act(() => webSocketOptions.current?.onConnect?.())
      expect(getSessionControls().newTurnDelivery).toBe("supported")

      expect(await send({ clientMessageId: "stale", delivery: "new_turn" })).toMatchObject({
        message: "Message not sent: this connection does not take a delivery declaration.",
        disposition: "not_sent",
      })
      expect(sendChatMessageMock).not.toHaveBeenCalled()

      announce(NEW_TURN_CAPABILITIES)
      expect(await send({ clientMessageId: "fresh", delivery: "new_turn" })).toBe("ok")
      expect(sendChatMessageMock.mock.calls.at(-1)?.[7]).toBe("new_turn")
    })

    it("refuses an unknown declaration, and any declaration off the Session transport, before sending", async () => {
      mount("session")
      expect(await send({ clientMessageId: "unknown", delivery: "inject" })).toMatchObject({
        message: "Message not sent: the delivery declaration is not valid.",
        disposition: "not_sent",
      })
      expect(await send({
        clientMessageId: "answer", delivery: "new_turn", metadata: { request_id: "req-1" },
      })).toMatchObject({
        message: "A delivery declaration cannot accompany an answer to a request.",
        disposition: "not_sent",
      })
      cleanup()
      mount("task")
      expect(await send({ clientMessageId: "task", delivery: "new_turn" })).toMatchObject({
        message: "A delivery declaration is not supported for this connection.",
        disposition: "not_sent",
      })
      expect(sendChatMessageMock).not.toHaveBeenCalled()
    })
  })

  describe("a conversation source on a send", () => {
    const SOURCES = [
      ["no source", undefined],
      ["a number", 101],
      ["a numeric string", "5"],
      ["null", null],
    ] as const
    const TRANSPORTS = ["session", "task"] as const
    const CASES = SOURCES.flatMap(([label, source]) => TRANSPORTS.map((transport) => [label, transport, source] as const))

    const mount = (transport: "session" | "task") => {
      render(transport === "session"
        ? <AppProvider token="token" transport={makeSessionTransport()}><SessionControlsProbe /></AppProvider>
        : <AppProvider token="token"><SeedRunningTask /><SessionControlsProbe /></AppProvider>)
      act(() => webSocketOptions.current?.onConnect?.())
    }

    it.each(CASES)("handles %s on the %s transport", async (_label, transport, source) => {
      mount(transport)
      const config = source === undefined
        ? { clientMessageId: "with-source" }
        : { clientMessageId: "with-source", sourceTaskId: source }

      const outcome = await act(async () => getSessionControls()
        .sendMessage("continue", config)
        .then(() => "ok", (error: unknown) => error))

      if (source === undefined) {
        expect(outcome).toBe("ok")
        // The same arguments a send made without a source has always passed.
        expect(sendChatMessageMock.mock.calls).toEqual([
          ["continue", undefined, undefined, "with-source", undefined],
        ])
        expect(sendChatMessageMock.mock.calls[0]).toHaveLength(5)
        return
      }
      if (transport === "session" && typeof source === "number") {
        expect(outcome).toBe("ok")
        expect(sendChatMessageMock.mock.calls).toEqual([
          ["continue", undefined, undefined, "with-source", undefined, undefined, source],
        ])
        return
      }
      expect(outcome).toBeInstanceOf(MessageDeliveryError)
      expect(outcome).toMatchObject({
        message: typeof source === "number"
          ? "A conversation source is not supported for this connection."
          : "Message not sent: the conversation source is not valid.",
        disposition: "not_sent",
      })
      expect(sendChatMessageMock).not.toHaveBeenCalled()
    })

    it("refuses a source while a conversation is bound and sends nothing", async () => {
      mount("session")
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(150)))
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("bound")

      const outcome = await act(async () => getSessionControls()
        .sendMessage("continue", { clientMessageId: "bound-source", sourceTaskId: 101 })
        .then(() => "ok", (error: unknown) => error))

      expect(outcome).toBeInstanceOf(MessageDeliveryError)
      expect(outcome).toMatchObject({
        message: "Message not sent: a conversation source can only start a new conversation.",
        disposition: "not_sent",
      })
      expect(sendChatMessageMock).not.toHaveBeenCalled()
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("bound")
    })

    it("carries a source on the message that starts the replacement conversation", async () => {
      mount("session")
      const onMessage = webSocketOptions.current?.onMessage
      act(() => onMessage?.(taskInfoMessage(150)))
      const reset = getSessionControls().startNewConversation()
      await act(async () => {
        onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
        await reset
      })
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("replacement_ready")

      void getSessionControls().sendMessage("continue", { clientMessageId: "replacement-source", sourceTaskId: 101 })
      await act(async () => {})

      expect(sendChatMessageMock.mock.calls).toEqual([
        ["continue", undefined, undefined, "replacement-source", undefined, undefined, 101],
      ])
    })

    it("passes the uploaded file ids and the source together", async () => {
      const transport = makeSessionTransport()
      const fileId = "0b1e5c9e-3f1a-4a63-9b0e-6c1d2f3a4b5c"
      render(
        <AppProvider
          token="token"
          transport={{ ...transport, session: { ...transport.session, attachments: { accept: ".pdf", maxFiles: 3, maxFileBytes: 1024 } } }}
        >
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onConnect?.())

      await act(async () => {
        await getSessionControls().sendMessage(
          "continue",
          { clientMessageId: "both", sourceTaskId: 101 },
          [],
          { uploadedFiles: [{ kind: "uploaded", fileId, name: "a.pdf", size: 1, type: "application/pdf" }] },
        )
      })

      expect(sendChatMessageMock).toHaveBeenLastCalledWith(
        "continue", [], undefined, "both", undefined, { fileIds: [fileId], maxFileIds: 3 }, 101,
      )
    })

    it("resends a send with a source once on the new connection with the same id and source", async () => {
      sendChatMessageMock.mockRejectedValueOnce(
        new MessageDeliveryError("lost", "outcome_unknown", { connectionLost: true }),
      )
      const sessionTree = (identity: string) => (
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(identity))}>
          <SessionControlsProbe />
        </AppProvider>
      )
      const { rerender } = render(sessionTree("session-one"))
      act(() => webSocketOptions.current?.onConnect?.())
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("unbound")
      const outcome = getSessionControls()
        .sendMessage("continue", { clientMessageId: "resent-source", sourceTaskId: 101 })
        .then(() => "ok", (error: Error) => error)
      await act(async () => {})

      rerender(sessionTree("session-two"))
      act(() => webSocketOptions.current?.onConnect?.())
      await act(async () => { expect(await outcome).toBe("ok") })

      expect(sendChatMessageMock.mock.calls.map((call) => [call[3], call[6]])).toEqual([
        ["resent-source", 101],
        ["resent-source", 101],
      ])
    })

    it("resends a spoken send with the voice marker on the new connection", async () => {
      sendChatMessageMock.mockRejectedValueOnce(
        new MessageDeliveryError("lost", "outcome_unknown", { connectionLost: true }),
      )
      const sessionTree = (identity: string) => (
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(identity))}>
          <SessionControlsProbe />
        </AppProvider>
      )
      const { rerender } = render(sessionTree("session-one"))
      act(() => webSocketOptions.current?.onConnect?.())
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("unbound")
      const outcome = getSessionControls()
        .sendMessage("hello", { clientMessageId: "resent-spoken", inputMode: "voice" })
        .then(() => "ok", (error: Error) => error)
      await act(async () => {})

      rerender(sessionTree("session-two"))
      act(() => webSocketOptions.current?.onConnect?.())
      await act(async () => { expect(await outcome).toBe("ok") })

      expect(sendChatMessageMock.mock.calls.map((call) => [call[3], call[8]])).toEqual([
        ["resent-spoken", "voice"],
        ["resent-spoken", "voice"],
      ])
    })
  })

  it("refuses a second send from the same call stack while the first one starts the replacement conversation", async () => {
    const acknowledgement = deferred<{ client_message_id: string; turn_id: string }>()
    sendChatMessageMock.mockReturnValueOnce(acknowledgement.promise)
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    act(() => onMessage?.(taskInfoMessage(150)))
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("replacement_ready")

    const { sendMessage } = getSessionControls()
    const first = sendMessage("first", { clientMessageId: "same-stack-1" })
    const second = sendMessage("second", { clientMessageId: "same-stack-2", sourceTaskId: 101 })

    await expect(second).rejects.toThrow("The replacement conversation is already starting.")
    expect(sendChatMessageMock).toHaveBeenCalledTimes(1)
    expect(sendChatMessageMock.mock.calls[0][0]).toBe("first")
    await waitFor(() => {
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("replacement_sending")
    })
    await act(async () => {
      acknowledgement.resolve({ client_message_id: "same-stack-1", turn_id: "same-stack-1" })
      await first
    })
  })

  it("forwards taskless Session files so unsupported delivery rejects instead of sending text alone", async () => {
    const transport = makeSessionTransport()
    // Exercise the branch-level contract independently from today's
    // intentionally literal-disabled Session descriptor.
    const enabledTransport = {
      ...transport,
      session: {
        ...transport.session,
        files: "enabled",
      },
    } as unknown as AppProviderTransportConfig
    const file = new File(["secret"], "secret.txt", { type: "text/plain" })
    const deliveryError = Object.assign(
      new Error("File delivery is not supported for this connection."),
      { disposition: "not_sent" as const },
    )
    sendChatMessageMock.mockImplementationOnce(async (_message: string, files?: File[]) => {
      if (files?.length) throw deliveryError
      return {
        client_message_id: "session-file-turn",
        turn_id: "session-file-turn",
      }
    })

    render(
      <AppProvider token="token" transport={enabledTransport}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )

    expect(screen.getByTestId("files-disabled").textContent).toBe("false")
    await expect(
      getSessionControls().sendMessage(
        "Read the attached file",
        { clientMessageId: "session-file-turn" },
        [file],
      )
    ).rejects.toMatchObject({ disposition: "not_sent" })
    expect(sendChatMessageMock).toHaveBeenCalledWith(
      "Read the attached file",
      [file],
      undefined,
      "session-file-turn",
      undefined,
    )
    expect(apiRequestMock).not.toHaveBeenCalled()
    expect(transport.uploadFiles).not.toHaveBeenCalled()
    expect(screen.getByTestId("messages").textContent).not.toContain(
      "Read the attached file"
    )
  })

  it("applies explicit public transport capabilities without disabling public files", () => {
    const ambientAuthCache = JSON.stringify({
      schemaVersion: 2,
      sessionId: "personal-session",
      credentialRevision: 0,
      profileRevision: 0,
      user: { id: "personal-user", username: "personal" },
      token: "personal-access-token",
      refreshToken: "personal-refresh-token",
      timestamp: Date.now(),
    })
    localStorage.setItem("auth_cache", ambientAuthCache)

    render(
      <AppProvider
        token="public-token"
        transport={{
          capabilities: {
            agentCards: "disabled",
            voice: "disabled",
          },
          fileAccess: {
            previewUrl: (fileId) => `/api/widget/files/preview/${fileId}`,
            downloadUrl: (fileId) => `/api/widget/files/download/${fileId}`,
            inlinePreviewUrl: (fileId) => `/api/widget/files/public/preview/${fileId}`,
            inlineDownloadUrl: (fileId) => `/api/widget/files/public/download/${fileId}`,
            relativePreviewUrl: (fileId, relativePath) =>
              `/api/widget/files/public/preview/${fileId}?relative_path=${encodeURIComponent(relativePath)}`,
            request: vi.fn(),
          },
          uploadFiles: vi.fn(),
        }}
      >
        <SessionControlsProbe />
        <TransportCapabilityConsumerProbe />
        <MarkdownRenderer content="[Specialist](agent://42)" />
      </AppProvider>
    )

    expect(screen.getByTestId("files-disabled")).toHaveTextContent("false")
    expect(screen.getByTestId("voice-input-enabled")).toHaveTextContent("false")
    expect(screen.getByTestId("agent-cards-enabled")).toHaveTextContent("false")
    expect(screen.getByText("Specialist")).not.toHaveAttribute("data-agent-id")
    expect(screen.queryByLabelText("voiceInput.start")).not.toBeInTheDocument()
    expect(apiRequestMock).not.toHaveBeenCalled()
    expect(localStorage.getItem("auth_cache")).toBe(ambientAuthCache)
  })

  it("renders Session events live and adopts task_info without legacy navigation or conversation clearing", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )

    act(() => {
      webSocketOptions.current?.onConnect?.()
    })
    expect(screen.getByTestId("history-loading").textContent).toBe("false")

    act(() => {
      const tasklessLiveEvent = assistantMessage("Live before task_info")
      webSocketOptions.current?.onMessage?.({
        ...tasklessLiveEvent,
        task_id: undefined,
        task: { id: undefined },
        data: {
          ...(tasklessLiveEvent.data as object),
          task_id: undefined,
          task: { id: undefined },
        },
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "Live before task_info"
      )
    })

    for (const invalidId of [0, -1, true, ""] as const) {
      act(() => {
        webSocketOptions.current?.onMessage?.(taskInfoMessage(invalidId))
      })
      expect(screen.getByTestId("task-id").textContent).toBe("")
    }

    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage("37"))
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-id").textContent).toBe("37")
    })
    expect(screen.getByTestId("messages").textContent).toContain(
      "Live before task_info"
    )
    expect(routerPushMock).not.toHaveBeenCalled()

    act(() => {
      webSocketOptions.current?.onMessage?.({
        ...assistantMessage("Null-bound frame"),
        task_id: null,
      } as unknown as TestWebSocketMessage)
      webSocketOptions.current?.onMessage?.({
        ...assistantMessage("Boolean-bound frame"),
        task_id: true,
      } as unknown as TestWebSocketMessage)
      webSocketOptions.current?.onMessage?.({
        ...assistantMessage("Conflicting-bound frame", 37),
        data: {
          ...(assistantMessage("Conflicting-bound frame", 37).data as object),
          task_id: 38,
        },
      })
    })
    expect(screen.getByTestId("messages").textContent).not.toContain(
      "Null-bound frame"
    )
    expect(screen.getByTestId("messages").textContent).not.toContain(
      "Boolean-bound frame"
    )
    expect(screen.getByTestId("messages").textContent).not.toContain(
      "Conflicting-bound frame"
    )
  })

  it("preserves Session conversation on connection refresh and rejects callbacks from the replaced socket", async () => {
    const firstTransport = makeSessionTransport(
      makeSessionConnection("session-before-refresh")
    )
    const { rerender } = render(
      <AppProvider token="token" transport={firstTransport}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )

    const oldOnMessage = webSocketOptions.current?.onMessage
    act(() => {
      oldOnMessage?.(taskInfoMessage(41))
      oldOnMessage?.(assistantMessage("Preserved answer", 41))
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-id").textContent).toBe("41")
      expect(screen.getByTestId("messages").textContent).toContain(
        "Preserved answer"
      )
    })

    const refreshedTransport = makeSessionTransport(
      makeSessionConnection("session-after-refresh")
    )
    rerender(
      <AppProvider token="token" transport={refreshedTransport}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => {
      webSocketOptions.current?.onConnect?.()
    })

    expect(screen.getByTestId("task-id").textContent).toBe("41")
    expect(screen.getByTestId("messages").textContent).toContain(
      "Preserved answer"
    )
    expect(screen.getByTestId("history-loading").textContent).toBe("false")

    act(() => {
      oldOnMessage?.(assistantMessage("Stale socket answer", 41))
      webSocketOptions.current?.onMessage?.(
        assistantMessage("Current socket answer", 41)
      )
    })
    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "Current socket answer"
      )
    })
    expect(screen.getByTestId("messages").textContent).not.toContain(
      "Stale socket answer"
    )
  })

  it("rejects a Session send without a connection as connection_not_ready", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport(null)}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    sendChatMessageMock.mockClear()
    sendRawMessageMock.mockClear()

    const rejection = await getSessionControls()
      .sendMessage("Before the connection exists", { clientMessageId: "no-connection" })
      .then(() => null, (error: unknown) => error)

    expect(rejection).toBeInstanceOf(MessageDeliveryError)
    expect(rejection).toMatchObject({
      disposition: "not_sent",
      errorCode: "connection_not_ready",
      retryWithNewId: false,
      message: "Message not sent: the Session connection is not ready.",
    })
    expect(sendChatMessageMock).not.toHaveBeenCalled()
    expect(sendRawMessageMock).not.toHaveBeenCalled()
  })

  it("rebinds a bound Session to a refreshed connection before a later reset", async () => {
    const { rerender } = render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("rebind-old"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(83)))
    rerender(
      <AppProvider token="token" transport={makeSessionTransport(null)}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    rerender(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("rebind-new"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      webSocketOptions.current?.onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })
    await getSessionControls().sendMessage("Replacement", { clientMessageId: "rebind-replacement" })
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(84)))
    await waitFor(() => expect(screen.getByTestId("task-id").textContent).toBe("84"))
  })

  it("serializes Session reset, clears only on the owned acknowledgement, and gates the next task lineage", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    const physicalOnMessage = webSocketOptions.current?.onMessage
    expect(physicalOnMessage).toBeDefined()

    act(() => {
      physicalOnMessage?.(taskInfoMessage(51))
      physicalOnMessage?.(
        assistantMessage("Old conversation", 51)
      )
      getSessionControls().dispatch({
        type: "SET_STEPS",
        payload: [{
          id: "old-step",
          name: "Old step",
          description: "Old step",
          status: "running",
          dependencies: [],
        }],
      })
      getSessionControls().dispatch({
        type: "SET_TRACE_EVENTS",
        payload: [{
          event_id: "old-trace",
          event_type: "tool_call",
          timestamp: "2026-05-27T05:00:02Z",
          data: {},
        }],
      })
      getSessionControls().dispatch({ type: "SET_PROCESSING", payload: true })
      getSessionControls().dispatch({
        type: "OPEN_FILE_PREVIEW",
        payload: { fileId: "old-file", fileName: "old.pdf" },
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-id").textContent).toBe("51")
      expect(screen.getByTestId("steps-count").textContent).toBe("1")
      expect(screen.getByTestId("preview-open").textContent).toBe("true")
    })

    let firstReset!: Promise<void>
    let duplicateReset!: Promise<void>
    const preResetState = getSessionControls().state
    act(() => {
      firstReset = getSessionControls().startNewConversation()
      duplicateReset = getSessionControls().startNewConversation()
    })
    expect(duplicateReset).toBe(firstReset)
    expect(sendRawMessageMock).toHaveBeenCalledTimes(1)
    expect(sendRawMessageMock).toHaveBeenCalledWith({
      type: "new_conversation",
    })
    expect(screen.getByTestId("reset-pending").textContent).toBe("true")
    expect(screen.getByTestId("messages").textContent).toContain(
      "Old conversation"
    )
    await expect(
      getSessionControls().sendMessage("Blocked during reset")
    ).rejects.toThrow(/reset/i)
    expect(sendChatMessageMock).not.toHaveBeenCalled()

    await act(async () => {
      physicalOnMessage?.({
        type: "conversation_reset",
        timestamp: "2026-05-27T05:00:03Z",
        data: {},
      })
      await firstReset
    })

    expect(screen.getByTestId("reset-pending").textContent).toBe("false")
    expect(screen.getByTestId("task-id").textContent).toBe("")
    expect(screen.getByTestId("messages").textContent).toBe("[]")
    expect(screen.getByTestId("trace-events").textContent).toBe("[]")
    expect(screen.getByTestId("steps-count").textContent).toBe("0")
    expect(screen.getByTestId("preview-open").textContent).toBe("false")
    expect(screen.getByTestId("processing").textContent).toBe("false")
    expect(getSessionControls().state.messages).not.toBe(preResetState.messages)
    expect(getSessionControls().state.traceEvents).not.toBe(preResetState.traceEvents)
    expect(getSessionControls().state.filePreview).not.toBe(preResetState.filePreview)
    expect(getSessionControls().state.filePreview.availableFiles).not.toBe(
      preResetState.filePreview.availableFiles,
    )
    expect(webSocketOptions.current?.deliveryGeneration).toBe(1)

    act(() => {
      physicalOnMessage?.(
        assistantMessage("Retired task output", 51)
      )
      physicalOnMessage?.(taskInfoMessage(52))
      physicalOnMessage?.(
        assistantMessage("Premature new task output", 52)
      )
    })
    expect(screen.getByTestId("task-id").textContent).toBe("")
    expect(screen.getByTestId("messages").textContent).not.toContain(
      "Retired task output"
    )
    expect(screen.getByTestId("messages").textContent).not.toContain(
      "Premature new task output"
    )

    await act(async () => {
      await getSessionControls().sendMessage("Start replacement conversation", {
        clientMessageId: "session-turn-after-reset",
      })
    })
    expect(apiRequestMock).not.toHaveBeenCalled()
    expect(sendChatMessageMock).toHaveBeenLastCalledWith(
      "Start replacement conversation",
      undefined,
      undefined,
      "session-turn-after-reset",
      undefined,
    )

    act(() => {
      physicalOnMessage?.(taskInfoMessage(52))
      physicalOnMessage?.(
        assistantMessage("Replacement answer", 52)
      )
      physicalOnMessage?.(
        assistantMessage("Late retired answer", 51)
      )
      physicalOnMessage?.(
        assistantMessage("Wrong task answer", 99)
      )
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-id").textContent).toBe("52")
      expect(screen.getByTestId("messages").textContent).toContain(
        "Replacement answer"
      )
    })
    expect(screen.getByTestId("messages").textContent).not.toContain(
      "Late retired answer"
    )
    expect(screen.getByTestId("messages").textContent).not.toContain(
      "Wrong task answer"
    )
  })

  it("allows only one first replacement-conversation send until task_info adoption", async () => {
    const firstAcknowledgement = deferred<{
      client_message_id: string
      turn_id: string
    }>()
    sendChatMessageMock
      .mockReturnValueOnce(firstAcknowledgement.promise)
      .mockImplementationOnce(() => (
        firstAcknowledgement.promise.then(() => {
          throw new Error("Later concurrent delivery failed")
        })
      ))
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    const physicalOnMessage = webSocketOptions.current?.onMessage
    act(() => {
      physicalOnMessage?.(taskInfoMessage(54))
    })

    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      physicalOnMessage?.({
        type: "conversation_reset",
        timestamp: "2026-05-27T05:00:03Z",
        data: {},
      })
      await reset
    })

    const acceptedSend = getSessionControls().sendMessage(
      "Accepted replacement turn",
      { clientMessageId: "accepted-replacement-turn" },
    )
    const concurrentOutcome = getSessionControls().sendMessage(
      "Concurrent replacement turn",
      { clientMessageId: "concurrent-replacement-turn" },
    ).then(
      () => "resolved",
      error => error instanceof Error ? error.message : String(error),
    )

    await act(async () => {
      firstAcknowledgement.resolve({
        client_message_id: "accepted-replacement-turn",
        turn_id: "accepted-replacement-turn",
      })
      await acceptedSend
      await concurrentOutcome
    })

    expect(sendChatMessageMock).toHaveBeenCalledTimes(1)
    await expect(concurrentOutcome).resolves.toMatch(
      /replacement|conversation|pending/i
    )
    expect(apiRequestMock).not.toHaveBeenCalled()

    act(() => {
      physicalOnMessage?.(taskInfoMessage(55))
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-id").textContent).toBe("55")
    })
  })

  it("ignores a late replacement acceptance after its connection owner changes", async () => {
    const acknowledgement = deferred<{ client_message_id: string; turn_id: string }>()
    sendChatMessageMock.mockReturnValueOnce(acknowledgement.promise)
    const { rerender } = render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("late-owner-old"))}>
        <SessionControlsProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(86)))
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      webSocketOptions.current?.onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })
    const replacement = getSessionControls().sendMessage("Late acceptance")
    rerender(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("late-owner-new"))}>
        <SessionControlsProbe />
      </AppProvider>
    )
    await act(async () => {
      acknowledgement.resolve({ client_message_id: "late", turn_id: "late" })
      await replacement
    })
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
  })

  it("does not reopen replacement state when a late replacement rejection settles after unmount", async () => {
    const acknowledgement = deferred<{ client_message_id: string; turn_id: string }>()
    sendChatMessageMock.mockReturnValueOnce(acknowledgement.promise)
    const { unmount } = render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(87)))
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      webSocketOptions.current?.onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })
    const replacement = getSessionControls().sendMessage("Late rejection")
    unmount()
    acknowledgement.reject(new Error("late rejection"))
    await expect(replacement).rejects.toThrow("late rejection")
  })

  it("rejects Session reset while a durable message delivery is pending", async () => {
    const acknowledgement = deferred<{
      client_message_id: string
      turn_id: string
    }>()
    sendChatMessageMock.mockReturnValueOnce(acknowledgement.promise)
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )

    let delivery!: Promise<void>
    act(() => {
      delivery = getSessionControls().sendMessage("Still delivering", {
        clientMessageId: "pending-delivery",
      })
    })
    expect(
      screen.getByTestId("message-delivery-pending").textContent
    ).toBe("true")
    await expect(
      getSessionControls().startNewConversation()
    ).rejects.toThrow(/delivery|message/i)
    expect(sendRawMessageMock).not.toHaveBeenCalled()

    await act(async () => {
      acknowledgement.resolve({
        client_message_id: "pending-delivery",
        turn_id: "pending-delivery",
      })
      await delivery
    })
    expect(
      screen.getByTestId("message-delivery-pending").textContent
    ).toBe("false")
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(58))
    })

    let reset!: Promise<void>
    act(() => {
      reset = getSessionControls().startNewConversation()
    })
    expect(sendRawMessageMock).toHaveBeenCalledWith({
      type: "new_conversation",
    })
    await act(async () => {
      webSocketOptions.current?.onMessage?.({
        type: "conversation_reset",
        timestamp: "2026-05-27T05:00:03Z",
        data: {},
      })
      await reset
    })
  })

  it("rejects reset before the Session has adopted an established task", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )

    let reset!: Promise<void>
    act(() => {
      reset = getSessionControls().startNewConversation()
    })
    const resetOutcome = reset.then(
      () => "resolved",
      error => error instanceof Error ? error.message : String(error),
    )
    await expect(Promise.race([
      resetOutcome,
      new Promise<string>(resolve => {
        window.setTimeout(() => resolve("timeout"), 20)
      }),
    ])).resolves.toMatch(/established|task/i)
  })

  it("fails closed when the reset command throws synchronously instead of stranding controls", async () => {
    sendRawMessageMock.mockImplementationOnce(() => {
      throw new Error("socket write failed")
    })
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(85)))
    await act(async () => {
      await expect(getSessionControls().startNewConversation()).rejects.toThrow("socket write failed")
    })
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
    await act(async () => {
      await expect(getSessionControls().startNewConversation()).rejects.toThrow(/reload required/i)
    })
  })

  it("keeps an unsent reset bound and lets the caller retry without retiring its task", async () => {
    sendRawMessageMock.mockReturnValueOnce("not_sent")
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(88)))

    const unsentReset = getSessionControls().startNewConversation()
    void unsentReset.catch(() => {})

    await waitFor(() => {
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("bound")
      expect(screen.getByTestId("reset-pending").textContent).toBe("false")
    })
    await expect(unsentReset).rejects.toThrow(/not sent|retry/i)
    expect(screen.getByTestId("task-id").textContent).toBe("88")

    const retry = getSessionControls().startNewConversation()
    await act(async () => {
      webSocketOptions.current?.onMessage?.({
        type: "conversation_reset",
        timestamp: "2026-05-27T05:00:03Z",
        data: {},
      })
      await retry
    })
  })

  it("commits an early replacement task candidate and its ordered frames only after delivery acceptance", async () => {
    const acknowledgement = deferred<{ client_message_id: string; turn_id: string }>()
    sendChatMessageMock.mockReturnValueOnce(acknowledgement.promise)
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    act(() => onMessage?.(taskInfoMessage(89)))
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })

    const replacement = getSessionControls().sendMessage("replacement", {
      clientMessageId: "early-replacement",
    })
    act(() => {
      onMessage?.(taskInfoMessage(90))
      onMessage?.(assistantMessage("Early ordered output", 90))
    })
    expect(screen.getByTestId("task-id").textContent).toBe("")
    expect(screen.getByTestId("messages").textContent).not.toContain("Early ordered output")

    await act(async () => {
      acknowledgement.resolve({ client_message_id: "early-replacement", turn_id: "early-replacement" })
      await replacement
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-id").textContent).toBe("90")
      expect(screen.getByTestId("messages").textContent).toContain("Early ordered output")
    })
  })

  it("requires reload when a pre-acceptance candidate accompanies an untyped replacement failure", async () => {
    const acknowledgement = deferred<{ client_message_id: string; turn_id: string }>()
    sendChatMessageMock.mockReturnValueOnce(acknowledgement.promise)
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    act(() => onMessage?.(taskInfoMessage(91)))
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })

    const replacement = getSessionControls().sendMessage("rejected replacement", {
      clientMessageId: "rejected-replacement",
    })
    act(() => {
      onMessage?.(taskInfoMessage(92))
      onMessage?.(assistantMessage("Rejected candidate output", 92))
    })
    await act(async () => {
      acknowledgement.reject(new Error("delivery rejected"))
      await expect(replacement).rejects.toThrow("delivery rejected")
    })

    expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
    expect(screen.getByTestId("task-id").textContent).toBe("")
    expect(screen.getByTestId("messages").textContent).not.toContain("Rejected candidate output")
  })

  it.each([
    ["not_sent", false, "replacement_ready"],
    ["rejected", false, "replacement_ready"],
    ["outcome_unknown", false, "reload_required"],
    ["not_sent", true, "reload_required"],
    ["rejected", true, "reload_required"],
    ["outcome_unknown", true, "reload_required"],
  ] as const)("settles replacement %s with candidate=%s as %s", async (disposition, candidatePresent, expectedPhase) => {
    const acknowledgement = deferred<{ client_message_id: string; turn_id: string }>()
    sendChatMessageMock.mockReturnValueOnce(acknowledgement.promise)
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    act(() => onMessage?.(taskInfoMessage(190)))
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })

    const replacement = getSessionControls().sendMessage("replacement", {
      clientMessageId: `replacement-${disposition}-${String(candidatePresent)}`,
    })
    if (candidatePresent) {
      act(() => onMessage?.(taskInfoMessage(191)))
    }
    const error = Object.assign(new Error(`replacement ${disposition}`), { disposition })
    await act(async () => {
      acknowledgement.reject(error)
      await expect(replacement).rejects.toBe(error)
    })

    expect(screen.getByTestId("session-conversation-state").textContent).toBe(expectedPhase)
  })

  it("fails closed when a bound Session receives a different task id", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
      </AppProvider>
    )
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(93))
      webSocketOptions.current?.onMessage?.(taskInfoMessage(94))
    })
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
  })

  it("keeps reload-required absorbing across generic state resets", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
      </AppProvider>
    )
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(95))
      webSocketOptions.current?.onMessage?.(taskInfoMessage(96))
      getSessionControls().dispatch({ type: "RESET_STATE" })
    })
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
  })

  it("drops retired frames before replacement buffering can consume its frame budget", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    act(() => onMessage?.(taskInfoMessage(97)))
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })
    await getSessionControls().sendMessage("replacement", { clientMessageId: "retired-budget" })

    act(() => {
      for (let index = 0; index < 65; index += 1) {
        onMessage?.(assistantMessage(`Retired ${index}`, 97))
      }
      onMessage?.(taskInfoMessage(98))
      onMessage?.(assistantMessage("Current replacement output", 98))
    })
    await waitFor(() => {
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("bound")
      expect(screen.getByTestId("task-id").textContent).toBe("98")
      expect(screen.getByTestId("messages").textContent).toContain("Current replacement output")
    })
  })

  it("projects every normal Session DAG burst frame against the prior frame", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <StateProbe />
      </AppProvider>
    )
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(99))
      dagBurst(99).forEach((message) => webSocketOptions.current?.onMessage?.(message))
    })

    await waitFor(() => {
      expect(screen.getByTestId("dag-phase").textContent).toBe("failed")
      expect(screen.getByTestId("steps-count").textContent).toBe("1")
    })
    expect(screen.getByTestId("steps").textContent).toContain('"status":"failed"')
    expect(screen.getByTestId("steps").textContent).toContain('"dependencies":["dependency-one"]')
    expect(screen.getByTestId("steps").textContent).toContain('"started_at":"2026-05-27T05:00:03Z"')
    expect(screen.getByTestId("steps").textContent).toContain('"completed_at":"2026-05-27T05:00:05Z"')
  })

  it("projects every buffered Session DAG burst frame against the prior frame", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    act(() => onMessage?.(taskInfoMessage(100)))
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })
    await getSessionControls().sendMessage("replacement", { clientMessageId: "buffered-dag-burst" })

    act(() => {
      dagBurst(101).forEach((message) => onMessage?.(message))
      onMessage?.(taskInfoMessage(101))
    })

    await waitFor(() => {
      expect(screen.getByTestId("task-id").textContent).toBe("101")
      expect(screen.getByTestId("dag-phase").textContent).toBe("failed")
      expect(screen.getByTestId("steps-count").textContent).toBe("1")
    })
    expect(screen.getByTestId("steps").textContent).toContain('"status":"failed"')
    expect(screen.getByTestId("steps").textContent).toContain('"dependencies":["dependency-one"]')
    expect(screen.getByTestId("steps").textContent).toContain('"started_at":"2026-05-27T05:00:03Z"')
    expect(screen.getByTestId("steps").textContent).toContain('"completed_at":"2026-05-27T05:00:05Z"')
  })

  for (const strictMode of [false, true]) {
    for (const order of ["ordinary-first", "session-first"] as const) {
      it(`preserves ${order} actions in one batch${strictMode ? " under StrictMode" : ""}`, async () => {
        const captured = { current: null as null | ReturnType<typeof useApp> }
        function Capture() {
          captured.current = useApp()
          return <StateProbe />
        }
        const provider = (
          <AppProvider token="token" transport={makeSessionTransport()}>
            <Capture />
          </AppProvider>
        )
        render(strictMode ? <React.StrictMode>{provider}</React.StrictMode> : provider)

        const onMessage = webSocketOptions.current?.onMessage
        const sessionTaskId = order === "ordinary-first"
          ? (strictMode ? 104 : 103)
          : (strictMode ? 106 : 105)
        const ordinaryAction = {
          type: "ADD_MESSAGE" as const,
          payload: {
            id: `${order}-${String(strictMode)}-ordinary`,
            role: "assistant" as const,
            content: "ordinary action",
            timestamp: "2026-05-27T05:00:00Z",
            status: "completed" as const,
          },
        }

        act(() => {
          if (order === "ordinary-first") {
            captured.current?.dispatch(ordinaryAction)
            onMessage?.(taskInfoMessage(sessionTaskId))
            return
          }
          onMessage?.(taskInfoMessage(sessionTaskId))
          captured.current?.dispatch(ordinaryAction)
        })

        await waitFor(() => {
          expect(screen.getByTestId("messages").textContent).toContain("ordinary action")
          expect(screen.getByTestId("task-id").textContent).toBe(String(sessionTaskId))
        })
      })
    }
  }

  it("projects an effectful replay action once under StrictMode", () => {
    const captured = { current: null as null | ReturnType<typeof useApp> }
    const replayScheduler = { setPlaybackSpeed: vi.fn() }
    function Capture() {
      captured.current = useApp()
      return null
    }

    render(
      <React.StrictMode>
        <AppProvider token="token">
          <Capture />
        </AppProvider>
      </React.StrictMode>,
    )

    act(() => {
      captured.current?.dispatch({
        type: "SET_REPLAY_SCHEDULER",
        payload: replayScheduler as never,
      })
      captured.current?.dispatch({ type: "SET_REPLAY_SPEED", payload: 2 })
    })

    expect(replayScheduler.setPlaybackSpeed).toHaveBeenCalledTimes(1)
    expect(replayScheduler.setPlaybackSpeed).toHaveBeenCalledWith(2)
    expect(captured.current?.state.replaySpeed).toBe(2)
  })

  it("keeps the projection head through a priority-split provider render", async () => {
    const captured = { current: null as null | ReturnType<typeof useApp> }
    let renderAtHigherPriority!: () => void
    function Capture() {
      captured.current = useApp()
      return <StateProbe />
    }
    function PriorityHarness() {
      const [revision, setRevision] = React.useState(0)
      renderAtHigherPriority = () => setRevision(current => current + 1)
      return (
        <AppProvider token="token">
          <div data-testid="priority-revision">{revision}</div>
          <Capture />
        </AppProvider>
      )
    }

    render(<PriorityHarness />)

    act(() => {
      React.startTransition(() => {
        captured.current?.dispatch({
          type: "ADD_MESSAGE",
          payload: {
            id: "pending-low-priority",
            role: "assistant",
            content: "pending low priority",
            timestamp: "2026-05-27T05:00:00Z",
            status: "completed",
          },
        })
      })
      flushSync(renderAtHigherPriority)
      captured.current?.dispatch({
        type: "ADD_MESSAGE",
        payload: {
          id: "later-action",
          role: "assistant",
          content: "later action",
          timestamp: "2026-05-27T05:00:01Z",
          status: "completed",
        },
      })
    })

    await waitFor(() => {
      expect(screen.getByTestId("priority-revision").textContent).toBe("1")
      expect(screen.getByTestId("messages").textContent).toContain("pending low priority")
      expect(screen.getByTestId("messages").textContent).toContain("later action")
    })
  })

  it("keeps a reconnected Session bound when same-task task_info is replayed and accepts its newer follow-up state", async () => {
    const { rerender } = render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("same-task-old"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(102, {
      run_id: "same-task-run",
      state_version: 5,
    })))

    rerender(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("same-task-new"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(102, {
        run_id: "same-task-run",
        state_version: 5,
        title: "Refreshed same task",
        status: "paused",
      }))
      webSocketOptions.current?.onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:06Z",
        task_id: 102,
        run_id: "same-task-run",
        state_version: 4,
        control_state: "paused",
        status: "paused",
      })
      webSocketOptions.current?.onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:07Z",
        task_id: 102,
        run_id: "same-task-run",
        state_version: 6,
        control_state: "paused",
        status: "paused",
      })
    })

    await waitFor(() => {
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("bound")
      expect(screen.getByTestId("task-id").textContent).toBe("102")
      expect(screen.getByTestId("task-title").textContent).toBe("Refreshed same task")
      expect(screen.getByTestId("task-status").textContent).toBe("paused")
    })
  })

  it("replaces a cached waiting identity with the request replayed after reconnect", async () => {
    const { rerender } = render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("waiting-old"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(103))
      webSocketOptions.current?.onMessage?.({
        type: "task_waiting_for_user",
        timestamp: "2026-05-27T05:00:05Z",
        task_id: 103,
        question: "Which city?",
        interactions: [],
        request_id: "inputreq_0011223344556677889900aabbccddee",
      } as TestWebSocketMessage)
    })
    await waitFor(() => {
      expect(screen.getByTestId("waiting-request-id").textContent).toBe(
        "inputreq_0011223344556677889900aabbccddee"
      )
    })

    rerender(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("waiting-new"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(103))
      webSocketOptions.current?.onMessage?.({
        type: "task_waiting_for_user",
        timestamp: "2026-05-27T05:00:06Z",
        task_id: 103,
        question: "Which hotel?",
        interactions: [],
        request_id: "inputreq_ffeeddccbbaa00998877665544332211",
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("bound")
      expect(screen.getByTestId("waiting-request-id").textContent).toBe(
        "inputreq_ffeeddccbbaa00998877665544332211"
      )
      expect(screen.getByTestId("messages").textContent).toContain(
        "inputreq_ffeeddccbbaa00998877665544332211"
      )
    })
  })

  it("requires reload when the current replacement connection publishes a different task", async () => {
    const { rerender } = render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("different-task-old"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(102)))

    rerender(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("different-task-new"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(103)))

    await waitFor(() => {
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
    })
  })

  it("requires reload before replacing a rebound Session task the server cannot replay", async () => {
    const { rerender } = render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("unreplayable-old"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(102))
      webSocketOptions.current?.onMessage?.(assistantMessage("Preserved transcript", 102))
    })

    rerender(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("unreplayable-new"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "conversation_reload_required",
        timestamp: "2026-05-27T05:00:03Z",
        task_id: 102,
        data: {},
      })
    })

    expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
    expect(screen.getByTestId("task-id").textContent).toBe("102")
    expect(screen.getByTestId("messages").textContent).toContain("Preserved transcript")
    await expect(getSessionControls().sendMessage("Replacement")).rejects.toThrow(/reload required/i)
    await expect(getSessionControls().startNewConversation()).rejects.toThrow(/reload required/i)
    expect(sendChatMessageMock).not.toHaveBeenCalled()
    expect(sendRawMessageMock).not.toHaveBeenCalled()
  })

  it("requires reload when a stale sibling reset is fenced before acknowledgement", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("stale-reset"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(102)))

    let reset!: Promise<void>
    act(() => {
      reset = getSessionControls().startNewConversation()
    })
    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "conversation_reload_required",
        timestamp: "2026-05-27T05:00:03Z",
        task_id: 102,
        data: {},
      })
    })

    await expect(reset).rejects.toThrow(/reload required/i)
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
    expect(screen.getByTestId("task-id").textContent).toBe("102")
    await expect(getSessionControls().sendMessage("Must not send")).rejects.toThrow(/reload required/i)
    await expect(getSessionControls().startNewConversation()).rejects.toThrow(/reload required/i)
  })

  it("ignores a stale, invalid, or mismatched server reload requirement", () => {
    const { rerender } = render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("unreplayable-old"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(102)))
    const staleOnMessage = webSocketOptions.current?.onMessage

    rerender(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("unreplayable-current"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )

    act(() => staleOnMessage?.({
      type: "conversation_reload_required",
      timestamp: "2026-05-27T05:00:03Z",
      task_id: 102,
      data: {},
    }))

    for (const taskId of [undefined, true, 0, 103]) {
      act(() => {
        webSocketOptions.current?.onMessage?.({
          type: "conversation_reload_required",
          timestamp: "2026-05-27T05:00:03Z",
          ...(taskId === undefined ? {} : { task_id: taskId as unknown as number }),
          data: {},
        })
      })
    }

    expect(screen.getByTestId("session-conversation-state").textContent).toBe("bound")
    expect(screen.getByTestId("task-id").textContent).toBe("102")
  })

  it("ignores a server reload requirement before the Session adopts a task", () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )

    act(() => webSocketOptions.current?.onMessage?.({
      type: "conversation_reload_required",
      timestamp: "2026-05-27T05:00:03Z",
      task_id: 102,
      data: {},
    }))

    expect(screen.getByTestId("session-conversation-state").textContent).toBe("unbound")
    expect(screen.getByTestId("task-id").textContent).toBe("")
  })

  it("rejects an outstanding reset when AppProvider unmounts", async () => {
    const { unmount } = render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(62))
    })
    const resetOutcome = getSessionControls()
      .startNewConversation()
      .then(() => "resolved", () => "rejected")

    unmount()

    await expect(Promise.race([
      resetOutcome,
      new Promise<string>(resolve => {
        window.setTimeout(() => resolve("timeout"), 20)
      }),
    ])).resolves.toBe("rejected")
  })

  it("rejects the current reset when the same Session connection disconnects", async () => {
    const transport = makeSessionTransport()
    const sessionView = () => (
      <AppProvider token="token" transport={transport}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    const { rerender } = render(sessionView())
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(64))
      webSocketOptions.current?.onMessage?.(
        assistantMessage("Conversation survives disconnect", 64)
      )
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-id").textContent).toBe("64")
      expect(screen.getByTestId("messages").textContent).toContain(
        "Conversation survives disconnect"
      )
    })

    let reset!: Promise<void>
    act(() => {
      reset = getSessionControls().startNewConversation()
    })
    const resetOutcome = reset.then(
      () => "resolved",
      error => error instanceof Error ? error.message : String(error),
    )
    expect(screen.getByTestId("reset-pending").textContent).toBe("true")
    expect(sendRawMessageMock).toHaveBeenCalledTimes(1)

    act(() => {
      wsHarness.isConnected = false
      rerender(sessionView())
    })

    await expect(Promise.race([
      resetOutcome,
      new Promise<string>(resolve => {
        window.setTimeout(() => resolve("timeout"), 20)
      }),
    ])).resolves.toMatch(/disconnect|connection/i)
    expect(screen.getByTestId("reset-pending").textContent).toBe("false")
    expect(screen.getByTestId("task-id").textContent).toBe("64")
    expect(screen.getByTestId("messages").textContent).toContain(
      "Conversation survives disconnect"
    )
  })

  it("does not mutate AppProvider state when a pending Session delivery settles after unmount", async () => {
    const acknowledgement = deferred<{
      client_message_id: string
      turn_id: string
    }>()
    sendChatMessageMock.mockReturnValueOnce(acknowledgement.promise)
    const consoleError = vi
      .spyOn(console, "error")
      .mockImplementation(() => {})
    const { unmount } = render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
      </AppProvider>
    )
    const delivery = getSessionControls().sendMessage("Unmounted delivery", {
      clientMessageId: "unmounted-delivery",
    })

    unmount()
    acknowledgement.resolve({
      client_message_id: "unmounted-delivery",
      turn_id: "unmounted-delivery",
    })
    await delivery

    expect(
      consoleError.mock.calls.flat().join(" ")
    ).not.toMatch(/state update.*unmounted|unmounted.*state update/i)
    consoleError.mockRestore()
  })

  it("uses adopted task_info version as the Session state-ordering baseline", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )

    act(() => {
      webSocketOptions.current?.onMessage?.(
        taskInfoMessage(63, {
          run_id: "session-run",
          state_version: 5,
        })
      )
      webSocketOptions.current?.onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:01Z",
        task_id: 63,
        run_id: "session-run",
        state_version: 4,
        control_state: "paused",
        status: "paused",
      })
    })
    expect(screen.getByTestId("task-status").textContent).toBe("running")

    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_paused",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 63,
        run_id: "session-run",
        state_version: 6,
        control_state: "paused",
        status: "paused",
      })
    })
    expect(screen.getByTestId("task-status").textContent).toBe("paused")
  })

  it("ignores stale and unsolicited Session reset acknowledgements", async () => {
    const firstTransport = makeSessionTransport(
      makeSessionConnection("session-reset-old")
    )
    const { rerender } = render(
      <AppProvider token="token" transport={firstTransport}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(61))
      webSocketOptions.current?.onMessage?.(
        assistantMessage("Keep on refresh", 61)
      )
    })
    const oldOnMessage = webSocketOptions.current?.onMessage
    const resetOutcome = getSessionControls()
      .startNewConversation()
      .then(() => "resolved", () => "rejected")

    rerender(
      <AppProvider
        token="token"
        transport={makeSessionTransport(
          makeSessionConnection("session-reset-new")
        )}
      >
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => {
      oldOnMessage?.({
        type: "conversation_reset",
        timestamp: "2026-05-27T05:00:04Z",
        data: {},
      })
      webSocketOptions.current?.onMessage?.({
        type: "conversation_reset",
        timestamp: "2026-05-27T05:00:05Z",
        data: {},
      })
    })

    await expect(resetOutcome).resolves.toBe("rejected")
    expect(screen.getByTestId("task-id").textContent).toBe("61")
    expect(screen.getByTestId("messages").textContent).toContain(
      "Keep on refresh"
    )
    expect(screen.getByTestId("reset-pending").textContent).toBe("false")
  })

  it("fails closed with reload-required when the reset acknowledgement deadline expires", async () => {
    vi.useFakeTimers()
    try {
      render(
        <AppProvider token="token" transport={makeSessionTransport()}>
          <SessionControlsProbe />
          <StateProbe />
        </AppProvider>
      )
      act(() => {
        webSocketOptions.current?.onMessage?.(taskInfoMessage(73))
      })

      let outcome = "pending"
      act(() => {
        void getSessionControls().startNewConversation().then(
          () => { outcome = "resolved" },
          error => { outcome = error instanceof Error ? error.message : String(error) },
        )
      })
      await act(async () => {
        vi.advanceTimersByTime(30_001)
        await Promise.resolve()
      })

      expect(outcome).toMatch(/reload|required|unknown/i)
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
      expect(screen.getByTestId("task-id").textContent).toBe("73")
    } finally {
      vi.useRealTimers()
    }
  })

  it("fails closed rather than carrying a reset acknowledgement across a connection refresh", async () => {
    const { rerender } = render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("reset-old"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(74))
    })
    const reset = getSessionControls().startNewConversation()
    rerender(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("reset-new"))}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )

    await expect(reset).rejects.toThrow(/reload|required|unknown/i)
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
    expect(screen.getByTestId("task-id").textContent).toBe("74")
  })

  it("buffers ordered frames only after a replacement send is accepted and flushes them after task_info", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    act(() => {
      onMessage?.(taskInfoMessage(75))
    })
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })

    act(() => {
      onMessage?.(assistantMessage("Before acceptance", 76))
    })
    await act(async () => {
      await getSessionControls().sendMessage("Replacement", { clientMessageId: "replacement-buffer" })
    })
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("replacement_awaiting_task")

    act(() => {
      onMessage?.(assistantMessage("Buffered first", 76))
      onMessage?.(assistantMessage("Buffered second", 76))
      onMessage?.(taskInfoMessage(76))
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-id").textContent).toBe("76")
      expect(screen.getByTestId("messages").textContent).toContain("Buffered first")
      expect(screen.getByTestId("messages").textContent).toContain("Buffered second")
    })
    expect(screen.getByTestId("messages").textContent).not.toContain("Before acceptance")
  })

  it("enters reload-required when the post-acceptance frame buffer overflows", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    act(() => onMessage?.(taskInfoMessage(77)))
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })
    await getSessionControls().sendMessage("Replacement", { clientMessageId: "replacement-overflow" })
    act(() => {
      for (let index = 0; index < 65; index += 1) {
        onMessage?.(assistantMessage(`Buffered ${index}`, 78))
      }
    })
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
  })

  it("enters reload-required when one buffered frame exceeds the serialized byte cap", async () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    act(() => onMessage?.(taskInfoMessage(80)))
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })
    await getSessionControls().sendMessage("Replacement", { clientMessageId: "replacement-byte-cap" })
    act(() => {
      onMessage?.(assistantMessage("x".repeat(256 * 1024), 81))
    })
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
  })

  it("counts a task_info candidate in the bounded replacement buffer", async () => {
    const acknowledgement = deferred<{ client_message_id: string; turn_id: string }>()
    sendChatMessageMock.mockReturnValueOnce(acknowledgement.promise)
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    act(() => onMessage?.(taskInfoMessage(82)))
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })
    const replacement = getSessionControls().sendMessage("Replacement", { clientMessageId: "candidate-budget" })
    act(() => {
      for (let index = 0; index < 63; index += 1) {
        onMessage?.(assistantMessage(`Buffered ${index}`, 83))
      }
      onMessage?.(taskInfoMessage(83))
      onMessage?.(assistantMessage("one frame too many", 83))
    })
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
    await act(async () => {
      acknowledgement.reject(Object.assign(new Error("ambiguous replacement"), {
        disposition: "outcome_unknown",
      }))
      await expect(replacement).rejects.toThrow("ambiguous replacement")
    })
  })

  it("applies the byte cap to an oversized task_info candidate before acceptance", async () => {
    const acknowledgement = deferred<{ client_message_id: string; turn_id: string }>()
    sendChatMessageMock.mockReturnValueOnce(acknowledgement.promise)
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    act(() => onMessage?.(taskInfoMessage(84)))
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })
    const replacement = getSessionControls().sendMessage("Replacement", { clientMessageId: "oversized-candidate" })
    act(() => onMessage?.(taskInfoMessage(85, { description: "x".repeat(256 * 1024) })))
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
    await act(async () => {
      acknowledgement.reject(Object.assign(new Error("ambiguous replacement"), {
        disposition: "outcome_unknown",
      }))
      await expect(replacement).rejects.toThrow("ambiguous replacement")
    })
  })

  it("expires an accepted replacement awaiting task_info instead of guessing after its deadline", async () => {
    vi.useFakeTimers()
    try {
      render(
        <AppProvider token="token" transport={makeSessionTransport()}>
          <SessionControlsProbe />
        </AppProvider>
      )
      const onMessage = webSocketOptions.current?.onMessage
      act(() => onMessage?.(taskInfoMessage(82)))
      const reset = getSessionControls().startNewConversation()
      await act(async () => {
        onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
        await reset
      })
      await getSessionControls().sendMessage("Replacement", { clientMessageId: "replacement-deadline" })
      await act(async () => {
        vi.advanceTimersByTime(30_001)
        await Promise.resolve()
      })
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
    } finally {
      vi.useRealTimers()
    }
  })

  it("does not share Session message dedupe state between provider instances", async () => {
    render(
      <>
        <AppProvider token="first" transport={makeSessionTransport(makeSessionConnection("provider-one"))}>
          <ScopedMessagesProbe testId="provider-one-messages" />
        </AppProvider>
        <AppProvider token="second" transport={makeSessionTransport(makeSessionConnection("provider-two"))}>
          <ScopedMessagesProbe testId="provider-two-messages" />
        </AppProvider>
      </>
    )
    const [first, second] = webSocketOptions.all
    act(() => {
      first?.onMessage?.(assistantMessage("Same content, separate provider"))
      second?.onMessage?.(assistantMessage("Same content, separate provider"))
    })
    await waitFor(() => {
      expect(screen.getByTestId("provider-one-messages").textContent).toContain("Same content, separate provider")
      expect(screen.getByTestId("provider-two-messages").textContent).toContain("Same content, separate provider")
    })
  })

  it("runs delayed historical replay only for the provider that received completion", async () => {
    vi.useFakeTimers()
    try {
      const first = { current: null as null | ReturnType<typeof useApp> }
      const second = { current: null as null | ReturnType<typeof useApp> }
      function Capture({ target }: { target: typeof first }) {
        target.current = useApp()
        return null
      }
      render(<><AppProvider token="replay-one"><Capture target={first} /></AppProvider><AppProvider token="replay-two"><Capture target={second} /></AppProvider></>)
      act(() => {
        first.current?.dispatch({ type: "START_REPLAY", payload: { taskId: 1, events: [] } })
        first.current?.dispatch({ type: "ADD_TO_REPLAY_CACHE", payload: assistantMessage("first replay") as never })
      })
      act(() => {
        second.current?.dispatch({ type: "SET_HISTORY_LOADING", payload: false })
      })
      expect(webSocketOptions.all.at(-1)?.token).toBe("replay-two")
      const firstHandler = webSocketOptions.all.filter(option => option.token === "replay-one").at(-1)?.onMessage
      act(() => firstHandler?.({ type: "historical_data_complete", timestamp: "2026-05-27T05:00:00Z" }))
      act(() => vi.advanceTimersByTime(500))
      expect(first.current?.state.replayScheduler).not.toBeNull()
      expect(second.current?.state.replayScheduler).toBeNull()
    } finally { vi.useRealTimers() }
  })

  it("stops a replay scheduler before publishing the fresh replacement state", async () => {
    const replayScheduler = { stop: vi.fn() }
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
      </AppProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    act(() => {
      onMessage?.(taskInfoMessage(79))
      getSessionControls().dispatch({ type: "SET_REPLAY_SCHEDULER", payload: replayScheduler as never })
    })
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })
    expect(replayScheduler.stop).toHaveBeenCalledOnce()
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("replacement_ready")
  })

  it("fails closed for every Session file entry point without issuing HTTP or socket egress", async () => {
    const transport = makeSessionTransport()
    render(
      <AppProvider token="token" transport={transport}>
        <SessionControlsProbe />
        <StateProbe />
        <MessageContentProbe />
      </AppProvider>
    )
    expect(screen.getByTestId("files-disabled").textContent).toBe("true")
    expect(screen.getByTestId("voice-input-enabled").textContent).toBe("false")
    expect(screen.getByTestId("task-controls-enabled").textContent).toBe("false")
    const file = new File(["secret"], "secret.txt", { type: "text/plain" })

    await expect(
      getSessionControls().sendMessage("Taskless file", undefined, [file])
    ).rejects.toThrow(/files.*disabled|disabled.*files/i)
    expect(apiRequestMock).not.toHaveBeenCalled()
    expect(sendChatMessageMock).not.toHaveBeenCalled()
    expect(transport.uploadFiles).not.toHaveBeenCalled()

    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(71))
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-id").textContent).toBe("71")
    })
    await expect(
      getSessionControls().sendMessage("Task file", undefined, [file])
    ).rejects.toThrow(/files.*disabled|disabled.*files/i)
    expect(apiRequestMock).not.toHaveBeenCalled()
    expect(sendChatMessageMock).not.toHaveBeenCalled()
    expect(transport.uploadFiles).not.toHaveBeenCalled()

    act(() => {
      getSessionControls().openFilePreview("manual-file", "manual.pdf")
    })
    expect(screen.getByTestId("preview-open").textContent).toBe("false")
    expect(() =>
      getSessionControls().getFilePreviewUrl("manual-file")
    ).toThrow(/files.*disabled|disabled.*files/i)
    expect(() =>
      getSessionControls().getFileDownloadUrl("manual-file")
    ).toThrow(/files.*disabled|disabled.*files/i)

    const previewEvents: Event[] = []
    const previewListener = (event: Event) => previewEvents.push(event)
    window.addEventListener("openFilePreview", previewListener)
    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:06Z",
        task_id: 71,
        task: { id: 71, status: "completed" },
        status: "completed",
        file_outputs: [{
          file_id: "generated-file",
          filename: "generated.pdf",
        }],
      } as TestWebSocketMessage)
    })
    expect(screen.getByTestId("preview-open").textContent).toBe("false")
    fireEvent.click(
      screen.getByRole("button", {
        name: "agent.logs.event.messages.previewLabel",
      })
    )
    expect(previewEvents).toHaveLength(0)
    expect(screen.getByTestId("preview-open").textContent).toBe("false")
    expect(apiRequestMock).not.toHaveBeenCalled()
    window.removeEventListener("openFilePreview", previewListener)
  })

  it("uses a top-level disabled files capability at every transport and presentation boundary", async () => {
    const transport = {
      capabilities: { files: "disabled" as const },
      uploadFiles: vi.fn(),
    }
    render(
      <AppProvider token="token" transport={transport}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>,
    )

    const file = new File(["secret"], "secret.txt", { type: "text/plain" })
    expect(screen.getByTestId("files-disabled")).toHaveTextContent("true")

    const disabledUpload = webSocketOptions.current?.uploadFiles as (
      files: File[],
      params: { taskId?: number | null; taskType: string },
    ) => Promise<unknown>
    await expect(disabledUpload([file], { taskType: "task" })).rejects.toThrow(
      /files.*disabled|disabled.*files/i,
    )
    await expect(
      getSessionControls().sendMessage("Disabled file", undefined, [file]),
    ).rejects.toThrow(/files.*disabled|disabled.*files/i)
    expect(apiRequestMock).not.toHaveBeenCalled()
    expect(sendChatMessageMock).not.toHaveBeenCalled()
    expect(transport.uploadFiles).not.toHaveBeenCalled()

    act(() => {
      getSessionControls().openFilePreview("manual-file", "manual.pdf")
    })
    expect(screen.getByTestId("preview-open")).toHaveTextContent("false")
    expect(() => getSessionControls().getFilePreviewUrl("manual-file")).toThrow(
      /files.*disabled|disabled.*files/i,
    )
    expect(() => getSessionControls().getFileDownloadUrl("manual-file")).toThrow(
      /files.*disabled|disabled.*files/i,
    )

    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "task_completed",
        timestamp: "2026-05-27T05:00:06Z",
        task_id: 71,
        task: { id: 71, status: "completed" },
        status: "completed",
        file_outputs: [{ file_id: "generated-file", filename: "generated.pdf" }],
      } as TestWebSocketMessage)
    })
    expect(screen.getByTestId("preview-open")).toHaveTextContent("false")
  })

  it("fails closed when a malformed Session descriptor omits files", async () => {
    const transport = makeSessionTransport() as unknown as {
      uploadFiles: ReturnType<typeof vi.fn>
      session: Record<string, unknown>
    }
    delete transport.session.files
    render(
      <AppProvider token="token" transport={transport as never}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>,
    )

    const file = new File(["secret"], "secret.txt", { type: "text/plain" })
    expect(screen.getByTestId("files-disabled")).toHaveTextContent("true")
    const disabledUpload = webSocketOptions.current?.uploadFiles as (
      files: File[],
      params: { taskId?: number | null; taskType: string },
    ) => Promise<unknown>
    await expect(disabledUpload([file], { taskType: "task" })).rejects.toThrow(
      /files.*disabled|disabled.*files/i,
    )
    await expect(
      getSessionControls().sendMessage("Malformed Session file", undefined, [file]),
    ).rejects.toThrow(/files.*disabled|disabled.*files/i)
    expect(apiRequestMock).not.toHaveBeenCalled()
    expect(sendChatMessageMock).not.toHaveBeenCalled()
    expect(transport.uploadFiles).not.toHaveBeenCalled()
  })

  it("disables agent cards when Session files are disabled even if the transport requests cards", () => {
    const transport = makeSessionTransport() as unknown as {
      session: Record<string, unknown>
    }
    transport.session.agentCards = "enabled"

    const { container } = render(
      <AppProvider token="token" transport={transport as never}>
        <SessionControlsProbe />
        <MarkdownRenderer content="[Specialist](agent://42)" />
      </AppProvider>,
    )

    expect(screen.getByTestId("files-disabled")).toHaveTextContent("true")
    expect(screen.getByTestId("agent-cards-enabled")).toHaveTextContent("false")
    expect(screen.getByText("Specialist")).not.toHaveAttribute("data-agent-id")
    expect(container.querySelector("[data-agent-card-wrapper]")).toBeNull()
    expect(apiRequestMock).not.toHaveBeenCalled()
  })

  it("fails closed for agent cards when a malformed Session transport omits the capability", () => {
    const malformedTransport = makeSessionTransport() as unknown as {
      session: Record<string, unknown>
    }
    delete malformedTransport.session.agentCards

    const { container } = render(
      <AppProvider token="token" transport={malformedTransport as never}>
        <MarkdownRenderer content="[Specialist](agent://42)" />
      </AppProvider>,
    )

    expect(screen.getByText("Specialist")).not.toHaveAttribute("data-agent-id")
    expect(container.querySelector("[data-agent-card-wrapper]")).toBeNull()
    expect(apiRequestMock).not.toHaveBeenCalled()
  })

  it("opens markdown links in a new tab only when the transport enables linksOpenInNewTab", () => {
    const { unmount } = render(
      <AppProvider
        token="public-token"
        transport={{ capabilities: { linksOpenInNewTab: "enabled" } }}
      >
        <MarkdownRenderer content="[Docs](https://example.com/docs)" />
      </AppProvider>,
    )

    const widgetLink = screen.getByRole("link", { name: "Docs" })
    expect(widgetLink).toHaveAttribute("target", "_blank")
    expect(widgetLink).toHaveAttribute("rel", "noopener noreferrer")
    unmount()

    render(
      <AppProvider token="public-token" transport={{ capabilities: {} }}>
        <MarkdownRenderer content="[Docs](https://example.com/docs)" />
      </AppProvider>,
    )

    const defaultLink = screen.getByRole("link", { name: "Docs" })
    expect(defaultLink).not.toHaveAttribute("target")
    expect(defaultLink).not.toHaveAttribute("rel")
  })

  it("keeps task stop closed for a transport that does not declare it", () => {
    // The fourth row (a non-Session transport) never reaches "bound" -- the
    // phase guard already excludes it regardless of the capability flag, so
    // this row is a product invariant kept for completeness, not a proof
    // that the capability default is false there.
    const cases: Array<[string, AppProviderTransportConfig]> = [
      ["a Session transport with no capabilities bucket", makeSessionTransport()],
      ["a Session transport with an empty capabilities bucket", makeSessionTransport(makeSessionConnection(), {})],
      ["a Session transport with taskStop explicitly disabled", makeSessionTransport(makeSessionConnection(), { taskStop: "disabled" })],
      ["a non-Session transport", { capabilities: {} }],
    ]

    cases.forEach(([, transport], index) => {
      const { unmount } = render(
        <AppProvider token="token" transport={transport}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(1500 + index)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      expect(screen.getByTestId("can-stop-task").textContent).toBe("false")
      unmount()
    })
  })

  it("never sends a stop frame on a transport that does not declare taskStop", () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport()}>
        <SessionControlsProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(1550)))
    act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
    expect(screen.getByTestId("session-conversation-state").textContent).toBe("bound")
    act(() => getSessionControls().stopTask())
    expect(sendRawMessageMock).not.toHaveBeenCalled()
  })

  it("withholds task stop for each unmet precondition", () => {
    // 1) taskStop not declared, everything else satisfied.
    {
      const { unmount } = render(
        <AppProvider token="token" transport={makeSessionTransport()}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(801)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("bound")
      expect(screen.getByTestId("can-stop-task").textContent).toBe("false")
      unmount()
    }

    // 2) taskStop declared, isProcessing never set true.
    {
      const { unmount } = render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(802)))
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("bound")
      expect(screen.getByTestId("can-stop-task").textContent).toBe("false")
      unmount()
    }

    // 3) taskStop declared, isProcessing true, phase unbound (no task_info fired).
    {
      const { unmount } = render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("unbound")
      expect(screen.getByTestId("can-stop-task").textContent).toBe("false")
      unmount()
    }

    // 4) taskStop declared, isProcessing true, phase reset_requested.
    {
      const { unmount } = render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(804)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      // Never acknowledged, and unmount below cancels it - attach a no-op
      // catch so that cancellation does not surface as an unhandled rejection.
      act(() => { getSessionControls().startNewConversation().catch(() => {}) })
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("reset_requested")
      expect(screen.getByTestId("can-stop-task").textContent).toBe("false")
      unmount()
    }

    // 5) taskStop declared, isProcessing true, phase replacement_ready.
    {
      const { unmount } = render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(805)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      const reset = getSessionControls().startNewConversation().catch(() => {})
      act(() => {
        webSocketOptions.current?.onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      })
      void reset
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:04Z" }))
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("replacement_ready")
      expect(screen.getByTestId("can-stop-task").textContent).toBe("false")
      unmount()
    }

    // 6) taskStop declared, isProcessing true, phase reload_required.
    {
      const { unmount } = render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(806)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      act(() => webSocketOptions.current?.onMessage?.({
        type: "conversation_reload_required",
        timestamp: "2026-05-27T05:00:03Z",
        task_id: 806,
        data: {},
      }))
      expect(screen.getByTestId("session-conversation-state").textContent).toBe("reload_required")
      expect(screen.getByTestId("can-stop-task").textContent).toBe("false")
      unmount()
    }
  })

  it("sends a field-less stop frame", () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
        <SessionControlsProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(901)))
    act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
    expect(screen.getByTestId("can-stop-task").textContent).toBe("true")

    sendRawMessageMock.mockClear()
    act(() => getSessionControls().stopTask())

    expect(sendRawMessageMock.mock.calls).toEqual([[{ type: "stop" }]])
  })

  it("renders a stopped turn as a neutral result", () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(1001)))
    act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
    expect(screen.getByTestId("can-stop-task").textContent).toBe("true")

    act(() => getSessionControls().stopTask())
    expect(screen.getByTestId("stop-state").textContent).toBe("stopping")

    act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(1001)))

    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
      content: string
      isResult?: boolean
      status?: string
    }>
    const stopped = messages.find((message) => message.content === STOPPED_TURN_TEXT)
    expect(stopped).toBeDefined()
    expect(stopped?.isResult).toBe(true)
    expect(stopped?.status).not.toBe("failed")
    expect(screen.getByTestId("stop-state").textContent).toBe("idle")
  })

  it("renders a stopped turn in the client's own words on a page that distrusts server prose", () => {
    render(
      <AppProvider
        token="token"
        transport={{ ...makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" }), legacyErrorProse: "untrusted" }}
      >
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(1011)))
    act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
    act(() => getSessionControls().stopTask())
    act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(1011)))

    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
      content: string
      isResult?: boolean
      status?: string
    }>
    expect(messages.map((message) => [message.content, message.status, message.isResult])).toEqual([
      [STOPPED_TURN_TEXT, "completed", true],
    ])
  })

  it("renders a terminal failure that is not an interruption as a failure even with a stop pending", () => {
    const transport = { ...makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" }), legacyErrorProse: "untrusted" as const }
    const readMessages = () => JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
      content: string
      status?: string
    }>

    // 1) a connector-runtime failure lands before the stop is applied.
    {
      const taskId = 1021
      const { unmount } = render(
        <AppProvider token="token" transport={transport}>
          <SessionControlsProbe />
          <StateProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      act(() => getSessionControls().stopTask())
      act(() => webSocketOptions.current?.onMessage?.({
        ...taskErrorMessage(taskId, "This connector needs a runtime credential."),
        ...({ code: "runtime_secret_unavailable" } as Record<string, unknown>),
      }))
      expect(readMessages().map((message) => [message.content, message.status])).toEqual([
        ["clientErrors.runtimeSecretUnavailable", "failed"],
      ])
      expect(screen.getByTestId("stop-state").textContent).toBe("idle")
      // That failure ended the intent: a later interruption of the same task
      // that this visitor did not ask for is not rendered as their stop.
      act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(taskId, { run_id: "run-later", state_version: 2 })))
      expect(readMessages().map((message) => message.status)).toEqual(["failed", "failed"])
      unmount()
    }

    // 2) the stop was never confirmed, and a codeless failure ends the turn later.
    {
      const taskId = 1022
      vi.useFakeTimers()
      try {
        const { unmount } = render(
          <AppProvider token="token" transport={transport}>
            <SessionControlsProbe />
            <StateProbe />
          </AppProvider>
        )
        act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
        act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
        act(() => getSessionControls().stopTask())
        act(() => { vi.advanceTimersByTime(30_001) })
        act(() => webSocketOptions.current?.onMessage?.(taskErrorMessage(taskId, "Task execution failed.")))
        expect(readMessages().map((message) => [message.content, message.status])).toEqual([
          ["agent.logs.event.messages.errorPrefix Unknown error", "failed"],
        ])
        unmount()
      } finally {
        vi.useRealTimers()
      }
    }
  })

  it("adds no bubble for a stopped turn whose frame names a message the display events already carry", () => {
    render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(1031)))
    act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
    act(() => getSessionControls().stopTask())
    act(() => webSocketOptions.current?.onMessage?.({
      ...interruptedTurnMessage(1031),
      ...({ message_id: "execution_message_1031" } as Record<string, unknown>),
    }))
    expect(JSON.parse(screen.getByTestId("messages").textContent || "[]")).toEqual([])
    expect(screen.getByTestId("stop-state").textContent).toBe("idle")
    // The frame still ended the intent even though it added no bubble.
    act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(1031, { run_id: "run-later", state_version: 2 })))
    expect(
      (JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{ status?: string }>).map((message) => message.status)
    ).toEqual(["failed"])
  })

  describe("stopped-turn record", () => {
    const addUserMessage = (id: string, timestamp = "2026-05-27T05:00:01Z") =>
      act(() => getSessionControls().dispatch({
        type: "ADD_MESSAGE",
        payload: { id, role: "user", content: `question ${id}`, timestamp },
      }))
    const stopAndSettle = (frame: TestWebSocketMessage) => {
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      act(() => getSessionControls().stopTask())
      act(() => webSocketOptions.current?.onMessage?.(frame))
    }
    const mountSession = (taskId: number) => {
      const view = render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
          <StateProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
      return view
    }

    it("records the turn the visitor stopped under the user message that opened it", () => {
      mountSession(1101)
      addUserMessage("user-first", "2026-05-27T05:00:01Z")
      addUserMessage("user-second", "2026-05-27T05:00:03Z")
      stopAndSettle(interruptedTurnMessage(1101))
      expect(getSessionControls().state.stoppedTurnAnchorIds).toEqual(["user-second"])
    })

    it("records the turn even when the terminal frame names a message and adds no bubble", () => {
      mountSession(1102)
      addUserMessage("user-only")
      stopAndSettle({
        ...interruptedTurnMessage(1102),
        ...({ message_id: "execution_message_1102" } as Record<string, unknown>),
      })
      expect(
        (JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{ role: string }>)
          .filter((message) => message.role === "assistant")
      ).toEqual([])
      expect(getSessionControls().state.stoppedTurnAnchorIds).toEqual(["user-only"])
    })

    it("records nothing, and keeps the stopped bubble, when no user message opened the turn", () => {
      mountSession(1103)
      stopAndSettle(interruptedTurnMessage(1103))
      expect(getSessionControls().state.stoppedTurnAnchorIds).toEqual([])
      expect(screen.getByTestId("messages").textContent).toContain(STOPPED_TURN_TEXT)
    })

    it.each([
      {
        cell: "a coded interruption with no local stop",
        stop: false,
        frame: (taskId: number) => interruptedTurnMessage(taskId),
      },
      {
        cell: "a different terminal failure while a stop is pending",
        stop: true,
        frame: (taskId: number) => ({
          ...taskErrorMessage(taskId, "This connector needs a runtime credential."),
          ...({ code: "runtime_secret_unavailable" } as Record<string, unknown>),
        }),
      },
      {
        cell: "a codeless terminal failure while a stop is pending",
        stop: true,
        frame: (taskId: number) => taskErrorMessage(taskId, "Task execution failed."),
      },
    ])("does not record the turn for $cell", ({ stop, frame }) => {
      const taskId = 1104
      mountSession(taskId)
      addUserMessage("user-failed")
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      if (stop) act(() => getSessionControls().stopTask())
      act(() => webSocketOptions.current?.onMessage?.(frame(taskId)))
      expect(getSessionControls().state.stoppedTurnAnchorIds).toEqual([])
    })

    it("keeps the record when the next turn's task_info re-adopts the same task", () => {
      mountSession(1106)
      addUserMessage("user-a")
      stopAndSettle(interruptedTurnMessage(1106))
      expect(getSessionControls().state.stoppedTurnAnchorIds).toEqual(["user-a"])
      addUserMessage("user-b")
      act(() => webSocketOptions.current?.onMessage?.(
        taskInfoMessage(1106, { status: "pending", state_version: 3 }),
      ))
      expect(getSessionControls().state.taskId).toBe(1106)
      expect(getSessionControls().state.stoppedTurnAnchorIds).toEqual(["user-a"])
    })

    it("clears the record when a different task is adopted", () => {
      mountSession(1107)
      addUserMessage("user-a")
      stopAndSettle(interruptedTurnMessage(1107))
      expect(getSessionControls().state.stoppedTurnAnchorIds).toEqual(["user-a"])
      act(() => getSessionControls().dispatch({
        type: "ADOPT_SESSION_TASK",
        payload: {
          taskId: 2207,
          task: { id: 2207, title: "Other", status: "running", description: "", created_at: "2026-05-27T05:00:00Z", updated_at: "2026-05-27T05:00:00Z" } as never,
        },
      }))
      expect(getSessionControls().state.taskId).toBe(2207)
      expect(getSessionControls().state.stoppedTurnAnchorIds).toEqual([])
    })

    it.each([
      { action: "RESET_SESSION_CONVERSATION", dispatchIt: () => getSessionControls().dispatch({ type: "RESET_SESSION_CONVERSATION" }) },
      { action: "RESET_STATE", dispatchIt: () => getSessionControls().dispatch({ type: "RESET_STATE" }) },
      { action: "CLEAR_MESSAGES", dispatchIt: () => getSessionControls().dispatch({ type: "CLEAR_MESSAGES" }) },
      { action: "SET_TASK_ID to another task", dispatchIt: () => getSessionControls().dispatch({ type: "SET_TASK_ID", payload: 99 }) },
    ])("clears the record on $action", ({ dispatchIt }) => {
      mountSession(1105)
      addUserMessage("user-reset")
      stopAndSettle(interruptedTurnMessage(1105))
      expect(getSessionControls().state.stoppedTurnAnchorIds).toEqual(["user-reset"])
      act(() => { dispatchIt() })
      expect(getSessionControls().state.stoppedTurnAnchorIds).toEqual([])
    })
  })

  // How each way a stop can fail to take effect reaches this page today. A
  // stop that finds the turn already over is answered with no code; one the
  // server could not confirm carries external_stop_not_applied. Neither is the
  // interruption code, so each stays an ordinary failure notice and releases
  // the control.
  it.each([
    { cell: "the turn had already failed for another reason", message: "This response was interrupted.", status: "failed", extra: {}, shown: "agent.logs.event.messages.errorPrefix Unknown error" },
    { cell: "the run moved on before the stop arrived", message: "Stopping this response didn't go through — please try again.", status: "running", extra: { error_code: "external_stop_not_applied" }, shown: "agent.logs.event.messages.errorPrefix clientErrors.externalStopNotApplied" },
    { cell: "a settlement the stop did not cause landed first", message: "This response was interrupted.", status: "failed", extra: {}, shown: "agent.logs.event.messages.errorPrefix Unknown error" },
    { cell: "lease recovery paused the run mid-stop", message: "Stopping this response didn't go through — please try again.", status: "paused", extra: { error_code: "external_stop_not_applied" }, shown: "agent.logs.event.messages.errorPrefix clientErrors.externalStopNotApplied" },
  ])("shows a stop that did not take effect as a failure: $cell", ({ message, status, extra, shown }) => {
    const taskId = 1041
    render(
      <AppProvider
        token="token"
        transport={{ ...makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" }), legacyErrorProse: "untrusted" }}
      >
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
    act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
    act(() => getSessionControls().stopTask())
    act(() => webSocketOptions.current?.onMessage?.({
      type: "agent_error",
      timestamp: "2026-05-27T05:00:03Z",
      task_id: taskId,
      ...({ message, status, ...extra } as Record<string, unknown>),
    }))
    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
      content: string
      status?: string
    }>
    expect(messages.map((entry) => [entry.content, entry.status])).toEqual([
      [shown, "failed"],
    ])
    expect(screen.getByTestId("stop-state").textContent).toBe("idle")
  })

  it("withdraws the stop control while the socket is down", () => {
    const buildTree = () => (
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
        <SessionControlsProbe />
      </AppProvider>
    )
    const { rerender } = render(buildTree())
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(1051)))
    act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
    act(() => getSessionControls().stopTask())
    expect(screen.getByTestId("stop-state").textContent).toBe("stopping")

    act(() => {
      wsHarness.isConnected = false
      rerender(buildTree())
    })
    expect(screen.getByTestId("can-stop-task").textContent).toBe("false")
    expect(screen.getByTestId("stop-state").textContent).toBe("idle")

    act(() => {
      wsHarness.isConnected = true
      rerender(buildTree())
    })
    expect(screen.getByTestId("can-stop-task").textContent).toBe("true")
  })

  it("keeps the stop intent across a reconnect and a waiting turn", () => {
    const assertNeutral = () => {
      const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
        content: string
        isResult?: boolean
        status?: string
      }>
      const stopped = messages.find((message) => message.content === STOPPED_TURN_TEXT)
      expect(stopped).toBeDefined()
      expect(stopped?.isResult).toBe(true)
      expect(stopped?.status).not.toBe("failed")
    }

    // 1) connection identity changes (routine token refresh) mid-cancel.
    {
      const taskId = 1101
      const { rerender, unmount } = render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("stop-intent-reconnect-old"), { taskStop: "enabled" })}>
          <SessionControlsProbe />
          <StateProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      act(() => getSessionControls().stopTask())
      expect(screen.getByTestId("stop-state").textContent).toBe("stopping")

      rerender(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("stop-intent-reconnect-new"), { taskStop: "enabled" })}>
          <SessionControlsProbe />
          <StateProbe />
        </AppProvider>
      )
      expect(screen.getByTestId("stop-state").textContent).toBe("idle")

      act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(taskId)))
      assertNeutral()
      unmount()
    }

    // 2) the turn asks the visitor a question (isProcessing dips) before the terminal frame.
    {
      const taskId = 1102
      const { unmount } = render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("stop-intent-waiting"), { taskStop: "enabled" })}>
          <SessionControlsProbe />
          <StateProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      act(() => getSessionControls().stopTask())

      act(() => webSocketOptions.current?.onMessage?.({
        type: "task_waiting_for_user",
        timestamp: "2026-05-27T05:00:03Z",
        question: "Anything else I should know?",
        interactions: [],
      } as TestWebSocketMessage))
      expect(screen.getByTestId("can-stop-task").textContent).toBe("false")

      act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(taskId)))
      assertNeutral()
      unmount()
    }

    // 3) the local 30s timeout elapses before the terminal frame arrives.
    {
      const taskId = 1103
      vi.useFakeTimers()
      try {
        const { unmount } = render(
          <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("stop-intent-timeout"), { taskStop: "enabled" })}>
            <SessionControlsProbe />
            <StateProbe />
          </AppProvider>
        )
        act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
        act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
        act(() => getSessionControls().stopTask())

        act(() => { vi.advanceTimersByTime(30_001) })
        expect(screen.getByTestId("stop-state").textContent).toBe("timed_out")

        act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(taskId)))
        assertNeutral()
        unmount()
      } finally {
        vi.useRealTimers()
      }
    }
  })

  it("leaves an unsolicited failure on the error path", async () => {
    const assertRed = () => {
      const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
        content: string
        isResult?: boolean
        status?: string
      }>
      const failed = messages.find((message) => message.status === "failed")
      expect(failed?.content).toBe(STOPPED_TURN_TEXT)
      // isResult is deliberately not asserted here: a terminal task_error is
      // this turn's result whether or not the visitor asked to stop, so the
      // flag is true on both branches and cannot tell them apart. Both
      // branches also read the same coded sentence, so what separates them is
      // the status: no bubble with that sentence may be anything but failed.
      expect(
        messages.some((message) => message.content === STOPPED_TURN_TEXT && message.status !== "failed")
      ).toBe(false)
    }

    // 1) never pressed stop.
    {
      const { unmount } = render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
          <StateProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(1201)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(1201)))
      assertRed()
      unmount()
    }

    // 2) bound switches to another task before the OLD task's terminal frame arrives.
    {
      const oldTaskId = 1202
      const newTaskId = 1212
      const { unmount } = render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
          <StateProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(oldTaskId)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      act(() => getSessionControls().stopTask())

      const reset = getSessionControls().startNewConversation()
      await act(async () => {
        webSocketOptions.current?.onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
        await reset
      })
      await getSessionControls().sendMessage("Replacement", { clientMessageId: "unsolicited-failure-replacement" })
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(newTaskId)))
      expect(screen.getByTestId("task-id").textContent).toBe(String(newTaskId))

      const beforeCount = (
        JSON.parse(screen.getByTestId("messages").textContent || "[]") as unknown[]
      ).length
      act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(oldTaskId)))
      // The view has already moved to newTaskId, and oldTaskId was added to
      // retiredSessionTaskIdsRef in the same reset that rebound the
      // connection. The session lineage guard in handleSessionMessage
      // returns on a retired task id before handleMessage ever runs, so
      // neither the message-append code nor the stop-intent branching sees
      // this frame at all. No message - neutral or failed - is added for it;
      // this is the same guard every other stray cross-task frame already
      // goes through, unrelated to stop.
      const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
        content: string
      }>
      expect(messages).toHaveLength(beforeCount)
      expect(
        messages.find((message) => message.content === STOPPED_TURN_TEXT)
      ).toBeUndefined()
      unmount()
    }

    // 3) the stop frame was not sent.
    {
      const taskId = 1203
      const { unmount } = render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
          <StateProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      sendRawMessageMock.mockReturnValueOnce("not_sent")
      act(() => getSessionControls().stopTask())
      expect(screen.getByTestId("stop-state").textContent).toBe("not_sent")

      act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(taskId)))
      assertRed()
      unmount()
    }

    // 4) the same task's next turn fails after a normal completion ended the stopped turn.
    {
      const taskId = 1204
      const { unmount } = render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
          <StateProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      act(() => getSessionControls().stopTask())
      act(() => webSocketOptions.current?.onMessage?.(taskCompletedMessage(taskId)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:05Z" }))
      act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(taskId)))
      assertRed()
      unmount()
    }

    // 5) a non-terminal rejection arrives on the mixed error channel mid-stop.
    {
      const taskId = 1205
      const { unmount } = render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
          <StateProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      act(() => getSessionControls().stopTask())

      // The root "error" type is a mixed channel: a rejected chat message and
      // a rejected pause or resume all arrive on it while the task is still
      // running. Carrying no task status, it leaves the turn live, so it is
      // neither this turn's result nor the answer to the stop request.
      act(() => webSocketOptions.current?.onMessage?.({
        type: "error",
        timestamp: "2026-05-27T05:00:04Z",
        task_id: taskId,
        ...({ message: "Message rejected.", error: "Message rejected." } as Record<string, unknown>),
      }))
      const afterRejection = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
        content: string
        isResult?: boolean
        status?: string
      }>
      const rejection = afterRejection.find((message) => message.content.includes("Message rejected."))
      expect(rejection).toBeDefined()
      expect(rejection?.status).toBe("failed")
      expect(rejection?.isResult).toBeFalsy()
      expect(
        afterRejection.some((message) => message.content === STOPPED_TURN_TEXT)
      ).toBe(false)

      // The rejection did not retire the intent, so this task's own terminal
      // frame still renders as the stopped turn it is.
      act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(taskId)))
      const afterTerminal = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
        content: string
        isResult?: boolean
        status?: string
      }>
      const stopped = afterTerminal.find((message) => message.content === STOPPED_TURN_TEXT)
      expect(stopped).toBeDefined()
      expect(stopped?.isResult).toBe(true)
      expect(stopped?.status).not.toBe("failed")
      unmount()
    }
  })

  // A stop the server could not confirm is answered with an agent_error
  // carrying external_stop_not_applied; an older server, or any other
  // external-scope command failing on this task, sends the same frame with no
  // code. Neither names which stop press it answers, so each returns the
  // control to pressable -- a button left on "Stopping..." would contradict
  // the sentence the visitor has just been shown -- and leaves the stop intent
  // standing, so this task's own terminal frame still renders as the stopped
  // turn it is.
  it.each([
    { shape: "carries no code", extra: {} },
    { shape: "carries external_stop_not_applied", extra: { error_code: "external_stop_not_applied", status: "running" } },
  ])("releases the stop control without retiring the intent when the stop answer $shape", ({ extra }) => {
    const taskId = 1206
    render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
    act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
    act(() => getSessionControls().stopTask())
    expect(screen.getByTestId("stop-state").textContent).toBe("stopping")

    act(() => webSocketOptions.current?.onMessage?.({
      type: "agent_error",
      timestamp: "2026-05-27T05:00:03Z",
      task_id: taskId,
      ...({
        message: "Stopping this response didn't go through — please try again.",
        error: "Stopping this response didn't go through — please try again.",
        ...extra,
      } as Record<string, unknown>),
    }))
    expect(screen.getByTestId("stop-state").textContent).toBe("idle")

    act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(taskId)))
    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
      content: string
      isResult?: boolean
      status?: string
    }>
    const stopped = messages.find((message) => message.content === STOPPED_TURN_TEXT)
    expect(stopped).toBeDefined()
    expect(stopped?.isResult).toBe(true)
    expect(stopped?.status).not.toBe("failed")
  })

  it("retires the stop intent on the stopped turn's own terminal frame", () => {
    // Isolates the cleanup that runs when a stopped turn's terminal frame
    // arrives. Its reset of the control is not observable on its own -- the
    // same frame also ends processing, and that already returns the control to
    // idle through canStopTask -- so this pins the half only this cleanup
    // does: retiring the intent, so the same task's NEXT failure is rendered
    // as a failure and not as a second stopped turn.
    const taskId = 1302
    render(
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
        <SessionControlsProbe />
        <StateProbe />
      </AppProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
    act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
    act(() => getSessionControls().stopTask())
    act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(taskId)))

    const afterStop = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
      content: string
      status?: string
    }>
    const stopped = afterStop.find((message) => message.content === STOPPED_TURN_TEXT)
    expect(stopped).toBeDefined()
    expect(stopped?.status).not.toBe("failed")

    // The next turn of the same task starts and is interrupted by a stop this
    // visitor did not send (another tab, a scheduled stop). A distinct
    // (run_id, state_version) keeps it from collapsing into the first bubble.
    act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:11:00Z" }))
    act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(taskId, { run_id: "run-next", state_version: 2 })))

    const afterFailure = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
      content: string
      status?: string
    }>
    expect(
      afterFailure.filter((message) => message.content === STOPPED_TURN_TEXT).map((message) => message.status)
    ).toEqual(["completed", "failed"])
  })

  it("recovers the stop control on the local timeout", () => {
    vi.useFakeTimers()
    try {
      render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(1301)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      act(() => getSessionControls().stopTask())

      act(() => { vi.advanceTimersByTime(29_999) })
      expect(screen.getByTestId("stop-state").textContent).toBe("stopping")

      act(() => { vi.advanceTimersByTime(2) })
      expect(screen.getByTestId("stop-state").textContent).toBe("timed_out")
    } finally {
      vi.useRealTimers()
    }
  })

  it("clears the stop control when the server reports the stop did not apply", () => {
    vi.useFakeTimers()
    try {
      // 1) a codeless agent_error rejection returns the control to idle and
      // disarms the local timeout, so the rest of the 30s window does not
      // re-arm it.
      {
        const taskId = 1208
        const { unmount } = render(
          <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
            <SessionControlsProbe />
          </AppProvider>
        )
        act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
        act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
        act(() => getSessionControls().stopTask())
        expect(screen.getByTestId("stop-state").textContent).toBe("stopping")

        act(() => webSocketOptions.current?.onMessage?.({
          type: "agent_error",
          timestamp: "2026-05-27T05:00:03Z",
          task_id: taskId,
          ...({
            message: "Stopping this response didn't go through — please try again.",
            error: "Stopping this response didn't go through — please try again.",
          } as Record<string, unknown>),
        }))
        expect(screen.getByTestId("stop-state").textContent).toBe("idle")

        act(() => { vi.advanceTimersByTime(30_001) })
        expect(screen.getByTestId("stop-state").textContent).toBe("idle")
        unmount()
      }

      // 2) an agent_error carrying any other error_code is a different
      // producer's coded failure, not an answer to the stop -- it must not
      // reset the button.
      {
        const taskId = 1209
        const { unmount } = render(
          <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
            <SessionControlsProbe />
          </AppProvider>
        )
        act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
        act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
        act(() => getSessionControls().stopTask())
        expect(screen.getByTestId("stop-state").textContent).toBe("stopping")

        act(() => webSocketOptions.current?.onMessage?.({
          type: "agent_error",
          timestamp: "2026-05-27T05:00:03Z",
          task_id: taskId,
          ...({ message: "Message processing failed.", error_code: "message_processing_failed" } as Record<string, unknown>),
        }))
        expect(screen.getByTestId("stop-state").textContent).toBe("stopping")
        act(() => { vi.advanceTimersByTime(30_001) })
        expect(screen.getByTestId("stop-state").textContent).toBe("timed_out")
        unmount()
      }
    } finally {
      vi.useRealTimers()
    }
  })

  it("arms a fresh 30s window when the stop control is pressed again after a rejection", () => {
    vi.useFakeTimers()
    try {
      const taskId = 1211
      render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(taskId)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))

      act(() => getSessionControls().stopTask())
      expect(screen.getByTestId("stop-state").textContent).toBe("stopping")

      // Let the first attempt's timeout age for a while before the rejection
      // lands, so a re-press that wrongly inherited the first timer's
      // deadline -- instead of arming its own -- is distinguishable from one
      // that started a fresh 30s window.
      act(() => { vi.advanceTimersByTime(10_000) })
      act(() => webSocketOptions.current?.onMessage?.({
        type: "agent_error",
        timestamp: "2026-05-27T05:00:13Z",
        task_id: taskId,
        ...({
          message: "Stopping this response didn't go through — please try again.",
          error: "Stopping this response didn't go through — please try again.",
        } as Record<string, unknown>),
      }))
      expect(screen.getByTestId("stop-state").textContent).toBe("idle")
      expect(screen.getByTestId("can-stop-task").textContent).toBe("true")

      act(() => getSessionControls().stopTask())
      expect(screen.getByTestId("stop-state").textContent).toBe("stopping")

      // The first attempt's original deadline (30s from its own press) would
      // have landed here if the re-press had not armed its own timer. It has
      // not: the control is still counting down its own window.
      act(() => { vi.advanceTimersByTime(29_999) })
      expect(screen.getByTestId("stop-state").textContent).toBe("stopping")

      act(() => { vi.advanceTimersByTime(2) })
      expect(screen.getByTestId("stop-state").textContent).toBe("timed_out")
    } finally {
      vi.useRealTimers()
    }
  })

  it("does not latch a stopping state when the frame is not sent", () => {
    vi.useFakeTimers()
    try {
      render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
          <StateProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(1401)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))
      sendRawMessageMock.mockReturnValueOnce("not_sent")

      act(() => getSessionControls().stopTask())
      expect(screen.getByTestId("stop-state").textContent).toBe("not_sent")

      act(() => { vi.advanceTimersByTime(30_001) })
      expect(screen.getByTestId("stop-state").textContent).toBe("not_sent")

      act(() => webSocketOptions.current?.onMessage?.(interruptedTurnMessage(1401)))
      const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
        content: string
        isResult?: boolean
        status?: string
      }>
      const failed = messages.find((message) => message.status === "failed")
      expect(failed?.content).toBe(STOPPED_TURN_TEXT)
      // See assertRed above for why the status, not isResult or the wording,
      // is what distinguishes an un-neutralized failure here.
      expect(
        messages.some((message) => message.content === STOPPED_TURN_TEXT && message.status !== "failed")
      ).toBe(false)
    } finally {
      vi.useRealTimers()
    }
  })

  it("keeps an armed stop window alive when a later attempt sends nothing", () => {
    vi.useFakeTimers()
    try {
      render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), { taskStop: "enabled" })}>
          <SessionControlsProbe />
        </AppProvider>
      )
      act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(1501)))
      act(() => webSocketOptions.current?.onMessage?.({ type: "message_received", timestamp: "2026-05-27T05:00:02Z" }))

      act(() => getSessionControls().stopTask())
      expect(screen.getByTestId("stop-state").textContent).toBe("stopping")

      act(() => { vi.advanceTimersByTime(10_000) })
      sendRawMessageMock.mockReturnValueOnce("not_sent")
      act(() => getSessionControls().stopTask())
      expect(screen.getByTestId("stop-state").textContent).toBe("not_sent")

      // The first attempt did leave the socket, so its own 30s window is what
      // decides that request's outcome; a second attempt that sent nothing
      // cancels nothing, so the window is still running here.
      act(() => { vi.advanceTimersByTime(19_999) })
      expect(screen.getByTestId("stop-state").textContent).toBe("not_sent")

      act(() => { vi.advanceTimersByTime(2) })
      expect(screen.getByTestId("stop-state").textContent).toBe("timed_out")
    } finally {
      vi.useRealTimers()
    }
  })
})

describe("session conversation attachment", () => {
  const ATTACH_CAPABILITIES = ["heartbeat", "conversation_attached"] as const
  const attachedFrame = (): TestWebSocketMessage => ({
    type: "conversation_attached",
    timestamp: "2026-10-28T00:00:00Z",
    data: { type: "conversation_attached" },
  })
  const futureFrame = (): TestWebSocketMessage => ({
    type: "some_future_frame",
    timestamp: "2026-10-28T00:00:00Z",
    data: { type: "some_future_frame" },
  })
  const attachment = () =>
    screen.getByTestId("session-conversation-attachment").textContent
  const socket = () => webSocketOptions.current
  const tree = (transport?: AppProviderTransportConfig) => (
    <AppProvider token="token" transport={transport}>
      <SessionControlsProbe />
      <StateProbe />
      <StateCapture />
    </AppProvider>
  )

  let capturedState: ReturnType<typeof useApp>["state"] | null = null
  function StateCapture() {
    capturedState = useApp().state
    return null
  }
  const currentState = () => {
    if (!capturedState) throw new Error("AppProvider is not mounted")
    return capturedState
  }

  beforeEach(() => {
    webSocketOptions.current = null
    webSocketOptions.all = []
    sessionControls = null
    capturedState = null
    wsHarness.isConnected = true
    wsHarness.connectionPhase = "connected"
    sendRawMessageMock.mockReset()
    sendRawMessageMock.mockReturnValue("sent")
    sendChatMessageMock.mockReset()
    sendChatMessageMock.mockResolvedValue({
      client_message_id: "turn-optimistic",
      turn_id: "turn-optimistic",
    })
    localStorage.clear()
    ;(window as typeof window & { clearDuplicateMessageCache?: () => void })
      .clearDuplicateMessageCache?.()
  })

  afterEach(() => {
    cleanup()
    wsHarness.isConnected = true
    localStorage.clear()
  })

  const attachCurrentSocket = () => {
    act(() => socket()?.onConnect?.())
    act(() => socket()?.onConnectionCapabilities?.(ATTACH_CAPABILITIES))
    act(() => socket()?.onMessage?.(attachedFrame()))
  }

  const renderAttached = () => {
    const transport = makeSessionTransport()
    const view = render(tree(transport))
    attachCurrentSocket()
    expect(attachment()).toBe("attached")
    return { ...view, transport }
  }

  describe("exposes the current socket's conversation attachment", () => {
    it("stays pending until the socket that declared it announces attach completion", () => {
      render(tree(makeSessionTransport()))
      act(() => socket()?.onConnect?.())
      expect(attachment()).toBe("pending")

      act(() => socket()?.onConnectionCapabilities?.(ATTACH_CAPABILITIES))
      expect(attachment()).toBe("pending")

      act(() => socket()?.onMessage?.(attachedFrame()))
      expect(attachment()).toBe("attached")
    })

    it("is unsupported when the socket's server does not declare it", () => {
      render(tree(makeSessionTransport()))
      act(() => socket()?.onConnect?.())
      act(() => socket()?.onConnectionCapabilities?.(["heartbeat"]))

      expect(attachment()).toBe("unsupported")
    })

    it("the new-turn capability is read from the current connection and survives a drop", () => {
      const newTurnDelivery = () => getSessionControls().newTurnDelivery
      const NEW_TURN_CAPABILITIES = [...ATTACH_CAPABILITIES, "delivery_new_turn"]
      const view = render(tree(makeSessionTransport()))
      act(() => socket()?.onConnect?.())
      expect(newTurnDelivery()).toBe("unknown")

      act(() => socket()?.onConnectionCapabilities?.(NEW_TURN_CAPABILITIES))
      expect(newTurnDelivery()).toBe("supported")

      // A drop does not reset it; only the next capabilities frame changes it.
      wsHarness.isConnected = false
      view.rerender(tree(makeSessionTransport()))
      expect(newTurnDelivery()).toBe("supported")

      wsHarness.isConnected = true
      view.rerender(tree(makeSessionTransport(makeSessionConnection("session-two"))))
      act(() => socket()?.onConnect?.())
      expect(newTurnDelivery()).toBe("supported")
      act(() => socket()?.onConnectionCapabilities?.(ATTACH_CAPABILITIES))
      expect(newTurnDelivery()).toBe("unsupported")
    })

    it("ignores a capabilities frame from a socket that is no longer current", () => {
      const view = render(tree(makeSessionTransport()))
      const previousOnCapabilities = socket()?.onConnectionCapabilities
      act(() => socket()?.onConnect?.())
      view.rerender(tree(makeSessionTransport(makeSessionConnection("session-two"))))

      act(() => previousOnCapabilities?.([...ATTACH_CAPABILITIES, "delivery_new_turn"]))
      expect(getSessionControls().newTurnDelivery).toBe("unknown")
    })

    it("returns to pending once the connection drops", () => {
      const { rerender, transport } = renderAttached()
      wsHarness.isConnected = false
      rerender(tree(transport))

      expect(attachment()).toBe("pending")
    })

    // Not reachable in production: every Session reconnect comes with a new
    // connection identity. Kept as a defensive check of the reset on open.
    it("returns to pending when a new socket opens under the same identity", () => {
      renderAttached()
      act(() => socket()?.onConnect?.())

      expect(attachment()).toBe("pending")
    })

    it("voids the attachment as soon as the connection identity changes", () => {
      const { rerender } = renderAttached()
      rerender(tree(makeSessionTransport(makeSessionConnection("session-two"))))
      expect(attachment()).toBe("pending")

      act(() => socket()?.onConnect?.())
      expect(attachment()).toBe("pending")
      act(() => socket()?.onConnectionCapabilities?.(ATTACH_CAPABILITIES))
      expect(attachment()).toBe("pending")
      act(() => socket()?.onMessage?.(attachedFrame()))
      expect(attachment()).toBe("attached")
    })

    it("ignores an announcement that arrives before any declared capability", () => {
      render(tree(makeSessionTransport()))
      act(() => socket()?.onConnect?.())
      act(() => socket()?.onMessage?.(attachedFrame()))
      expect(attachment()).toBe("pending")

      // The ignored announcement is not remembered for a later declaration.
      act(() => socket()?.onConnectionCapabilities?.(ATTACH_CAPABILITIES))
      expect(attachment()).toBe("pending")
    })

    it("ignores an announcement from the previous identity's socket", () => {
      const { rerender } = render(tree(makeSessionTransport()))
      const previousOnMessage = socket()?.onMessage
      act(() => socket()?.onConnect?.())
      rerender(tree(makeSessionTransport(makeSessionConnection("session-two"))))
      act(() => socket()?.onConnect?.())
      act(() => socket()?.onConnectionCapabilities?.(ATTACH_CAPABILITIES))

      act(() => previousOnMessage?.(attachedFrame()))
      expect(attachment()).toBe("pending")

      act(() => socket()?.onMessage?.(attachedFrame()))
      expect(attachment()).toBe("attached")
    })

    it("is pending for a transport that is not a Session", () => {
      render(tree())
      expect(socket()?.onConnectionCapabilities).toBeUndefined()
      act(() => socket()?.onConnect?.())
      act(() => socket()?.onMessage?.(attachedFrame()))

      expect(attachment()).toBe("pending")
    })

    // Not reachable in production, like the same-identity reopen above: this
    // checks the reset on disconnect on its own, without the reset on open.
    it("stays pending when the connection returns without a new socket opening", () => {
      const { rerender, transport } = renderAttached()
      wsHarness.isConnected = false
      rerender(tree(transport))
      wsHarness.isConnected = true
      rerender(tree(transport))

      expect(attachment()).toBe("pending")
    })
  })

  type Phase = ReturnType<typeof useApp>["sessionConversationState"]
  const BOUND_TASK_ID = 91
  const reachBound = () => {
    act(() => socket()?.onMessage?.(taskInfoMessage(BOUND_TASK_ID)))
  }
  const reachReplacementReady = async () => {
    reachBound()
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      socket()?.onMessage?.({
        type: "conversation_reset",
        timestamp: "2026-10-28T00:00:01Z",
        data: {},
      })
      await reset
    })
  }
  // A literal per phase: adding a phase fails type checking until it is listed.
  const REACH_PHASE: Record<Phase, () => Promise<void>> = {
    unbound: async () => {},
    bound: async () => reachBound(),
    reset_requested: async () => {
      reachBound()
      act(() => {
        void getSessionControls().startNewConversation().catch(() => {})
      })
    },
    replacement_ready: reachReplacementReady,
    replacement_sending: async () => {
      await reachReplacementReady()
      sendChatMessageMock.mockReturnValueOnce(new Promise(() => {}))
      act(() => {
        void getSessionControls()
          .sendMessage("Replacement", { clientMessageId: "attachment-sending" })
          .catch(() => {})
      })
    },
    replacement_awaiting_task: async () => {
      await reachReplacementReady()
      await act(async () => {
        await getSessionControls().sendMessage("Replacement", {
          clientMessageId: "attachment-awaiting",
        })
      })
    },
    reload_required: async () => {
      reachBound()
      act(() => socket()?.onMessage?.({
        type: "conversation_reload_required",
        timestamp: "2026-10-28T00:00:01Z",
        task_id: BOUND_TASK_ID,
        data: {},
      }))
    },
  }
  const PHASES = Object.keys(REACH_PHASE) as Phase[]
  const FRAMES = [attachedFrame, futureFrame]

  it.each(
    PHASES.flatMap(phase => FRAMES.map(frame => [frame().type, phase, frame] as const))
  )("ignores %s frames in the %s phase", async (frameType, phase, frame) => {
    render(tree(makeSessionTransport()))
    act(() => socket()?.onConnect?.())
    act(() => socket()?.onConnectionCapabilities?.(ATTACH_CAPABILITIES))
    await REACH_PHASE[phase]()
    await waitFor(() => {
      expect(currentState().sessionConversation.phase).toBe(phase)
    })
    const conversation = currentState().sessionConversation
    const messages = currentState().messages

    act(() => socket()?.onMessage?.(frame()))

    expect(currentState().sessionConversation).toEqual(conversation)
    expect(currentState().messages).toEqual(messages)
    if (phase === "replacement_sending" && frameType === "conversation_attached") {
      // More frames than the pre-adoption buffer holds.
      act(() => {
        for (let index = 0; index < 65; index += 1) {
          socket()?.onMessage?.(frame())
        }
      })
      expect(currentState().sessionConversation).toEqual(conversation)
    }
  })
})

describe("terminal error frames", () => {
  // Same reset as the routing suite above: the websocket harness ref and the
  // duplicate-message cache both outlive a single render, so without this the
  // second test in this block would keep talking to the first one's provider.
  beforeEach(() => {
    webSocketOptions.current = null
    webSocketOptions.all = []
    sessionControls = null
    wsHarness.isConnected = true
    apiRequestMock.mockReset()
    routerPushMock.mockReset()
    sendRawMessageMock.mockReset()
    sendRawMessageMock.mockReturnValue("sent")
    sendChatMessageMock.mockReset()
    sendChatMessageMock.mockResolvedValue({
      client_message_id: "turn-optimistic",
      turn_id: "turn-optimistic",
    })
    currentPathname.current = "/task/1"
    localStorage.clear()
    ;(window as typeof window & { clearDuplicateMessageCache?: () => void })
      .clearDuplicateMessageCache?.()
  })

  afterEach(() => {
    cleanup()
    localStorage.clear()
    currentPathname.current = "/"
  })

  // The conversation panel renders only user / isResult / system-notice
  // messages. Without the flag the bubble is filtered out and the UI falls
  // back to a generic "unknown error" placeholder until the page reloads.
  it("flags the terminal task_error bubble as the turn's result", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Task execution failed.",
        error: "Task execution failed.",
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "Task execution failed."
      )
    })

    const messages = JSON.parse(
      screen.getByTestId("messages").textContent || "[]"
    )
    const bubble = messages.find((m: { content: string }) =>
      m.content.includes("Task execution failed.")
    )
    expect(bubble?.isResult).toBe(true)
  })

  // Rejections arrive on the root "error" type while the task keeps running:
  // websocket.py refuses a chat message (:5521-5554) and a pause command
  // (:8491, :8502) that way. Flagging one as this turn's result makes the
  // conversation panel treat the turn as answered -- it renders only user /
  // isResult / system-notice messages, so a flagged rejection ends the live
  // progress indicator of a turn that is still running.
  it.each([
    ["task_busy", "clientErrors.taskBusy", false],
    ["message_outcome_unknown", "clientErrors.messageOutcomeUnknown", true],
  ])("does not treat %s on a running task as the turn's result", async (code, translation, isNotice) => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "running" },
        message: "Task is currently busy; please wait for the previous turn to finish.",
        error_code: code,
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        translation
      )
    })

    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    const bubble = messages.find((m: { content: string }) =>
      m.content.includes(translation)
    )
    expect(bubble).toBeDefined()
    expect(bubble?.isResult).not.toBe(true)
    expect(bubble?.isSystemNotice).toBe(isNotice)
    // The turn is untouched: still running, still processing.
    expect(screen.getByTestId("task-status").textContent).toBe("running")
    expect(screen.getByTestId("processing").textContent).toBe("true")
  })

  it.each([
    ["input_review_blocked", "clientErrors.inputReviewBlocked"],
    ["input_review_unavailable", "clientErrors.inputReviewUnavailable"],
  ])("renders each %s notice in the conversation panel", async (code, translation) => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <TaskConversationPanel mode="embedded-preview" showProcessView={false} />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()
    act(() => {
      for (const turnId of ["refusal-1", "refusal-1", "refusal-2"]) {
        onMessage?.({
          type: "error",
          timestamp: "2026-05-27T05:00:02Z",
          task_id: 1,
          data: { error_code: code, turn_id: turnId },
        })
      }
    })
    await waitFor(() => expect(screen.getAllByText(translation)).toHaveLength(2))
  })

  it("keeps one completed input refusal across live delivery and history replay", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <TaskConversationPanel mode="embedded-preview" showProcessView={false} />
        <StateProbe />
      </AppProvider>
    )

    const refusal = "This request didn't pass input review. Please rephrase it."
    const payload = {
      message: refusal,
      message_type: "input_review_rejected",
      role: "assistant",
      display: "chat",
    }
    const frame = {
      type: "trace_event",
      task_id: 1,
      timestamp: "2026-05-27T05:00:02Z",
    }
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()
    const sendLive = (id: string) => onMessage?.({
      ...frame,
      event_type: "agent_message",
      event_id: id,
      data: { ...payload, status: "completed" },
    } as TestWebSocketMessage)
    const sendReplay = (id: string) => onMessage?.({
      ...frame,
      data: {
        event_type: "agent_message",
        event_id: id,
        data: { ...payload, source: "chat_history" },
      },
    })
    const expectRefusalCount = (count: number) => {
      expect(screen.getAllByText(refusal)).toHaveLength(count)
      const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
      expect(messages.filter((m: { content: string }) => m.content === refusal)).toEqual(
        Array.from({ length: count }, () => expect.objectContaining({ status: "completed" }))
      )
    }

    act(() => sendLive("chat_message_21"))
    await waitFor(() => expectRefusalCount(1))
    expect(screen.getByTestId("task-status")).toHaveTextContent("running")
    act(() => sendReplay("chat_message_21"))
    expectRefusalCount(1)
    act(() => sendLive("chat_message_24"))
    expectRefusalCount(2)
  })

  it("does not infer completion from an input refusal replay without a status", async () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>)

    act(() => webSocketOptions.current?.onMessage?.({
      type: "trace_event",
      task_id: 1,
      timestamp: "2026-05-27T05:00:02Z",
      data: {
        event_type: "agent_message",
        event_id: "chat_message_21",
        data: {
          message: "Input review temporarily unavailable.",
          message_type: "input_review_rejected",
          role: "assistant",
          display: "chat",
          source: "chat_history",
        },
      },
    }))
    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    expect(messages).toContainEqual(expect.objectContaining({
      content: "Input review temporarily unavailable.",
      status: "running",
    }))
  })

  // The waiting half. A refused resume arrives on the root "error" type
  // carrying the task's real current status (built from TaskControlSnapshot
  // in websocket.py's _handle_resume_task_unserialized, near where
  // resume_control_state is assembled -- that function is long, so look for
  // the assignment rather than a fixed offset). The question the user still
  // has to answer lives on the panel's virtual bubble, which a flagged
  // rejection would remove.
  // The fixture below combines fields from two producers: `task` comes from
  // the resume-refusal branch, websocket.py's
  // _handle_resume_task_unserialized; `error_code` comes from the
  // pause-refusal branch, websocket.py's handle_pause_task, near its
  // ClientErrorCode.MESSAGE_PROCESSING_FAILED fallback. Neither path emits
  // both fields together today; each field is genuinely emitted by its own
  // path.
  // Carrying `task` drives the reducer's preservation branch (it is what
  // makes `UPDATE_TASK_STATUS` dispatch at all) -- without it the assertions
  // below would pass vacuously instead of exercising that branch.
  it("does not treat a rejection on a waiting task as the turn's result", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    // Put the task where a resume can be refused: waiting on a question that
    // carries an interaction the user has to fill in.
    act(() => {
      onMessage?.({
        type: "task_waiting_for_user",
        timestamp: "2026-05-27T05:00:01Z",
        task_id: 1,
        task: { id: 1, status: "waiting_for_user" },
        message: "Which region should I use?",
        request_id: "req-1",
        interactions: [
          { type: "text", request_id: "req-1", prompt: "Which region should I use?" },
        ],
      } as TestWebSocketMessage)
    })
    await waitFor(() => {
      expect(screen.getByTestId("task-status").textContent).toBe("waiting_for_user")
    })
    expect(screen.getByTestId("waiting-interactions").textContent).not.toBe("[]")

    act(() => {
      onMessage?.({
        type: "error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "waiting_for_user" },
        message: "Task pause is still being applied; please retry shortly.",
        error_code: "task_pause_in_progress",
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "clientErrors.taskPauseInProgress"
      )
    })

    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    const bubble = messages.find((m: { content: string }) =>
      m.content.includes("clientErrors.taskPauseInProgress")
    )
    expect(bubble).toBeDefined()
    expect(bubble?.isResult).not.toBe(true)
    // The question the user still owes an answer to is untouched.
    expect(screen.getByTestId("task-status").textContent).toBe("waiting_for_user")
    expect(screen.getByTestId("waiting-interactions").textContent).not.toBe("[]")
  })

  // The frame's code alone decides the wording -- nothing the raise site
  // attached beyond the code reaches the client, so a missing-value code
  // gets its own table entry regardless of what it would have named.
  it("resolves wording from the code alone", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Connector secrets are unavailable.",
        error: "Connector secrets are unavailable.",
        code: "runtime_secret_unavailable",
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "clientErrors.runtimeSecretUnavailable"
      )
    })

    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    const bubble = messages.find((m: { content: string }) =>
      m.content.includes("clientErrors.runtimeSecretUnavailable")
    )
    // Same toBe as the test below, on a different code: an interpolation
    // regression has to be caught on both.
    expect(bubble?.content).toBe("clientErrors.runtimeSecretUnavailable")
  })

  // What the server now sends for a missing declared context key: the code
  // survives, and nothing else about the failure -- the key name included --
  // ever reaches this frame at all. The bubble therefore says a value is
  // missing without saying which -- the key name is owner configuration and
  // this frame reaches anonymous widget and share-link visitors. Asserted
  // with toBe, under a variable-aware i18n mock: had the wording
  // interpolated anything, the content would read "<key>:{...}" and this
  // assertion would fail.
  it("names no declared key when a runtime value is missing", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Required connector runtime context is missing.",
        error: "Required connector runtime context is missing.",
        code: "missing_runtime_context",
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "clientErrors.missingRuntimeContext"
      )
    })

    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]")
    const bubble = messages.find((m: { content: string }) =>
      m.content.includes("clientErrors.missingRuntimeContext")
    )
    // No prefix: this wording replaces the server sentence rather than
    // decorating it. Exactly the key, with nothing appended: no variable was
    // interpolated, so no key name can be in the rendered text.
    expect(bubble?.content).toBe("clientErrors.missingRuntimeContext")
    expect(bubble?.isResult).toBe(true)
  })

  // The frame's code decides the wording -- this code reports a server-side
  // component being down, and it has its own table entry rather than the
  // generic prefix.
  it("uses the code's own wording when a server-side component is down", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Connector runtime is unavailable.",
        error: "Connector runtime is unavailable.",
        code: "connector_runtime_unavailable",
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "clientErrors.connectorRuntimeUnavailable"
      )
    })

    // The server sentence is no longer relayed: this code has its own table
    // entry now, on every transport, so the logged-in audience no longer sees
    // a different wording than the one an untrusted transport gets.
    expect(screen.getByTestId("messages").textContent).not.toContain(
      "Connector runtime is unavailable."
    )
  })

  // The dedup identity is the frame's own (run_id, state_version), not its
  // code. These two turns fail under the same code -- the same runtime
  // secret, both times unavailable -- and each settlement bumps
  // state_version at least once (the retry takes the lease FAILED ->
  // RUNNING, then settles RUNNING -> FAILED), so the second turn's version
  // is strictly greater. Two distinct versions mean two distinct
  // identities, and the bubble is the turn's result.
  it("keeps both bubbles when one code fails twice at different state versions", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    const frameAtVersion = (timestamp: string, stateVersion: number) => ({
      type: "task_error",
      timestamp,
      task_id: 1,
      task: { id: 1, status: "failed" },
      // Identical on both frames, and that is the production shape:
      // _message_for_code returns one string per code.
      message: "Required runtime secret is unavailable.",
      error: "Required runtime secret is unavailable.",
      code: "runtime_secret_unavailable",
      run_id: "run-1",
      state_version: stateVersion,
    }) as TestWebSocketMessage

    act(() => {
      onMessage?.(frameAtVersion("2026-05-27T05:00:02Z", 12))
    })
    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "clientErrors.runtimeSecretUnavailable"
      )
    })

    act(() => {
      onMessage?.(frameAtVersion("2026-05-27T05:00:03Z", 14))
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      )
      const bubbles = messages.filter(
        (m: { content: string }) =>
          m.content === "clientErrors.runtimeSecretUnavailable"
      )
      expect(bubbles).toHaveLength(2)
    })
  })

  // The other half of the same contract: a genuine redelivery of one
  // settlement (same run_id, same state_version) is still collapsed, so the
  // identity did not simply disable deduplication.
  it("still collapses a redelivery of one settlement", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    const frame = {
      type: "task_error",
      timestamp: "2026-05-27T05:00:02Z",
      task_id: 1,
      task: { id: 1, status: "failed" },
      message: "Required runtime secret is unavailable.",
      error: "Required runtime secret is unavailable.",
      code: "runtime_secret_unavailable",
      run_id: "run-1",
      state_version: 12,
    } as TestWebSocketMessage

    act(() => {
      onMessage?.(frame)
    })
    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "clientErrors.runtimeSecretUnavailable"
      )
    })

    act(() => {
      onMessage?.({ ...frame, timestamp: "2026-05-27T05:00:03Z" })
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      )
      const bubbles = messages.filter(
        (m: { content: string }) =>
          m.content === "clientErrors.runtimeSecretUnavailable"
      )
      expect(bubbles).toHaveLength(1)
    })
  })

  // Two failed turns under the same code, distinguished only by their
  // state_version. Keying on the failure's class -- the code or the
  // rendered sentence -- cannot tell these apart; keying on the frame's own
  // state tuple can.
  it("keeps both bubbles when one failure repeats on the next turn", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    const frameAtVersion = (stateVersion: number, timestamp: string) => ({
      type: "task_error",
      timestamp,
      task_id: 1,
      task: { id: 1, status: "failed" },
      message: "Required runtime secret is unavailable.",
      error: "Required runtime secret is unavailable.",
      code: "runtime_secret_unavailable",
      run_id: "run-1",
      state_version: stateVersion,
    }) as TestWebSocketMessage

    act(() => {
      onMessage?.(frameAtVersion(12, "2026-05-27T05:00:02Z"))
    })
    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "clientErrors.runtimeSecretUnavailable"
      )
    })

    act(() => {
      onMessage?.(frameAtVersion(14, "2026-05-27T05:00:03Z"))
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      )
      const bubbles = messages.filter(
        (m: { content: string }) =>
          m.content === "clientErrors.runtimeSecretUnavailable"
      )
      expect(bubbles).toHaveLength(2)
    })
  })

  // Two failed turns that carry no code at all -- the rendered sentence is
  // identical on both -- distinguished only by their state_version. Before
  // this change the dedup key was the rendered sentence alone, so the
  // second of these vanished and that bubble
  // is the turn's result.
  it("keeps both bubbles for two generic failures on consecutive turns", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    const frameAtVersion = (stateVersion: number, timestamp: string) => ({
      type: "task_error",
      timestamp,
      task_id: 1,
      task: { id: 1, status: "failed" },
      message: "Task execution failed.",
      error: "Task execution failed.",
      run_id: "run-1",
      state_version: stateVersion,
    }) as TestWebSocketMessage

    act(() => {
      onMessage?.(frameAtVersion(12, "2026-05-27T05:00:02Z"))
    })
    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "Task execution failed."
      )
    })

    act(() => {
      onMessage?.(frameAtVersion(14, "2026-05-27T05:00:03Z"))
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      )
      const bubbles = messages.filter(
        (m: { content: string }) =>
          typeof m.content === "string" && m.content.includes("Task execution failed.")
      )
      expect(bubbles).toHaveLength(2)
    })
  })

  // The widest form of the same case: a generic failure on an untrusted
  // transport reads the same fixed "Unknown error" constant regardless of
  // what precedes it, so a version-blind identity would collapse it into
  // whatever coded failure happened to precede it within the window. The
  // frame's own state tuple tells these two turns apart even though their
  // rendered sentence -- and, on this transport, their entire dedup text --
  // is identical.
  it("keeps a generic failure that follows a coded one on an untrusted transport", async () => {
    render(
      <AppProvider token="public-token" transport={{ legacyErrorProse: "untrusted" }}>
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Required connector runtime context is missing.",
        error: "Required connector runtime context is missing.",
        code: "missing_runtime_context",
        run_id: "run-1",
        state_version: 12,
      } as TestWebSocketMessage)
    })
    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "clientErrors.missingRuntimeContext"
      )
    })

    act(() => {
      onMessage?.({
        type: "task_error",
        timestamp: "2026-05-27T05:00:03Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Task execution failed.",
        error: "Task execution failed.",
        run_id: "run-1",
        state_version: 14,
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      )
      expect(messages).toHaveLength(2)
      const codedBubbles = messages.filter(
        (m: { content: string }) =>
          m.content === "clientErrors.missingRuntimeContext"
      )
      const genericBubbles = messages.filter(
        (m: { content: string }) =>
          typeof m.content === "string" && m.content.includes("Unknown error")
      )
      expect(codedBubbles).toHaveLength(1)
      expect(genericBubbles).toHaveLength(1)
    })
  })

  // The witness at the integration level: two non-terminal rejections each
  // carry a version ("error" is in VERSIONED_TASK_EVENT_TYPES too), but the
  // terminal-only identity must not leak into this channel -- if it did, two
  // different versions would make these look like two distinct rejections
  // instead of one repeated one.
  it("still collapses two identical non-terminal rejections", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    const rejectionAtVersion = (stateVersion: number, timestamp: string) => ({
      type: "error",
      timestamp,
      task_id: 1,
      task: { id: 1, status: "running" },
      message: "Task is currently busy; please wait for the previous turn to finish.",
      error_code: "task_busy",
      run_id: "run-1",
      state_version: stateVersion,
    }) as TestWebSocketMessage

    act(() => {
      onMessage?.(rejectionAtVersion(12, "2026-05-27T05:00:02Z"))
    })
    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "clientErrors.taskBusy"
      )
    })

    act(() => {
      onMessage?.(rejectionAtVersion(14, "2026-05-27T05:00:03Z"))
    })

    await waitFor(() => {
      const messages = JSON.parse(
        screen.getByTestId("messages").textContent || "[]"
      )
      const bubbles = messages.filter(
        (m: { content: string }) =>
          typeof m.content === "string" && m.content.includes("clientErrors.taskBusy")
      )
      expect(bubbles).toHaveLength(1)
    })
  })

  // connector_runtime_unavailable has its own table entry, so it survives a
  // transport that marks legacy prose untrusted the same way the three
  // previously-curated codes always did. Before this, only those three had
  // client-side wording; every other code, this one included, fell through
  // to "Unknown error" for an anonymous widget or share-link visitor.
  it("localizes a connector-runtime code for an untrusted transport", async () => {
    render(
      <AppProvider token="public-token" transport={{ legacyErrorProse: "untrusted" }}>
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Connector runtime is unavailable.",
        error: "Connector runtime is unavailable.",
        code: "connector_runtime_unavailable",
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "clientErrors.connectorRuntimeUnavailable"
      )
    })

    expect(screen.getByTestId("messages").textContent).not.toContain(
      "Unknown error"
    )
  })

  // The boundary the client wording table draws: a code the table does not
  // list keeps the generic prefixed wording, even though it is a member of
  // the same connector-runtime family. connector_not_found is real -- it is
  // one of the ten V1ErrorCode connector-runtime members -- but its only
  // raise site is in the payload-validation stage before a task row exists,
  // so it never reaches a terminal frame in production; this pins what the
  // table does when a code outside its five members shows up anyway, not a
  // claim that this specific code will arrive on this path.
  it("falls back to generic wording for a code the table does not list", async () => {
    render(
      <AppProvider token="public-token" transport={{ legacyErrorProse: "untrusted" }}>
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Connector could not be found.",
        error: "Connector could not be found.",
        code: "connector_not_found",
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "agent.logs.event.messages.errorPrefix Unknown error"
      )
    })
  })

  // getTaskErrorProjection reads `data?.code` before `root.code` -- this
  // pins the nested half of that fallback, which no existing fixture
  // exercises (they all carry code on the root).
  it("reads code nested under data", async () => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      onMessage?.({
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        data: {
          code: "missing_runtime_context",
        },
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(
        "clientErrors.missingRuntimeContext"
      )
    })
  })

  // isTerminal alone -- not a code -- makes a terminal frame the turn's
  // result and routes it through ADD_MESSAGE's isResult branch, the one place
  // trace events accumulated on state.traceEvents move onto the settling
  // message and state.traceEvents is cleared. One cell per shape the server
  // sends: the external cancel frame carries a code, a generic setup/run
  // failure does not.
  it.each([
    { label: "cancellation", code: "external_turn_interrupted", sentence: "This response was interrupted.", shown: "clientErrors.externalTurnInterrupted" },
    { label: "codeless failure", code: undefined, sentence: "Task execution failed.", shown: "Task execution failed." },
  ])("drains accumulated trace events onto the $label bubble", async ({ code, sentence, shown }) => {
    render(
      <AppProvider token="token">
        <SeedRunningTask />
        <StateProbe />
        <SessionControlsProbe />
      </AppProvider>
    )

    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()

    act(() => {
      getSessionControls().dispatch({
        type: "ADD_TRACE_EVENT",
        payload: {
          event_id: "trace-1",
          event_type: "agent_progress",
          timestamp: "2026-05-27T05:00:01Z",
          data: { message: "Reading the connector config" },
        },
      })
      getSessionControls().dispatch({
        type: "ADD_TRACE_EVENT",
        payload: {
          event_id: "trace-2",
          event_type: "agent_progress",
          timestamp: "2026-05-27T05:00:01.500Z",
          data: { message: "Calling the tool" },
        },
      })
    })
    expect(getSessionControls().state.traceEvents).toHaveLength(2)

    act(() => {
      onMessage?.({
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: sentence,
        error: sentence,
        ...(code ? { code } : {}),
      } as TestWebSocketMessage)
    })

    await waitFor(() => {
      expect(screen.getByTestId("messages").textContent).toContain(shown)
    })

    expect(getSessionControls().state.traceEvents).toEqual([])
    const bubble = getSessionControls().state.messages.find(
      (message) =>
        typeof message.content === "string" &&
        message.content.includes(shown)
    )
    expect(bubble?.traceEvents?.map((event) => event.event_id)).toEqual([
      "trace-1",
      "trace-2",
    ])
  })
})

let connectorRuntimeState: { request: unknown; payload: unknown } = { request: null, payload: null }
function ConnectorRuntimeStateProbe() {
  const { request, payload } = useConnectorRuntimeDialog()
  connectorRuntimeState = { request, payload }
  return null
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
}

const CONNECTOR_RUNTIME_REPORT_NEEDS_FILL = {
  satisfied: false,
  secrets_expires_at: null,
  connectors: [{
    connector_ref: { connector_type: "custom_api", connector_id: 1 },
    name: "A",
    inputs: [{ section: "context", key: "token", type: "string", required: true, satisfied: false, expired: false }],
  }],
}

/**
 * How the connector-runtime client calls apiRequest: the URL, and a
 * RequestInit carrying the abort signal behind its own request timeout.
 * Both halves are named here, so the negative rows below stay real
 * assertions -- matching the URL alone would pass against any call shape
 * and stop noticing a read that did go out.
 */
const connectorRuntimeReadCall = [
  expect.stringContaining("connector-runtime-requirements"),
  expect.objectContaining({ signal: expect.any(AbortSignal) }),
] as const

function stubConnectorRuntimeGet(): void {
  apiRequestMock.mockImplementation(async (url: string) => {
    if (typeof url === "string" && url.includes("connector-runtime-requirements")) {
      return jsonResponse(CONNECTOR_RUNTIME_REPORT_NEEDS_FILL)
    }
    if (typeof url === "string" && url.includes("connector-runtime-values")) {
      return jsonResponse({ satisfied: true, secrets_expires_at: null, connectors: [] })
    }
    return jsonResponse({})
  })
}

describe("connector runtime dialog trigger", () => {
  beforeEach(() => {
    webSocketOptions.current = null
    webSocketOptions.all = []
    sessionControls = null
    wsHarness.isConnected = true
    apiRequestMock.mockReset()
    routerPushMock.mockReset()
    sendRawMessageMock.mockReset()
    sendRawMessageMock.mockReturnValue("sent")
    sendChatMessageMock.mockReset()
    sendChatMessageMock.mockResolvedValue({ client_message_id: "turn-optimistic", turn_id: "turn-optimistic" })
    currentPathname.current = "/task/1"
    connectorRuntimeState = { request: null, payload: null }
    localStorage.clear()
    ;(window as typeof window & { clearDuplicateMessageCache?: () => void })
      .clearDuplicateMessageCache?.()
  })

  afterEach(() => {
    cleanup()
    localStorage.clear()
    currentPathname.current = "/"
  })

  it("opens the connector runtime dialog on a triggering terminal frame", async () => {
    stubConnectorRuntimeGet()
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    expect(onMessage).toBeDefined()
    expect(CONNECTOR_RUNTIME_DIALOG_TRIGGER_CODES).toHaveLength(3)

    let version = 1
    for (const code of CONNECTOR_RUNTIME_DIALOG_TRIGGER_CODES) {
      apiRequestMock.mockClear()
      act(() => {
        onMessage?.({
          type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 1,
          task: { id: 1, status: "failed" }, message: "x", error: "x",
          code, run_id: `run-${version}`, state_version: version,
        } as TestWebSocketMessage)
      })
      version += 1
      await waitFor(() =>
        expect(apiRequestMock).toHaveBeenCalledWith(...connectorRuntimeReadCall)
      )
    }

    // Control rows: none of these reach the read endpoint. The last two are
    // task_error look-alikes: a root error frame is never terminal, and
    // task_completed's own error_code is never read by this path.
    for (const extra of [
      { code: "invalid_runtime_context" },
      { code: "connector_runtime_unavailable" },
      {},
      { type: "error", code: "missing_runtime_context" },
      { type: "task_completed", task: { id: 1, status: "failed" }, error_code: "missing_runtime_context" },
    ]) {
      apiRequestMock.mockClear()
      act(() => {
        onMessage?.({
          type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 1,
          task: { id: 1, status: "failed" }, message: "x", error: "x",
          run_id: `run-${version}`, state_version: version, ...extra,
        } as unknown as TestWebSocketMessage)
      })
      version += 1
      expect(apiRequestMock).not.toHaveBeenCalledWith(...connectorRuntimeReadCall)
    }

    // Same code, state_version differing by 2 (a resend hitting the same
    // failure again): the second must still re-open, not be folded by a
    // dedup layer keyed on the error code alone.
    for (const stateVersion of [500, 502]) {
      apiRequestMock.mockClear()
      act(() => {
        onMessage?.({
          type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 1,
          task: { id: 1, status: "failed" }, message: "x", error: "x",
          code: "missing_runtime_context", run_id: "run-retry", state_version: stateVersion,
        } as TestWebSocketMessage)
      })
      await waitFor(() =>
        expect(apiRequestMock).toHaveBeenCalledWith(...connectorRuntimeReadCall)
      )
    }

    // Another task's frame never opens this task's dialog.
    apiRequestMock.mockClear()
    act(() => {
      onMessage?.({
        type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 999,
        task: { id: 999, status: "failed" }, message: "x", error: "x",
        code: "missing_runtime_context", run_id: `run-${version}`, state_version: version,
      } as TestWebSocketMessage)
    })
    expect(apiRequestMock).not.toHaveBeenCalledWith(...connectorRuntimeReadCall)

    // A repeated occurrence (same run_id/state_version, so the same bubble
    // text and occurrence identity) is swallowed by the bubble dedup guard --
    // but the dialog/stash resolution below it runs unconditionally on every
    // terminal frame, the same as the task_completed and agent_error sibling
    // call sites above, so it still re-opens.
    apiRequestMock.mockClear()
    const dup = {
      type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 1,
      task: { id: 1, status: "failed" }, message: "x", error: "x",
      code: "missing_runtime_context", run_id: "run-dup", state_version: 900,
    } as TestWebSocketMessage
    act(() => { onMessage?.(dup) })
    await waitFor(() => expect(apiRequestMock).toHaveBeenCalled())
    apiRequestMock.mockClear()
    act(() => { onMessage?.(dup) })
    await waitFor(() =>
      expect(apiRequestMock).toHaveBeenCalledWith(...connectorRuntimeReadCall)
    )
  })

  // This case drives the effect through `rerender` with `isConnected` flipped
  // directly, in an order the real connection callback does not produce (see
  // the comment on that `act` below). In the running app `use-websocket.ts`
  // sets the connected flag and then synchronously invokes
  // `app-context-chat.tsx`'s own `onConnect`, whose one-second timer is
  // therefore always registered before this effect's and, when it finds
  // `pendingTaskToExecuteRef` filled, clears it first. On a first connection
  // the ref is not filled yet when this effect's guard runs, so this effect
  // schedules no timer at all. This case therefore does not prove the
  // auto-send below runs in the app; it pins the bookkeeping rule -- a
  // pending candidate is staged before the send goes out, and settles the
  // same way every other send in this dialog does -- so that rule holds
  // wherever this effect's send line does get reached.
  it("stages a resend candidate for the pending-task auto-send", async () => {
    stubConnectorRuntimeGet()
    // The auto-send effect only fires its 1-second timer once the socket is
    // connected and a stored pending-task description is already waiting --
    // start disconnected so mounting this tree does not race that gate
    // before the task_info below ever arrives.
    wsHarness.isConnected = false
    sendChatMessageMock.mockReset()
    let resolveAck: ((v: { client_message_id: string; turn_id: string }) => void) | undefined
    sendChatMessageMock.mockReturnValueOnce(new Promise((resolve) => { resolveAck = resolve }))
    const buildTree = () => (
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    const { rerender } = render(buildTree())
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(1, {
        status: "pending",
        description: "run the pending task",
      }))
    })

    vi.useFakeTimers()
    try {
      // Flips this effect's own `isConnected` dependency by re-rendering with
      // a fresh element (reusing the same one bails out of the render
      // entirely) rather than through the real hook's onopen handler. That
      // handler also runs app-context-chat.tsx's own onConnect, whose
      // "Auto-execute PENDING tasks" timer is registered first and clears
      // the ref this effect reads. Driving the dependency directly keeps
      // this case about this effect's own staging logic rather than about
      // that timer.
      act(() => {
        wsHarness.isConnected = true
        rerender(buildTree())
      })
      act(() => { vi.advanceTimersByTime(1000) })
    } finally {
      vi.useRealTimers()
    }

    expect(sendChatMessageMock).toHaveBeenCalledTimes(1)
    const [sentText, sentFiles, sentForce, clientMessageId] = sendChatMessageMock.mock.calls[0]
    expect(sentText).toBe("run the pending task")
    expect(sentFiles).toEqual([])
    expect(sentForce).toBe(false)
    expect(typeof clientMessageId).toBe("string")

    // The acknowledgement above is still unresolved -- the terminal frame
    // this auto-send provokes arrives first, independently of it, which is
    // exactly the ordering the staged candidate exists to survive.
    const onMessage = webSocketOptions.current?.onMessage
    act(() => {
      onMessage?.({
        type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 1,
        task: { id: 1, status: "failed" }, message: "x", error: "x",
        code: "missing_runtime_context", run_id: "run-1", state_version: 2,
      } as TestWebSocketMessage)
    })

    await waitFor(() => expect(connectorRuntimeState.request).not.toBeNull())
    const request = connectorRuntimeState.request as {
      resendPayload: { clientMessageId: string; text: string } | null
    }
    expect(request.resendPayload?.clientMessageId).toBe(clientMessageId)
    expect(request.resendPayload?.text).toBe("run the pending task")

    // The task_error above already claimed this candidate through
    // openForTask, which both hands it to the request as resendPayload and
    // drops it from the pending list in the same update. The acknowledgement
    // resolving after that finds no matching pending ticket, so recordDelivery
    // is a no-op here -- it must not resurrect a stash for a candidate this
    // tab already settled.
    await act(async () => {
      resolveAck?.({ client_message_id: clientMessageId as string, turn_id: clientMessageId as string })
    })
    expect(connectorRuntimeState.payload).toBeNull()
  })

  it("records the delivery once the pending-task auto-send's acknowledgement resolves before anything else claims it", async () => {
    stubConnectorRuntimeGet()
    wsHarness.isConnected = false
    sendChatMessageMock.mockReset()
    let resolveAck: ((v: { client_message_id: string; turn_id: string }) => void) | undefined
    sendChatMessageMock.mockReturnValueOnce(new Promise((resolve) => { resolveAck = resolve }))
    const buildTree = () => (
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    const { rerender } = render(buildTree())
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(1, {
        status: "pending",
        description: "run the pending task",
      }))
    })

    vi.useFakeTimers()
    try {
      act(() => {
        wsHarness.isConnected = true
        rerender(buildTree())
      })
      act(() => { vi.advanceTimersByTime(1000) })
    } finally {
      vi.useRealTimers()
    }

    expect(sendChatMessageMock).toHaveBeenCalledTimes(1)
    const clientMessageId = sendChatMessageMock.mock.calls[0][3] as string

    // Nothing has settled this task yet, so the staged candidate is still
    // sitting in the pending list when the acknowledgement resolves --
    // recordDelivery finds its ticket and writes the stash.
    await act(async () => {
      resolveAck?.({ client_message_id: clientMessageId, turn_id: clientMessageId })
    })
    const payload = connectorRuntimeState.payload as { clientMessageId: string; text: string } | null
    expect(payload?.clientMessageId).toBe(clientMessageId)
    expect(payload?.text).toBe("run the pending task")
  })

  it("discards the pending-task auto-send's staged candidate when the send throws", async () => {
    stubConnectorRuntimeGet()
    wsHarness.isConnected = false
    sendChatMessageMock.mockReset()
    let rejectAck: ((e: Error) => void) | undefined
    sendChatMessageMock.mockReturnValueOnce(new Promise((_resolve, reject) => { rejectAck = reject }))
    const buildTree = () => (
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    const { rerender } = render(buildTree())
    act(() => {
      webSocketOptions.current?.onMessage?.(taskInfoMessage(1, {
        status: "pending",
        description: "run the pending task",
      }))
    })

    vi.useFakeTimers()
    try {
      act(() => {
        wsHarness.isConnected = true
        rerender(buildTree())
      })
      act(() => { vi.advanceTimersByTime(1000) })
    } finally {
      vi.useRealTimers()
    }

    expect(sendChatMessageMock).toHaveBeenCalledTimes(1)

    // The send throws before any terminal frame arrives -- discardPendingDelivery
    // must withdraw the ticket rather than leaving it for a later,
    // unrelated terminal frame to claim.
    const consoleWarn = vi.spyOn(console, "warn").mockImplementation(() => {})
    await act(async () => {
      rejectAck?.(new Error("closed"))
    })

    // This send has no bubble and no toast of its own, so the log is the only
    // trace it leaves. It is not rethrown: the promise is detached inside a
    // setTimeout callback, where a rethrow becomes an unhandled rejection
    // rather than reaching a caller.
    expect(consoleWarn.mock.calls.flat().join(" ")).toContain("pending-task auto-send failed")
    consoleWarn.mockRestore()

    const onMessage = webSocketOptions.current?.onMessage
    act(() => {
      onMessage?.({
        type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 1,
        task: { id: 1, status: "failed" }, message: "x", error: "x",
        code: "missing_runtime_context", run_id: "run-1", state_version: 2,
      } as TestWebSocketMessage)
    })
    await waitFor(() => expect(connectorRuntimeState.request).not.toBeNull())
    const request = connectorRuntimeState.request as { resendPayload: unknown }
    expect(request.resendPayload).toBeNull()
  })

  it("stashes a delivered turn for the viewed task only", async () => {
    stubConnectorRuntimeGet()
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
          <StateProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    let send: (() => Promise<void>) | undefined
    function SendProbe() {
      const { sendMessage } = useApp()
      send = () => sendMessage("hello there", { clientMessageId: "turn-a" })
      return null
    }
    cleanup()

    // Row 1: delivered while still viewing this task -> stashed.
    sendChatMessageMock.mockResolvedValue({ client_message_id: "turn-a", turn_id: "turn-a" })
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
          <SendProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    await act(async () => { await send?.() })
    expect((connectorRuntimeState.payload as { clientMessageId: string } | null)?.clientMessageId).toBe("turn-a")
    cleanup()

    // Row 2: the delivery is rejected -> nothing stashed.
    sendChatMessageMock.mockRejectedValueOnce(new Error("network"))
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
          <SendProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    await act(async () => { await send?.().catch(() => {}) })
    expect(connectorRuntimeState.payload).toBeNull()
    cleanup()

    // Row 3: the user switches to a different task before the delivery
    // acknowledgement arrives -> nothing stashed for either task.
    let acknowledgeDelivery: (() => void) | undefined
    sendChatMessageMock.mockImplementation(
      () => new Promise((resolve) => {
        acknowledgeDelivery = () => resolve({ client_message_id: "turn-a", turn_id: "turn-a" })
      }),
    )
    let switchTask: (() => void) | undefined
    function SwitchProbe() {
      const { sendMessage, setTaskId } = useApp()
      send = () => sendMessage("hello there", { clientMessageId: "turn-a" })
      switchTask = () => setTaskId(2, { navigate: false })
      return null
    }
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
          <SwitchProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    const delivery = send?.()
    switchTask?.()
    await act(async () => {
      acknowledgeDelivery?.()
      await delivery
    })
    expect(connectorRuntimeState.payload).toBeNull()
  })

  it("forgets the stash on every settlement frame of the viewed task", async () => {
    // Binds the tested frame-type set to the production source's own
    // VERSIONED_TASK_EVENT_TYPES (imported directly, not re-typed by hand),
    // so a future addition to that set is caught here rather than silently
    // untested.
    expect(Array.from(VERSIONED_TASK_EVENT_TYPES).sort()).toEqual([
      "agent_error", "error", "task_completed", "task_error", "task_pause_requested",
      "task_paused", "task_resumed", "task_started", "task_stream_snapshot",
      "task_waiting_for_user",
    ].sort())

    async function deliverThenFeed(
      frame: Partial<TestWebSocketMessage> & { code?: string; error_code?: string },
    ): Promise<boolean> {
      sendChatMessageMock.mockResolvedValue({ client_message_id: "turn-a", turn_id: "turn-a" })
      let send: (() => Promise<void>) | undefined
      function SendProbe() {
        const { sendMessage } = useApp()
        send = () => sendMessage("hello there", { clientMessageId: "turn-a" })
        return null
      }
      render(
        <ConnectorRuntimeDialogProvider>
          <AppProvider token="token">
            <SeedRunningTask />
            <ConnectorRuntimeStateProbe />
            <SendProbe />
          </AppProvider>
        </ConnectorRuntimeDialogProvider>
      )
      await act(async () => { await send?.() })
      const stashedBefore = connectorRuntimeState.payload !== null
      const onMessage = webSocketOptions.current?.onMessage
      act(() => {
        onMessage?.({
          timestamp: "2026-05-27T05:00:02Z", task_id: 1, task: { id: 1, status: "failed" },
          message: "x", error: "x", run_id: "run-1", state_version: 2, ...frame,
        } as unknown as TestWebSocketMessage)
      })
      const clearedAfter = connectorRuntimeState.payload === null
      cleanup()
      return stashedBefore && clearedAfter
    }

    expect(await deliverThenFeed({ type: "task_completed", task: { id: 1, status: "completed" } })).toBe(true)
    expect(await deliverThenFeed({
      type: "task_completed", task: { id: 1, status: "failed" }, error_code: "task_execution_failed",
    })).toBe(true)
    expect(await deliverThenFeed({ type: "task_error", code: "invalid_runtime_context" })).toBe(true)
    expect(await deliverThenFeed({ type: "task_error" })).toBe(true)
    expect(await deliverThenFeed({ type: "error" })).toBe(false)
    // agent_error's task status is a live DB read from a command-execution
    // rejection path, not a constant -- it settles the turn when that status
    // is terminal (completed/failed) and must leave the stash alone when it
    // only pauses processing (running/paused/waiting_for_user) for a turn
    // that is still live.
    for (const status of ["failed", "completed"]) {
      expect(await deliverThenFeed({ type: "agent_error", task: { id: 1, status } })).toBe(true)
    }
    for (const status of ["running", "paused", "waiting_for_user"]) {
      expect(await deliverThenFeed({ type: "agent_error", task: { id: 1, status } })).toBe(false)
    }
    for (const type of ["task_paused", "task_waiting_for_user", "task_started", "task_resumed", "task_pause_requested"]) {
      expect(await deliverThenFeed({ type })).toBe(false)
    }
    // A stream snapshot replays task state after a reconnect; it is not a
    // settlement of the turn this tab sent, so the stash survives it even
    // when the replayed status is terminal. A stale stash is harmless: the
    // next delivery on this task replaces it before any dialog can read it.
    expect(await deliverThenFeed({
      type: "task_stream_snapshot", task: { id: 1, status: "failed" }, data: { output: "" },
    })).toBe(false)

    // A settlement for a different task never touches this one's stash.
    expect(await deliverThenFeed({ type: "task_completed", task_id: 999, task: { id: 999, status: "completed" } })).toBe(false)
  })

  it("still clears the stash for a version-less terminal frame whose text repeats within 30 seconds", async () => {
    // Dialog/stash resolution runs unconditionally on every terminal frame,
    // ahead of the bubble-dedup guard, precisely so a frame the guard
    // collapses still settles the turn. A version-less task_error frame (no
    // run_id/state_version) keys the guard on its rendered text alone, so a
    // second one with identical text within the 30-second window is exactly
    // the case the guard swallows -- if the stash-clearing call were moved
    // back inside that guard, this second delivery's stash would survive it.
    sendChatMessageMock.mockResolvedValue({ client_message_id: "turn-a", turn_id: "turn-a" })
    let send: ((clientMessageId: string) => Promise<void>) | undefined
    function SendProbe() {
      const { sendMessage } = useApp()
      send = (clientMessageId: string) => sendMessage("hello there", { clientMessageId })
      return null
    }
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
          <SendProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    const versionLessFrame = {
      type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 1,
      task: { id: 1, status: "failed" }, message: "x", error: "x",
    } as unknown as TestWebSocketMessage

    await act(async () => { await send?.("turn-a") })
    expect(connectorRuntimeState.payload).not.toBeNull()
    act(() => { onMessage?.(versionLessFrame) })
    expect(connectorRuntimeState.payload).toBeNull()

    // A second delivery, then the identical version-less frame again: same
    // dedup text, still no run_id/state_version, well inside the 30-second
    // window.
    await act(async () => { await send?.("turn-b") })
    expect(connectorRuntimeState.payload).not.toBeNull()
    act(() => { onMessage?.(versionLessFrame) })
    expect(connectorRuntimeState.payload).toBeNull()
  })

  it("does not re-render the app tree on dialog state changes", async () => {
    stubConnectorRuntimeGet()
    let appRenderCount = 0
    let appDispatch: ReturnType<typeof useApp>["dispatch"] | undefined
    function AppRenderCounter() {
      const { dispatch } = useApp()
      appDispatch = dispatch
      appRenderCount += 1
      return null
    }
    let dialogActions: ReturnType<typeof useConnectorRuntimeDialogActions> | undefined
    function DialogActionsProbe() {
      dialogActions = useConnectorRuntimeDialogActions()
      return null
    }
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <AppRenderCounter />
          <DialogActionsProbe />
          <ConnectorRuntimeStateProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    await waitFor(() => expect(dialogActions).toBeDefined())
    appRenderCount = 0

    await act(async () => { dialogActions?.openForTask(1) })
    await waitFor(() => expect(connectorRuntimeState.request).not.toBeNull())
    expect(appRenderCount).toBe(0)

    act(() => { dialogActions?.stagePendingDelivery({ taskId: 1, clientMessageId: "x", text: "hi" }) })
    expect(appRenderCount).toBe(0)

    act(() => { dialogActions?.recordDelivery({ taskId: 1, clientMessageId: "x", text: "hi" }) })
    expect(appRenderCount).toBe(0)

    act(() => { dialogActions?.close("dismissed", 1) })
    expect(appRenderCount).toBe(0)

    // Control: a real app-state dispatch does bump the counter, proving it
    // would have caught a leak above.
    act(() => { appDispatch?.({ type: "SET_PROCESSING", payload: true }) })
    expect(appRenderCount).toBeGreaterThan(0)
  })

  it("hands the stash to the dialog before the triggering frame settles it", async () => {
    stubConnectorRuntimeGet()
    sendChatMessageMock.mockResolvedValue({ client_message_id: "turn-a", turn_id: "turn-a" })
    let send: (() => Promise<void>) | undefined
    function SendProbe() {
      const { sendMessage } = useApp()
      send = () => sendMessage("hello there", { clientMessageId: "turn-a" })
      return null
    }
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
          <SendProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    await act(async () => { await send?.() })
    expect((connectorRuntimeState.payload as { clientMessageId: string } | null)?.clientMessageId).toBe("turn-a")

    const onMessage = webSocketOptions.current?.onMessage
    act(() => {
      onMessage?.({
        type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 1,
        task: { id: 1, status: "failed" }, message: "x", error: "x",
        code: "missing_runtime_context", run_id: "run-1", state_version: 2,
      } as TestWebSocketMessage)
    })

    await waitFor(() => expect(connectorRuntimeState.request).not.toBeNull())
    expect(connectorRuntimeState.payload).toBeNull()
    const request = connectorRuntimeState.request as { resendPayload: { clientMessageId: string } | null }
    expect(request.resendPayload?.clientMessageId).toBe("turn-a")

    await waitFor(() => expect(screen.getByText("connectorRuntime.actions.saveAndResend")).toBeInTheDocument())
    sendChatMessageMock.mockClear()
    sendChatMessageMock.mockResolvedValue({ client_message_id: "turn-b", turn_id: "turn-b" })
    fireEvent.change(screen.getByLabelText("token"), { target: { value: "x" } })
    fireEvent.click(screen.getByText("connectorRuntime.actions.saveAndResend"))
    await waitFor(() => expect(sendChatMessageMock).toHaveBeenCalled())
    expect(sendChatMessageMock.mock.calls[0][0]).toBe("hello there")
  })

  it("claims a pending candidate staged before the delivery acknowledgement resolves (T1)", async () => {
    // The transport gives no ordering guarantee between a terminal frame and
    // sendMessage's own delivery acknowledgement (see the stash lifecycle
    // docs) -- this fires the terminal frame first, while the acknowledgement
    // is still unresolved, to prove openForTask can still claim the turn via
    // the staged candidate rather than the (not yet written) confirmed stash.
    stubConnectorRuntimeGet()
    let resolveAck: ((v: { client_message_id: string; turn_id: string }) => void) | undefined
    sendChatMessageMock.mockReturnValueOnce(
      new Promise((resolve) => { resolveAck = resolve }),
    )
    let send: (() => Promise<void>) | undefined
    function SendProbe() {
      const { sendMessage } = useApp()
      send = () => sendMessage("hello there", { clientMessageId: "turn-a" })
      return null
    }
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
          <SendProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    let sendPromise: Promise<void> | undefined
    act(() => { sendPromise = send?.() })
    // Not yet acknowledged: nothing has been written to the confirmed stash.
    expect(connectorRuntimeState.payload).toBeNull()

    const onMessage = webSocketOptions.current?.onMessage
    act(() => {
      onMessage?.({
        type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 1,
        task: { id: 1, status: "failed" }, message: "x", error: "x",
        code: "missing_runtime_context", run_id: "run-1", state_version: 2,
      } as TestWebSocketMessage)
    })
    await waitFor(() => expect(connectorRuntimeState.request).not.toBeNull())
    const request = connectorRuntimeState.request as { resendPayload: { clientMessageId: string } | null }
    expect(request.resendPayload?.clientMessageId).toBe("turn-a")

    // The late acknowledgement must not resurrect a stale candidate for the
    // next failure: openForTask already consumed the ticket, so this finds
    // nothing to redeem and the stash stays empty.
    await act(async () => {
      resolveAck?.({ client_message_id: "turn-a", turn_id: "turn-a" })
      await sendPromise
    })
    expect(connectorRuntimeState.payload).toBeNull()
  })

  it("drops a staged candidate at a non-triggering settlement that arrives before the acknowledgement (T2)", async () => {
    stubConnectorRuntimeGet()
    let resolveAck: ((v: { client_message_id: string; turn_id: string }) => void) | undefined
    sendChatMessageMock.mockReturnValueOnce(
      new Promise((resolve) => { resolveAck = resolve }),
    )
    let send: (() => Promise<void>) | undefined
    function SendProbe() {
      const { sendMessage } = useApp()
      send = () => sendMessage("hello there", { clientMessageId: "turn-a" })
      return null
    }
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
          <SendProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    let sendPromise: Promise<void> | undefined
    act(() => { sendPromise = send?.() })

    const onMessage = webSocketOptions.current?.onMessage
    act(() => {
      onMessage?.({
        type: "task_completed", timestamp: "2026-05-27T05:00:02Z", task_id: 1,
        task: { id: 1, status: "completed" },
      } as unknown as TestWebSocketMessage)
    })

    // The settlement already dropped this task's pending candidate, so the
    // late acknowledgement redeems no ticket and the stash stays empty --
    // not the just-completed turn's text.
    await act(async () => {
      resolveAck?.({ client_message_id: "turn-a", turn_id: "turn-a" })
      await sendPromise
    })
    expect(connectorRuntimeState.payload).toBeNull()
  })

  it("discards a staged candidate when the send itself throws, leaving nothing for a later failure to offer (T3)", async () => {
    stubConnectorRuntimeGet()
    sendChatMessageMock.mockRejectedValueOnce(new Error("network"))
    let send: (() => Promise<void>) | undefined
    function SendProbe() {
      const { sendMessage } = useApp()
      send = () => sendMessage("hello there", { clientMessageId: "turn-a" })
      return null
    }
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
          <SendProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    await act(async () => { await send?.().catch(() => {}) })
    expect(connectorRuntimeState.payload).toBeNull()

    const onMessage = webSocketOptions.current?.onMessage
    act(() => {
      onMessage?.({
        type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 1,
        task: { id: 1, status: "failed" }, message: "x", error: "x",
        code: "missing_runtime_context", run_id: "run-1", state_version: 2,
      } as TestWebSocketMessage)
    })
    await waitFor(() => expect(connectorRuntimeState.request).not.toBeNull())
    const request = connectorRuntimeState.request as { resendPayload: unknown }
    expect(request.resendPayload).toBeNull()
  })

  it("discards a staged candidate in the session transport path's finally, not only its catch (T4)", async () => {
    // The session (taskless-chat) send path's replacement branch has its own
    // early-return guard that is not a thrown error: once the delivery
    // acknowledgement resolves, it checks whether this send still owns the
    // in-flight replacement conversation and, if not, returns without ever
    // reaching the write-back. AppProvider stays mounted throughout this
    // test -- unlike unmounting it, which would clear every pending
    // candidate through its own cleanup effect regardless of whether
    // `finally` ran -- so only the send's own ownership check can explain
    // what happens to the staged candidate below.
    stubConnectorRuntimeGet()
    const acknowledgement = deferred<{ client_message_id: string; turn_id: string }>()
    sendChatMessageMock.mockReturnValueOnce(acknowledgement.promise)
    let dialogActions: ReturnType<typeof useConnectorRuntimeDialogActions> | undefined
    function DialogActionsProbe() {
      dialogActions = useConnectorRuntimeDialogActions()
      return null
    }
    const { rerender } = render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("t4-old"))}>
          <DialogActionsProbe />
          <ConnectorRuntimeStateProbe />
          <SessionControlsProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    act(() => webSocketOptions.current?.onMessage?.(taskInfoMessage(97)))
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      webSocketOptions.current?.onMessage?.({ type: "conversation_reset", timestamp: "2026-05-27T05:00:03Z", data: {} })
      await reset
    })
    // The reset drops the app's own taskId along with the session's, but the
    // widget can still point sendMessage at an already-established task
    // while a replacement conversation is pending -- the same setTaskId
    // call the "select task" UI elsewhere in this file uses.
    act(() => { getSessionControls().setTaskId(97, { navigate: false }) })

    let sendPromise: Promise<void> | undefined
    act(() => {
      sendPromise = getSessionControls().sendMessage("hello there", { clientMessageId: "turn-a" })
    })

    // The connection rebinds to a new identity while the acknowledgement is
    // still in flight. AppProvider is rerendered with the new transport, not
    // unmounted, so no unmount cleanup runs.
    rerender(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection("t4-new"))}>
          <DialogActionsProbe />
          <ConnectorRuntimeStateProbe />
          <SessionControlsProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )

    await act(async () => {
      acknowledgement.resolve({ client_message_id: "turn-a", turn_id: "turn-a" })
      await sendPromise?.catch(() => {})
    })

    act(() => { dialogActions?.openForTask(97) })
    const request = connectorRuntimeState.request as { resendPayload: unknown } | null
    expect(request?.resendPayload).toBeNull()
    // Let the dialog's own requirements fetch (triggered by `request`
    // becoming non-null) settle before the test ends, so it cannot resolve
    // during a later test and corrupt its apiRequestMock call history.
    await waitFor(() =>
      expect(apiRequestMock).toHaveBeenCalledWith(...connectorRuntimeReadCall)
    )
  })

  it("stages a resend candidate on the session transport path before its delivery is acknowledged", async () => {
    stubConnectorRuntimeGet()
    let resolveAck: ((v: { client_message_id: string; turn_id: string }) => void) | undefined
    sendChatMessageMock.mockReturnValueOnce(
      new Promise((resolve) => { resolveAck = resolve }),
    )
    let send: (() => Promise<void>) | undefined
    function SendProbe() {
      const { sendMessage } = useApp()
      send = () => sendMessage("hello there", { clientMessageId: "turn-a-stage" })
      return null
    }
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token" transport={makeSessionTransport()}>
          <ConnectorRuntimeStateProbe />
          <SendProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    act(() => onMessage?.(taskInfoMessage(197)))

    let sendPromise: Promise<void> | undefined
    act(() => { sendPromise = send?.() })
    // Not yet acknowledged: nothing has been written to the confirmed stash.
    expect(connectorRuntimeState.payload).toBeNull()

    act(() => {
      onMessage?.({
        type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 197,
        task: { id: 197, status: "failed" }, message: "x", error: "x",
        code: "missing_runtime_context", run_id: "run-1", state_version: 2,
      } as TestWebSocketMessage)
    })
    await waitFor(() => expect(connectorRuntimeState.request).not.toBeNull())
    const request = connectorRuntimeState.request as { resendPayload: { clientMessageId: string } | null }
    expect(request.resendPayload?.clientMessageId).toBe("turn-a-stage")
    // Let the dialog's own requirements fetch settle before the test ends,
    // so it cannot resolve during a later test and corrupt its
    // apiRequestMock call history.
    await waitFor(() =>
      expect(apiRequestMock).toHaveBeenCalledWith(...connectorRuntimeReadCall)
    )

    await act(async () => {
      resolveAck?.({ client_message_id: "turn-a-stage", turn_id: "turn-a-stage" })
      await sendPromise?.catch(() => {})
    })
  })

  it("stages a resend candidate before a queued non-current-task delivery is acknowledged", async () => {
    stubConnectorRuntimeGet()
    let send: (() => Promise<void>) | undefined
    let resetTask: (() => void) | undefined
    function TargetTaskProbe() {
      const { sendMessage, setTaskId } = useApp()
      send = () => {
        // Mirrors the widget's bootstrap (see the "rejects a queued
        // message..." test above): taskId is set in the same tick the
        // opening message is queued for it, so this send's own state.taskId
        // closure is still stale/null and takes the non-current-task
        // branch, while the task it stages for is the one actually being
        // viewed by the time the terminal frame below arrives.
        setTaskId(209, { navigate: false })
        return sendMessage("hello there", { clientMessageId: "turn-b-stage", targetTaskId: 209 })
      }
      resetTask = () => setTaskId(null, { navigate: false })
      return null
    }
    // The socket for task 209 never connects, so the queued message stays
    // pending while the terminal frame below arrives.
    wsHarness.isConnected = false
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <ConnectorRuntimeStateProbe />
          <TargetTaskProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    let sendPromise: Promise<void | undefined> | undefined
    await act(async () => {
      sendPromise = Promise.resolve(send?.()).catch(() => undefined)
      await new Promise((resolve) => setTimeout(resolve, 0))
    })

    const onMessage = webSocketOptions.current?.onMessage
    act(() => {
      onMessage?.({
        type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 209,
        task: { id: 209, status: "failed" }, message: "x", error: "x",
        code: "missing_runtime_context", run_id: "run-1", state_version: 2,
      } as TestWebSocketMessage)
    })
    await waitFor(() => expect(connectorRuntimeState.request).not.toBeNull())
    const request = connectorRuntimeState.request as { resendPayload: { clientMessageId: string } | null }
    expect(request.resendPayload?.clientMessageId).toBe("turn-b-stage")
    // Let the dialog's own requirements fetch settle before the test ends,
    // so it cannot resolve during a later test and corrupt its
    // apiRequestMock call history.
    await waitFor(() =>
      expect(apiRequestMock).toHaveBeenCalledWith(...connectorRuntimeReadCall)
    )

    // Clean up the still-queued send so it does not linger past this test:
    // nulling the viewed task makes the queue reject it instead of leaving it
    // to sit out its own timeout.
    await act(async () => {
      resetTask?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    await act(async () => { await sendPromise })
  })

  it("still resolves the dialog for a version-less terminal frame the bubble dedup guard collapses", async () => {
    // Two frames with the same dedup text and no state_version: the second
    // has no occurrenceIdentity, so the bubble dedup guard folds it and the
    // ADD_MESSAGE it would have produced never dispatches. The dialog/stash
    // resolution must still run for both, not only the first.
    stubConnectorRuntimeGet()
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <SeedRunningTask />
          <ConnectorRuntimeStateProbe />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    const onMessage = webSocketOptions.current?.onMessage
    const frame = {
      type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: 1,
      task: { id: 1, status: "failed" }, message: "x", error: "x",
      code: "missing_runtime_context", run_id: "run-1",
      // No state_version: occurrenceIdentity is undefined below, so the
      // dedup guard keys purely on dedup text.
    } as TestWebSocketMessage

    act(() => { onMessage?.(frame) })
    await waitFor(() =>
      expect(apiRequestMock).toHaveBeenCalledWith(...connectorRuntimeReadCall)
    )
    apiRequestMock.mockClear()

    // Same dedup text (same code, same generic message/error), a different
    // run_id, still no state_version: this is exactly what the dedup guard
    // collapses, and exactly the version-less shape production sees whenever
    // the task's whole lifetime never emits a versioned control frame.
    act(() => { onMessage?.({ ...frame, run_id: "run-2" }) })
    await waitFor(() =>
      expect(apiRequestMock).toHaveBeenCalledWith(...connectorRuntimeReadCall)
    )
  })

  // The task page counts on this order when it checks a conversation it has
  // just started showing: for a first message that is not held, sendMessage
  // stages its ticket in the same synchronous stretch that sets the new task
  // id, so a check asked for from an effect on that task id always finds the
  // ticket and yields. A held first message has no ticket until it is
  // released; there the check yields to the first-gate request on the same
  // task instead, which the first-gate cases below pin.
  it("stages a new conversation's first message before an effect on its task id can ask for a check", async () => {
    apiRequestMock.mockImplementation(async (url: string) => {
      if (typeof url === "string" && url.endsWith("/api/chat/task/create")) {
        return jsonResponse({ task_id: 31, title: "hello", description: "hello", status: "pending" })
      }
      if (typeof url === "string" && url.includes("connector-runtime-requirements")) {
        return jsonResponse(CONNECTOR_RUNTIME_REPORT_NEEDS_FILL)
      }
      return jsonResponse({})
    })
    const checked: number[] = []
    let send: (() => Promise<void>) | undefined
    function NewConversationPage() {
      const { state, sendMessage } = useApp()
      const { openSessionCheck } = useConnectorRuntimeDialogActions()
      send = () => sendMessage("hello", { clientMessageId: "turn-first" })
      React.useEffect(() => {
        if (state.taskId === null) return
        checked.push(state.taskId)
        openSessionCheck(state.taskId, "opened")
      }, [state.taskId, openSessionCheck])
      return null
    }
    // Disconnected, so the first message stays queued with its ticket held.
    wsHarness.isConnected = false
    render(
      <ConnectorRuntimeDialogProvider>
        <AppProvider token="token">
          <ConnectorRuntimeStateProbe />
          <NewConversationPage />
        </AppProvider>
      </ConnectorRuntimeDialogProvider>
    )
    let delivery: Promise<void> | undefined
    await act(async () => {
      delivery = send?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(checked).toEqual([31])
    expect(connectorRuntimeState.request).toBeNull()

    await act(async () => {
      wsHarness.isConnected = true
      webSocketOptions.current?.onConnect?.()
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    await act(async () => { await delivery })
    expect(sendChatMessageMock).toHaveBeenCalledTimes(1)
  })

  it("counts a socket open as a same-task reconnect only when the task was already connected", () => {
    let reconnects: number | undefined
    let setTask: ((taskId: number) => void) | undefined
    function ReconnectProbe() {
      const app = useApp()
      reconnects = app.sameTaskReconnects
      setTask = (taskId) => app.setTaskId(taskId, { navigate: false })
      return null
    }
    render(<AppProvider token="token"><ReconnectProbe /></AppProvider>)
    const open = () => act(() => { webSocketOptions.current?.onConnect?.() })

    act(() => { setTask?.(5) })
    open()
    expect(reconnects).toBe(0)
    open()
    expect(reconnects).toBe(1)
    act(() => { setTask?.(6) })
    open()
    expect(reconnects).toBe(1)
    // Two opens that land before one render still count as two.
    act(() => {
      webSocketOptions.current?.onConnect?.()
      webSocketOptions.current?.onConnect?.()
    })
    expect(reconnects).toBe(3)
  })

  // A companion assertion -- this context runs with no
  // ConnectorRuntimeDialogProvider above it on widget/share pages, and that
  // must never trip the dev-only "called outside provider" warning -- lives
  // in connector-runtime-dialog-context.test.tsx instead of here: the
  // warning is deduplicated by a module-level "already warned about this
  // action" set (see warnCalledOutsideProvider), and this file's other
  // suites already exercise plenty of AppProvider trees with no dialog
  // provider above them, so the very first call here can land after that
  // set already has every action name in it -- the assertion would pass
  // whether or not this fix is in place. A dedicated test file gets its own
  // fresh module instance and does not have that problem.
})

describe("error frame display projection", () => {
  const translate = ((key: string) => key) as unknown as Translate

  it.each([
    {
      name: "a terminal frame with a missing-value code on a trusted transport",
      frame: {
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Required connector runtime context is missing.",
        error: "Required connector runtime context is missing.",
        code: "missing_runtime_context",
      } as unknown as TaskControlMessage,
      trustLegacyErrorProse: true,
      expected: {
        isTerminal: true,
        taskStatus: "failed",
        stopsProcessing: true,
        dedupText: "Required connector runtime context is missing.",
        // No run_id/state_version on this fixture, same as production for a
        // frame the version gate would drop once any versioned event has
        // been seen; the second case below is the witness for that fallback.
        occurrenceIdentity: undefined,
        bubbleContent: "clientErrors.missingRuntimeContext",
        isResult: true,
        terminalErrorCode: "missing_runtime_context",
      },
    },
    {
      name: "a terminal frame with no code on a trusted transport",
      frame: {
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Task execution failed.",
        error: "Task execution failed.",
      } as unknown as TaskControlMessage,
      trustLegacyErrorProse: true,
      expected: {
        isTerminal: true,
        taskStatus: "failed",
        stopsProcessing: true,
        dedupText: "Task execution failed.",
        // This is the witness for withholding the identity when the frame
        // has no state version.
        occurrenceIdentity: undefined,
        bubbleContent: "agent.logs.event.messages.errorPrefix Task execution failed.",
        isResult: true,
        terminalErrorCode: null,
      },
    },
    {
      // A resume that settles the task before the caller can hand it a code:
      // websocket.py's resume-settlement broadcast (:3038) carries error_code
      // on the root, the same field the non-terminal rejection channel
      // uses -- not the code field create_terminal_task_error_event writes.
      // getWebSocketErrorCode reads it regardless of which channel it came
      // from, so dedupText picks up the coded wording; the bubble still gets
      // the generic prefix, because that only drops for a frame carrying a
      // `code` field, which this one does not.
      name: "a resume-settlement frame with a root error_code on a trusted transport",
      frame: {
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Task execution failed.",
        error: "Task execution failed.",
        error_code: "task_execution_failed",
      } as unknown as TaskControlMessage,
      trustLegacyErrorProse: true,
      expected: {
        isTerminal: true,
        taskStatus: "failed",
        stopsProcessing: true,
        dedupText: "clientErrors.taskExecutionFailed",
        occurrenceIdentity: undefined,
        bubbleContent: "agent.logs.event.messages.errorPrefix clientErrors.taskExecutionFailed",
        isResult: true,
        // error_code lives on the root, not the `code` field
        // getTaskErrorProjection reads -- this frame carries no code by this
        // function's own definition.
        terminalErrorCode: null,
      },
    },
    {
      name: "a terminal frame with a missing-value code on an untrusted transport",
      frame: {
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Required connector runtime context is missing.",
        error: "Required connector runtime context is missing.",
        code: "missing_runtime_context",
      } as unknown as TaskControlMessage,
      trustLegacyErrorProse: false,
      expected: {
        isTerminal: true,
        taskStatus: "failed",
        stopsProcessing: true,
        dedupText: "Unknown error",
        occurrenceIdentity: undefined,
        bubbleContent: "clientErrors.missingRuntimeContext",
        isResult: true,
        terminalErrorCode: "missing_runtime_context",
      },
    },
    {
      name: "a terminal frame with a state version on a trusted transport",
      frame: {
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Required runtime secret is unavailable.",
        error: "Required runtime secret is unavailable.",
        code: "runtime_secret_unavailable",
        run_id: "run-1",
        state_version: 12,
      } as unknown as TaskControlMessage,
      trustLegacyErrorProse: true,
      expected: {
        isTerminal: true,
        taskStatus: "failed",
        stopsProcessing: true,
        dedupText: "Required runtime secret is unavailable.",
        occurrenceIdentity: "run-1:12",
        bubbleContent: "clientErrors.runtimeSecretUnavailable",
        isResult: true,
        terminalErrorCode: "runtime_secret_unavailable",
      },
    },
    {
      name: "a terminal frame with a state version and no code on a trusted transport",
      frame: {
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Task execution failed.",
        error: "Task execution failed.",
        run_id: "run-1",
        state_version: 12,
      } as unknown as TaskControlMessage,
      trustLegacyErrorProse: true,
      expected: {
        isTerminal: true,
        taskStatus: "failed",
        stopsProcessing: true,
        dedupText: "Task execution failed.",
        occurrenceIdentity: "run-1:12",
        bubbleContent: "agent.logs.event.messages.errorPrefix Task execution failed.",
        isResult: true,
        terminalErrorCode: null,
      },
    },
    {
      name: "a non-terminal frame with a code and a state version on a trusted transport",
      frame: {
        type: "error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "running" },
        message: "Task is currently busy; please wait for the previous turn to finish.",
        error: "Task is currently busy; please wait for the previous turn to finish.",
        code: "connector_runtime_unavailable",
        state_version: 12,
      } as unknown as TaskControlMessage,
      trustLegacyErrorProse: true,
      expected: {
        isTerminal: false,
        taskStatus: "running",
        stopsProcessing: false,
        dedupText: "Task is currently busy; please wait for the previous turn to finish.",
        // This is the witness for keeping the terminal-only identity out of
        // the rejection channel.
        occurrenceIdentity: undefined,
        bubbleContent: "agent.logs.event.messages.errorPrefix Task is currently busy; please wait for the previous turn to finish.",
        isResult: false,
        terminalErrorCode: null,
      },
    },
    // The external cancel core's frame, field for field as the server sends
    // it once broadcast_to_task has attached the state tuple. On a transport
    // that marks legacy prose untrusted the dedup text stays the constant,
    // but the bubble reads the client's own sentence for the code.
    ...([false, true] as const).map((trustLegacyErrorProse) => ({
      name: `the external cancel frame on ${trustLegacyErrorProse ? "a trusted" : "an untrusted"} transport`,
      frame: {
        type: "task_error",
        timestamp: 1767225600.5,
        task_id: 1,
        task: { id: 1, status: "failed", run_id: "run-external", state_version: 5, control_state: "failed" },
        message: "This response was interrupted.",
        error: "This response was interrupted.",
        code: "external_turn_interrupted",
        run_id: "run-external",
        state_version: 5,
        control_state: "failed",
        status: "failed",
      } as unknown as TaskControlMessage,
      trustLegacyErrorProse,
      expected: {
        isTerminal: true,
        taskStatus: "failed" as const,
        stopsProcessing: true,
        dedupText: trustLegacyErrorProse ? "This response was interrupted." : "Unknown error",
        occurrenceIdentity: "run-external:5",
        bubbleContent: "clientErrors.externalTurnInterrupted",
        isResult: true,
        terminalErrorCode: "external_turn_interrupted" as const,
      },
    })),
    {
      // The server can also emit this code on this frame (see
      // create_terminal_task_error_event's docstring), but the client error
      // table does not list it;
      // this row proves the new field is never widened to "whatever code
      // the frame carries" -- it stays null for a code outside the table,
      // even though the frame is terminal and the code did survive.
      name: "a terminal frame with a code outside the client error table on a trusted transport",
      frame: {
        type: "task_error",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: 1,
        task: { id: 1, status: "failed" },
        message: "Model unavailable.",
        error: "Model unavailable.",
        code: "auto_model_unavailable",
      } as unknown as TaskControlMessage,
      trustLegacyErrorProse: true,
      expected: {
        isTerminal: true,
        taskStatus: "failed",
        stopsProcessing: true,
        dedupText: "Model unavailable.",
        occurrenceIdentity: undefined,
        bubbleContent: "agent.logs.event.messages.errorPrefix Model unavailable.",
        isResult: true,
        terminalErrorCode: null,
      },
    },
  ])("derives $name", ({ frame, trustLegacyErrorProse, expected }) => {
    // The envelope is parsed here rather than hand-built, matching the one
    // call site in production (app-context-chat.tsx, before the switch): a
    // hand-built envelope would be non-production-shaped input, and this is
    // also what makes the no-version cell above (see its comment) actually
    // exercise stateVersion being undefined rather than a value we chose.
    const controlEnvelope = extractTaskControlEnvelope(frame)
    expect(
      projectErrorFrameForDisplay(frame, {
        trustLegacyErrorProse,
        translate,
        controlEnvelope,
        stopIntentTaskId: null,
      }),
    ).toEqual({ ...expected, endsStopIntent: false, isVisitorStoppedTurn: false })
  })

  const stopFrame = (overrides: Record<string, unknown>) => ({
    type: "task_error",
    timestamp: "2026-05-27T05:00:02Z",
    task_id: 7,
    task: { id: 7, status: "failed" },
    message: "This response was interrupted.",
    error: "This response was interrupted.",
    code: "external_turn_interrupted",
    ...overrides,
  }) as unknown as TaskControlMessage

  it.each([
    {
      name: "the interrupted terminal frame of the task the visitor stopped",
      frame: stopFrame({}),
      stopIntentTaskId: 7,
      endsStopIntent: true,
      isVisitorStoppedTurn: true,
    },
    {
      name: "the interrupted terminal frame when no stop was asked for",
      frame: stopFrame({}),
      stopIntentTaskId: null,
      endsStopIntent: false,
      isVisitorStoppedTurn: false,
    },
    {
      name: "the interrupted terminal frame of a task other than the stopped one",
      frame: stopFrame({}),
      stopIntentTaskId: 8,
      endsStopIntent: false,
      isVisitorStoppedTurn: false,
    },
    {
      name: "an interrupted terminal frame that names no task",
      frame: stopFrame({ task_id: undefined, task: { status: "failed" } }),
      stopIntentTaskId: 7,
      endsStopIntent: false,
      isVisitorStoppedTurn: false,
    },
    {
      name: "a terminal frame with another code for the stopped task",
      frame: stopFrame({ code: "missing_runtime_context" }),
      stopIntentTaskId: 7,
      endsStopIntent: true,
      isVisitorStoppedTurn: false,
    },
    {
      name: "a terminal frame with no code for the stopped task",
      frame: stopFrame({ code: undefined }),
      stopIntentTaskId: 7,
      endsStopIntent: true,
      isVisitorStoppedTurn: false,
    },
    {
      name: "a non-terminal rejection for the stopped task",
      frame: stopFrame({ type: "error", task: { id: 7, status: "running" } }),
      stopIntentTaskId: 7,
      endsStopIntent: false,
      isVisitorStoppedTurn: false,
    },
  ])("derives the stop outcome of $name", ({
    frame,
    stopIntentTaskId,
    endsStopIntent,
    isVisitorStoppedTurn,
  }) => {
    const projected = projectErrorFrameForDisplay(frame, {
      trustLegacyErrorProse: true,
      translate,
      controlEnvelope: extractTaskControlEnvelope(frame),
      stopIntentTaskId,
    })
    expect(projected.endsStopIntent).toBe(endsStopIntent)
    expect(projected.isVisitorStoppedTurn).toBe(isVisitorStoppedTurn)
  })
})

describe("session stop reducer", () => {
  const stop = (overrides: Partial<SessionStop>): SessionStop => ({
    ...initialSessionStop,
    ...overrides,
  })

  it.each([
    { intentTaskId: null, frameTaskId: undefined, matches: false },
    { intentTaskId: null, frameTaskId: 7, matches: false },
    { intentTaskId: 7, frameTaskId: undefined, matches: false },
    { intentTaskId: 7, frameTaskId: 8, matches: false },
    { intentTaskId: 7, frameTaskId: 7, matches: true },
  ])(
    "matches intent $intentTaskId against frame task $frameTaskId: $matches",
    ({ intentTaskId, frameTaskId, matches }) => {
      expect(isFrameForStopIntent(intentTaskId, frameTaskId)).toBe(matches)
    },
  )

  it("starts idle with no intent and no bound task", () => {
    expect(initialSessionStop).toEqual({
      control: "idle",
      intentTaskId: null,
      boundTaskId: null,
    })
  })

  it.each(["idle", "stopping", "timed_out", "not_sent"] as const)(
    "a sent stop from %s records the intent and arms a fresh window",
    (control) => {
      expect(
        reduceSessionStop(stop({ control, intentTaskId: 3, boundTaskId: 7 }), {
          type: "STOP_SENT",
          taskId: 7,
        }),
      ).toEqual({
        next: { control: "stopping", intentTaskId: 7, boundTaskId: 7 },
        effect: "arm_timeout",
      })
    },
  )

  it.each(["idle", "stopping", "timed_out", "not_sent"] as const)(
    "a refused stop from %s shows not_sent and leaves the intent and any window alone",
    (control) => {
      expect(
        reduceSessionStop(stop({ control, intentTaskId: 7, boundTaskId: 7 }), {
          type: "STOP_NOT_SENT",
        }),
      ).toEqual({
        next: { control: "not_sent", intentTaskId: 7, boundTaskId: 7 },
        effect: null,
      })
    },
  )

  it.each(["stopping", "not_sent"] as const)(
    "the window running out from %s shows timed_out and keeps the intent",
    (control) => {
      expect(
        reduceSessionStop(stop({ control, intentTaskId: 7, boundTaskId: 7 }), {
          type: "STOP_TIMED_OUT",
        }),
      ).toEqual({
        next: { control: "timed_out", intentTaskId: 7, boundTaskId: 7 },
        effect: null,
      })
    },
  )

  it.each(["idle", "stopping", "timed_out", "not_sent"] as const)(
    "the stopped task's terminal failure from %s ends the intent and releases the control",
    (control) => {
      expect(
        reduceSessionStop(stop({ control, intentTaskId: 7, boundTaskId: 7 }), {
          type: "STOPPED_TASK_FAILED",
        }),
      ).toEqual({
        next: { control: "idle", intentTaskId: null, boundTaskId: 7 },
        effect: "clear_timeout",
      })
    },
  )

  it.each(["idle", "stopping", "timed_out", "not_sent"] as const)(
    "the stopped task's completion from %s ends the intent and leaves the control alone",
    (control) => {
      expect(
        reduceSessionStop(stop({ control, intentTaskId: 7, boundTaskId: 7 }), {
          type: "TASK_COMPLETED",
          taskId: 7,
        }),
      ).toEqual({
        next: { control, intentTaskId: null, boundTaskId: 7 },
        effect: null,
      })
    },
  )

  it.each([
    { name: "another task", intentTaskId: 7, taskId: 8 },
    { name: "a frame that names no task", intentTaskId: 7, taskId: undefined },
    { name: "no intent", intentTaskId: null, taskId: 7 },
    { name: "no intent and a frame that names no task", intentTaskId: null, taskId: undefined },
  ])("a completion with $name changes nothing", ({ intentTaskId, taskId }) => {
    const state = stop({ control: "stopping", intentTaskId, boundTaskId: 7 })
    const result = reduceSessionStop(state, { type: "TASK_COMPLETED", taskId })
    expect(result.next).toBe(state)
    expect(result.effect).toBeNull()
  })

  it.each(["idle", "stopping", "timed_out", "not_sent"] as const)(
    "a stop that did not apply from %s releases the control and keeps the intent",
    (control) => {
      expect(
        reduceSessionStop(stop({ control, intentTaskId: 7, boundTaskId: 7 }), {
          type: "STOP_NOT_APPLIED",
          taskId: 7,
        }),
      ).toEqual({
        next: { control: "idle", intentTaskId: 7, boundTaskId: 7 },
        effect: "clear_timeout",
      })
    },
  )

  it.each([
    { name: "another task", intentTaskId: 7, taskId: 8 },
    { name: "a frame that names no task", intentTaskId: 7, taskId: undefined },
    { name: "no intent", intentTaskId: null, taskId: 7 },
    { name: "no intent and a frame that names no task", intentTaskId: null, taskId: undefined },
  ])("a stop-not-applied frame with $name changes nothing", ({ intentTaskId, taskId }) => {
    const state = stop({ control: "stopping", intentTaskId, boundTaskId: 7 })
    const result = reduceSessionStop(state, { type: "STOP_NOT_APPLIED", taskId })
    expect(result.next).toBe(state)
    expect(result.effect).toBeNull()
  })

  it.each([
    ...(["CONNECTION_CHANGED", "STOP_UNAVAILABLE"] as const).flatMap((type) =>
      (["idle", "stopping", "timed_out", "not_sent"] as const).map((control) => ({
        type,
        control,
      })),
    ),
  ])("$type from $control releases the control and keeps the intent", ({ type, control }) => {
    expect(
      reduceSessionStop(stop({ control, intentTaskId: 7, boundTaskId: 7 }), { type }),
    ).toEqual({
      next: { control: "idle", intentTaskId: 7, boundTaskId: 7 },
      effect: "clear_timeout",
    })
  })

  it("the first bound task is recorded and keeps the intent", () => {
    expect(
      reduceSessionStop(stop({ control: "stopping", intentTaskId: 7 }), {
        type: "TASK_BOUND",
        taskId: 7,
      }),
    ).toEqual({
      next: { control: "stopping", intentTaskId: 7, boundTaskId: 7 },
      effect: null,
    })
  })

  it("the same bound task again keeps the intent", () => {
    expect(
      reduceSessionStop(stop({ control: "stopping", intentTaskId: 7, boundTaskId: 7 }), {
        type: "TASK_BOUND",
        taskId: 7,
      }),
    ).toEqual({
      next: { control: "stopping", intentTaskId: 7, boundTaskId: 7 },
      effect: null,
    })
  })

  it("a different bound task ends the intent and leaves the control alone", () => {
    expect(
      reduceSessionStop(stop({ control: "stopping", intentTaskId: 7, boundTaskId: 7 }), {
        type: "TASK_BOUND",
        taskId: 8,
      }),
    ).toEqual({
      next: { control: "stopping", intentTaskId: null, boundTaskId: 8 },
      effect: null,
    })
  })
})

// A new conversation's first message, sent through the create branch of
// sendMessage with the real dialog provider and the real dialog: the create
// response carries `requirements`, and the dialog's own per-task read
// answers with `read()`. The first gate holds the message only while that
// create report has something the user can fill here.
const FIRST_GATE_TASK_ID = 41
const FIRST_GATE_REPORTS = {
  met: { satisfied: true, secrets_expires_at: null, connectors: [] },
  secretsOnly: {
    satisfied: false,
    secrets_expires_at: null,
    connectors: [{
      connector_ref: { connector_type: "custom_api", connector_id: 1 },
      name: "A",
      inputs: [{ section: "secrets", key: "api_key", type: "string", required: true, satisfied: false, expired: false }],
    }],
  },
  nothingFillable: { satisfied: false, secrets_expires_at: null, connectors: [] },
  // The server rejects any value saved under this name.
  badNameOnly: {
    satisfied: false,
    secrets_expires_at: null,
    connectors: [{
      connector_ref: { connector_type: "custom_api", connector_id: 1 },
      name: "A",
      inputs: [{ section: "context", key: "bad key", type: "string", required: true, satisfied: false, expired: false }],
    }],
  },
}

function stubFirstMessage(requirements: unknown, read: () => Response = () => jsonResponse(CONNECTOR_RUNTIME_REPORT_NEEDS_FILL)): void {
  apiRequestMock.mockImplementation(async (url: string) => {
    if (typeof url === "string" && url.endsWith("/api/chat/task/create")) {
      return jsonResponse({
        task_id: FIRST_GATE_TASK_ID, title: "hello", description: "hello", status: "pending",
        connector_runtime_requirements: requirements,
      })
    }
    if (typeof url === "string" && url.includes("connector-runtime-requirements")) return read()
    if (typeof url === "string" && url.includes("connector-runtime-values")) return jsonResponse(FIRST_GATE_REPORTS.met)
    return jsonResponse({})
  })
}

let firstGateApp: ReturnType<typeof useApp> | undefined
let firstGateActions: ReturnType<typeof useConnectorRuntimeDialogActions> | undefined
function FirstMessageProbe() {
  firstGateApp = useApp()
  return null
}
function FirstGateActionsProbe() {
  firstGateActions = useConnectorRuntimeDialogActions()
  return null
}

function firstGateTree() {
  return (
    <ConnectorRuntimeDialogProvider>
      <AppProvider token="token">
        <StateProbe />
        <ConnectorRuntimeStateProbe />
        <FirstMessageProbe />
        <FirstGateActionsProbe />
      </AppProvider>
    </ConnectorRuntimeDialogProvider>
  )
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 0))

// Starts the first message and lets the create response land. The returned
// promise never rejects: it settles to "resolved" or to the error sendMessage
// threw, so a test can read either without an unhandled rejection.
async function sendFirstMessage(): Promise<{ settled: Promise<"resolved" | unknown>; done: () => boolean }> {
  let finished = false
  let settled: Promise<"resolved" | unknown> = Promise.resolve("resolved")
  await act(async () => {
    settled = firstGateApp!.sendMessage("hello", {
      clientMessageId: "turn-first",
      metadata: { request_id: "req-first" },
    }).then(() => "resolved" as const, (error: unknown) => error)
    void settled.then(() => { finished = true })
    await tick()
  })
  return { settled, done: () => finished }
}

// The new task's socket opening (each test starts disconnected), so a
// queued message goes out.
async function connectNewTask(): Promise<void> {
  await act(async () => {
    wsHarness.isConnected = true
    webSocketOptions.current?.onConnect?.()
    await tick()
  })
}

// Renders the tree with a create report the user can fill, sends the first
// message and opens the new task's socket, then waits for the held dialog.
// `beforeSend` runs between the render and the send.
async function startHeld(tree = firstGateTree(), beforeSend?: () => Promise<void> | void) {
  stubFirstMessage(CONNECTOR_RUNTIME_REPORT_NEEDS_FILL)
  const view = render(tree)
  const stage = vi.spyOn(firstGateActions!, "stagePendingDelivery")
  const openFirstGate = vi.spyOn(firstGateActions!, "openFirstGate")
  await beforeSend?.()
  const sent = await sendFirstMessage()
  await connectNewTask()
  await waitFor(() => expect(screen.getByText("connectorRuntime.actions.saveAndSend")).toBeInTheDocument())
  return { ...sent, stage, openFirstGate, view }
}

function userMessages(): unknown[] {
  const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{ role: string }>
  return messages.filter(message => message.role === "user")
}

describe("a new conversation's first message behind the first gate", () => {
  beforeEach(() => {
    webSocketOptions.current = null
    webSocketOptions.all = []
    wsHarness.isConnected = false
    apiRequestMock.mockReset()
    routerPushMock.mockReset()
    sendRawMessageMock.mockReset()
    sendRawMessageMock.mockReturnValue("sent")
    sendChatMessageMock.mockReset()
    sendChatMessageMock.mockResolvedValue({ client_message_id: "turn-first", turn_id: "turn-first" })
    vi.mocked(toast.error).mockClear()
    currentPathname.current = "/task"
    authHarness.user = undefined
    connectorRuntimeState = { request: null, payload: null }
    firstGateApp = undefined
    firstGateActions = undefined
    localStorage.clear()
    ;(window as typeof window & { clearDuplicateMessageCache?: () => void })
      .clearDuplicateMessageCache?.()
  })

  afterEach(() => {
    vi.useRealTimers()
    cleanup()
    localStorage.clear()
    currentPathname.current = "/"
    authHarness.user = undefined
  })

  describe("holds the first message only while a real dialog holds it", () => {
    it("stages, queues and shows nothing until save and send lets it go", async () => {
      // The socket is open for the new task: anything queued would go now.
      const { settled, done, stage } = await startHeld()

      expect(sendChatMessageMock).not.toHaveBeenCalled()
      expect(stage).not.toHaveBeenCalled()
      expect(userMessages()).toEqual([])
      expect(connectorRuntimeState.payload).toBeNull()
      expect((connectorRuntimeState.request as { trigger: string }).trigger).toBe("first_gate")
      expect(done()).toBe(false)

      fireEvent.change(screen.getByLabelText("token"), { target: { value: "v" } })
      fireEvent.click(screen.getByText("connectorRuntime.actions.saveAndSend"))

      await waitFor(() => expect(sendChatMessageMock).toHaveBeenCalledTimes(1))
      expect(sendChatMessageMock.mock.calls[0]).toEqual(["hello", undefined, undefined, "turn-first", "req-first"])
      await act(async () => { await settled })
      expect(await settled).toBe("resolved")
      expect(stage.mock.calls).toEqual([[{ taskId: FIRST_GATE_TASK_ID, clientMessageId: "turn-first", text: "hello", files: [] }]])
      expect(userMessages()).toHaveLength(1)
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    })

    it("sends it once, with its own ids, when the first read finds nothing to fill", async () => {
      stubFirstMessage(CONNECTOR_RUNTIME_REPORT_NEEDS_FILL, () => jsonResponse(FIRST_GATE_REPORTS.met))
      render(firstGateTree())
      const openFirstGate = vi.spyOn(firstGateActions!, "openFirstGate")
      const { settled } = await sendFirstMessage()
      await connectNewTask()
      await waitFor(() => expect(sendChatMessageMock).toHaveBeenCalledTimes(1))
      expect(sendChatMessageMock.mock.calls[0]).toEqual(["hello", undefined, undefined, "turn-first", "req-first"])
      expect(await settled).toBe("resolved")
      expect(openFirstGate.mock.calls).toEqual([[FIRST_GATE_TASK_ID]])
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    })

    it("returns without sending when the user closes the dialog", async () => {
      const { settled, stage } = await startHeld()

      fireEvent.click(screen.getByRole("button", { name: "Close" }))

      expect(await settled).toBe("resolved")
      await act(async () => { await tick() })
      expect(sendChatMessageMock).not.toHaveBeenCalled()
      expect(stage).not.toHaveBeenCalled()
      expect(userMessages()).toEqual([])
      expect(connectorRuntimeState.request).toBeNull()
    })

    it("fails with the translated cleared sentence when a task switch takes the dialog away", async () => {
      const { settled, stage } = await startHeld()

      await act(async () => { firstGateApp!.setTaskId(99, { navigate: false }) })

      const error = await settled
      expect(error).toBeInstanceOf(Error)
      expect((error as Error).message).toBe("connectorRuntime.firstGateCleared")
      expect((error as { userFacing?: unknown }).userFacing).toBe(true)
      expect(sendChatMessageMock).not.toHaveBeenCalled()
      expect(stage).not.toHaveBeenCalled()
    })

    it("fails with the cleared sentence when the signed-in user changes during the hold", async () => {
      authHarness.user = { id: 1 }
      const { settled, stage, view } = await startHeld()

      authHarness.user = undefined
      view.rerender(firstGateTree())

      const error = await settled
      expect((error as Error).message).toBe("connectorRuntime.firstGateCleared")
      expect((error as { userFacing?: unknown }).userFacing).toBe(true)
      expect(sendChatMessageMock).not.toHaveBeenCalled()
      expect(stage).not.toHaveBeenCalled()
    })

    it("fails with the cleared sentence when the dialog provider unmounts during the hold", async () => {
      const { settled, stage, view } = await startHeld()

      view.unmount()

      const error = await settled
      expect((error as Error).message).toBe("connectorRuntime.firstGateCleared")
      expect((error as { userFacing?: unknown }).userFacing).toBe(true)
      expect(sendChatMessageMock).not.toHaveBeenCalled()
      expect(stage).not.toHaveBeenCalled()
    })

    it("sends at once with no dialog provider mounted", async () => {
      stubFirstMessage(CONNECTOR_RUNTIME_REPORT_NEEDS_FILL)
      render(
        <AppProvider token="token">
          <StateProbe />
          <FirstMessageProbe />
        </AppProvider>
      )
      const { settled } = await sendFirstMessage()
      await connectNewTask()
      await waitFor(() => expect(sendChatMessageMock).toHaveBeenCalledTimes(1))
      expect(await settled).toBe("resolved")
      expect(apiRequestMock).not.toHaveBeenCalledWith(...connectorRuntimeReadCall)
    })

    it.each([
      ["no report (public and share create paths)", null],
      ["a response without the field", undefined],
      ["a malformed report", { satisfied: "no" }],
      ["a met report", FIRST_GATE_REPORTS.met],
      ["secrets only", FIRST_GATE_REPORTS.secretsOnly],
      ["nothing fillable", FIRST_GATE_REPORTS.nothingFillable],
      ["only a required key it can never save", FIRST_GATE_REPORTS.badNameOnly],
    ] as const)("does not hold on %s: staged with the new task id, then sent", async (_name, requirements) => {
      stubFirstMessage(requirements)
      render(firstGateTree())
      const openFirstGate = vi.spyOn(firstGateActions!, "openFirstGate")
      const stage = vi.spyOn(firstGateActions!, "stagePendingDelivery")
      const { settled } = await sendFirstMessage()
      // Staged as today: in the create response's own continuation, before
      // the socket for the new task has even opened.
      expect(stage).toHaveBeenCalledTimes(1)
      await connectNewTask()
      await waitFor(() => expect(sendChatMessageMock).toHaveBeenCalledTimes(1))
      expect(await settled).toBe("resolved")
      expect(openFirstGate).not.toHaveBeenCalled()
      expect(apiRequestMock).not.toHaveBeenCalledWith(...connectorRuntimeReadCall)
    })

    // The create response lands while the user is on a page the first gate
    // may not show on (they left the start page while it was in flight).
    // Never visible, so it releases the message exactly as today.
    it("sends it as today when the user was off the dialog's pages before it ever showed", async () => {
      currentPathname.current = "/settings"
      stubFirstMessage(CONNECTOR_RUNTIME_REPORT_NEEDS_FILL)
      render(firstGateTree())
      const openFirstGate = vi.spyOn(firstGateActions!, "openFirstGate")
      const { settled } = await sendFirstMessage()
      await connectNewTask()
      await waitFor(() => expect(sendChatMessageMock).toHaveBeenCalledTimes(1))
      expect(await settled).toBe("resolved")
      expect(openFirstGate.mock.calls).toEqual([[FIRST_GATE_TASK_ID]])
      expect(apiRequestMock).not.toHaveBeenCalledWith(...connectorRuntimeReadCall)
      expect(toast.error).not.toHaveBeenCalled()
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    })
  })

  it("leaves the held message alone when another message's failure frame lands during the hold", async () => {
    const { settled } = await startHeld()
    const held = connectorRuntimeState.request as { seq: number; trigger: string; resendPayload: unknown }

    // The navigation to the new conversation lands, and the user sends a
    // second message into it while the first is held; it is delivered, then
    // its turn fails.
    currentPathname.current = `/task/${FIRST_GATE_TASK_ID}`
    sendChatMessageMock.mockResolvedValueOnce({ client_message_id: "turn-second", turn_id: "turn-second" })
    await act(async () => {
      await firstGateApp!.sendMessage("second", { clientMessageId: "turn-second" })
    })
    expect(sendChatMessageMock.mock.calls.map(call => call[3])).toEqual(["turn-second"])
    expect((connectorRuntimeState.payload as { clientMessageId: string } | null)?.clientMessageId).toBe("turn-second")
    const onMessage = webSocketOptions.current?.onMessage
    act(() => {
      onMessage?.({
        type: "task_error", timestamp: "2026-05-27T05:00:02Z", task_id: FIRST_GATE_TASK_ID,
        task: { id: FIRST_GATE_TASK_ID, status: "failed" }, message: "x", error: "x",
        code: "missing_runtime_context", run_id: "run-second", state_version: 2,
      } as TestWebSocketMessage)
    })
    await act(async () => { await tick() })
    expect(connectorRuntimeState.request).toBe(held)
    expect(held.trigger).toBe("first_gate")
    expect(held.resendPayload).toBeNull()
    expect(connectorRuntimeState.payload).toBeNull()
    expect(screen.getByText("connectorRuntime.actions.saveAndSend")).toBeInTheDocument()
    expect(screen.queryByText("connectorRuntime.actions.saveAndResend")).not.toBeInTheDocument()

    // Released, the first message goes out; its own failure frame then
    // opens the per-turn dialog with that message as the resend.
    fireEvent.change(screen.getByLabelText("token"), { target: { value: "v" } })
    fireEvent.click(screen.getByText("connectorRuntime.actions.saveAndSend"))
    await waitFor(() => expect(sendChatMessageMock).toHaveBeenCalledTimes(2))
    expect(await settled).toBe("resolved")
    act(() => {
      onMessage?.({
        type: "task_error", timestamp: "2026-05-27T05:00:03Z", task_id: FIRST_GATE_TASK_ID,
        task: { id: FIRST_GATE_TASK_ID, status: "failed" }, message: "x", error: "x",
        code: "missing_runtime_context", run_id: "run-first", state_version: 3,
      } as TestWebSocketMessage)
    })
    await waitFor(() => expect((connectorRuntimeState.request as { trigger: string } | null)?.trigger).toBe("turn_failure"))
    const failure = connectorRuntimeState.request as { resendPayload: { clientMessageId: string } | null }
    expect(failure.resendPayload?.clientMessageId).toBe("turn-first")
  })

  // The held message has no ticket yet, so the task page's check for the new
  // conversation finds the first gate's own request on that task instead,
  // and leaves it as it is, on opening and on a reconnect alike.
  it("leaves the held message alone when the task page checks the new conversation", async () => {
    stubFirstMessage(CONNECTOR_RUNTIME_REPORT_NEEDS_FILL)
    render(firstGateTree())
    const { done } = await sendFirstMessage()
    await waitFor(() => expect(screen.getByText("connectorRuntime.actions.saveAndSend")).toBeInTheDocument())
    const held = connectorRuntimeState.request
    for (const cause of ["opened", "reconnected"] as const) {
      await act(async () => { firstGateActions!.openSessionCheck(FIRST_GATE_TASK_ID, cause) })
      expect(connectorRuntimeState.request).toBe(held)
    }
    expect(screen.getByText("connectorRuntime.actions.saveAndSend")).toBeInTheDocument()
    expect(done()).toBe(false)
  })

  // The pending-task auto-send predates the dialog: a pending task_info with
  // a description arms it, and on the next connect it would send that
  // description after one second. The held task's description is the held
  // message's text, so a reconnect during the hold must never send it.
  it("never auto-sends the task description while the first message is held", async () => {
    stubFirstMessage(CONNECTOR_RUNTIME_REPORT_NEEDS_FILL)
    render(firstGateTree())
    await sendFirstMessage()
    await waitFor(() => expect(screen.getByText("connectorRuntime.actions.saveAndSend")).toBeInTheDocument())

    vi.useFakeTimers()
    act(() => {
      webSocketOptions.current?.onMessage?.({
        type: "trace_event",
        timestamp: "2026-05-27T05:00:02Z",
        task_id: FIRST_GATE_TASK_ID,
        data: {
          event_id: "task-info-first-gate",
          event_type: "task_info",
          data: {
            id: FIRST_GATE_TASK_ID, title: "hello", description: "hello", status: "PENDING",
            created_at: "2026-05-27T05:00:00Z", updated_at: "2026-05-27T05:00:01Z",
          },
        },
      } as unknown as TestWebSocketMessage)
    })
    // Drop and reopen the socket.
    wsHarness.isConnected = false
    act(() => { firstGateApp!.dispatch({ type: "TRIGGER_TASK_UPDATE" }) })
    wsHarness.isConnected = true
    act(() => { webSocketOptions.current?.onConnect?.() })
    act(() => { vi.advanceTimersByTime(2000) })

    expect(sendChatMessageMock).not.toHaveBeenCalled()
    expect(screen.getByText("connectorRuntime.actions.saveAndSend")).toBeInTheDocument()
  })

  // Not by timer order: here the socket reports connected again with no
  // onConnect, so onConnect's own one-second disarm never runs. The auto-send
  // is armed before the send by another task's pending task_info, and the
  // held task's pending task_info lands during the hold.
  it("never auto-sends while the first message is held, even with no disarm timer", async () => {
    const pendingTaskInfo = (id: number, description: string, taskId?: number) => ({
      type: "trace_event",
      timestamp: "2026-05-27T05:00:02Z",
      ...(taskId === undefined ? {} : { task_id: taskId }),
      data: {
        event_id: `task-info-${id}`,
        event_type: "task_info",
        data: { id, title: description, description, status: "PENDING", created_at: "2026-05-27T05:00:00Z", updated_at: "2026-05-27T05:00:01Z" },
      },
    }) as unknown as TestWebSocketMessage
    stubFirstMessage(CONNECTOR_RUNTIME_REPORT_NEEDS_FILL)
    render(firstGateTree())
    act(() => { webSocketOptions.current?.onMessage?.(pendingTaskInfo(7, "earlier")) })
    await sendFirstMessage()
    await waitFor(() => expect(screen.getByText("connectorRuntime.actions.saveAndSend")).toBeInTheDocument())

    vi.useFakeTimers()
    act(() => { webSocketOptions.current?.onMessage?.(pendingTaskInfo(FIRST_GATE_TASK_ID, "hello", FIRST_GATE_TASK_ID)) })
    wsHarness.isConnected = true
    act(() => { firstGateApp!.dispatch({ type: "TRIGGER_TASK_UPDATE" }) })
    act(() => { vi.advanceTimersByTime(2000) })

    expect(sendChatMessageMock).not.toHaveBeenCalled()
    expect(screen.getByText("connectorRuntime.actions.saveAndSend")).toBeInTheDocument()
  })

  it("sends the released first message exactly once under StrictMode", async () => {
    const { settled, openFirstGate } = await startHeld(<React.StrictMode>{firstGateTree()}</React.StrictMode>, async () => {
      // The provider has been updated before, as on a page that sent a message
      // earlier, so the gate's update is computed during render (and twice here).
      await act(async () => { firstGateActions!.stagePendingDelivery({ taskId: 5, clientMessageId: "warm", text: "x" }) })
      await act(async () => { firstGateActions!.discardPendingDelivery("warm") })
    })
    fireEvent.change(screen.getByLabelText("token"), { target: { value: "v" } })
    fireEvent.click(screen.getByText("connectorRuntime.actions.saveAndSend"))
    await waitFor(() => expect(sendChatMessageMock).toHaveBeenCalledTimes(1))
    expect(await settled).toBe("resolved")
    await act(async () => { await tick() })
    expect(sendChatMessageMock).toHaveBeenCalledTimes(1)
    expect(openFirstGate).toHaveBeenCalledTimes(1)
  })
})

// Who may open which dialog request, read off the production sources: a
// first gate only from the app context, and a session check only from the
// task page. The scans count call sites and nothing else; that the one first
// gate call sits in sendMessage's create branch, after the create response
// and before the message is staged, is held by the behavior tests above.
describe("opens the first gate and the session check from one place each", () => {
  const root = path.resolve(__dirname, "..")
  function productionSources(dir: string): string[] {
    return readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
      const full = path.join(dir, entry.name)
      if (entry.isDirectory()) return entry.name === "__tests__" ? [] : productionSources(full)
      return /\.(ts|tsx)$/.test(entry.name) && !/\.test\.(ts|tsx)$/.test(entry.name) ? [full] : []
    })
  }
  // Comments go first: prose may name these actions.
  const code = (file: string) => readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "")
  const callers = (pattern: RegExp) => productionSources(root)
    .map(file => ({ file: path.relative(root, file).split(path.sep).join("/"), calls: Array.from(code(file).matchAll(pattern)).length }))
    .filter(({ calls }) => calls > 0)

  it("calls openFirstGate once, from the app context", () => {
    expect(callers(/\bopenFirstGate\s*\(/g)).toEqual([{ file: "contexts/app-context-chat.tsx", calls: 1 }])
  })

  it("calls openSessionCheck only from the task page", () => {
    expect(callers(/\bopenSessionCheck\s*\(/g)).toEqual([{ file: "app/task/[id]/page-client.tsx", calls: 1 }])
  })
})

describe("resend after reconnect", () => {
  const ack = { client_message_id: "a", turn_id: "a" }
  const connectionLost = (message: string) =>
    new MessageDeliveryError(message, "outcome_unknown", { connectionLost: true })
  const tree = (token = "token") => (
    <AppProvider token={token}><SeedRunningTask /><SessionControlsProbe /></AppProvider>
  )

  beforeEach(() => {
    sendChatMessageMock.mockReset()
    sendChatMessageMock.mockResolvedValue(ack)
    wsHarness.isConnected = true
    wsHarness.connectionPhase = "connected"
    wsHarness.loginIdentity = "auth:0"
  })
  afterEach(() => cleanup())

  type Scene = { rerender: (ui: React.ReactElement) => void; unmount: () => void }
  const sameLogin = ({ rerender }: Scene) => rerender(tree("token-2"))
  const login = (identity: string | null) => () => { wsHarness.loginIdentity = identity }
  const notSent = new MessageDeliveryError("not sent", "not_sent")
  // [name, ids, rejections in call order (default: every first call is lost), change, wakes by reconnecting, ids sent, first call's rejection settles it]
  it.each<[string, string[], Error[] | undefined, (scene: Scene) => void, boolean, string[], number | "ok"]>([
    ["nothing changed, three messages", ["a", "b", "c"], undefined, () => {}, true, ["a", "b", "c", "a", "b", "c"], "ok"],
    ["a token refresh of the same login", ["a"], undefined, sameLogin, true, ["a", "a"], "ok"],
    ["a switch to another task", ["a"], undefined, () => act(() => getSessionControls().setTaskId(2, { navigate: false })), true, ["a"], 0],
    ["another account", ["a"], undefined, login("auth:1"), true, ["a"], 0],
    ["another guest token", ["a"], undefined, login("external:1"), true, ["a"], 0],
    ["a login that cannot be read", ["a"], undefined, login(null), true, ["a"], 0],
    ["a first failure that was not sent", ["a"], [notSent], () => {}, true, ["a"], 0],
    ["two lost connections", ["a"], [connectionLost("first"), connectionLost("again")], () => {}, true, ["a", "a"], 1],
    ["the phase turning lost", ["a"], undefined, ({ rerender }) => { wsHarness.connectionPhase = "lost"; rerender(tree()) }, false, ["a"], 0],
    ["a switch to a view with no task", ["a"], undefined, ({ rerender }) => {
      act(() => getSessionControls().setTaskId(null, { navigate: false }))
      wsHarness.connectionPhase = "idle"
      rerender(tree())
    }, false, ["a"], 0],
    ["an unmount", ["a"], undefined, ({ unmount }) => unmount(), false, ["a"], 0],
    ["a phase that was already lost", ["a"], undefined, () => {}, false, ["a"], 0],
  ])("resends after %s", async (_name, ids, rejections, change, reconnects, expectedIds, settlesWith) => {
    const failures = rejections ?? ids.map(() => connectionLost("first"))
    if (_name === "a phase that was already lost") wsHarness.connectionPhase = "lost"
    failures.forEach(error => sendChatMessageMock.mockRejectedValueOnce(error))
    const { rerender, unmount } = render(tree())
    await act(async () => {})
    const results = ids.map(id => getSessionControls()
      .sendMessage(`m-${id}`, { clientMessageId: id }).then(() => "ok", (error: Error) => error))
    await act(async () => {})

    change({ rerender, unmount })
    if (reconnects) act(() => webSocketOptions.current?.onConnect?.())
    let settled: unknown[] = []
    await act(async () => { settled = await Promise.all(results) })

    expect(sendChatMessageMock.mock.calls.map(call => call[3])).toEqual(expectedIds)
    expect(settled[0]).toBe(settlesWith === "ok" ? "ok" : failures[settlesWith])
  })

  it.each(["lost", "idle"] as const)("resends a Session send once on the new connection although its phase reads %s", async (phase) => {
    wsHarness.connectionPhase = phase
    sendChatMessageMock.mockRejectedValueOnce(connectionLost("first"))
    const sessionTree = (identity: string) => (
      <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(identity))}>
        <SessionControlsProbe /><StateProbe />
      </AppProvider>
    )
    const { rerender } = render(sessionTree("session-one"))
    const outcome = getSessionControls().sendMessage("Resent turn", { clientMessageId: "s-1" }).then(() => "ok", (error: Error) => error)
    await act(async () => {})

    rerender(sessionTree("session-two"))
    act(() => webSocketOptions.current?.onConnect?.())
    await act(async () => { expect(await outcome).toBe("ok") })

    expect(sendChatMessageMock.mock.calls.map(call => call[3])).toEqual(["s-1", "s-1"])
    // The bubble guard compares against the connection of the resend.
    expect(screen.getByTestId("messages").textContent).toContain("Resent turn")
  })

  it("resends a queued first message once on the next connection", async () => {
    apiRequestMock.mockResolvedValue({
      ok: true,
      json: async () => ({ task_id: 7, title: "queued", description: "queued", status: "pending" }),
    })
    sendChatMessageMock.mockRejectedValueOnce(connectionLost("first"))
    // The new task's socket has not connected yet, so the message is queued.
    wsHarness.isConnected = false
    render(<AppProvider token="token"><SessionControlsProbe /></AppProvider>)
    let delivery: Promise<unknown> | undefined
    await act(async () => {
      delivery = getSessionControls().sendMessage("queued", { clientMessageId: "q-1" })
        .then(() => "ok", (error: Error) => error)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    await act(async () => {
      wsHarness.isConnected = true
      webSocketOptions.current?.onConnect?.()
      await new Promise(resolve => setTimeout(resolve, 0))
    })
    act(() => webSocketOptions.current?.onConnect?.())
    await act(async () => { expect(await delivery).toBe("ok") })

    expect(sendChatMessageMock.mock.calls.map(call => call[3])).toEqual(["q-1", "q-1"])
  })

  describe("a wait with no reconnect", () => {
    beforeEach(() => { vi.useFakeTimers() })
    afterEach(() => { vi.useRealTimers() })

    it("ends at 90 seconds with the original error and leaves no timer", async () => {
      const lost = connectionLost("first")
      const send = vi.fn().mockRejectedValueOnce(lost)
      let outcome: unknown = "pending"
      void sendWithResend(send, new ResendWaiters(), () => true).then(() => { outcome = "ok" }, (error) => { outcome = error })

      await vi.advanceTimersByTimeAsync(89_999)
      expect(outcome).toBe("pending")
      await vi.advanceTimersByTimeAsync(1)

      expect(outcome).toBe(lost)
      expect(send).toHaveBeenCalledOnce()
      expect(vi.getTimerCount()).toBe(0)
    })

    it("clears its deadline timer when the next open ends it", async () => {
      const waiters = new ResendWaiters()
      const send = vi.fn().mockRejectedValueOnce(connectionLost("first")).mockResolvedValueOnce("ok")
      const outcome = sendWithResend(send, waiters, () => true)
      await vi.advanceTimersByTimeAsync(0)
      expect(vi.getTimerCount()).toBe(1)

      waiters.release(true)

      expect(await outcome).toBe("ok")
      expect(vi.getTimerCount()).toBe(0)
    })
  })

  const bound = (taskId: number | null, deliveryGeneration = 0, phase = "bound"): ResendOwnership =>
    ({ loginIdentity: "widget-session:0", boundTaskId: taskId, session: { deliveryGeneration, phase } })
  it.each<[string, ResendOwnership, ResendOwnership, boolean]>([
    ["nothing changed", bound(5), bound(5), true],
    ["another delivery generation", bound(5), bound(5, 1), false],
    ["a replacement conversation under way", bound(5), bound(5, 0, "replacement_sending"), false],
    ["a task bound where there was none", bound(null, 0, "unbound"), bound(5), true],
    ["another bound task", bound(5), bound(6), false],
    ["a login that was never readable", { ...bound(5), loginIdentity: null }, { ...bound(5), loginIdentity: null }, false],
  ])("a Session send after %s", (_name, first, now, resends) => {
    expect(mayResend(first, now)).toBe(resends)
  })

  it("keeps the resend window at a fixed 90 seconds", () => {
    expect(RESEND_RECONNECT_DEADLINE_MS).toBe(90_000)
  })
})

describe("projectAppState exact settlement routing", () => {
  let timestampSequence = 0
  beforeEach(() => { timestampSequence = 0 })
  // Valid ordered timestamps keep message sorting independent of clock speed
  // and coverage instrumentation (invalid dates fall back to Date.now()).
  const nextTimestamp = () => new Date(Date.UTC(2026, 9, 21) + ++timestampSequence * 1000).toISOString()
  type ProjectAction = Parameters<typeof projectAppState>[1]
  type TracePayload = Extract<ProjectAction, { type: "ADD_TRACE_EVENT" }>["payload"]
  type ProjectState = ReturnType<typeof createInitialState>
  const trace = (
    eventType: string,
    eventId: string,
    stepId: string,
    data: Record<string, unknown>,
  ): TracePayload => ({
    event_id: eventId,
    event_type: eventType,
    step_id: stepId,
    timestamp: nextTimestamp(),
    data,
  })
  const apply = (state: ProjectState, action: ProjectAction) =>
    projectAppState(state, action)
  const dispatch = (state: ProjectState, payload: TracePayload) =>
    apply(state, { type: "ADD_TRACE_EVENT", payload })
  const seal = (
    state: ProjectState,
    id: string,
    content: string,
  ) => apply(state, {
    type: "ADD_MESSAGE",
    payload: {
      id,
      role: "assistant",
      content,
      timestamp: nextTimestamp(),
      isResult: true,
    },
  })
  const addUser = (state: ProjectState, id: string) => apply(state, {
    type: "ADD_MESSAGE",
    payload: { id, role: "user", content: id, timestamp: nextTimestamp() },
  })

  it("routes a settlement to the exact invocation when one step reuses a provider id", () => {
    let state = createInitialState()
    state = dispatch(state, trace("tool_execution_start", "a1", "same-step", {
      tool_name: "approval_gate",
      tool_call_id: "tool_call_0",
      invocation_id: "invocation-a",
    }))
    state = seal(state, "message-a", "A")
    state = addUser(state, "between")
    state = dispatch(state, trace("tool_execution_start", "b1", "same-step", {
      tool_name: "approval_gate",
      tool_call_id: "tool_call_0",
      invocation_id: "invocation-b",
    }))
    state = seal(state, "message-b", "B")
    state = addUser(state, "reply")

    state = dispatch(state, trace("tool_execution_end", "a2", "same-step", {
      tool_name: "approval_gate",
      tool_call_id: "tool_call_0",
      invocation_id: "invocation-a",
      settlement_delivery: true,
      result: { output: "settled-a" },
    }))

    expect(state.messages.find(message => message.id === "message-a")?.traceEvents?.map(event => event.event_id))
      .toEqual(["a1", "a2"])
    expect(state.messages.find(message => message.id === "message-b")?.traceEvents?.map(event => event.event_id))
      .toEqual(["b1"])
    expect(state.traceEvents).toHaveLength(0)
  })

  it("routes an exact settlement across steps without consulting the provider id collision", () => {
    let state = createInitialState()
    state = dispatch(state, trace("tool_execution_start", "a1", "step-a", {
      tool_call_id: "tool_call_0",
      invocation_id: "invocation-a",
    }))
    state = seal(state, "message-a", "A")
    state = addUser(state, "between")
    state = dispatch(state, trace("tool_execution_start", "b1", "step-b", {
      tool_call_id: "tool_call_0",
      invocation_id: "invocation-b",
    }))
    state = seal(state, "message-b", "B")
    state = addUser(state, "reply")

    state = dispatch(state, trace("tool_execution_end", "a2", "new-resume-step", {
      tool_call_id: "tool_call_0",
      invocation_id: "invocation-a",
      settlement_delivery: true,
    }))

    expect(state.messages.find(message => message.id === "message-a")?.traceEvents?.map(event => event.event_id))
      .toEqual(["a1", "a2"])
    expect(state.messages.find(message => message.id === "message-b")?.traceEvents?.map(event => event.event_id))
      .toEqual(["b1"])
  })

  it.each([false, true])("does not route an unknown exact invocation into a legacy owner (later user: %s)", (hasLaterUser) => {
    let state = createInitialState()
    state = dispatch(state, trace("tool_execution_start", "legacy", "step-a", {
      tool_call_id: "tool_call_0",
    }))
    state = seal(state, "legacy-message", "legacy")
    if (hasLaterUser) state = addUser(state, "reply")
    expect(state.messages.at(-1)?.role).toBe(hasLaterUser ? "user" : "assistant")

    state = dispatch(state, trace("tool_execution_end", "exact", "step-a", {
      tool_call_id: "tool_call_0",
      invocation_id: "unknown-invocation",
      settlement_delivery: true,
    }))

    expect(state.messages.find(message => message.id === "legacy-message")?.traceEvents?.map(event => event.event_id))
      .toEqual(["legacy"])
    expect(state.traceEvents.map(event => event.event_id)).toEqual(["exact"])
  })

  it("uses the original step to route an ambiguous legacy settlement", () => {
    let state = createInitialState()
    state = dispatch(state, trace("tool_execution_start", "a1", "step-a", {
      tool_call_id: "tool_call_0",
    }))
    state = seal(state, "message-a", "A")
    state = addUser(state, "between")
    state = dispatch(state, trace("tool_execution_start", "b1", "step-b", {
      tool_call_id: "tool_call_0",
    }))
    state = seal(state, "message-b", "B")
    state = addUser(state, "reply")

    state = dispatch(state, trace("tool_execution_end", "a2", "step-a", {
      tool_call_id: "tool_call_0",
      settlement_delivery: true,
    }))

    expect(state.messages.find(message => message.id === "message-a")?.traceEvents?.map(event => event.event_id))
      .toEqual(["a1", "a2"])
    expect(state.messages.find(message => message.id === "message-b")?.traceEvents?.map(event => event.event_id))
      .toEqual(["b1"])
  })

  it("does not guess the last result for an ambiguous legacy settlement", () => {
    let state = createInitialState()
    for (const id of ["a", "b"]) {
      state = dispatch(state, trace("tool_execution_start", id, "shared-step", { tool_call_id: "reused" }))
      state = seal(state, `message-${id}`, id)
      if (id === "a") state = addUser(state, "between")
    }
    state = dispatch(state, trace("tool_execution_end", "ambiguous", "shared-step", {
      tool_call_id: "reused", settlement_delivery: true,
    }))
    expect(state.messages.find(message => message.id === "message-a")?.traceEvents?.map(event => event.event_id)).toEqual(["a"])
    expect(state.messages.find(message => message.id === "message-b")?.traceEvents?.map(event => event.event_id)).toEqual(["b"])
    expect(state.traceEvents.map(event => event.event_id)).toEqual(["ambiguous"])
  })

  it("keeps an orphan settlement in the live buffer for truncated windows", () => {
    const state = dispatch(createInitialState(), trace("tool_execution_end", "orphan", "old-step", {
      tool_call_id: "tool_call_0",
      invocation_id: "orphan-invocation",
      settlement_delivery: true,
    }))

    expect(state.messages).toHaveLength(0)
    expect(state.traceEvents.map(event => event.event_id)).toEqual(["orphan"])
  })
})

describe("sends in flight", () => {
  let latestApp: ReturnType<typeof useApp> | null = null
  let renders: Array<{ taskId: number | null; inFlight: boolean }> = []

  function SendProbe() {
    latestApp = useApp()
    renders.push({ taskId: latestApp.state.taskId, inFlight: latestApp.isSendInFlight })
    return null
  }

  const app = () => {
    if (!latestApp) throw new Error("SendProbe is not mounted")
    return latestApp
  }
  // Each change of isSendInFlight across renders, starting from the first.
  const inFlightChanges = () => renders
    .map(({ inFlight }) => inFlight)
    .filter((inFlight, index, all) => index === 0 || inFlight !== all[index - 1])

  beforeEach(() => {
    latestApp = null
    renders = []
    webSocketOptions.current = null
    webSocketOptions.all = []
    wsHarness.isConnected = true
    wsHarness.connectionPhase = "connected"
    wsHarness.loginIdentity = "auth:0"
    sendChatMessageMock.mockReset()
    localStorage.clear()
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    localStorage.clear()
  })

  describe.each(["task", "session"] as const)("counts every exposed sendMessage call until it settles (%s transport)", (transport) => {
    function mount() {
      const view = transport === "session"
        ? render(<AppProvider token="token" transport={makeSessionTransport()}><SendProbe /></AppProvider>)
        : render(<AppProvider token="token"><SeedRunningTask /><SendProbe /></AppProvider>)
      act(() => webSocketOptions.current?.onConnect?.())
      return view
    }

    function holdAcknowledgement() {
      const acknowledgement = deferred<{ client_message_id: string; turn_id: string }>()
      sendChatMessageMock.mockReturnValueOnce(acknowledgement.promise)
      return acknowledgement
    }

    const ack = (id: string) => ({ client_message_id: id, turn_id: id })

    it("from the call until it is accepted", async () => {
      mount()
      const acknowledgement = holdAcknowledgement()
      let send!: Promise<void>

      act(() => { send = app().sendMessage("hi", { clientMessageId: "turn-1" }) })
      expect(app().isSendInFlight).toBe(true)
      await act(async () => {
        acknowledgement.resolve(ack("turn-1"))
        await send
      })

      expect(inFlightChanges()).toEqual([false, true, false])
    })

    it("from the call until it fails, handing the caller the same error", async () => {
      mount()
      const acknowledgement = holdAcknowledgement()
      const rejection = new MessageDeliveryError("Message rejected.", "rejected")
      let outcome: unknown = "pending"

      act(() => {
        void app().sendMessage("hi", { clientMessageId: "turn-1" }).catch((error) => { outcome = error })
      })
      expect(app().isSendInFlight).toBe(true)
      await act(async () => {
        acknowledgement.reject(rejection)
        await Promise.resolve()
      })
      await waitFor(() => expect(outcome).toBe(rejection))

      expect(inFlightChanges()).toEqual([false, true, false])
    })

    it("until the last of two concurrent calls settles", async () => {
      mount()
      const first = holdAcknowledgement()
      const second = holdAcknowledgement()
      let sends: Array<Promise<void>> = []

      act(() => {
        sends = [
          app().sendMessage("one", { clientMessageId: "turn-1" }),
          app().sendMessage("two", { clientMessageId: "turn-2" }),
        ]
      })
      await act(async () => {
        first.resolve(ack("turn-1"))
        await sends[0]
      })
      expect(app().isSendInFlight).toBe(true)
      await act(async () => {
        second.resolve(ack("turn-2"))
        await sends[1]
      })

      expect(inFlightChanges()).toEqual([false, true, false])
    })

    it.each(["accepted", "rejected"] as const)("and still hands the caller its outcome when it is %s after unmount", async (outcome) => {
      const view = mount()
      const acknowledgement = holdAcknowledgement()
      const rejection = new MessageDeliveryError("Message rejected.", "rejected")
      let send!: Promise<void>
      act(() => { send = app().sendMessage("hi", { clientMessageId: "turn-1" }) })

      view.unmount()
      if (outcome === "accepted") {
        acknowledgement.resolve(ack("turn-1"))
        await expect(send).resolves.toBeUndefined()
      } else {
        acknowledgement.reject(rejection)
        await expect(send).rejects.toBe(rejection)
      }
    })
  })

  it("keeps a send in flight from the moment it is called, with no render between setTaskId and the send", async () => {
    vi.useFakeTimers()
    wsHarness.isConnected = false
    render(<AppProvider token="token"><SendProbe /></AppProvider>)
    let failure: unknown
    let delivery!: Promise<void>

    // handleSend sets the new task and starts its first send with no await in
    // between; nothing may render the new task without the send counted.
    act(() => {
      app().setTaskId(77, { navigate: false })
      delivery = app().sendMessage("hi", { targetTaskId: 77 }).catch((error) => { failure = error })
    })

    expect(renders).not.toContainEqual({ taskId: 77, inFlight: false })
    expect(renders[renders.length - 1]).toEqual({ taskId: 77, inFlight: true })

    // No connection opens, so the queued send times out and settles.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_000)
    })
    await delivery
    expect(renders[renders.length - 1]).toEqual({ taskId: 77, inFlight: false })
    expect(failure).toMatchObject({ disposition: "not_sent" })
  })
})

describe("a turn about to start", () => {
  let latestApp: ReturnType<typeof useApp> | null = null
  function TurnProbe() {
    latestApp = useApp()
    return null
  }
  const app = () => {
    if (!latestApp) throw new Error("TurnProbe is not mounted")
    return latestApp
  }
  const receive = (type: string, fields: Partial<TestWebSocketMessage> = {}) => act(() => {
    webSocketOptions.current?.onMessage?.({
      type, timestamp: "2026-11-17T00:00:00Z", task_id: 5, ...fields,
    })
  })
  const showTask = (status: string, stateVersion: number, fields: Record<string, unknown> = {}) => act(() => {
    webSocketOptions.current?.onMessage?.(taskInfoMessage(5, { status, state_version: stateVersion, ...fields }))
  })
  const send = async () => {
    sendChatMessageMock.mockResolvedValueOnce({ client_message_id: "turn-1", turn_id: "turn-1" })
    await act(async () => { await app().sendMessage("hi", { clientMessageId: "turn-1" }) })
  }

  beforeEach(async () => {
    latestApp = null
    webSocketOptions.current = null
    webSocketOptions.all = []
    wsHarness.isConnected = true
    wsHarness.connectionPhase = "connected"
    wsHarness.loginIdentity = "auth:0"
    sendChatMessageMock.mockReset()
    localStorage.clear()
    render(<AppProvider token="token"><TurnProbe /></AppProvider>)
    act(() => app().setTaskId(5, { navigate: false }))
    act(() => webSocketOptions.current?.onConnect?.())
    showTask("completed", 2)
  })

  afterEach(() => {
    cleanup()
    localStorage.clear()
  })

  it("is reported from an accepted send until the task's state moves on", async () => {
    expect(app().isTurnStarting).toBe(false)
    await send()
    expect(app().isTurnStarting).toBe(true)

    // The server shows the finished turn once more before it starts the next.
    showTask("completed", 2)
    expect(app().isTurnStarting).toBe(true)
    showTask("running", 3)
    expect(app().isTurnStarting).toBe(false)
  })

  it.each(["agent_error", "error"])("ends when the server answers the accepted message with %s", async (type) => {
    await send()

    receive(type, { task_id: 6, error_code: "task_busy", message: "busy" })
    expect(app().isTurnStarting).toBe(true)
    receive(type, { error_code: "task_busy", message: "busy" })

    expect(app().isTurnStarting).toBe(false)
  })

  it("ends when the turn fails before anything else shows it", async () => {
    await send()
    receive("task_error", { state_version: 3, status: "failed", message: "failed" })
    expect(app().state.currentTask?.status).toBe("failed")
    expect(app().isTurnStarting).toBe(false)
  })

  it("ends when a task asked to go on fails instead", () => {
    showTask("paused", 3, { control_state: "resume_requested" })
    receive("task_error", { state_version: 4, status: "failed", message: "failed" })
    expect(app().state.currentTask?.status).toBe("failed")
    expect(app().isTurnStarting).toBe(false)
  })

  it("is reported for a task stopped only to take in a message", () => {
    showTask("paused", 3, { control_state: "resume_requested" })
    expect(app().isTurnStarting).toBe(true)

    showTask("paused", 4, { control_state: "paused" })
    expect(app().isTurnStarting).toBe(false)
  })
})

describe("the task state version gate", () => {
  const frame = (
    type: string,
    fields: Partial<TestWebSocketMessage> = {},
  ): TestWebSocketMessage => ({ type, timestamp: "2026-11-17T00:00:00Z", task_id: 5, ...fields })
  const accept = (
    versions: Map<number, { version: number; runId?: string | null; status?: string }>,
    message: TestWebSocketMessage,
  ) => acceptTaskControlVersion(
    message as Parameters<typeof acceptTaskControlVersion>[0],
    extractTaskControlEnvelope(message as Parameters<typeof extractTaskControlEnvelope>[0]),
    versions as Parameters<typeof acceptTaskControlVersion>[2],
  )

  it("the version gate records the status of an accepted versioned frame and keeps it only across the same version", () => {
    const versions = new Map<number, { version: number; runId?: string | null; status?: string }>()

    // A frame with a status records it with its version.
    expect(accept(versions, frame("task_completed", { state_version: 2, status: "completed" }))).toBe(true)
    expect(versions.get(5)).toMatchObject({ version: 2, status: "completed" })

    // A replayed task_info at the same version that reports no status keeps
    // the recorded status. Defensive: a frame carrying a version normally
    // carries its status too, and dropping a known status would only lose
    // information.
    expect(accept(versions, taskInfoMessage(5, { state_version: 2, status: undefined }))).toBe(true)
    expect(versions.get(5)).toMatchObject({ version: 2, status: "completed" })

    // A frame the gate drops as older writes nothing.
    expect(accept(versions, frame("task_error", { state_version: 1, status: "failed" }))).toBe(false)
    expect(versions.get(5)).toMatchObject({ version: 2, status: "completed" })

    // A same-version frame of another run does not inherit the status either.
    expect(accept(versions, frame("task_started", { state_version: 2, run_id: "r2" }))).toBe(true)
    expect(versions.get(5)).toMatchObject({ version: 2, runId: "r2" })
    expect(versions.get(5)?.status).toBeUndefined()

    // A newer frame that reports no status does not inherit the older one.
    expect(accept(versions, frame("task_resumed", { state_version: 3 }))).toBe(true)
    expect(versions.get(5)?.version).toBe(3)
    expect(versions.get(5)?.status).toBeUndefined()

    // An unversioned error frame writes nothing, even with a status.
    expect(accept(versions, frame("agent_error", { status: "failed" }))).toBe(true)
    expect(versions.get(5)?.version).toBe(3)
    expect(versions.get(5)?.status).toBeUndefined()
  })
})

describe("session message queue", () => {
  const TASK = 7
  const CAPABILITIES = ["heartbeat", "conversation_attached", "delivery_new_turn"]
  type Status = "pending" | "running" | "completed" | "failed" | "paused" | "waiting_for_user"
  const socket = () => webSocketOptions.current
  const push = (message: TestWebSocketMessage) => act(async () => { socket()?.onMessage?.(message) })

  // The task row and what the Session server does with a chat frame. A frame
  // appended to a finished task only reserves a start: the row stays as it was
  // until the task process takes the start up, and a frame arriving before then
  // is refused as busy. The row's state reaches the page as frames or snapshots.
  const makeServer = (initial: { status: Status; version: number }) => {
    const server = {
      ...initial,
      startPending: false,
      windDown: false,
      deferAnswers: false,
      ackGate: null as null | ReturnType<typeof deferred<void>>,
      refuseHead: null as null | (() => Error),
      refuseDirect: null as null | (() => Error),
      accepted: new Set<string>(),
      frame(type: string, extra: Partial<TestWebSocketMessage> = {}): TestWebSocketMessage {
        return {
          type, timestamp: "2026-11-17T00:00:00Z", task_id: TASK, state_version: server.version,
          status: server.status, task: { id: TASK, status: server.status }, ...extra,
        }
      },
      snapshot: () => server.frame("task_stream_snapshot"),
      handover() { server.startPending = false; server.status = "running"; server.version += 1 },
      end(status: Status = "completed") {
        server.status = status
        server.version += 1
        return server.frame(status === "paused" ? "task_paused" : "task_completed")
      },
      ask() {
        server.status = "waiting_for_user"
        server.version += 1
        return taskInfoMessage(TASK, { status: server.status, state_version: server.version })
      },
      chat: async (...args: unknown[]) => {
        const id = args[3] as string
        const declared = args[7] === "new_turn"
        await server.ackGate?.promise
        // A message the server already took is acknowledged again, unchanged.
        if (server.accepted.has(id)) return { client_message_id: id, turn_id: id }
        if (declared && server.refuseHead) throw server.refuseHead()
        if (!declared && server.refuseDirect) throw server.refuseDirect()
        const refuse = (code: "task_busy" | "interaction_response_required") =>
          new MessageDeliveryError("refused", "rejected", { errorCode: code })
        if (server.status === "waiting_for_user") {
          if (declared) throw refuse("interaction_response_required")
          if (!server.deferAnswers) { server.status = "running"; server.version += 1 }
        } else if (server.startPending || server.windDown || server.status === "running") {
          throw refuse("task_busy")
        } else {
          server.startPending = true
        }
        server.accepted.add(id)
        return { client_message_id: id, turn_id: id }
      },
    }
    return server
  }

  const tree = (identity = "session-one") => (
    <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(identity), { messageQueue: "enabled" })}>
      <SessionControlsProbe />
    </AppProvider>
  )
  const connect = async (capabilities: readonly string[] = CAPABILITIES) => {
    act(() => socket()?.onConnect?.())
    act(() => socket()?.onConnectionCapabilities?.(capabilities))
    await push({ type: "conversation_attached", timestamp: "2026-11-17T00:00:00Z", data: { type: "conversation_attached" } })
  }
  const mount = async (initial: { status: Status; version: number } = { status: "completed", version: 2 }) => {
    const server = makeServer(initial)
    sendChatMessageMock.mockImplementation(server.chat)
    const view = render(tree())
    await connect()
    await push(taskInfoMessage(TASK, { status: initial.status, state_version: initial.version }))
    return { server, view }
  }
  const submit = (text: string) => act(async () => {
    const id = `id-${text}`
    const send = () => getSessionControls().sendMessage(text, { clientMessageId: id })
    return getSessionControls().messageQueue!.submit(text, { hasFiles: false, clientMessageId: id }, send)
      .then(outcome => outcome, (error: unknown) => error)
  })
  const queue = () => getSessionControls().messageQueue!.state
  const phase = () => queue().phase
  const sent = () => sendChatMessageMock.mock.calls.map(call => [call[0], call[7] ?? null])
  const toasts = () => vi.mocked(toast.error).mock.calls.map(call => call[0])
  // A queued head the task has not yet taken: A is sent, B waits behind it.
  const startedTurnWithWaitingB = async () => {
    const mounted = await mount()
    await submit("A")
    await submit("B")
    return mounted
  }

  beforeEach(() => {
    webSocketOptions.current = null
    webSocketOptions.all = []
    sessionControls = null
    wsHarness.isConnected = true
    wsHarness.connectionPhase = "connected"
    sendRawMessageMock.mockReset()
    sendRawMessageMock.mockReturnValue("sent")
    sendChatMessageMock.mockReset()
    vi.mocked(toast.error).mockClear()
    localStorage.clear()
  })
  afterEach(() => {
    cleanup()
    localStorage.clear()
  })

  it("queue scripts follow the frame order the Session server produces: consecutive messages", async () => {
    const { server } = await mount()
    expect(await submit("A")).toBe("sent")
    expect(await submit("B")).toBe("queued")
    expect(await submit("C")).toBe("queued")
    expect(phase()).toMatchObject({ kind: "waiting", since: 2 })

    // The start has not been taken up yet: the retry is refused and unseen.
    await push(server.snapshot())
    expect(sent()).toEqual([["A", null], ["B", "new_turn"]])
    expect(phase()).toMatchObject({ kind: "waiting", since: 2 })

    server.handover()
    await push(server.snapshot())
    await push(server.end())
    expect(sent().slice(2)).toEqual([["B", "new_turn"]])
    expect(queue().items.map(item => item.text)).toEqual(["C"])

    server.handover()
    await push(server.snapshot())
    await push(server.end())
    server.handover()
    await push(server.snapshot())
    await push(server.end())
    expect(sent().slice(3)).toEqual([["C", "new_turn"]])
    expect(queue()).toMatchObject({ items: [], phase: { kind: "idle" } })
    expect(toasts()).toEqual([])
  })

  it("queue scripts follow the frame order the Session server produces: a start that was never taken up", async () => {
    const { server } = await startedTurnWithWaitingB()
    server.startPending = false
    for (let snapshots = 0; snapshots < 3; snapshots += 1) await push(server.snapshot())
    // The row never changed, so the first snapshot sends B and the server takes it.
    expect(sent()).toEqual([["A", null], ["B", "new_turn"]])
    expect(queue().items).toEqual([])
    expect(toasts()).toEqual([])
  })

  it("queue scripts follow the frame order the Session server produces: a refusal while an answered turn winds down", async () => {
    // The turn that resumed after the visitor's inline answer runs in the web
    // process, which still refuses new messages for a moment after the turn's
    // end frame.
    const { server } = await startedTurnWithWaitingB()
    server.handover()
    await push(server.ask())
    await submit("X")
    await push(server.frame("task_resumed"))
    server.windDown = true
    await push(server.end())
    expect(sent().at(-1)).toEqual(["B", "new_turn"])
    expect(phase()).toMatchObject({ kind: "waiting" })
    expect(toasts()).toEqual([])

    server.windDown = false
    await push(server.snapshot())
    expect(sent().filter(([text]) => text === "B")).toHaveLength(2)
    expect(queue().items).toEqual([])
  })

  it("queue scripts follow the frame order the Session server produces: a question answered inline", async () => {
    const { server } = await startedTurnWithWaitingB()
    server.handover()
    await push(server.snapshot())
    await push(server.ask())
    expect(sent()).toEqual([["A", null]])
    expect(isAwaitingAnswer(queue())).toBe(true)

    // The visitor answers: sent as a plain message the server takes as the answer.
    expect(await submit("X")).toBe("sent")
    expect(sent().at(-1)).toEqual(["X", null])
    await push(server.frame("task_resumed"))
    expect(isAwaitingAnswer(queue())).toBe(false)
    expect(sent()).toHaveLength(2)

    await push(server.end())
    expect(sent().at(-1)).toEqual(["B", "new_turn"])
  })

  it("queue scripts follow the frame order the Session server produces: a question answered later", async () => {
    const { server } = await startedTurnWithWaitingB()
    server.handover()
    await push(server.ask())
    server.deferAnswers = true
    await submit("X")
    // The answer is accepted but the row does not move: nothing goes out, and
    // an unversioned error frame does not read as the turn ending.
    await push({ type: "agent_error", timestamp: "2026-11-17T00:00:01Z", task_id: TASK, message: "late" })
    for (let snapshots = 0; snapshots < 3; snapshots += 1) await push(server.snapshot())
    expect(sent()).toEqual([["A", null], ["X", null]])
    expect(isAwaitingAnswer(queue())).toBe(false)

    server.deferAnswers = false
    server.status = "running"
    server.version += 1
    await push(server.snapshot())
    await push(server.end())
    expect(sent().at(-1)).toEqual(["B", "new_turn"])
  })

  it.each([
    ["no one has answered", false],
    ["the answer is still on its way", true],
  ])("queue scripts follow the frame order the Session server produces: continuing while a question waits and %s", async (_name, answered) => {
    const { server } = await startedTurnWithWaitingB()
    server.handover()
    await push(server.end("failed"))
    expect(phase()).toMatchObject({ kind: "held", reason: "turn_failed" })
    await push(server.ask())
    if (answered) {
      server.deferAnswers = true
      await submit("X")
    }
    await act(async () => getSessionControls().messageQueue!.continueSending())
    // The server refuses the head until the question is answered; no alert.
    expect(sent().filter(([, delivery]) => delivery).length).toBe(1)
    expect(phase()).toMatchObject({ kind: "waiting", answerRequired: true })
    expect(isAwaitingAnswer(queue())).toBe(true)
    expect(toasts()).toEqual([])

    if (!answered) {
      await submit("X")
      await push(server.frame("task_resumed"))
    } else {
      server.deferAnswers = false
      server.status = "running"
      server.version += 1
      await push(server.snapshot())
    }
    expect(isAwaitingAnswer(queue())).toBe(false)
    await push(server.end())
    expect(sent().at(-1)).toEqual(["B", "new_turn"])
    expect(sent().filter(([text]) => text === "B").length).toBe(2)
  })

  it.each([
    ["a failed turn", (server: ReturnType<typeof makeServer>) => server.end("failed"), "turn_failed"],
    ["a paused turn", (server: ReturnType<typeof makeServer>) => server.end("paused"), "turn_paused"],
    ["an interrupted turn", (server: ReturnType<typeof makeServer>) => {
      server.status = "failed"
      server.version += 1
      return server.frame("task_error", { code: "external_turn_interrupted" } as Partial<TestWebSocketMessage>)
    }, "turn_failed"],
    ["a turn that ended without a frame", (server: ReturnType<typeof makeServer>) => {
      server.status = "failed"
      server.version += 1
      return server.snapshot()
    }, "turn_failed"],
  ])("queue scripts follow the frame order the Session server produces: %s holds the queue", async (_name, end, reason) => {
    const { server } = await startedTurnWithWaitingB()
    server.handover()
    await push(end(server))
    await push(server.snapshot())
    expect(phase()).toEqual({ kind: "held", reason })
    expect(sent()).toEqual([["A", null]])

    await submit("D")
    expect(queue().items.map(item => item.text)).toEqual(["B", "D"])
    await act(async () => getSessionControls().messageQueue!.continueSending())
    expect(sent().at(-1)).toEqual(["B", "new_turn"])
  })

  it("queue scripts follow the frame order the Session server produces: the end frame before the acknowledgement", async () => {
    const { server } = await mount()
    server.ackGate = deferred<void>()
    const first = submit("A")
    await act(async () => {})
    expect(await submit("B")).toBe("queued")
    // The turn fails and says so before the server's answer to A arrives.
    server.status = "failed"
    server.version += 1
    await push(server.frame("task_completed"))
    server.ackGate.resolve()
    await first
    expect(phase()).toEqual({ kind: "held", reason: "turn_failed" })
    expect(sent()).toEqual([["A", null]])
  })

  it("holds a message queued behind a direct send that then fails, until the visitor continues", async () => {
    const { server } = await mount()
    server.ackGate = deferred<void>()
    server.refuseDirect = () => new MessageDeliveryError("lost", "outcome_unknown", { errorCode: "message_outcome_unknown" })
    // A send that does not go through the queue, as a spoken message does.
    let direct!: Promise<unknown>
    act(() => { direct = getSessionControls().sendMessage("D", { clientMessageId: "id-D" }, []).catch((error: unknown) => error) })
    await act(async () => {})
    expect(await submit("B")).toBe("queued")

    await act(async () => server.ackGate!.resolve())
    expect(await direct).toMatchObject({ disposition: "outcome_unknown" })
    expect(sent()).toEqual([["D", null]])
    expect(phase()).toEqual({ kind: "held", reason: "earlier_send_failed" })
    expect(queue().items.map(entry => `${entry.text}:${entry.status}`)).toEqual(["B:waiting"])
    expect(toasts()).toEqual([])

    server.refuseDirect = null
    await act(async () => getSessionControls().messageQueue!.continueSending())
    expect(sent()).toEqual([["D", null], ["B", "new_turn"]])
  })

  it("leaves a direct send refused as busy out of the queue and still sends the message queued behind it", async () => {
    const { server } = await mount()
    server.ackGate = deferred<void>()
    server.refuseDirect = () => new MessageDeliveryError("refused", "rejected", { errorCode: "task_busy" })
    // A send that does not go through the queue, as a spoken message does.
    let direct!: Promise<unknown>
    act(() => { direct = getSessionControls().sendMessage("D", { clientMessageId: "id-D" }, []).catch((error: unknown) => error) })
    await act(async () => {})
    expect(await submit("B")).toBe("queued")

    await act(async () => server.ackGate!.resolve())
    expect(await direct).toMatchObject({ disposition: "rejected", errorCode: "task_busy" })
    await waitFor(() => expect(sent()).toEqual([["D", null], ["B", "new_turn"]]))
    expect(queue().items).toEqual([])
    expect(phase()).toMatchObject({ kind: "waiting" })
    expect(toasts()).toEqual([])
  })

  it("puts a direct send refused as busy back in submission order, without holding, while a later message is queued", async () => {
    const { server } = await mount()
    server.ackGate = deferred<void>()
    const first = submit("A")
    await act(async () => {})
    expect(await submit("B")).toBe("queued")
    server.status = "running"
    await act(async () => server.ackGate!.resolve())
    expect(await first).toBe("queued")
    expect(queue().items.map(entry => entry.text)).toEqual(["A", "B"])
    expect(phase()).toMatchObject({ kind: "waiting" })
    expect(toasts()).toEqual([])
  })

  describe("a refused or failed send of the head", () => {
    const refusal = (disposition: "not_sent" | "rejected" | "outcome_unknown", errorCode: ClientErrorCode | null, retryWithNewId = false) =>
      () => new MessageDeliveryError("refused", disposition, { errorCode, retryWithNewId })
    it.each([
      ["busy", refusal("rejected", "task_busy"), "waiting", false],
      ["still processing on another connection", refusal("outcome_unknown", "message_acceptance_pending"), "waiting", false],
      ["not sent", refusal("not_sent", null), "waiting", false],
      ["id unusable", refusal("rejected", "message_not_accepted", true), "held", true],
      ["task unavailable", refusal("rejected", "task_unavailable"), "held", true],
      ["outcome unknown", refusal("outcome_unknown", null), "held", true],
      ["not a delivery error", () => new Error("boom"), "held", true],
    ])("lands in its own outcome: %s", async (_name, error, expected, alert) => {
      const { server } = await startedTurnWithWaitingB()
      server.handover()
      server.refuseHead = error
      await push(server.end())
      expect(phase().kind).toBe(expected)
      expect(toasts()).toEqual(alert ? ["messageQueue.held.sendFailed"] : [])
      expect(queue().items[0].status).toBe(alert ? "failed" : "waiting")
      if (_name === "id unusable") expect(queue().items[0].clientMessageId).not.toBe("id-B")
      else expect(queue().items[0].clientMessageId).toBe("id-B")
      if (!alert) {
        // Another turn now runs: snapshots at one version neither send again
        // nor alert while the queue waits it out.
        const before = sent().length
        server.handover()
        for (let snapshots = 0; snapshots < 20; snapshots += 1) await push(server.snapshot())
        expect(sent()).toHaveLength(before)
        expect(toasts()).toEqual([])
        expect(queue().items.map(item => item.status)).toEqual(["waiting"])
      }
    })
  })

  it("the queue is dropped and never sent into another conversation", async () => {
    await startedTurnWithWaitingB()
    const callsBefore = sendChatMessageMock.mock.calls.length
    const reset = getSessionControls().startNewConversation()
    await act(async () => {
      socket()?.onMessage?.({ type: "conversation_reset", timestamp: "2026-11-17T00:00:03Z", data: {} })
      await reset
    })
    expect(queue()).toMatchObject({ items: [], phase: { kind: "idle" } })
    expect(sendChatMessageMock.mock.calls).toHaveLength(callsBefore)
  })

  it("the queue survives what does not end the conversation", async () => {
    const { view } = await startedTurnWithWaitingB()
    // A replaced connection of the same conversation, whose server still takes new turns.
    view.rerender(tree("session-two"))
    await connect()
    expect(queue().items.map(item => item.text)).toEqual(["B"])
    expect(phase().kind).toBe("waiting")
  })

  it("holds the queue as failed, once, when a new connection's server stops taking new turns", async () => {
    const { server, view } = await startedTurnWithWaitingB()
    expect(getSessionControls().newTurnDelivery).toBe("supported")
    view.rerender(tree("session-two"))
    await connect(["heartbeat", "conversation_attached"])
    expect(getSessionControls().newTurnDelivery).toBe("unsupported")
    expect(queue().items.map(item => item.status)).toEqual(["failed"])
    expect(phase()).toEqual({ kind: "held", reason: "send_failed" })
    expect(toasts()).toEqual(["messageQueue.supportLost"])

    // Nothing is sent, the visitor's own sends go out as before, and continue does nothing.
    await act(async () => getSessionControls().messageQueue!.continueSending())
    server.handover()
    await push(server.end())
    expect(sent()).toEqual([["A", null]])
    expect(await submit("N")).toBe("sent")
    expect(sent().at(-1)).toEqual(["N", null])
  })

  describe("what a submit does while a message has not finished", () => {
    const submitWithFiles = (text: string, hasFiles: boolean) => act(async () => {
      const id = `id-${text}`
      const send = () => getSessionControls().sendMessage(text, { clientMessageId: id })
      return getSessionControls().messageQueue!.submit(text, { hasFiles, clientMessageId: id }, send)
        .then(outcome => outcome, (error: unknown) => error)
    })

    it.each([
      ["a message behind a running turn is held", { status: "completed" as const, version: 2 }, async () => {
        await submit("A")
        expect(await submit("B")).toBe("queued")
        return { items: 1, alerts: [] }
      }],
      ["a sixth message is refused", { status: "completed" as const, version: 2 }, async () => {
        await submit("A")
        for (const text of ["B", "C", "D", "E", "F"]) expect(await submit(text)).toBe("queued")
        expect(await submit("G")).toMatchObject({ notificationHandled: true })
        return { items: 5, alerts: ['messageQueue.full:{"count":5}'] }
      }],
      ["a message with files is not held", { status: "completed" as const, version: 2 }, async () => {
        await submit("A")
        expect(await submitWithFiles("B", true)).toMatchObject({ notificationHandled: true })
        return { items: 0, alerts: ["messageQueue.filesNotQueued"] }
      }],
      ["a direct send refused as busy joins the queue", { status: "running" as const, version: 3 }, async () => {
        expect(await submit("A")).toBe("queued")
        return { items: 1, alerts: [] }
      }],
      ["a direct send with files refused as busy is not held", { status: "running" as const, version: 3 }, async () => {
        expect(await submitWithFiles("A", true)).toMatchObject({ notificationHandled: true })
        return { items: 0, alerts: ["messageQueue.filesNotQueued"] }
      }],
    ])("%s", async (_name, initial, run) => {
      await mount(initial)
      const expected = await run()
      expect(queue().items).toHaveLength(expected.items)
      expect(toasts()).toEqual(expected.alerts)
    })

    it("a direct send refused as busy is not held once the queue is full", async () => {
      const { server } = await startedTurnWithWaitingB()
      for (const text of ["C", "D", "E", "F"]) await submit(text)
      server.handover()
      await push(server.ask())
      // Another tab answered; this page has not heard yet and sends its own answer.
      server.status = "running"
      expect(await submit("X")).toMatchObject({ notificationHandled: true })
      expect(queue().items).toHaveLength(5)
      expect(toasts()).toEqual(['messageQueue.full:{"count":5}'])
    })

    it("a direct send refused as busy is not held when the connection stops taking new turns during the send", async () => {
      const { server } = await mount({ status: "running", version: 3 })
      server.ackGate = deferred<void>()
      const first = submit("A")
      await act(async () => {})
      act(() => socket()?.onConnectionCapabilities?.(["heartbeat", "conversation_attached"]))
      server.ackGate.resolve()
      expect(await first).toMatchObject({ disposition: "rejected", errorCode: "task_busy" })
      expect(queue().items).toEqual([])
      expect(toasts()).toEqual([])
    })

    it("a direct send refused for any other reason throws as it is and is not held", async () => {
      const { server } = await mount()
      server.refuseDirect = () => new MessageDeliveryError("gone", "rejected", { errorCode: "task_unavailable" })
      expect(await submit("A")).toMatchObject({ errorCode: "task_unavailable", disposition: "rejected" })
      expect(queue()).toMatchObject({ items: [], phase: { kind: "idle" } })
      expect(toasts()).toEqual([])
    })
  })

  describe("the queue is inert unless the page, the transport and the server all offer it", () => {
    const WITHOUT_NEW_TURNS = ["heartbeat", "conversation_attached"]
    it.each([
      ["the page does not ask", undefined],
      ["the page switches it off", { messageQueue: "disabled" as const }],
    ])("%s", async (_name, capabilities) => {
      render(
        <AppProvider token="token" transport={makeSessionTransport(makeSessionConnection(), capabilities)}>
          <SessionControlsProbe />
        </AppProvider>,
      )
      await connect()
      expect(getSessionControls().messageQueue).toBeNull()
    })

    it("a transport without a Session ignores the page's request", () => {
      render(
        <AppProvider token="token" transport={{ capabilities: { messageQueue: "enabled" } }}>
          <SessionControlsProbe />
        </AppProvider>,
      )
      expect(getSessionControls().messageQueue).toBeNull()
    })

    it.each([
      ["the server does not declare new turns", WITHOUT_NEW_TURNS],
      ["the server's capabilities have not arrived", null],
    ])("sends as before when %s", async (_name, frames) => {
      const server = makeServer({ status: "running", version: 3 })
      sendChatMessageMock.mockImplementation(server.chat)
      render(tree())
      if (frames) await connect(frames)
      else {
        act(() => socket()?.onConnect?.())
        await push({ type: "conversation_attached", timestamp: "2026-11-17T00:00:00Z", data: { type: "conversation_attached" } })
      }
      await push(taskInfoMessage(TASK, { status: "running", state_version: 3 }))
      // The refusal reaches the caller as it is: nothing is held or alerted.
      expect(await submit("A")).toMatchObject({ disposition: "rejected", errorCode: "task_busy" })
      expect(sent()).toEqual([["A", null]])
      expect(queue().items).toEqual([])
      expect(toasts()).toEqual([])
      server.handover()
      await push(server.snapshot())
      await push(server.end())
      expect(sent()).toEqual([["A", null]])
    })
  })

  describe("the head waits for every send check", () => {
    // B is the head and its turn has ended, but something still holds it back.
    const onceHeld = async (hold: (server: ReturnType<typeof makeServer>) => Promise<void> | void) => {
      const { server, view } = await startedTurnWithWaitingB()
      server.handover()
      await hold(server)
      await push(server.end())
      return { server, view }
    }
    const headSends = () => sent().filter(([text]) => text === "B")

    it("another delivery is in flight", async () => {
      let release!: () => void
      const { server } = await onceHeld(async current => {
        current.ackGate = deferred<void>()
        release = () => current.ackGate!.resolve()
        void getSessionControls().sendMessage("Z", { clientMessageId: "id-Z" }).catch(() => undefined)
        await act(async () => {})
      })
      expect(phase()).toEqual({ kind: "ready" })
      expect(headSends()).toHaveLength(0)
      await act(async () => release())
      expect(headSends()).toHaveLength(1)
      expect(server.accepted.has("id-Z")).toBe(true)
    })

    it("the new connection has not announced attach completion", async () => {
      const { server, view } = await startedTurnWithWaitingB()
      server.handover()
      view.rerender(tree("session-two"))
      act(() => socket()?.onConnect?.())
      expect(getSessionControls().sessionConversationState).toBe("bound")
      await push(server.end())
      expect(phase()).toEqual({ kind: "ready" })
      expect(headSends()).toHaveLength(0)
      await connect()
      expect(headSends()).toHaveLength(1)
    })

    it("the conversation is no longer bound", async () => {
      let release!: () => void
      const { server } = await onceHeld(async current => {
        current.ackGate = deferred<void>()
        release = () => current.ackGate!.resolve()
        void getSessionControls().sendMessage("Z", { clientMessageId: "id-Z" }).catch(() => undefined)
        await act(async () => {})
      })
      await push({ type: "conversation_reload_required", timestamp: "2026-11-17T00:00:02Z", task_id: TASK })
      expect(getSessionControls().sessionConversationState).toBe("reload_required")
      await act(async () => release())
      expect(headSends()).toHaveLength(0)
      expect(server.accepted.has("id-B")).toBe(false)
      // Nothing was attempted: the head is still ready and untouched.
      expect(phase()).toEqual({ kind: "ready" })
      expect(queue().items.map(item => item.status)).toEqual(["waiting"])
      expect(toasts()).toEqual([])
    })
  })

  describe("a head in flight when the connection changes", () => {
    it("is sent again on the new connection as the same declared message", async () => {
      const { server, view } = await startedTurnWithWaitingB()
      server.handover()
      sendChatMessageMock.mockImplementationOnce(async () => {
        throw new MessageDeliveryError("lost", "outcome_unknown", { connectionLost: true })
      })
      await push(server.end())
      expect(headCalls()).toHaveLength(1)
      view.rerender(tree("session-two"))
      act(() => socket()?.onConnect?.())
      await connect()
      expect(headCalls()).toHaveLength(2)
      expect(headCalls().map(call => [call[3], call[7]])).toEqual([["id-B", "new_turn"], ["id-B", "new_turn"]])
      expect(queue().items).toEqual([])
      expect(phase()).toMatchObject({ kind: "waiting" })
      expect(toasts()).toEqual([])
    })

    it("is dropped on acknowledgement when the new server stops taking new turns, and sent again as the same message once it does", async () => {
      const { server, view } = await startedTurnWithWaitingB()
      server.handover()
      server.ackGate = deferred<void>()
      await push(server.end())
      expect(queue().items.map(item => item.status)).toEqual(["sending"])

      view.rerender(tree("session-two"))
      await connect(["heartbeat", "conversation_attached"])
      expect(queue().items.map(item => item.status)).toEqual(["failed"])
      expect(toasts()).toEqual(["messageQueue.supportLost"])
      await act(async () => server.ackGate!.resolve())
      // The late acknowledgement is not applied.
      expect(queue().items.map(item => [item.clientMessageId, item.status])).toEqual([["id-B", "failed"]])
      expect(toasts()).toEqual(["messageQueue.supportLost"])

      view.rerender(tree("session-three"))
      await connect()
      await act(async () => getSessionControls().messageQueue!.continueSending())
      expect(headCalls().map(call => [call[3], call[7]])).toEqual([["id-B", "new_turn"], ["id-B", "new_turn"]])
      expect(queue().items).toEqual([])
      expect(phase()).toMatchObject({ kind: "waiting" })
    })
    const headCalls = () => sendChatMessageMock.mock.calls.filter(call => call[0] === "B")
  })

  it("holds a message sent after the one that created the task", async () => {
    const server = makeServer({ status: "completed", version: 0 })
    sendChatMessageMock.mockImplementation(server.chat)
    render(tree())
    await connect()
    expect(await submit("A")).toBe("sent")
    // The server created the task and announced it after acknowledging A.
    server.startPending = false
    server.status = "pending"
    server.version = 1
    expect(phase()).toMatchObject({ kind: "waiting", since: undefined })
    await push(taskInfoMessage(TASK, { status: "pending", state_version: 1 }))
    expect(phase()).toMatchObject({ kind: "waiting", since: undefined })
    expect(await submit("B")).toBe("queued")
    expect(sent()).toEqual([["A", null]])

    server.status = "running"
    server.version = 2
    await push(server.snapshot())
    await push(server.end())
    expect(sent()).toEqual([["A", null], ["B", "new_turn"]])
    expect(queue().items).toEqual([])
  })

  it("an unchanged observation leaves the queue's state object alone", async () => {
    const { server } = await startedTurnWithWaitingB()
    server.handover()
    await push(server.snapshot())
    const before = queue()
    await push(server.snapshot())
    expect(queue()).toBe(before)
  })

  describe("sending a queued message into the turn in progress", () => {
    const NOW_CAPABILITIES = [...CAPABILITIES, "delivery_send_now"]
    const refusal = (code: ClientErrorCode, retryWithNewId = false) =>
      new MessageDeliveryError("refused", "rejected", { errorCode: code, retryWithNewId })
    const lost = () => new MessageDeliveryError("lost", "outcome_unknown", { connectionLost: true })
    const liveFrames = () => sendChatMessageMock.mock.calls.filter(call => call[7] === "send_now").map(call => call[3])
    const newTurnFrames = () => sendChatMessageMock.mock.calls.filter(call => call[7] === "new_turn").map(call => [call[0], call[3]])
    const sendNow = (id: string) => act(async () => getSessionControls().messageQueue!.sendNow(id))
    const echo = (id: string) => push({
      type: "trace_event", task_id: TASK, timestamp: "2026-11-17T00:00:02Z",
      data: { event_id: `echo-${id}`, event_type: "user_message", data: { message: id, turn_id: id } },
    })
    // The socket layer nests the server's own fields of a frame it has no
    // shape for inside `data`; the provider is fed what that layer produces.
    const returned = (id: string, reason: string, taskId = TASK) => push({
      type: "live_input_returned", task_id: taskId, timestamp: "2026-11-17T00:00:02Z", data: { turn_id: id, reason },
    } as TestWebSocketMessage)
    // In steps, because a retry is scheduled by an effect that runs once the
    // step's updates have been applied.
    const advance = async (ms: number) => {
      for (let left = ms; left > 0; left -= 1000) await act(async () => { await vi.advanceTimersByTimeAsync(Math.min(left, 1000)) })
    }
    const insert = (id: string) => queue().items.find(entry => entry.clientMessageId === id)?.insert

    // A running turn with A and B queued behind it. `live.reply` answers each
    // request into the turn: it may refuse, wait or return.
    const startRunning = async (capabilities: readonly string[] = NOW_CAPABILITIES) => {
      const server = makeServer({ status: "running", version: 3 })
      const live = {
        attempts: 0, active: 0, mostActive: 0,
        // When set, the acknowledgement says the message is already in the
        // conversation.
        applied: false,
        reply: (async () => undefined) as (id: string, attempt: number) => Promise<void>,
      }
      sendChatMessageMock.mockImplementation(async (...args: unknown[]) => {
        if (args[7] !== "send_now") return server.chat(...args)
        live.attempts += 1
        live.active += 1
        live.mostActive = Math.max(live.mostActive, live.active)
        try {
          await live.reply(args[3] as string, live.attempts)
          return { client_message_id: args[3], turn_id: args[3], ...(live.applied ? { live_input: "applied" } : {}) }
        } finally {
          live.active -= 1
        }
      })
      const view = render(tree())
      await connect(capabilities)
      await push(taskInfoMessage(TASK, { status: "running", state_version: 3 }))
      expect(await submit("A")).toBe("queued")
      expect(await submit("B")).toBe("queued")
      return { server, live, view }
    }
    const statuses = () => queue().items.map(entry => `${entry.text}:${entry.status}${entry.next ? ":next" : ""}`)

    beforeEach(() => { vi.useFakeTimers() })
    afterEach(() => { vi.useRealTimers() })

    it.each([
      ["only a heartbeat", ["heartbeat"], false],
      ["attach completion", ["heartbeat", "conversation_attached"], false],
      ["new turns", CAPABILITIES, true],
    ])("hides send-now and never sends it without the capability [%s]", async (_name, capabilities, holdsMessages) => {
      const server = makeServer({ status: "running", version: 3 })
      sendChatMessageMock.mockImplementation(server.chat)
      render(tree())
      await connect(capabilities)
      await push(taskInfoMessage(TASK, { status: "running", state_version: 3 }))
      if (holdsMessages) {
        expect(await submit("A")).toBe("queued")
        expect(queue().items).toHaveLength(1)
      }
      expect(getSessionControls().sendNowDelivery).toBe("unsupported")
      const before = queue()
      await sendNow("id-A")
      expect(queue()).toBe(before)
      expect(liveFrames()).toEqual([])
    })

    it("sends the message first, once, without a bubble of its own", async () => {
      await startRunning()
      await sendNow("id-B")
      await sendNow("id-B")
      expect(liveFrames()).toEqual(["id-B"])
      expect(statuses()).toEqual(["B:inserting", "A:waiting"])
      expect(getSessionControls().state.messages).toEqual([])
      await echo("id-B")
      expect(statuses()).toEqual(["A:waiting"])
    })

    it("does not send into a turn that waits on an answer", async () => {
      const { server } = await startRunning()
      await push(server.ask())
      await sendNow("id-A")
      expect(liveFrames()).toEqual([])
      expect(statuses()).toEqual(["A:waiting", "B:waiting"])
    })

    it.each([
      ["no run", () => refusal("live_input_not_running"), ["A:waiting:next", "B:waiting"], null],
      ["a pending question", () => refusal("interaction_response_required"), ["A:waiting:next", "B:waiting"], null],
      ["unavailable", () => refusal("live_input_unavailable"), ["A:failed", "B:waiting"], "messageQueue.held.sendFailed"],
      ["outcome unknown", () => refusal("live_input_outcome_unknown"), ["A:failed", "B:waiting"], "clientErrors.liveInputOutcomeUnknown"],
      ["an unusable id", () => refusal("message_id_conflict", true), ["A:failed", "B:waiting"], "messageQueue.held.sendFailed"],
      ["not sent", () => new MessageDeliveryError("no", "not_sent", {}), ["A:waiting", "B:waiting"], null],
    ])("a refusal for %s lands in its own outcome", async (_name, error, expected, alert) => {
      const { live } = await startRunning()
      live.reply = async () => { throw error() }
      await sendNow("id-A")
      expect(statuses()).toEqual(expected)
      expect(toasts()).toEqual(alert ? [alert] : [])
      if (alert) expect(phase().kind).toBe("held")
    })

    it.each([
      ["has", true],
      ["lacks", false],
    ])("waits for the new connection's capabilities before sending again [the new connection %s send-now]", async (_name, has) => {
      const { live, view } = await startRunning()
      live.reply = async () => { throw lost() }
      await sendNow("id-A")
      live.reply = async () => undefined
      view.rerender(tree("session-two"))
      act(() => socket()?.onConnect?.())
      expect(liveFrames()).toEqual(["id-A"])
      await connect(has ? NOW_CAPABILITIES : CAPABILITIES)
      if (has) {
        expect(liveFrames()).toEqual(["id-A", "id-A"])
        expect(statuses()[0]).toBe("A:inserting")
        expect(insert("id-A")).toMatchObject({ connection: "session-two", confirmed: true })
      } else {
        expect(liveFrames()).toEqual(["id-A"])
        expect(statuses()).toEqual(["A:failed", "B:waiting"])
        expect(phase()).toEqual({ kind: "held", reason: "send_now_unknown" })
        expect(toasts()).toEqual(["clientErrors.liveInputOutcomeUnknown"])
      }
    })

    it.each([
      ["run_ended", "waiting"], ["run_ended", "ready"], ["run_ended", "held"],
      ["not_applied", "waiting"], ["not_applied", "ready"], ["not_applied", "held"],
    ])("a returned message goes first [%s %s]", async (reason, when) => {
      const { server } = await startRunning()
      await sendNow("id-A")
      if (when !== "waiting") await push(server.end(when === "held" ? "failed" : "completed"))
      await returned("id-A", reason)
      // A ready queue sends the head at once, so only the other two phases
      // still show it first in the list.
      const head = queue().items[0]
      if (when !== "ready") expect(head).toMatchObject({ text: "A", status: "waiting", next: true, seq: 0 })
      if (when === "waiting") await push(server.end())
      if (when === "held") await act(async () => getSessionControls().messageQueue!.continueSending())
      const [first] = newTurnFrames()
      expect(first[0]).toBe("A")
      if (reason === "not_applied") expect(first[1]).not.toBe("id-A")
      else expect(first[1]).toBe("id-A")
      if (when !== "ready") expect(first[1]).toBe(head.clientMessageId)
    })

    it("sends no queued message as a new turn while a send-now acknowledgement is pending", async () => {
      const { server, live } = await startRunning()
      // A could not join this turn and now goes out first on the next one, so
      // the head is a waiting message and only the pending acknowledgement
      // keeps it from going out when the turn ends.
      live.reply = async () => { throw refusal("live_input_not_running") }
      await sendNow("id-A")
      const ack = deferred<void>()
      live.reply = () => ack.promise
      await sendNow("id-B")
      expect(statuses()).toEqual(["A:waiting:next", "B:inserting"])
      await push(server.end())
      await push(server.snapshot())
      expect(newTurnFrames()).toEqual([])
      await act(async () => { ack.resolve() })
      expect(newTurnFrames()[0]).toEqual(["A", "id-A"])
    })

    it("sends again once when the turn ended without the message being taken in", async () => {
      const { server, live } = await startRunning()
      await sendNow("id-A")
      live.reply = async (_id, attempt) => { if (attempt === 2) throw refusal("live_input_not_running") }
      await push(server.end())
      await push(server.snapshot())
      await push(server.snapshot())
      expect(liveFrames()).toEqual(["id-A", "id-A"])
      expect(newTurnFrames()[0]).toEqual(["A", "id-A"])
    })

    describe("when the turn has not started yet", () => {
      const notStarted = (until: number) => async (_id: string, attempt: number) => {
        if (attempt <= until) throw refusal("live_input_not_started")
      }
      it("sends again after a second and the message is taken in", async () => {
        const { live } = await startRunning()
        live.reply = notStarted(1)
        await sendNow("id-A")
        expect(statuses()[0]).toBe("A:inserting")
        expect(liveFrames()).toHaveLength(1)
        await advance(999)
        expect(liveFrames()).toHaveLength(1)
        await advance(1)
        expect(liveFrames()).toHaveLength(2)
        expect(insert("id-A")).toMatchObject({ confirmed: true, retries: 1, retryAt: undefined })
        expect(live.mostActive).toBe(1)
      })

      it("gives up after six sends and goes first on the next turn", async () => {
        const { live } = await startRunning()
        live.reply = notStarted(99)
        await sendNow("id-A")
        await advance(10_000)
        expect(liveFrames()).toHaveLength(6)
        expect(statuses()).toEqual(["A:waiting:next", "B:waiting"])
        expect(live.mostActive).toBe(1)
      })

      it.each([
        ["the visitor deletes it", (id: string) => getSessionControls().messageQueue!.remove(id)],
        ["the visitor clears the queue", () => getSessionControls().messageQueue!.clear()],
      ])("stops when %s", async (_name, act_) => {
        const { live } = await startRunning()
        live.reply = notStarted(99)
        await sendNow("id-A")
        await act(async () => act_("id-A"))
        await advance(10_000)
        expect(liveFrames()).toHaveLength(1)
        expect(queue().items.some(entry => entry.text === "A")).toBe(false)
      })

      it("keeps the count across a disconnect and sends once the new connection has the capability", async () => {
        const { live, view } = await startRunning()
        live.reply = notStarted(1)
        await sendNow("id-A")
        view.rerender(tree("session-two"))
        act(() => socket()?.onConnect?.())
        await advance(3000)
        expect(liveFrames()).toHaveLength(1)
        await connect(NOW_CAPABILITIES)
        expect(liveFrames()).toHaveLength(2)
        expect(insert("id-A")).toMatchObject({ retries: 1, confirmed: true })
      })

      it("fails the message when the new connection has no capability", async () => {
        const { live, view } = await startRunning()
        live.reply = notStarted(99)
        await sendNow("id-A")
        view.rerender(tree("session-two"))
        await connect(CAPABILITIES)
        await advance(10_000)
        expect(liveFrames()).toHaveLength(1)
        expect(statuses()).toEqual(["A:failed", "B:waiting"])
        expect(phase()).toEqual({ kind: "held", reason: "send_now_unknown" })
      })

      it("goes first on the next turn when the turn failed to start", async () => {
        const { server, live } = await startRunning()
        live.reply = async (_id, attempt) => {
          throw refusal(attempt === 1 ? "live_input_not_started" : "live_input_not_running")
        }
        await sendNow("id-A")
        await advance(1000)
        expect(statuses()).toEqual(["A:waiting:next", "B:waiting"])
        await push(server.end("failed"))
        await act(async () => getSessionControls().messageQueue!.continueSending())
        expect(newTurnFrames()[0]).toEqual(["A", "id-A"])
      })

      it("does not send again early when the turn ends while the retry waits", async () => {
        const { server, live } = await startRunning()
        live.reply = async (_id, attempt) => {
          throw refusal(attempt === 1 ? "live_input_not_started" : "live_input_not_running")
        }
        await sendNow("id-A")
        await push(server.end())
        await push(server.snapshot())
        expect(liveFrames()).toHaveLength(1)
        await advance(999)
        expect(liveFrames()).toHaveLength(1)
        await advance(1)
        expect(liveFrames()).toHaveLength(2)
        expect(live.mostActive).toBe(1)
      })

      it("late ack after not started keeps the retry wait", async () => {
        const { live } = await startRunning()
        const gate = deferred<void>()
        live.reply = async (_id, attempt) => { if (attempt === 1) await gate.promise }
        await sendNow("id-A")
        await returned("id-A", "not_started")
        await act(async () => gate.resolve())
        expect(insert("id-A")).toMatchObject({ confirmed: false, inFlight: false, retries: 1 })
        expect(insert("id-A")?.retryAt).toEqual(expect.any(Number))
        await advance(1000)
        expect(liveFrames()).toHaveLength(2)
        await advance(5000)
        expect(liveFrames()).toHaveLength(2)
      })
    })

    it("history replay bubble does not mark send-now applied", async () => {
      const { view } = await startRunning()
      await sendNow("id-A")
      view.rerender(tree("session-two"))
      act(() => socket()?.onConnect?.())
      act(() => socket()?.onConnectionCapabilities?.(NOW_CAPABILITIES))
      await echo("id-A")
      expect(statuses()[0]).toBe("A:inserting")
      await push({ type: "conversation_attached", timestamp: "2026-11-17T00:00:00Z", data: { type: "conversation_attached" } })
      await echo("id-A")
      expect(statuses()).toEqual(["B:waiting"])
    })

    describe("an acknowledgement saying the message is already in the conversation", () => {
      const userBubbles = (id: string) =>
        getSessionControls().state.messages.filter(m => m.role === "user" && m.id === `msg-user-turn-${id}`)

      it("a resend after the replay removes the row and leaves one bubble", async () => {
        const { live, view } = await startRunning()
        live.reply = async (_id, attempt) => { if (attempt === 1) throw lost() }
        await sendNow("id-A")
        view.rerender(tree("session-two"))
        act(() => socket()?.onConnect?.())
        act(() => socket()?.onConnectionCapabilities?.(NOW_CAPABILITIES))
        await echo("id-A")
        expect(statuses()[0]).toBe("A:inserting")
        live.applied = true
        await push({ type: "conversation_attached", timestamp: "2026-11-17T00:00:00Z", data: { type: "conversation_attached" } })
        await advance(1000)
        expect(liveFrames()).toHaveLength(2)
        expect(statuses()).toEqual(["B:waiting"])
        expect(userBubbles("id-A")).toHaveLength(1)
      })

      it("a resend after the turn ended removes the row", async () => {
        const { server, live } = await startRunning()
        await sendNow("id-A")
        expect(insert("id-A")).toMatchObject({ confirmed: true })
        live.applied = true
        await push(server.end())
        await push(server.snapshot())
        await advance(1000)
        expect(liveFrames()).toHaveLength(2)
        expect(statuses()).not.toContain("A:inserting")
        expect(queue().items.some(entry => entry.clientMessageId === "id-A")).toBe(false)
      })

      it("draws the bubble that no echo brought, once", async () => {
        const { server, live } = await startRunning()
        await sendNow("id-A")
        expect(userBubbles("id-A")).toHaveLength(0)
        live.applied = true
        await push(server.end())
        await push(server.snapshot())
        await advance(1000)
        expect(queue().items.some(entry => entry.clientMessageId === "id-A")).toBe(false)
        const bubbles = userBubbles("id-A")
        expect(bubbles).toHaveLength(1)
        expect(bubbles[0]).toMatchObject({ content: "A", isOptimistic: true })
        await echo("id-A")
        expect(userBubbles("id-A")).toHaveLength(1)
        expect(userBubbles("id-A")[0].isOptimistic).toBeFalsy()
      })

      it("after the live echo leaves one bubble that is not optimistic", async () => {
        const { live } = await startRunning()
        const gate = deferred<void>()
        live.reply = async () => { await gate.promise }
        await sendNow("id-A")
        await echo("id-A")
        expect(queue().items.some(entry => entry.clientMessageId === "id-A")).toBe(false)
        expect(userBubbles("id-A")).toHaveLength(1)
        live.applied = true
        await act(async () => gate.resolve())
        const bubbles = userBubbles("id-A")
        expect(bubbles).toHaveLength(1)
        expect(bubbles[0].isOptimistic).toBeFalsy()
      })

      it("for a message no longer listed changes nothing", async () => {
        const { live } = await startRunning()
        const gate = deferred<void>()
        live.reply = async () => { await gate.promise }
        await sendNow("id-A")
        await echo("id-A")
        expect(queue().items.some(entry => entry.clientMessageId === "id-A")).toBe(false)
        const before = queue()
        const messagesBefore = getSessionControls().state.messages
        live.applied = true
        await act(async () => gate.resolve())
        expect(queue()).toBe(before)
        expect(getSessionControls().state.messages).toBe(messagesBefore)
      })

      it("for a message whose row went away without a bubble draws none", async () => {
        const { live } = await startRunning()
        const gate = deferred<void>()
        live.reply = async () => { await gate.promise }
        await sendNow("id-A")
        await returned("id-A", "taken")
        expect(queue().items.some(entry => entry.clientMessageId === "id-A")).toBe(false)
        expect(userBubbles("id-A")).toHaveLength(0)
        live.applied = true
        await act(async () => gate.resolve())
        expect(userBubbles("id-A")).toHaveLength(0)
      })

      it("is not assumed when the acknowledgement has no marker", async () => {
        await startRunning()
        await sendNow("id-A")
        expect(statuses()[0]).toBe("A:inserting")
        expect(insert("id-A")).toMatchObject({ confirmed: true })
        expect(userBubbles("id-A")).toHaveLength(0)
      })
    })

    it.each([
      ["an unknown reason", "id-A", "something_new"],
      ["a turn id that is not in the list", "unknown-id", "run_ended"],
    ])("ignores a returned message with %s", async (_name, id, reason) => {
      await startRunning()
      await sendNow("id-A")
      const before = queue()
      await returned(id, reason)
      expect(queue()).toBe(before)
      expect(statuses()[0]).toBe("A:inserting")
    })

    it("a returned message for another task requires a reload and leaves the queue as it was", async () => {
      await startRunning()
      await sendNow("id-A")
      const before = queue()
      await returned("id-A", "run_ended", TASK + 1)
      expect(getSessionControls().sessionConversationState).toBe("reload_required")
      expect(queue()).toBe(before)
    })

    it("ignores a returned message that names no task", async () => {
      await startRunning()
      await sendNow("id-A")
      const before = queue()
      await push({
        type: "live_input_returned", timestamp: "2026-11-17T00:00:02Z", data: { turn_id: "id-A", reason: "run_ended" },
      } as TestWebSocketMessage)
      expect(queue()).toBe(before)
      expect(statuses()[0]).toBe("A:inserting")
    })

    // Both server-side causes (an injection proven unwritten, a claim that failed
    // to commit and was withdrawn) arrive as the same frame, so one case covers
    // what the browser does with either.
    it("not applied send-now switches to a new id", async () => {
      const { server } = await startRunning()
      await sendNow("id-A")
      await returned("id-A", "not_applied")
      const [head] = queue().items
      expect(head).toMatchObject({ text: "A", status: "waiting", next: true, seq: 0 })
      expect(head.clientMessageId).not.toBe("id-A")
      await push(server.end())
      expect(newTurnFrames()[0]).toEqual(["A", head.clientMessageId])
    })
  })

  describe("opening the chat with a message while the queue sends", () => {
    const resetConfirmed = () => push({ type: "conversation_reset", timestamp: "2026-11-17T00:00:03Z", data: {} } as TestWebSocketMessage)
    // A is sent, B waits behind it, and the turn ends so that B is next.
    const nextIsB = async () => {
      const mounted = await startedTurnWithWaitingB()
      mounted.server.handover()
      return mounted
    }

    it("sends nothing from the old conversation once the new one is requested", async () => {
      const { server } = await nextIsB()
      let reset!: Promise<void>
      act(() => { reset = getSessionControls().startNewConversation() })
      await push(server.end())
      expect(sent()).toEqual([["A", null]])
      // The held message is not failed or reported: it is simply not sent.
      expect(toasts()).toEqual([])
      expect(queue().items.map(item => item.status)).toEqual(["waiting"])
      await resetConfirmed()
      await act(async () => reset)
      expect(queue()).toMatchObject({ items: [], phase: { kind: "idle" } })
      await act(async () => getSessionControls().sendMessage("host", { clientMessageId: "id-host" }))
      expect(sent()).toEqual([["A", null], ["host", null]])
    })

    it("does not send a held queue's head when the visitor continues while a new conversation is being started", async () => {
      const { server } = await nextIsB()
      server.refuseHead = () => new MessageDeliveryError("refused", "rejected", { errorCode: "task_unavailable" })
      await push(server.end())
      expect(queue().items.map(item => item.status)).toEqual(["failed"])
      expect(toasts()).toEqual(["messageQueue.held.sendFailed"])
      const callsBefore = sendChatMessageMock.mock.calls.length

      let reset!: Promise<void>
      act(() => { reset = getSessionControls().startNewConversation() })
      await act(async () => getSessionControls().messageQueue!.continueSending())
      expect(sendChatMessageMock.mock.calls).toHaveLength(callsBefore)
      expect(toasts()).toEqual(["messageQueue.held.sendFailed"])
      expect(queue().items.map(item => item.status)).toEqual(["waiting"])

      await resetConfirmed()
      await act(async () => reset)
    })

    it("refuses the new conversation while the head is in flight and keeps the queue as it was", async () => {
      const { server } = await nextIsB()
      server.ackGate = deferred<void>()
      await push(server.end())
      expect(sent()).toEqual([["A", null], ["B", "new_turn"]])
      await expect(act(async () => getSessionControls().startNewConversation())).rejects.toThrow(/blocked/)
      expect(getSessionControls().sessionConversationState).toBe("bound")
      expect(queue().items.map(item => [item.text, item.status])).toEqual([["B", "sending"]])

      await act(async () => server.ackGate!.resolve())
      expect(queue()).toMatchObject({ items: [], phase: { kind: "waiting" } })
      expect(toasts()).toEqual([])
    })
  })
})

describe("assistant answer identity across live delivery and replay", () => {
  const ANSWER = "The refund was issued."
  const SECOND = "A different question."

  beforeEach(() => {
    webSocketOptions.current = null
    webSocketOptions.all = []
    wsHarness.isConnected = true
    wsHarness.connectionPhase = "connected"
    apiRequestMock.mockReset()
    localStorage.clear()
    ;(window as typeof window & { clearDuplicateMessageCache?: () => void })
      .clearDuplicateMessageCache?.()
    vi.useFakeTimers()
  })

  afterEach(() => {
    cleanup()
    localStorage.clear()
    vi.useRealTimers()
  })

  const mount = () => render(
    <AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>,
  )

  const deliver = (frame: Record<string, unknown>) => act(() => {
    webSocketOptions.current?.onMessage?.({
      type: "trace_event", task_id: 1, timestamp: "2026-05-27T05:00:00Z", ...frame,
    } as never)
  })

  const aiMessage = (event_id: string, content = ANSWER, extra: Record<string, unknown> = {}) => deliver({
    event_type: "ai_message", event_id,
    data: { content, status: "completed", ...extra },
  })

  // The transcript copy of an answer: an agent_message row that carries its
  // own event id, different from the trace row's.
  const chatRecord = (event_id: string, content = ANSWER, extra: Record<string, unknown> = {}) => deliver({
    event_type: "agent_message", event_id,
    data: {
      message: content, role: "assistant", source: "chat_history", display: "chat",
      expect_response: false, ...extra,
    },
  })

  const elapse = (ms: number) => act(() => { vi.advanceTimersByTime(ms) })

  const shown = (content: string) => (
    JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
      id: string; role: string; content: string
    }>
  ).filter(message => message.role === "assistant" && message.content === content)

  // The replayed copy of an answer can carry rewritten file links, so the two
  // deliveries of one event differ in text. The first delivery stays mounted.
  const LIVE_COPY = "Report ready: file:abc"
  const REPLAY_COPY = "Report ready: /files/abc"

  it("keeps the live copy when its replay with rewritten links arrives later", () => {
    mount()
    aiMessage("event-1", LIVE_COPY)
    elapse(31_000)
    aiMessage("event-1", REPLAY_COPY)
    expect(shown(LIVE_COPY)).toHaveLength(1)
    expect(shown(REPLAY_COPY)).toHaveLength(0)
  })

  it("keeps the replayed copy when the live frame with original links arrives later", () => {
    mount()
    act(() => { webSocketOptions.current?.onConnect?.() })
    aiMessage("event-1", REPLAY_COPY)
    elapse(31_000)
    aiMessage("event-1", LIVE_COPY)
    expect(shown(REPLAY_COPY)).toHaveLength(1)
    expect(shown(LIVE_COPY)).toHaveLength(0)
  })

  it("shows one answer when the live frame arrives before an identical replay", () => {
    mount()
    aiMessage("event-1")
    elapse(31_000)
    aiMessage("event-1")
    expect(shown(ANSWER)).toHaveLength(1)
  })

  it("shows one answer after consecutive reconnect replays", () => {
    mount()
    aiMessage("event-1")
    for (let reconnect = 0; reconnect < 4; reconnect += 1) {
      elapse(31_000)
      aiMessage("event-1")
    }
    expect(shown(ANSWER)).toHaveLength(1)
  })

  it("keeps two answers with identical text that are more than 30 seconds apart", () => {
    mount()
    aiMessage("event-1")
    elapse(31_000)
    aiMessage("event-2")
    expect(shown(ANSWER)).toHaveLength(2)
  })

  it("keeps the content dedup for a trace row plus an identical transcript row", () => {
    mount()
    aiMessage("trace-row-1")
    chatRecord("chat-row-1")
    expect(shown(ANSWER)).toHaveLength(1)
  })

  it("keeps the content dedup when the transcript row arrives first", () => {
    mount()
    chatRecord("chat-row-1")
    aiMessage("trace-row-1")
    expect(shown(ANSWER)).toHaveLength(1)
  })

  it("keeps ai_message under the content dedup when it carries a result card", () => {
    mount()
    const card = {
      title: "Query · top customers", items: ["Contoso Ltd · $182,400"],
      source: { name: "Cosmos", app_id: "cosmos", logo: { mark: "C", bg: "#0078D4", fg: "#fff", icon_url: null } },
      footnote: "1 of 1", created_at: "2026-11-17T06:00:00Z",
    }
    const cardExtra = {
      message_type: "result_card", display: "chat",
      metadata: { display: "result_card", result_card: card },
    }
    aiMessage("trace-row-1", card.title, cardExtra)
    // The same answer delivered twice under one identity is one bubble even
    // though it carries a card.
    elapse(31_000)
    aiMessage("trace-row-1", card.title, cardExtra)
    expect(shown(card.title)).toHaveLength(1)
    // A transcript row for the card is an agent_message and keeps its own
    // card-identity exemption from the content dedup, as it did before.
    chatRecord("chat-row-1", card.title, cardExtra)
    expect(shown(card.title)).toHaveLength(2)
  })

  it("shows one result card when it is delivered live and then replayed under the same identity", () => {
    mount()
    const card = {
      title: "Query · top customers", items: ["Contoso Ltd · $182,400"],
      source: { name: "Cosmos", app_id: "cosmos", logo: { mark: "C", bg: "#0078D4", fg: "#fff", icon_url: null } },
      footnote: "1 of 1", created_at: "2026-11-17T06:00:00Z",
    }
    const cardExtra = {
      message_type: "result_card", display: "chat", expect_response: false,
      metadata: { display: "result_card", result_card: card },
    }
    const cardFrame = () => deliver({
      event_type: "agent_message", event_id: "card-event-1",
      data: { message: card.title, ...cardExtra },
    })
    cardFrame()
    elapse(31_000)
    cardFrame()
    expect(shown(card.title)).toHaveLength(1)
  })

  it("keeps a repeat of the same ai_message identity as one answer without a turn identity on the user", () => {
    mount()
    const user = (event_id: string) => deliver({
      event_type: "user_message", event_id, data: { message: "refund please" },
    })
    user("user-event-1")
    aiMessage("event-1")
    elapse(31_000)
    user("user-event-1")
    aiMessage("event-1")
    const messages = JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{ role: string }>
    expect(messages.filter(message => message.role === "user")).toHaveLength(1)
    expect(shown(ANSWER)).toHaveLength(1)
  })

  it("keeps the streamed answer under its final_answer_ identity", () => {
    mount()
    const raw = (message: Record<string, unknown>) => act(() => {
      webSocketOptions.current?.onMessage?.({
        task_id: 1, timestamp: "2026-05-27T05:00:00Z", ...message,
      } as never)
    })
    raw({ type: "final_answer_start", message_id: "final_answer_s1" })
    raw({ type: "final_answer_end", message_id: "final_answer_s1", content: ANSWER })
    aiMessage("event-1", ANSWER, { stream_message_id: "final_answer_s1" })
    elapse(31_000)
    aiMessage("event-1", ANSWER, { stream_message_id: "final_answer_s1" })
    const answers = shown(ANSWER)
    expect(answers).toHaveLength(1)
    expect(answers[0].id).toBe("final_answer_s1")
  })

  it("new frontend with an old backend: differing live and replay ids inside 30 seconds still show one answer", () => {
    mount()
    aiMessage("random-live-uuid")
    elapse(5_000)
    aiMessage("persisted-row-id")
    expect(shown(ANSWER)).toHaveLength(1)
  })

  // New backend with an old frontend is not expressible here: the code under
  // test is always the new frontend. The old frontend's merge-by-id handling of
  // user messages, question messages and step records is not changed by this
  // PR and is covered by the existing cases in this file.

  it("does not merge a different answer into an earlier one", () => {
    mount()
    aiMessage("event-1")
    aiMessage("event-2", SECOND)
    expect(shown(ANSWER)).toHaveLength(1)
    expect(shown(SECOND)).toHaveLength(1)
  })
})

describe("connector waiting occurrence identity", () => {
  const QUESTION = "Connect DeepWiki to continue."

  beforeEach(() => {
    webSocketOptions.current = null
    webSocketOptions.all = []
    wsHarness.isConnected = true
    wsHarness.connectionPhase = "connected"
    apiRequestMock.mockReset()
    localStorage.clear()
    ;(window as typeof window & { clearDuplicateMessageCache?: () => void })
      .clearDuplicateMessageCache?.()
    vi.useFakeTimers()
  })

  afterEach(() => {
    cleanup()
    localStorage.clear()
    vi.useRealTimers()
  })

  const mount = () => render(
    <AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>,
  )

  const connectorInteractions = (interactionId: string) => [{
    type: "connect_connector",
    field: "connect_connector",
    label: QUESTION,
    interaction_id: interactionId,
    connector: { app_id: "deepwiki", name: "DeepWiki", route: "custom_mcp", fields: [] },
  }]

  const deliver = (frame: Record<string, unknown>) => act(() => {
    webSocketOptions.current?.onMessage?.({
      type: "trace_event", task_id: 1, timestamp: "2026-05-27T05:00:00Z", ...frame,
    } as never)
  })

  const agentQuestion = (eventId: string, interactionId: string) => deliver({
    event_type: "agent_message",
    event_id: eventId,
    data: {
      message: QUESTION,
      expect_response: true,
      metadata: { interactions: connectorInteractions(interactionId) },
    },
  })

  // Older backends included the full result payload (status, message and
  // interactions). Current public projections keep only success/status for a
  // waiting end, so this fixture covers those compatible frames only.
  const compatReactTaskEnd = (eventId: string, interactionId: string) => deliver({
    event_type: "react_task_end",
    event_id: eventId,
    data: {
      result: {
        status: "waiting_for_user",
        message: QUESTION,
        interactions: connectorInteractions(interactionId),
      },
    },
  })

  // The public websocket projection of a pattern end that pauses for the user
  // carries only ``result.success``/``result.status`` (see
  // public_trace_events.py), so waiting is a failure-shaped result with
  // ``status: "waiting_for_user"``.
  const publicWaitingReactTaskEnd = (eventId: string) => deliver({
    event_type: "react_task_end",
    event_id: eventId,
    data: { result: { success: false, status: "waiting_for_user" } },
  })

  const taskWaitingForUser = (interactionId: string) => act(() => {
    webSocketOptions.current?.onMessage?.({
      type: "task_waiting_for_user",
      task_id: 1,
      timestamp: "2026-05-27T05:00:17Z",
      data: {
        question: QUESTION,
        interactions: connectorInteractions(interactionId),
      },
    } as never)
  })

  const shownQuestions = () => (
    JSON.parse(screen.getByTestId("messages").textContent || "[]") as Array<{
      role: string; content: string
    }>
  ).filter((message) => message.role === "assistant" && message.content === QUESTION)

  const waitingIds = () => (
    JSON.parse(screen.getByTestId("waiting-interactions").textContent || "[]") as Array<{
      interaction_id?: string
    }>
  ).map((interaction) => interaction.interaction_id)
  const elapse = (ms: number) => act(() => { vi.advanceTimersByTime(ms) })

  it("shows a reissued card with a new interaction id even when its text repeats", () => {
    mount()

    agentQuestion("connect-question-a", "interaction-a")
    expect(screen.getByTestId("task-status").textContent).toBe("waiting_for_user")
    expect(waitingIds()).toEqual(["interaction-a"])
    expect(shownQuestions()).toHaveLength(1)

    // The user answers in the normal composer instead of the card. That turn
    // does not settle the card; the backend retires it later.
    deliver({
      event_type: "user_message",
      event_id: "user-url-turn",
      data: { message: "https://deepwiki.test/repo", turn_id: "user-url-turn" },
    })

    // The backend retired A and reissued the same wording for B. The new
    // occurrence must not be swallowed by the text-only dedup window.
    agentQuestion("connect-question-b", "interaction-b")
    expect(waitingIds()).toEqual(["interaction-b"])
    expect(shownQuestions()).toHaveLength(2)

    // A replay of the retired frame after the dedup window must not take the
    // pending state back to A. The end frame keeps its trace but must not
    // append its retired card, which would make the later replay look current.
    elapse(31_000)
    compatReactTaskEnd("connect-react-end-a-replay", "interaction-a")
    agentQuestion("connect-question-a-replay", "interaction-a")
    expect(waitingIds()).toEqual(["interaction-b"])
    expect(shownQuestions()).toHaveLength(2)
  })

  it("compatibility: renders one card for the three producers of a full-payload occurrence", () => {
    mount()

    agentQuestion("connect-question-a", "interaction-a")
    agentQuestion("connect-question-b", "interaction-b")
    expect(shownQuestions()).toHaveLength(2)

    // The full-payload react_task_end and task frame both describe occurrence
    // B. Only the first one adds a bubble; the paired frames settle the same
    // occurrence.
    compatReactTaskEnd("connect-react-end-b", "interaction-b")
    taskWaitingForUser("interaction-b")
    expect(shownQuestions()).toHaveLength(2)
    expect(waitingIds()).toEqual(["interaction-b"])
  })

  it("keeps a real public waiting react_task_end trace without adding a card", () => {
    render(<AppProvider token="token"><SeedRunningTask /><StateProbe /><SessionControlsProbe /></AppProvider>)

    const beforeMessages = JSON.parse(screen.getByTestId("messages").textContent || "[]") as unknown[]
    const beforeTrace = JSON.parse(screen.getByTestId("trace-events").textContent || "[]") as Array<{
      event_type?: string
    }>
    expect(shownQuestions()).toHaveLength(0)

    publicWaitingReactTaskEnd("connect-public-waiting")

    expect(shownQuestions()).toHaveLength(0)
    expect(waitingIds()).toEqual([])
    expect(JSON.parse(screen.getByTestId("messages").textContent || "[]")).toHaveLength(
      beforeMessages.length,
    )
    const afterTrace = JSON.parse(screen.getByTestId("trace-events").textContent || "[]") as Array<{
      event_type?: string
    }>
    expect(afterTrace).toHaveLength(beforeTrace.length + 1)
    expect(afterTrace.filter((event) => event.event_type === "react_task_end")).toHaveLength(1)
    const { state } = getSessionControls()
    const endEvent = state.traceEvents.find((event) => event.event_type === "react_task_end")
    expect(endEvent?.data).toMatchObject({
      result: { success: false, status: "waiting_for_user" },
    })
  })

  it("distinguishes a batch by its connector ids, not by interaction order", () => {
    mount()

    deliver({
      event_type: "agent_message",
      event_id: "batch-question-1",
      data: {
        message: QUESTION,
        expect_response: true,
        metadata: {
          interactions: [
            ...connectorInteractions("interaction-a"),
            ...connectorInteractions("interaction-b"),
          ],
        },
      },
    })
    expect(shownQuestions()).toHaveLength(1)

    // Same batch, different order: still one occurrence.
    deliver({
      event_type: "agent_message",
      event_id: "batch-question-1-replay",
      data: {
        message: QUESTION,
        expect_response: true,
        metadata: {
          interactions: [
            ...connectorInteractions("interaction-b"),
            ...connectorInteractions("interaction-a"),
          ],
        },
      },
    })
    expect(shownQuestions()).toHaveLength(1)

    // A reissued batch with a new member is a new occurrence.
    deliver({
      event_type: "agent_message",
      event_id: "batch-question-2",
      data: {
        message: QUESTION,
        expect_response: true,
        metadata: {
          interactions: [
            ...connectorInteractions("interaction-a"),
            ...connectorInteractions("interaction-c"),
          ],
        },
      },
    })
    expect(shownQuestions()).toHaveLength(2)
  })
})

describe("trusted visualization markers", () => {
  const VISUALIZATION = {
    version: 1,
    id: "counts",
    title: "Counts",
    columns: [{ key: "n", label: "N", type: "integer" }],
    rows: [[1]],
    views: [{ type: "table" }],
  }

  beforeEach(() => {
    webSocketOptions.current = null
    webSocketOptions.all = []
    wsHarness.isConnected = true
    wsHarness.connectionPhase = "connected"
    apiRequestMock.mockReset()
    localStorage.clear()
    ;(window as typeof window & { clearDuplicateMessageCache?: () => void })
      .clearDuplicateMessageCache?.()
    vi.useFakeTimers()
  })

  afterEach(() => {
    cleanup()
    localStorage.clear()
    vi.useRealTimers()
  })

  const mount = () => render(
    <AppProvider token="token"><SeedRunningTask /><StateProbe /></AppProvider>,
  )

  const deliver = (frame: Record<string, unknown>) => act(() => {
    webSocketOptions.current?.onMessage?.({
      type: "trace_event", task_id: 1, timestamp: "2026-05-27T05:00:00Z", ...frame,
    } as never)
  })

  const visualizationFrame = (
    eventId: string,
    options: {
      message?: string
      eventType?: string
      data?: Record<string, unknown>
      metadata?: Record<string, unknown>
      frame?: Record<string, unknown>
    } = {},
  ) => deliver({
    event_type: options.eventType ?? "agent_message",
    event_id: eventId,
    ...options.frame,
    data: {
      message: options.message ?? "Counts",
      message_type: "visualization",
      metadata: {
        display: "visualization",
        visualization: VISUALIZATION,
        ...options.metadata,
      },
      ...options.data,
    },
  })

  type ProbedMessage = {
    id: string
    role: string
    content: string
    isResult?: boolean
    interactionRequestId?: string
    visualization?: typeof VISUALIZATION | null
  }

  const messages = () => JSON.parse(
    screen.getByTestId("messages").textContent || "[]",
  ) as ProbedMessage[]

  it("renders a validated live/replay marker verbatim without settling the task", () => {
    mount()
    // Fallback text that final-answer unwrapping would otherwise rewrite.
    const fallback = '{"action":"final_answer","answer":"Counts"}'
    visualizationFrame("viz-event-1", { message: fallback, data: { status: "completed" } })

    const rendered = messages()
    expect(rendered).toEqual([
      expect.objectContaining({
        role: "assistant",
        content: fallback,
        visualization: VISUALIZATION,
      }),
    ])
    expect(rendered[0].isResult).toBeFalsy()
    // A completed marker is transcript content only: it must not settle the
    // running task or stop processing.
    expect(screen.getByTestId("task-status").textContent).toBe("running")
    expect(screen.getByTestId("processing").textContent).toBe("true")

    // Live and replay with different event ids still render one bubble.
    visualizationFrame("viz-event-2", { message: fallback, data: { status: "completed" } })
    act(() => { vi.advanceTimersByTime(31_000) })
    visualizationFrame("viz-event-1", { message: fallback, data: { status: "completed" } })
    expect(messages()).toHaveLength(1)
  })

  it("dedupes by visualization id across event ids and keeps independent ids with identical text", () => {
    mount()
    const renderMarker = (eventId: string, id: string) => visualizationFrame(eventId, {
      message: "Counts",
      metadata: { visualization: { ...VISUALIZATION, id } },
    })
    renderMarker("event-a", "first")
    renderMarker("event-b", "first")
    renderMarker("event-c", "second")
    renderMarker("event-d", "second")

    const rendered = messages()
    expect(rendered.map(message => message.visualization?.id)).toEqual(["first", "second"])
    expect(rendered.map(message => message.content)).toEqual(["Counts", "Counts"])
  })

  it.each([
    ["visualization first", ["visualization", "ordinary"]],
    ["ordinary first", ["ordinary", "visualization"]],
  ] as const)("keeps identical fallback text separate (%s)", (_label, order) => {
    mount()
    order.forEach((kind, index) => {
      if (kind === "visualization") {
        visualizationFrame(`viz-${index}`, { message: "Counts" })
      } else {
        deliver({
          event_type: "agent_message",
          event_id: `ordinary-${index}`,
          data: { message: "Counts", status: "completed", expect_response: false },
        })
      }
    })
    const rendered = messages()
    expect(rendered).toHaveLength(2)
    expect(rendered.filter(message => message.visualization !== undefined)).toEqual([
      expect.objectContaining({ content: "Counts", visualization: VISUALIZATION }),
    ])
    const ordinary = rendered.filter(message => message.visualization === undefined)
    expect(ordinary).toHaveLength(1)
    expect(ordinary[0]).not.toHaveProperty("visualization")
  })

  it("ignores interaction payloads and waiting side effects on a visualization marker", () => {
    mount()
    visualizationFrame("viz-interactions", {
      data: {
        status: "completed",
        request_id: "inputreq_viz",
        expect_response: false,
      },
      metadata: {
        interactions: [{ type: "text_input", field: "note", label: "Note" }],
      },
    })
    expect(screen.getByTestId("task-status").textContent).toBe("running")
    expect(screen.getByTestId("processing").textContent).toBe("true")
    expect(screen.getByTestId("waiting-interactions").textContent).toBe("[]")
    expect(messages()).toEqual([
      expect.objectContaining({
        content: "Counts",
        visualization: VISUALIZATION,
      }),
    ])
    expect(messages()[0].interactionRequestId).toBeUndefined()
  })

  it("keeps hidden markers hidden and ignores other tasks' frames", () => {
    mount()
    visualizationFrame("viz-metadata-display-none", { metadata: { display: "none" } })
    visualizationFrame("viz-top-display-none", { data: { display: "none" } })
    visualizationFrame("viz-hidden", { data: { visible: false } })
    visualizationFrame("viz-blank-fallback", { message: "" })
    visualizationFrame("viz-other-task", { frame: { task_id: 2 } })
    expect(messages()).toHaveLength(0)
  })

  it("degrades malformed, unsupported, ai_message and waiting markers to verbatim text", () => {
    mount()
    const cases: Array<{
      eventId: string
      message: string
      eventType?: string
      data?: Record<string, unknown>
      metadata?: Record<string, unknown>
    }> = [
      {
        eventId: "viz-malformed",
        message: "Malformed fallback",
        metadata: { visualization: { ...VISUALIZATION, rows: "bad" } },
      },
      {
        eventId: "viz-version",
        message: "Unknown version fallback",
        metadata: { visualization: { ...VISUALIZATION, version: 2 } },
      },
      {
        eventId: "viz-unsupported-view",
        message: "Unsupported view fallback",
        metadata: { visualization: { ...VISUALIZATION, views: [{ type: "pie" }] } },
      },
      {
        eventId: "viz-unsupported-display",
        message: "Unsupported display fallback",
        metadata: { display: "chat" },
      },
      {
        eventId: "viz-ai-message",
        eventType: "ai_message",
        message: "AI message fallback",
        data: { status: "completed" },
      },
      {
        eventId: "viz-waiting",
        message: "Waiting fallback",
        data: { expect_response: true },
      },
    ]
    for (const testCase of cases) {
      visualizationFrame(testCase.eventId, testCase)
    }
    expect(messages().map(message => ({
      content: message.content,
      visualization: message.visualization,
    }))).toEqual(cases.map(testCase => ({
      content: testCase.message,
      visualization: null,
    })))
    expect(screen.getByTestId("task-status").textContent).toBe("running")
    expect(screen.getByTestId("processing").textContent).toBe("true")
    expect(screen.getByTestId("waiting-interactions").textContent).toBe("[]")
  })

  it("degrades a live visualization containing DEL to its fallback text", () => {
    mount()
    visualizationFrame("viz-del-title", {
      message: "DEL fallback",
      metadata: { visualization: { ...VISUALIZATION, title: "bad\u007ftitle" } },
    })

    expect(messages()).toEqual([
      expect.objectContaining({
        role: "assistant",
        content: "DEL fallback",
        visualization: null,
      }),
    ])
  })
})
