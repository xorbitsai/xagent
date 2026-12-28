"use client"

import type { ResultCardData } from "@/components/chat/connector/types"
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { CheckCircle2, AlertCircle, FolderOpen, Loader2 } from "lucide-react"
import dagre from "dagre"
import { ChatInput, type ComposerAttachmentStatus } from "@/components/chat/ChatInput"
import { QueuedMessageList } from "@/components/chat/queued-message-list"
import { ChatMessage } from "@/components/chat/ChatMessage"
import { VoiceConversation } from "@/components/chat/voice-conversation"
import type { AgentExecutionSummary } from "@/components/chat/TraceEventRenderer"
import { CompactionNotice } from "@/components/chat/CompactionNotice"
import { ContextUsageRing } from "@/components/chat/ContextUsageRing"
import { TokenUsageDisplay } from "@/components/chat/TokenUsageDisplay"
import { FilePreviewActionButtons } from "@/components/file/file-preview-action-buttons"
import { FilePreviewContent } from "@/components/file/file-preview-content"
import { TaskFileManager } from "@/components/file/task-file-manager"
import { CenterPanel } from "@/components/layout/center-panel"
import { PreviewSheet } from "@/components/preview-sheet"
import { Button } from "@/components/ui/button"
import { toast } from "@/components/ui/sonner"
import {
  useApp,
  type Interaction,
  type SessionAttachmentsConfig,
  type TaskAutoResume,
  type Task,
} from "@/contexts/app-context-chat"
import { useFileAccess } from "@/contexts/file-access-context"
import { useI18n, type Translate } from "@/contexts/i18n-context"
import { isStreamingFinalAnswerMessage } from "@/lib/streaming-final-answer"
import { connectorOccurrenceIdentity } from "@/lib/connector-occurrence"
import type { VisualizationV1 } from "@/lib/visualization"
import {
  cancelTaskAutoResume,
  type CancelTaskAutoResumeFailure,
} from "@/lib/task-auto-resume-api"
import { getProcessGroupIndex, getUserTimelineAnchors } from "@/lib/task-timeline"
import { traceProviderFailure, type ProviderFailureKey } from "@/lib/provider-failure"
import { resolveTraceProcessStatus } from "@/lib/trace-process-status"
import { cn } from "@/lib/utils"
import { useAgentAccentAttributes } from "@/lib/agent-accent"
import type { AvatarPersona } from "@/lib/page-extension-contracts"
import { useVoiceCallView } from "@/contexts/voice-call-store"
import { VoiceOrb } from "@/components/chat/voice-call-ui"

export type TaskConversationPanelMode = "page" | "embedded-preview"

interface TaskConversationPanelProps {
  voiceConversationEnabled?: boolean
  // Opens a voice call that runs outside this panel (the composer then works
  // in its "provided" voice mode). It does not mount the signed-in call that
  // `voiceConversationEnabled` controls.
  onProvidedVoiceConversation?: () => void
  mode: TaskConversationPanelMode
  className?: string
  showTaskActions?: boolean
  showTokenUsage?: boolean
  showDagPreview?: boolean
  showTaskFiles?: boolean
  // Renders the execution trace (reasoning, tool arguments, tool output) above
  // each answer. Off for the embedded widget, where a visitor should see the
  // answer and a status line, not the run; share links keep it on.
  showProcessView?: boolean
  toolCallsOnly?: boolean
  // Starts the execution trace's steps folded, so the visitor opens one only on
  // request. Only the initial state of a step changes; with `showProcessView`
  // off there is no trace to fold.
  collapseProcessSteps?: boolean
  hideFileUpload?: boolean
  hideConfig?: boolean
  compactInput?: boolean
  autoFocusInput?: boolean
  uploadFile?: (file: File, params: { taskType: string }) => Promise<{ file_id: string }>
  deferFileUpload?: boolean
  onSend?: (message: string, config?: any, files?: File[]) => Promise<void> | void
  // Upload-only mode (see ChatInput): the composer collects files although
  // file reads stay disabled, and hands them to `onSend`.
  attachments?: SessionAttachmentsConfig
  attachmentStatuses?: ReadonlyMap<File, ComposerAttachmentStatus>
  onRetryAttachment?: (file: File) => void
  // Attachment work is in progress (an upload, or a send with files until it
  // has gone out and been accepted). It disables every file retry and counts
  // as a message in flight, which locks the composer only while the task is
  // pending or there is no task: while it is running, paused, waiting for an
  // answer, completed or failed, the composer stays open.
  attachmentsBusy?: boolean
  // The collected files, when the caller holds them so that they outlive this
  // panel. The panel then shows these and reports every change through
  // `onAttachmentFilesChange`.
  attachmentFiles?: File[]
  // Called with the collected files every time they change: when the visitor
  // adds or removes one, and once a send has completed.
  onAttachmentFilesChange?: (files: File[]) => void
  onAgentExecutionClick?: (execution: AgentExecutionSummary) => void
  // The agent this conversation is with, for a caller that presents it as a
  // chat with that agent: its avatar stands beside the status line while it
  // works, and its color (when its avatar has one) tints the conversation.
  agent?: AvatarPersona
  // Drawn above the first message once the history has loaded, such as the
  // embedded widget's welcome message. It is display only: not a message of
  // the task.
  leadingContent?: React.ReactNode
}

type CombinedItem = {
  providerFailure?: ProviderFailureKey
  id: string
  // The React identity of a row. Connector cards use their occurrence identity
  // so a snapshot-restored card and the real message that later represents it
  // keep the same component mounted.
  timelineKey?: string
  role: "user" | "assistant"
  content: string | React.ReactNode
  rawContent?: string
  timestamp: number
  status?: string
  isStreamingFinalAnswer?: boolean
  traceEvents?: any[]
  interactions?: any[]
  interactionRequestId?: string
  resultCard?: ResultCardData
  visualization?: VisualizationV1 | null
  showEmptyStatus?: boolean
  processStatus?: string
  showInterruptedStatus?: boolean
  timelineOrder?: number
  isSystemNotice?: boolean
}

function isAssistantFailure(item: CombinedItem) {
  return item.role === "assistant" && (item.status === "failed" || item.processStatus === "failed")
}

// A connector card restored from the task snapshot, before (or without) a
// matching transcript row. It stays in the timeline for the rest of the task
// so a resume cannot unmount the card while its save is in flight.
type SnapshotWaitingCard = {
  taskId: string
  identity: string
  interactions: Interaction[]
  prompt: string | null
  requestId?: string
  timestamp: number
}

// Notice text for a task a system interruption paused, by its reason.
const INTERRUPTION_NOTICE_KEYS = {
  lease_expired: "taskInterruption.leaseExpired",
  persistence_failure: "taskInterruption.persistenceFailure",
  llm_unavailable: "taskInterruption.llmUnavailable",
  model_output_invalid: "taskInterruption.modelOutputInvalid",
} as const

const interruptionNoticeKey = (reason: string) =>
  INTERRUPTION_NOTICE_KEYS[reason as keyof typeof INTERRUPTION_NOTICE_KEYS]
  ?? "taskInterruption.paused"

// Notice text once automatic resume stopped, by its ``stop_reason``. The
// superseded copy deliberately does not offer "click resume": a later tick
// of the same scheduled trigger already ran, and resuming this one would
// duplicate its work.
const AUTO_RESUME_STOPPED_KEYS = {
  limit_reached: "taskInterruption.autoResumeStoppedLimit",
  expired: "taskInterruption.autoResumeStoppedExpired",
  superseded: "taskInterruption.autoResumeStoppedSuperseded",
  failed: "taskInterruption.autoResumeStoppedFailed",
  disabled: "taskInterruption.autoResumeStoppedDisabled",
  cancelled: "taskInterruption.autoResumeStoppedCancelled",
  ineligible: "taskInterruption.autoResumeStoppedIneligible",
} as const

const autoResumeNotice = (
  autoResume: TaskAutoResume,
  t: Translate,
  locale?: string,
): string => {
  if (autoResume.status === "resuming") return t("taskInterruption.autoResumeResuming")
  if (autoResume.status === "stopped") {
    return t(
      AUTO_RESUME_STOPPED_KEYS[autoResume.stopReason as keyof typeof AUTO_RESUME_STOPPED_KEYS]
      ?? "taskInterruption.autoResumeStopped",
    )
  }
  const at = autoResume.nextAttemptAt ? new Date(autoResume.nextAttemptAt) : undefined
  return at && !Number.isNaN(at.getTime())
    ? t("taskInterruption.autoResumeScheduledAt", {
      time: at.toLocaleTimeString(locale, { hour: "2-digit", minute: "2-digit" }),
    })
    : t("taskInterruption.autoResumeScheduled")
}

const cancelAutoResumeErrorKey = (failure: CancelTaskAutoResumeFailure) => {
  if (failure.kind !== "http") return "taskInterruption.autoResumeCancelFailed" as const
  if (failure.code === "auto_resume_cancel_raced") {
    return "taskInterruption.autoResumeCancelRaced" as const
  }
  if (failure.code === "auto_resume_not_cancellable") {
    return "taskInterruption.autoResumeNotCancellable" as const
  }
  if (failure.code === "task_expired" || failure.status === 404 || failure.status === 410) {
    return "taskInterruption.autoResumeCancelUnavailable" as const
  }
  if (failure.status >= 500 || failure.status === 408 || failure.status === 429) {
    return "taskInterruption.autoResumeCancelFailed" as const
  }
  return "taskInterruption.autoResumeCancelRejected" as const
}

const toTimestampMs = (timestamp: unknown): number => {
  let time: number
  if (typeof timestamp === "number") {
    time = timestamp
  } else {
    const numeric = Number(timestamp)
    if (!Number.isNaN(numeric)) {
      time = numeric
    } else if (typeof timestamp === "string" || timestamp instanceof Date) {
      time = new Date(timestamp).getTime()
    } else {
      time = Number.NaN
    }
  }

  if (!Number.isFinite(time)) {
    return 0
  }

  return time < 100000000000 ? time * 1000 : time
}

const isDelegatedChildTraceEvent = (event: unknown): boolean => {
  if (!event || typeof event !== "object") return false
  const data = (event as { data?: unknown }).data
  return Boolean(
    data &&
    typeof data === "object" &&
    (data as Record<string, unknown>).source === "xagent-agent-tool-child",
  )
}

const isAgentDelegationToolName = (toolName: string): boolean => (
  /^agent_(?:[1-9]\d*|[a-z0-9_]+__a[1-9]\d*)$/.test(toolName) ||
  /^worker_[a-z0-9_]+__a[1-9]\d*$/.test(toolName) ||
  /^call_agent_[1-9]\d*$/.test(toolName)
)

const isWorkforceAgentToolTraceEvent = (event: unknown): boolean => {
  if (!event || typeof event !== "object") return false
  const traceEvent = event as { event_type?: unknown; data?: unknown }
  if (![
    "tool_execution_start",
    "tool_execution_end",
    "tool_execution_failed",
  ].includes(String(traceEvent.event_type || ""))) {
    return false
  }

  const data = traceEvent.data
  if (!data || typeof data !== "object") return false
  const record = data as Record<string, unknown>
  if (record.source === "xagent-agent-tool-child") return false
  const response = record.response && typeof record.response === "object"
    ? record.response as Record<string, unknown>
    : null
  const toolName = String(record.tool_name || response?.tool_name || "")
  return isAgentDelegationToolName(toolName)
}

type WaitingTraceEvent = {
  event_type?: unknown
  timestamp?: unknown
  data?: unknown
}

type WaitingTraceData = {
  expect_response?: unknown
  message?: unknown
  content?: unknown
  metadata?: { interactions?: unknown }
  result?: {
    status?: unknown
    message?: unknown
    interactions?: unknown
  }
}

const waitingTraceData = (event: WaitingTraceEvent): WaitingTraceData | undefined => (
  event.data && typeof event.data === "object"
    ? event.data as WaitingTraceData
    : undefined
)

const waitingInteractionsFrom = (value: unknown): Interaction[] | undefined => (
  Array.isArray(value) && value.length > 0 ? value as Interaction[] : undefined
)

const findWaitingPrompt = (
  currentTask: Task | null | undefined,
  traceEvents: readonly WaitingTraceEvent[],
) => {
  if (currentTask?.status !== "waiting_for_user") {
    return null
  }
  if (currentTask.waitingQuestion) {
    return currentTask.waitingQuestion
  }

  for (let i = traceEvents.length - 1; i >= 0; i--) {
    const event = traceEvents[i]
    const data = waitingTraceData(event)
    if (event.event_type === "agent_message") {
      const expectsResponse = data?.expect_response === true
      const message = data?.message || data?.content
      if (expectsResponse && typeof message === "string" && message.trim()) {
        return message
      }
    }
    if (event.event_type === "react_task_end") {
      const result = data?.result
      if (result?.status === "waiting_for_user" && typeof result.message === "string" && result.message.trim()) {
        return result.message
      }
    }
  }

  return null
}

const findWaitingInteractions = (
  currentTask: Task | null | undefined,
  traceEvents: readonly WaitingTraceEvent[],
): Interaction[] | undefined => {
  if (currentTask?.status !== "waiting_for_user") {
    return undefined
  }
  if (currentTask.waitingRequestId) {
    return currentTask.waitingInteractions?.length
      ? currentTask.waitingInteractions
      : undefined
  }
  if (currentTask.waitingInteractions?.length) {
    return currentTask.waitingInteractions
  }

  for (let i = traceEvents.length - 1; i >= 0; i--) {
    const event = traceEvents[i]
    const data = waitingTraceData(event)
    if (event.event_type === "agent_message") {
      const expectsResponse = data?.expect_response === true
      const interactions = waitingInteractionsFrom(data?.metadata?.interactions)
      if (expectsResponse && interactions) {
        return interactions
      }
    }
    if (event.event_type === "react_task_end") {
      const interactions = waitingInteractionsFrom(data?.result?.interactions)
      if (interactions) {
        return interactions
      }
    }
  }

  return undefined
}

const findWaitingEventTimestamp = (
  traceEvents: readonly WaitingTraceEvent[],
  identity: string,
): number | undefined => {
  for (let i = traceEvents.length - 1; i >= 0; i--) {
    const event = traceEvents[i]
    const data = waitingTraceData(event)
    const interactions =
      event.event_type === "agent_message" && data?.expect_response === true
        ? data?.metadata?.interactions
        : event.event_type === "react_task_end"
          ? data?.result?.interactions
          : undefined
    if (connectorOccurrenceIdentity(interactions) === identity) {
      const timestamp = toTimestampMs(event.timestamp)
      if (timestamp > 0) return timestamp
    }
  }
  return undefined
}

export function TaskConversationPanel({
  mode,
  className,
  showTaskActions = mode === "page",
  showTokenUsage = mode === "page",
  showDagPreview = mode === "page",
  showTaskFiles = mode === "page",
  showProcessView = true,
  toolCallsOnly = false,
  collapseProcessSteps = false,
  hideFileUpload = false,
  hideConfig = mode === "embedded-preview",
  compactInput = false,
  autoFocusInput = mode === "page",
  uploadFile,
  deferFileUpload = false,
  onSend,
  attachments,
  attachmentStatuses,
  onRetryAttachment,
  attachmentsBusy = false,
  attachmentFiles,
  onAttachmentFilesChange,
  onAgentExecutionClick,
  voiceConversationEnabled = false,
  onProvidedVoiceConversation,
  agent,
  leadingContent,
}: TaskConversationPanelProps) {
  const {
    state,
    sendMessage,
    filesDisabled,
    voiceInputEnabled,
    taskControlsEnabled,
    pauseTask,
    resumeTask,
    canStopTask,
    stopTask,
    stopState,
    openFilePreview,
    closeFilePreview,
    requestStatus,
    dispatch,
    getFileDownloadUrl,
    isConversationResetPending,
    isMessageDeliveryPending,
    isSessionInteractionLocked,
    connectionNotice,
    isConnected,
    messageQueue,
    newTurnDelivery,
    sendNowDelivery,
    sessionConversationState,
    sessionConversationAttachment,
  } = useApp()
  const accentAttributes = useAgentAccentAttributes(agent)
  const fileAccess = useFileAccess()
  const { t, locale } = useI18n()
  const [files, setFiles] = useState<File[]>([])
  const [voiceOpen, setVoiceOpen] = useState(false)
  const [dagPreviewOpen, setDagPreviewOpen] = useState(false)
  const [dagLayout, setDagLayout] = useState<"TB" | "LR">("TB")
  const [leftWidth, setLeftWidth] = useState(50)
  const [isDragging, setIsDragging] = useState(false)
  const [isCancellingAutoResume, setIsCancellingAutoResume] = useState(false)
  const [snapshotWaitingCards, setSnapshotWaitingCards] = useState<SnapshotWaitingCard[]>([])
  const messagesEndRef = useRef<HTMLDivElement>(null)
  // The orb belongs to this composer only when it can run a call itself.
  const voiceCall = useVoiceCallView()
  const voiceOrbCall = voiceCall && voiceConversationEnabled && taskControlsEnabled && !compactInput ? voiceCall : null
  const voiceOrbShown = voiceOrbCall !== null
  const containerRef = useRef<HTMLDivElement>(null)
  const userMessageContextBadges = useMemo(() => {
    const hasBoundLocalBrowser = (
      (
        state.currentTask?.id === String(state.taskId)
        && state.currentTask.runtimeExtensionBindings?.includes("local_browser")
      )
      || Object.values(state.taskRuntimeExtensions || {}).some(
        (metadata) => metadata.kind === "local_browser",
      )
    )
    return hasBoundLocalBrowser
      ? [{
          kind: "computer_use" as const,
          label: t("chatPage.input.localBrowser.chipLabel"),
          detail: t("chatPage.input.localBrowser.label"),
        }]
      : []
  }, [
    state.currentTask?.id,
    state.currentTask?.runtimeExtensionBindings,
    state.taskId,
    state.taskRuntimeExtensions,
    t,
  ])
  const isFilePreviewOpen = !filesDisabled && state.filePreview.isOpen
  const anyPreviewOpen = mode === "page" && (isFilePreviewOpen || dagPreviewOpen)
  const hideDelegatedChildTraces = Boolean(onAgentExecutionClick)
  const shouldHideWorkforceInternalTrace = useCallback(
    (event: unknown) =>
      hideDelegatedChildTraces && (
        isDelegatedChildTraceEvent(event) ||
        isWorkforceAgentToolTraceEvent(event)
      ),
    [hideDelegatedChildTraces],
  )
  const managerTraceEvents = useMemo(
    () => Array.isArray(state.traceEvents)
      ? state.traceEvents.filter(
        (event: unknown) => !shouldHideWorkforceInternalTrace(event),
      )
      : [],
    [shouldHideWorkforceInternalTrace, state.traceEvents],
  )

  const openDagPreview = useCallback(() => {
    closeFilePreview()
    setDagPreviewOpen(true)
  }, [closeFilePreview])

  // Upload-only mode keeps collecting files although `filesDisabled` closes
  // every request that reads a file back.
  const filesBlocked = filesDisabled && !attachments

  const selectedFiles = attachmentFiles ?? files
  // The newest selection. A send reads it once it has completed, because the
  // visitor may have changed the files while it was in flight.
  const latestFilesRef = useRef(selectedFiles)
  latestFilesRef.current = selectedFiles

  const updateFiles = (next: File[]) => {
    latestFilesRef.current = next
    setFiles(next)
    onAttachmentFilesChange?.(next)
  }

  const handleSend = async (message: string, config?: any, filesToSend?: File[]) => {
    const outboundFiles = filesBlocked ? [] : (filesToSend || selectedFiles)
    if (messageQueue) {
      // A message held for the turn in progress carries no files and leaves
      // the selection alone.
      const outcome = await messageQueue.submit(
        message,
        { hasFiles: outboundFiles.length > 0, clientMessageId: config?.clientMessageId },
        () => (onSend ?? sendMessage)(message, config, outboundFiles),
      )
      if (outcome === "queued") return
    } else {
      await (onSend ?? sendMessage)(message, config, outboundFiles)
    }
    // Only the files this send carried leave the selection: files added while
    // it was in flight, and in session mode files kept hidden while uploads
    // are not offered, stay.
    updateFiles(latestFilesRef.current.filter((file) => !outboundFiles.includes(file)))
  }

  const messageItems = useMemo<CombinedItem[]>(() => {
    const items = state.messages
      .filter((message: any) => message.role === "user" || message.isResult || message.isSystemNotice || message.visualization !== undefined)
      .map((message: any) => {
        const id = message.id || `${message.role}-${toTimestampMs(message.timestamp)}`
        return {
          id,
          role: message.role,
          content: message.content,
          rawContent: message.rawContent,
          providerFailure: message.providerFailure,
          timestamp: toTimestampMs(message.timestamp),
          status: message.status,
          isStreamingFinalAnswer: isStreamingFinalAnswerMessage({
            id,
            role: message.role,
            isResult: message.isResult,
          }),
          traceEvents: message.traceEvents?.filter(
            (event: unknown) => !shouldHideWorkforceInternalTrace(event),
          ),
          interactions: message.interactions,
          interactionRequestId: message.interactionRequestId,
          resultCard: message.resultCard,
          visualization: message.visualization,
          isSystemNotice: message.isSystemNotice,
        }
      })

    items.sort((a, b) => a.timestamp - b.timestamp)
    return items
  }, [shouldHideWorkforceInternalTrace, state.messages])

  const lastMessageItem = [...messageItems]
    .reverse()
    .find((item) => !item.isSystemNotice && item.visualization === undefined)
  const hasFinalAssistantMessage =
    !!lastMessageItem &&
    lastMessageItem.role === "assistant" &&
    !(
      lastMessageItem.isStreamingFinalAnswer &&
      lastMessageItem.status === "failed"
    )

  // A visualization payload (including the null fallback marker) is visible
  // content for the latest turn, so the turn does not render an empty process
  // or virtual status beside it. It is not a final answer: waiting prompts and
  // failure placeholders still render through the virtual message.
  const latestTurnHasVisualization = useMemo(() => {
    for (let i = messageItems.length - 1; i >= 0; i--) {
      const item = messageItems[i]
      if (item.isSystemNotice) continue
      if (item.role === "user") return false
      if (item.role === "assistant" && item.visualization !== undefined) return true
    }
    return false
  }, [messageItems])

  const waitingPrompt = useMemo(
    () => findWaitingPrompt(state.currentTask, managerTraceEvents),
    [managerTraceEvents, state.currentTask]
  )
  const waitingInteractions = useMemo(
    () => findWaitingInteractions(state.currentTask, managerTraceEvents),
    [managerTraceEvents, state.currentTask]
  )
  const waitingConnectorIdentity = useMemo(
    () => connectorOccurrenceIdentity(waitingInteractions),
    [waitingInteractions]
  )
  // The authoritative task snapshot is the only source allowed to restore a
  // connector card with no transcript row. Only its explicit waiting
  // interactions count: a trace-derived waiting occurrence is history, not a
  // live card the panel may persist. The restored row belongs to this task
  // while its save is in flight, including after waiting_for_user ends.
  const currentSnapshotWaitingCard = useMemo<SnapshotWaitingCard | null>(() => {
    const currentTask = state.currentTask
    if (
      !currentTask
      || state.taskId === null
      || currentTask.id !== String(state.taskId)
      || currentTask.status !== "waiting_for_user"
      || state.isHistoryLoading
      || state.isReplaying
    ) {
      return null
    }
    const interactions = currentTask.waitingInteractions?.length
      ? currentTask.waitingInteractions
      : undefined
    const identity = connectorOccurrenceIdentity(interactions)
    if (!interactions || !identity) {
      return null
    }
    const timestamp = findWaitingEventTimestamp(
      managerTraceEvents,
      identity,
    ) || toTimestampMs(currentTask.updatedAt) || toTimestampMs(currentTask.createdAt)
    return {
      taskId: String(state.taskId),
      identity,
      interactions,
      prompt: waitingPrompt,
      requestId: currentTask.waitingRequestId,
      timestamp,
    }
  }, [
    managerTraceEvents,
    state.currentTask,
    state.isHistoryLoading,
    state.isReplaying,
    state.taskId,
    waitingPrompt,
  ])

  const transcriptConnectorIdentities = useMemo(() => {
    const identities = new Set<string>()
    for (const item of messageItems) {
      if (item.role !== "assistant") continue
      const identity = connectorOccurrenceIdentity(item.interactions)
      if (identity) identities.add(identity)
    }
    return identities
  }, [messageItems])

  useEffect(() => {
    if (state.taskId === null) {
      setSnapshotWaitingCards((previous) => (previous.length === 0 ? previous : []))
      return
    }
    const taskId = String(state.taskId)
    setSnapshotWaitingCards((previous) => {
      const kept = previous.filter(
        (card) => card.taskId === taskId && !transcriptConnectorIdentities.has(card.identity),
      )
      const nextCard =
        currentSnapshotWaitingCard
        && !transcriptConnectorIdentities.has(currentSnapshotWaitingCard.identity)
          ? currentSnapshotWaitingCard
          : null
      if (!nextCard) {
        return kept.length === previous.length ? previous : kept
      }
      const existingIndex = kept.findIndex(
        (card) => card.identity === nextCard.identity,
      )
      if (existingIndex >= 0) {
        const existing = kept[existingIndex]
        if (
          existing.timestamp === nextCard.timestamp
          && existing.prompt === nextCard.prompt
          && existing.requestId === nextCard.requestId
          && existing.interactions === nextCard.interactions
        ) {
          return previous
        }
        return kept.map((card, index) =>
          index === existingIndex ? nextCard : card,
        )
      }
      return [...kept, nextCard]
    })
  }, [currentSnapshotWaitingCard, state.taskId, transcriptConnectorIdentities])

  const timelineItems = useMemo<CombinedItem[]>(() => {
    const taskId = state.taskId === null ? null : String(state.taskId)
    const sortedMessages = [...messageItems].sort((a, b) => a.timestamp - b.timestamp)
    const baseItems: CombinedItem[] = sortedMessages.map((item, index) => {
      const identity = item.role === "assistant"
        ? connectorOccurrenceIdentity(item.interactions)
        : undefined
      return {
        ...item,
        traceEvents: undefined,
        timelineKey: identity && taskId ? `connector-card-${taskId}-${identity}` : undefined,
        timelineOrder: index * 2 + 1,
      }
    })

    // A connector occurrence is one card. Keep the newest real row when a
    // replay or late delivery repeats it.
    const latestRealCardIdByIdentity = new Map<string, string>()
    for (const item of baseItems) {
      if (item.role !== "assistant") continue
      const identity = connectorOccurrenceIdentity(item.interactions)
      if (identity) latestRealCardIdByIdentity.set(identity, item.id)
    }
    const realCardIdentities = new Set(latestRealCardIdByIdentity.keys())
    const renderableBaseItems = realCardIdentities.size === 0
      ? baseItems
      : baseItems.filter((item) => {
        if (item.role !== "assistant") return true
        const identity = connectorOccurrenceIdentity(item.interactions)
        return !identity || latestRealCardIdByIdentity.get(identity) === item.id
      })

    const snapshotCardsByIdentity = new Map<string, SnapshotWaitingCard>()
    snapshotWaitingCards
      .filter((card) => taskId !== null && card.taskId === taskId)
      .forEach((card) => snapshotCardsByIdentity.set(card.identity, card))
    if (currentSnapshotWaitingCard) {
      snapshotCardsByIdentity.set(
        currentSnapshotWaitingCard.identity,
        currentSnapshotWaitingCard,
      )
    }
    const snapshotItems: CombinedItem[] = Array.from(snapshotCardsByIdentity.values())
      .filter((card) => !realCardIdentities.has(card.identity))
      .map((card, index) => ({
        id: `waiting-card-${card.taskId}-${card.identity}`,
        timelineKey: `connector-card-${card.taskId}-${card.identity}`,
        role: "assistant",
        content: card.prompt,
        timestamp: card.timestamp,
        interactions: card.interactions,
        interactionRequestId: card.requestId,
        showEmptyStatus: false,
        timelineOrder: (sortedMessages.length + index) * 2 + 1,
      }))

    const items: CombinedItem[] = [...renderableBaseItems, ...snapshotItems]

    type TimelineProcessEvent = {
      event_id?: string
      event_type?: string
      timestamp?: unknown
      data?: Record<string, unknown>
      [key: string]: unknown
    }

    const processEventsById = new Map<string, TimelineProcessEvent>()
    const addProcessEvent = (event: unknown, fallbackKey: string) => {
      if (!event || typeof event !== "object") {
        return
      }
      const processEvent = event as TimelineProcessEvent
      const eventKey =
        typeof processEvent.event_id === "string" && processEvent.event_id
          ? processEvent.event_id
          : fallbackKey
      if (!processEventsById.has(eventKey)) {
        processEventsById.set(eventKey, processEvent)
      }
    }

    if (managerTraceEvents.length > 0) {
      managerTraceEvents.forEach((event: unknown, index: number) => {
        addProcessEvent(event, `state-${index}`)
      })
    }
    messageItems.forEach((item) => {
      item.traceEvents?.forEach((event, index) => {
        addProcessEvent(event, `${item.id}-${index}`)
      })
    })

    const processEvents = Array.from(processEventsById.values())
    if (processEvents.length === 0) {
      items.sort(
        (a, b) =>
          a.timestamp - b.timestamp ||
          (a.timelineOrder ?? Number.MAX_SAFE_INTEGER) -
          (b.timelineOrder ?? Number.MAX_SAFE_INTEGER)
      )
      return items
    }

    const userTurnAnchors = getUserTimelineAnchors(sortedMessages)
    const userTurnCount = userTurnAnchors.length

    type ConnectorBoundary = {
      key: string
      timestamp: number
    }
    const boundariesByGroup = new Map<number, ConnectorBoundary[]>()
    items.forEach((item) => {
      if (item.role !== "assistant") return
      const identity = connectorOccurrenceIdentity(item.interactions)
      if (!identity) return
      const groupIndex =
        item.timestamp > 0
          ? getProcessGroupIndex(userTurnAnchors, item.timestamp)
          : userTurnCount
      const boundary: ConnectorBoundary = {
        key: item.timelineKey || identity,
        timestamp: item.timestamp,
      }
      const group = boundariesByGroup.get(groupIndex) || []
      group.push(boundary)
      boundariesByGroup.set(groupIndex, group)
    })
    boundariesByGroup.forEach((boundaries) => {
      boundaries.sort((a, b) => a.timestamp - b.timestamp || a.key.localeCompare(b.key))
    })

    const processGroups = new Map<number, TimelineProcessEvent[]>()
    processEvents.forEach((event) => {
      const eventTime = toTimestampMs(event.timestamp)
      // Events with a missing/invalid timestamp (eventTime === 0) must not be
      // grouped ahead of the first user turn; attach them to the current turn.
      const groupIndex =
        eventTime > 0
          ? getProcessGroupIndex(userTurnAnchors, eventTime)
          : userTurnCount
      const group = processGroups.get(groupIndex) || []
      group.push(event)
      processGroups.set(groupIndex, group)
    })

    const rawGroupEntries = Array.from(processGroups.entries()).sort((a, b) => a[0] - b[0])
    const latestGroupIndex =
      rawGroupEntries.length > 0 ? rawGroupEntries[rawGroupEntries.length - 1][0] : -1

    type ProcessGroupSegment = {
      groupIndex: number
      events: TimelineProcessEvent[]
      boundaryBefore?: ConnectorBoundary
      startsAfterLatestCard: boolean
    }

    const groupEntries: ProcessGroupSegment[] = []
    rawGroupEntries.forEach(([groupIndex, events]) => {
      const boundaries = boundariesByGroup.get(groupIndex) || []
      // A turn with no connector card keeps its events exactly as replayed;
      // there is nothing to split around and reordering could change a trace.
      if (boundaries.length === 0) {
        groupEntries.push({
          groupIndex,
          events,
          startsAfterLatestCard: true,
        })
        return
      }

      const ordered = events
        .map((event) => {
          const eventTime = toTimestampMs(event.timestamp)
          return { event, eventTime }
        })
        .sort((a, b) => a.eventTime - b.eventTime)

      const segments: TimelineProcessEvent[][] = [[]]
      const boundaryBeforeSegment: Array<ConnectorBoundary | undefined> = [undefined]
      // A settlement reopens the call it belongs to. Pin every event carrying
      // the same invocation id to the segment that first carried that call, so
      // a post-card START/END pair never becomes a second renderer/action.
      const invocationSegments = new Map<string, number>()
      let nextBoundaryIndex = 0

      for (const { event, eventTime } of ordered) {
        const data = event.data && typeof event.data === "object" ? event.data : undefined
        const invocationId = typeof data?.invocation_id === "string" && data.invocation_id
          ? data.invocation_id
          : undefined
        const pinnedSegment = invocationId
          ? invocationSegments.get(invocationId)
          : undefined

        let segmentIndex: number
        if (pinnedSegment !== undefined) {
          segmentIndex = pinnedSegment
        } else {
          // Cross every card before this event, but commit the pointer only
          // when a genuine start opens a segment. A lone late end stays with
          // the work it closes and must not consume the next card.
          let crossedBoundary: ConnectorBoundary | undefined
          let crossedBoundaryIndex = nextBoundaryIndex
          while (
            crossedBoundaryIndex < boundaries.length
            && boundaries[crossedBoundaryIndex].timestamp < eventTime
          ) {
            crossedBoundary = boundaries[crossedBoundaryIndex]
            crossedBoundaryIndex += 1
          }
          const startsNewWork =
            event.event_type === "react_task_start"
            || event.event_type === "task_start_react"
            || event.event_type === "tool_execution_start"
          if (crossedBoundary && startsNewWork) {
            segments.push([])
            boundaryBeforeSegment.push(crossedBoundary)
            nextBoundaryIndex = crossedBoundaryIndex
            segmentIndex = segments.length - 1
          } else {
            // A start before the next card is still the same resumed segment:
            // react -> tool, or two starts in the same stretch of work.
            segmentIndex = segments.length - 1
          }
        }

        if (invocationId !== undefined && !invocationSegments.has(invocationId)) {
          invocationSegments.set(invocationId, segmentIndex)
        }
        segments[segmentIndex].push(event)
      }

      const latestBoundary = boundaries[boundaries.length - 1]
      segments.forEach((segmentEvents, segmentIndex) => {
        if (segmentEvents.length === 0) return
        const firstTimestamp = segmentEvents
          .map((event) => toTimestampMs(event.timestamp))
          .find((timestamp) => timestamp > 0)
        groupEntries.push({
          groupIndex,
          events: segmentEvents,
          boundaryBefore: boundaryBeforeSegment[segmentIndex],
          startsAfterLatestCard: firstTimestamp !== undefined
            && firstTimestamp > latestBoundary.timestamp,
        })
      })
    })

    groupEntries.forEach(({
      groupIndex,
      events,
      boundaryBefore,
      startsAfterLatestCard,
    }, index) => {
      if (events.length === 0) {
        return
      }

      // Use only valid (>0) event timestamps; a missing/zero timestamp on any
      // event would otherwise drag the whole group to the top of the timeline.
      const validEventTimes = events
        .map((event) => toTimestampMs(event.timestamp))
        .filter((ts) => ts > 0)
      let groupTimestamp = validEventTimes.length
        ? Math.min(...validEventTimes)
        : 0
      // A process segment belongs after the user turn it was anchored to; never
      // let it sort above that turn's message (fixes replay ordering).
      const anchor = userTurnAnchors[groupIndex - 1]
      if (anchor && groupTimestamp <= anchor.timestamp) {
        groupTimestamp = anchor.timestamp + 1
      }
      if (boundaryBefore && groupTimestamp <= boundaryBefore.timestamp) {
        groupTimestamp = boundaryBefore.timestamp + 1
      }
      const isVisitorStoppedGroup =
        !!anchor && state.stoppedTurnAnchorIds.includes(anchor.id)
      const shouldShowEmptyStatus =
        !hasFinalAssistantMessage &&
        (!latestTurnHasVisualization || isVisitorStoppedGroup) &&
        groupIndex === latestGroupIndex &&
        groupIndex >= userTurnCount &&
        startsAfterLatestCard
      const isCurrentTurnGroup =
        groupIndex >= userTurnCount &&
        groupIndex === latestGroupIndex &&
        startsAfterLatestCard
      const inferredProcessStatus = resolveTraceProcessStatus({ traceEvents: events })
      // A connector can resume without starting a new segment. Only the last
      // segment can inherit the failed outcome, even if it began before the card.
      const isLastSegment = groupEntries[index + 1]?.groupIndex !== groupIndex
      const nextAnchor = userTurnAnchors[groupIndex]
      const failedProviderGroup = isLastSegment && events.some(traceProviderFailure) && (
        nextAnchor
          ? sortedMessages.findLast(item =>
              item.role === "assistant" && !item.isSystemNotice
              && item.timestamp >= (anchor?.timestamp ?? 0) && item.timestamp < nextAnchor.timestamp
            )?.status === "failed"
          : state.currentTask?.status === "failed"
      )
      // A turn the visitor stopped is recorded by the id of the user message
      // that opened it (the group's anchor). That record outranks both the
      // task status and the inferred status, for the current turn and for
      // earlier ones, so the group carries no "failed" status either and
      // never takes the turn's task-id failure reference. It is kept while
      // the same task stays bound and is cleared when the bound task changes
      // or the conversation or its messages are reset. When a bubble follows
      // the group, that bubble already says the turn was interrupted, so the
      // process does not repeat it; when nothing follows (the group still
      // shows the empty status), the process keeps its "Interrupted" line,
      // since nothing else on screen says so.
      const processStatus = isVisitorStoppedGroup
        ? "interrupted"
        : failedProviderGroup
        ? "failed"
        : isCurrentTurnGroup
        ? resolveTraceProcessStatus({
            processStatus: state.currentTask?.status,
            traceEvents: events,
          })
        // A later user turn, or a later card in the same turn, closes this
        // process segment. If the old trace has no terminal event (for example,
        // a server restart interrupted a nested Agent call), do not leave it
        // spinning forever after replay.
        : inferredProcessStatus || "completed"

      const firstEvent = events[0]
      const processIdentity = boundaryBefore?.key
        ?? `${groupIndex}-${firstEvent?.event_id || groupTimestamp}`
      const processItemKey = `process-${processIdentity}`
      items.push({
        id: processItemKey,
        timelineKey: processItemKey,
        role: "assistant",
        content: null,
        timestamp: groupTimestamp,
        status:
          shouldShowEmptyStatus && !isVisitorStoppedGroup
            ? state.currentTask?.status
            : undefined,
        traceEvents: events,
        showEmptyStatus: shouldShowEmptyStatus,
        processStatus,
        showInterruptedStatus:
          isVisitorStoppedGroup && !shouldShowEmptyStatus ? false : undefined,
        timelineOrder: groupIndex * 2,
      })
    })

    items.sort(
      (a, b) =>
        a.timestamp - b.timestamp ||
        (a.timelineOrder ?? Number.MAX_SAFE_INTEGER) -
        (b.timelineOrder ?? Number.MAX_SAFE_INTEGER)
    )
    return items
  }, [
    currentSnapshotWaitingCard,
    hasFinalAssistantMessage,
    latestTurnHasVisualization,
    managerTraceEvents,
    messageItems,
    snapshotWaitingCards,
    state.currentTask?.status,
    state.stoppedTurnAnchorIds,
    state.taskId,
  ])

  // A turn can include a failed stream, process steps and a terminal row.
  // The final result owns both the user-facing failure and the task ID.
  const { failureRows, lastTurnHasFailureReference } = useMemo(() => {
    // A row with no translation override keeps its existing failure text.
    const failureRows = new Map<string, ProviderFailureKey | undefined>()
    let turn: CombinedItem[] = []
    let visitorStopped = false
    let lastTurnHasReference = false
    const closeTurn = (latest = false) => {
      // A failed stream is an attempt. Wait for settlement before exposing a
      // failure, and never reuse its raw exception as a user-facing answer.
      const recovered = turn.findLast(item =>
        !item.traceEvents && (item.status === "completed" || item.status === "failed")
      )?.status === "completed"
      const streamFailed = !visitorStopped && (latest ? state.currentTask?.status === "failed" : !recovered)
      const failed = turn.filter(item => isAssistantFailure(item) && (!item.isStreamingFinalAnswer || streamFailed))
      const resultRows = failed.filter((item) => !Array.isArray(item.traceEvents))
      const chosen = resultRows.findLast((item) => !item.isStreamingFinalAnswer)
        ?? resultRows.at(-1) ?? failed.at(-1)
      if (chosen) {
        // A trace may describe an earlier attempt, so only a terminal result can select specific guidance.
        const genericFailure = chosen.isStreamingFinalAnswer || chosen.traceEvents?.some(traceProviderFailure)
        failureRows.set(chosen.id, chosen.providerFailure ?? (genericFailure ? "common.errors.taskFailed" : undefined))
      }
      lastTurnHasReference = Boolean(chosen)
      turn = []
    }
    timelineItems.forEach((item) => {
      // An inline notice is neither a failed result nor evidence of recovery.
      if (item.isSystemNotice) return
      if (item.role === "user") {
        closeTurn()
        visitorStopped = state.stoppedTurnAnchorIds.includes(item.id)
        return
      }
      turn.push(item)
    })
    closeTurn(true)
    return { failureRows, lastTurnHasFailureReference: lastTurnHasReference }
  }, [timelineItems, state.currentTask?.status, state.stoppedTurnAnchorIds])

  const currentTurnTraceEvents = useMemo(() => {
    if (latestTurnHasVisualization || managerTraceEvents.length === 0) {
      return []
    }

    const sortedMessages = [...messageItems].sort((a, b) => a.timestamp - b.timestamp)
    const userTurnAnchors = getUserTimelineAnchors(sortedMessages)
    const userTurnCount = userTurnAnchors.length
    if (userTurnCount === 0) {
      return managerTraceEvents
    }

    return managerTraceEvents.filter((event: any) => {
      const eventTime = toTimestampMs(event?.timestamp)
      return getProcessGroupIndex(userTurnAnchors, eventTime) >= userTurnCount
    })
  }, [latestTurnHasVisualization, managerTraceEvents, messageItems])

  const activeWaitingMessageId = useMemo(() => {
    if (state.currentTask?.status !== "waiting_for_user") {
      return null
    }

    // A connector card is only active when it carries the occurrence the task
    // waits on now. Matching wording would keep a retired card live when the
    // same prompt returns with a new interaction id.
    if (waitingConnectorIdentity) {
      for (let i = timelineItems.length - 1; i >= 0; i--) {
        const item = timelineItems[i]
        if (
          item.role === "assistant"
          && connectorOccurrenceIdentity(item.interactions) === waitingConnectorIdentity
        ) {
          return item.id
        }
      }
      return null
    }

    if (waitingPrompt) {
      const normalizedPrompt = waitingPrompt.trim()
      for (let i = timelineItems.length - 1; i >= 0; i--) {
        const item = timelineItems[i]
        if (item.role === "assistant" && typeof item.content === "string" && item.content.trim() === normalizedPrompt && item.visualization === undefined) {
          return item.id
        }
      }
    }

    for (let i = timelineItems.length - 1; i >= 0; i--) {
      const item = timelineItems[i]
      if (item.role === "assistant" && item.interactions && item.interactions.length > 0) {
        return item.id
      }
    }

    return null
  }, [state.currentTask?.status, timelineItems, waitingConnectorIdentity, waitingPrompt])
  // A connector card already in the transcript owns the wait. The virtual
  // message must not render its prompt or interactions a second time.
  const hasActiveWaitingConnectorCard = Boolean(
    waitingConnectorIdentity && activeWaitingMessageId,
  )

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView?.({ behavior: "smooth" })
  }, [state.messages, state.steps, voiceOrbShown])

  useEffect(() => {
    if (isFilePreviewOpen) {
      setDagPreviewOpen(false)
    }
  }, [isFilePreviewOpen])

  useEffect(() => {
    if (filesDisabled) {
      setFiles([])
    }
  }, [filesDisabled])

  useEffect(() => {
    if (filesDisabled) return

    const handleFilePreviewEvent = (event: Event) => {
      const { filePath, fileName, allFiles, currentIndex } = (event as CustomEvent<any>).detail || {}
      if (!filePath) return
      if (Array.isArray(allFiles) && allFiles.length > 0) {
        openFilePreview(filePath, fileName, allFiles, typeof currentIndex === "number" ? currentIndex : 0)
      } else {
        openFilePreview(filePath, fileName)
      }
    }

    window.addEventListener("openFilePreview", handleFilePreviewEvent as EventListener)
    return () => window.removeEventListener("openFilePreview", handleFilePreviewEvent as EventListener)
  }, [filesDisabled, openFilePreview])

  const handleDownload = async () => {
    if (filesDisabled) return

    try {
      if (!state.filePreview.fileId) return
      const response = await fileAccess.request(getFileDownloadUrl(state.filePreview.fileId))
      if (!response.ok) {
        throw new Error(`Download failed: ${response.statusText}`)
      }

      const blob = await response.blob()
      const url = window.URL.createObjectURL(blob)
      const link = document.createElement("a")
      link.href = url
      link.download = state.filePreview.fileName || "download"
      document.body.appendChild(link)
      link.click()
      document.body.removeChild(link)
      window.URL.revokeObjectURL(url)
    } catch (error) {
      console.error("Failed to download file:", error)
    }
  }

  const handleMouseDown = useCallback((event: React.MouseEvent) => {
    event.preventDefault()
    setIsDragging(true)
  }, [])

  const handleMouseMove = useCallback((event: MouseEvent) => {
    if (!isDragging || !containerRef.current) return
    const containerRect = containerRef.current.getBoundingClientRect()
    const nextWidth = Math.min(80, Math.max(20, ((event.clientX - containerRect.left) / containerRect.width) * 100))
    setLeftWidth(nextWidth)
  }, [isDragging])

  const handleMouseUp = useCallback(() => {
    setIsDragging(false)
  }, [])

  useEffect(() => {
    if (!isDragging) {
      document.body.style.cursor = ""
      document.body.style.userSelect = ""
      return
    }

    document.body.style.cursor = "col-resize"
    document.body.style.userSelect = "none"
    window.addEventListener("mousemove", handleMouseMove, { passive: true })
    window.addEventListener("mouseup", handleMouseUp)

    return () => {
      window.removeEventListener("mousemove", handleMouseMove)
      window.removeEventListener("mouseup", handleMouseUp)
      document.body.style.cursor = ""
      document.body.style.userSelect = ""
    }
  }, [isDragging, handleMouseMove, handleMouseUp])

  const dagreGraph = new dagre.graphlib.Graph()
  dagreGraph.setGraph({
    rankdir: dagLayout === "LR" ? "LR" : "TB",
    nodesep: 80,
    ranksep: 100,
    marginx: 20,
    marginy: 20,
  })
  dagreGraph.setDefaultEdgeLabel(() => "")

  const validSteps = state.steps.filter((step: any) => step && typeof step.id === "string" && step.id.trim() !== "")
  validSteps.forEach((step: any, index: number) => {
    try {
      dagreGraph.setNode(step.id, {
        label: step.name || `Step ${index + 1}`,
        width: 250,
        height: 200,
      })
    } catch (error) {
      console.error("Error adding node to dagre:", step, error)
    }
  })
  validSteps.forEach((step: any) => {
    if (!Array.isArray(step.dependencies)) return
    step.dependencies.forEach((depId: string) => {
      if (!depId || typeof depId !== "string" || depId.trim() === "") {
        return
      }
      const depStep = validSteps.find((candidate: any) => candidate.id === depId)
      if (depStep) {
        try {
          dagreGraph.setEdge(depId, step.id, {})
        } catch (error) {
          console.error("Error adding edge to dagre:", `${depId} -> ${step.id}`, error)
        }
      }
    })
  })

  let dagreLayoutSuccessful = true
  try {
    dagre.layout(dagreGraph)
  } catch (error) {
    dagreLayoutSuccessful = false
    console.error("Dagre layout failed:", error)
  }

  const dagNodes = state.steps.map((step: any, index: number) => {
    let node: any
    let safeNode: any
    if (!step.id || typeof step.id !== "string" || step.id.trim() === "") {
      safeNode = { x: (index % 3) * 300, y: Math.floor(index / 3) * 250 }
    } else if (dagreLayoutSuccessful) {
      try {
        node = dagreGraph.node(step.id)
        safeNode = typeof node === "object" && node !== null ? node : { x: (index % 3) * 300, y: Math.floor(index / 3) * 250 }
      } catch (error) {
        safeNode = { x: (index % 3) * 300, y: Math.floor(index / 3) * 250 }
      }
    } else {
      safeNode = { x: (index % 3) * 300, y: Math.floor(index / 3) * 250 }
    }
    return {
      id: step.id || `step-${index}`,
      type: "default",
      position: { x: (safeNode.x || 0) - 125, y: (safeNode.y || 0) - 100 },
      data: {
        label: step.name || `Step ${index + 1}`,
        status: step.status,
        description: step.description,
        tool_names: step.tool_names,
        started_at: step.started_at,
        completed_at: step.completed_at,
        result: step.result_data,
        conditional_branches: step.conditional_branches,
        required_branch: step.required_branch,
        is_conditional: step.is_conditional,
      },
    }
  })

  const validNodeIds = new Set(validSteps.map((step: any) => step.id))
  const dagEdges: any[] = []
  if (dagreLayoutSuccessful) {
    validSteps.forEach((step: any) => {
      if (!Array.isArray(step.dependencies)) {
        return
      }
      step.dependencies.forEach((depId: string) => {
        if (!depId || typeof depId !== "string" || depId.trim() === "") {
          return
        }
        if (validNodeIds.has(depId) && validNodeIds.has(step.id)) {
          dagEdges.push({
            id: `${depId}-${step.id}`,
            source: depId,
            target: step.id,
            data: {},
          })
        }
      })
    })
  }

  // "replanning" is a real, live phase the backend emits for a mid-run
  // replan (dag.py's on_dag_execution) - it's planning-like in exactly the
  // same way "planning" is (no NEW plan/graph to show yet), so it must show
  // the same in-progress indicator rather than falling through unrecognized.
  // Unlike "planning" (the very first plan, where dagNodes is naturally
  // still empty), a mid-run replan keeps the SAME turn_id as the run it's
  // revising, so app-context-chat's turn_id-based reset never clears the
  // prior plan's dagNodes - gating on dagNodes.length === 0 the same way
  // "planning" does would let the OLD, about-to-be-superseded graph keep
  // rendering as if it were still current for the whole replan. Show the
  // loading state unconditionally for "replanning" instead.
  const isPlanning =
    (dagNodes.length === 0 && state.dagExecution?.phase === "planning")
    || state.dagExecution?.phase === "replanning"
  const hasError = dagNodes.length === 0 && (state.dagExecution?.phase === "failed" || state.currentTask?.status === "failed")
  const shouldShowHistoryLoading =
    timelineItems.length === 0 &&
    state.isHistoryLoading
  // A user's own pause needs no explanation; a system interruption does.
  // Only for the viewed task: right after a switch currentTask can still be
  // the previous one.
  const interruptionReason = state.currentTask?.id === String(state.taskId)
    && state.currentTask.status === "paused"
    && state.currentTask.autoRecovery?.reason
    && state.currentTask.autoRecovery.reason !== "user_pause"
    ? state.currentTask.autoRecovery.reason
    : undefined
  // Automatic resume replaces the "click resume" advice while it applies to
  // the pause shown (the reducer drops it once the task leaves that fence).
  const autoResume = state.currentTask?.id === String(state.taskId)
    && state.currentTask.status === "paused"
    ? state.currentTask.autoResume
    : undefined
  const providerRetriesExhausted = interruptionReason === "llm_unavailable"
    && autoResume?.status === "stopped"
    && (autoResume.stopReason === "limit_reached" || autoResume.stopReason === "expired")
  const isSupersededAutoResume = autoResume?.status === "stopped"
    && autoResume.stopReason === "superseded"
  const showStoppedResumeAction = autoResume?.status === "stopped"
    && !isSupersededAutoResume
    && taskControlsEnabled
  const showCancelAutoResumeAction = autoResume?.status === "scheduled"
    && taskControlsEnabled
  const cancelAutoResume = useCallback(async () => {
    if (
      isCancellingAutoResume
      || state.taskId === null
      || autoResume?.status !== "scheduled"
    ) return

    const taskId = state.taskId
    const runId = autoResume.runId
    setIsCancellingAutoResume(true)
    try {
      const result = await cancelTaskAutoResume(taskId, runId)
      if (!result.ok) {
        toast.error(t(cancelAutoResumeErrorKey(result.failure)))
        return
      }

      dispatch({ type: "RECONCILE_AUTO_RESUME_CANCEL", payload: result.snapshot })
      if (result.snapshot.outcome === "resume_in_progress") {
        toast.info(t("taskInterruption.autoResumeAlreadyStarted"))
      } else if (result.snapshot.outcome === "not_pending") {
        toast.info(t("taskInterruption.autoResumeNotPending"))
      }
    } finally {
      setIsCancellingAutoResume(false)
    }
  }, [
    autoResume,
    dispatch,
    isCancellingAutoResume,
    state.taskId,
    t,
  ])
  // The virtual message belongs to the latest turn, so it follows that turn's
  // stopped record the same way the process groups above do, including taking
  // no task-id failure reference. It only appears while the turn has no answer
  // and no trace group of its own, so its "Interrupted" line is then the
  // turn's only sign of the interruption and stays on.
  const latestUserMessage = [...state.messages]
    .reverse()
    .find((message) => message.role === "user")
  const isLatestTurnVisitorStopped =
    !!latestUserMessage && state.stoppedTurnAnchorIds.includes(latestUserMessage.id)
  const shouldShowVirtualMessage =
    (state.isProcessing ||
      state.currentTask?.status === "paused" ||
      state.currentTask?.status === "waiting_for_user" ||
      state.currentTask?.status === "failed") &&
    !hasFinalAssistantMessage &&
    !(state.currentTask?.status === "failed" && lastTurnHasFailureReference) &&
    (!latestTurnHasVisualization ||
      state.currentTask?.status === "waiting_for_user" ||
      state.currentTask?.status === "failed") &&
    !timelineItems.some((item) => item.showEmptyStatus)
  const virtualWaitingContent =
    state.currentTask?.status === "waiting_for_user" && !hasActiveWaitingConnectorCard
      ? waitingPrompt
      : null
  const virtualWaitingInteractions =
    state.currentTask?.status === "waiting_for_user" && !hasActiveWaitingConnectorCard
      ? waitingInteractions
      : undefined
  return (
    <div
      ref={containerRef}
      {...accentAttributes}
      className={cn(
        "h-full bg-background relative transition-all flex overflow-hidden",
        anyPreviewOpen ? "flex-row items-stretch" : "flex-col",
        mode === "embedded-preview" && "border-0",
        className
      )}
    >
      <div
        style={{ width: anyPreviewOpen ? `${leftWidth}%` : "100%" }}
        className={cn(anyPreviewOpen ? "" : "flex-1", "min-w-0 flex flex-col min-h-0 transition-[width] duration-0 relative")}
      >
        {connectionNotice === "lost" && (
          <div role="status" className="mx-4 mt-3 rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900 dark:bg-amber-950 dark:text-amber-100">
            {t("clientErrors.connectionLost")}
          </div>
        )}
        {state.streamRecoveryTaskId === state.taskId && state.taskId !== null && (
          <div role="status" className="mx-4 mt-3 rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900 dark:bg-amber-950 dark:text-amber-100">
            {t("sharedStream.interrupted")}
          </div>
        )}
        {(autoResume || interruptionReason) && (
          <div data-testid="task-interruption-notice" className="mx-4 mt-3 flex items-center gap-3 rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900 dark:bg-amber-950 dark:text-amber-100">
            <span role="status" className="flex-1">
              {providerRetriesExhausted && state.taskId !== null
                ? <>{t("common.errors.modelUnavailable")} ({t("common.errors.taskIdReference", { id: state.taskId })})</>
                : autoResume
                  ? autoResumeNotice(autoResume, t, locale)
                  : t(interruptionNoticeKey(interruptionReason as string))}
            </span>
            {showCancelAutoResumeAction && (
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={isCancellingAutoResume}
                onClick={() => void cancelAutoResume()}
                className="shrink-0 border-amber-400 bg-transparent hover:bg-amber-100 dark:hover:bg-amber-900"
              >
                {t(isCancellingAutoResume
                  ? "taskInterruption.cancellingAutoResume"
                  : "taskInterruption.cancelAutoResume")}
              </Button>
            )}
            {showStoppedResumeAction && (
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={resumeTask}
                className="shrink-0 border-amber-400 bg-transparent hover:bg-amber-100 dark:hover:bg-amber-900"
              >
                {t("agent.input.actions.resumeTask")}
              </Button>
            )}
          </div>
        )}
        <div className="min-h-0 flex-1 overflow-y-auto">
          <main className={cn("mx-auto px-4 relative z-0 transition-all", mode === "page" ? "container max-w-4xl py-8" : "max-w-3xl py-4")}>
            <div className={cn(mode === "page" ? "space-y-6 pb-4" : "space-y-4 pb-4")}>
              {shouldShowHistoryLoading ? (
                <div className={cn("flex flex-col items-center justify-center py-16 text-center", mode === "page" ? "min-h-[60vh]" : "min-h-[40vh]")}>
                  <div className="relative mb-6">
                    <div className="w-16 h-16 rounded-2xl bg-muted/30 flex items-center justify-center animate-pulse">
                      <Loader2 className="w-8 h-8 text-primary animate-spin" />
                    </div>
                  </div>
                  <h2 className="text-xl font-medium mb-2 text-foreground/80">
                    {t("common.loading")}
                  </h2>
                </div>
              ) : (
                <>
                  {leadingContent}
                  {timelineItems.map((item) => {
                    if (item.isSystemNotice) {
                      return <CompactionNotice key={item.id} text={item.content as string} />
                    }
                    // A failed stream and its settlement can have different IDs.
                    // Keep process steps, but draw only the selected failure bubble.
                    const duplicateFailure = isAssistantFailure(item) && !failureRows.has(item.id)
                    if (duplicateFailure && !item.traceEvents) return null
                    // A failed final-answer stream always renders as failed; a
                    // verbatim terminal reason (#893) only needs the flag when
                    // the trace is hidden, so its raw text gets the generic
                    // replacement in ChatMessage.
                    const isFailedResultMessage =
                      item.status === "failed" &&
                      (item.isStreamingFinalAnswer || !showProcessView || failureRows.get(item.id) !== undefined)
                    return (
                      <ChatMessage
                        key={item.timelineKey ?? item.id}
                        role={item.role}
                        suppressFailure={duplicateFailure}
                        providerFailure={failureRows.get(item.id)}
                        content={item.content}
                        rawContent={item.rawContent}
                        traceEvents={item.traceEvents as any || []}
                        showProcessView={showProcessView}
                        toolCallsOnly={toolCallsOnly}
                        collapseProcessSteps={collapseProcessSteps}
                        showInterruptedStatus={item.showInterruptedStatus}
                        processStatus={item.status === "interrupted" ? "interrupted" : item.processStatus}
                        taskStatus={
                          isFailedResultMessage
                            ? "failed"
                            : item.showEmptyStatus
                              ? item.status
                              : undefined
                        }
                        timestamp={item.timestamp}
                        interactions={item.interactions}
                        interactionRequestId={item.interactionRequestId}
                        resultCard={item.resultCard}
                        visualization={item.visualization}
                        interactionsActive={item.id === activeWaitingMessageId}
                        showEmptyStatus={failureRows.get(item.id) !== undefined || item.showEmptyStatus}
                        contextBadges={item.role === "user" ? userMessageContextBadges : undefined}
                        taskRuntimeExtensionMetadata={item.role === "user" ? {
                          bindings:
                            state.currentTask?.id === String(state.taskId)
                              ? state.currentTask.runtimeExtensionBindings || []
                              : [],
                          publicMetadata: state.taskRuntimeExtensions || {},
                        } : undefined}
                        onOpenExecutionPlan={showDagPreview ? openDagPreview : undefined}
                        onAgentExecutionClick={onAgentExecutionClick}
                        failureTaskId={
                          failureRows.has(item.id) ? state.taskId : undefined
                        }
                        connectionNotice={connectionNotice}
                        agent={agent}
                      />
                    )
                  })}

                  {shouldShowVirtualMessage && (
                    <ChatMessage
                      role="assistant"
                      content={virtualWaitingContent}
                      traceEvents={currentTurnTraceEvents as any || []}
                      showProcessView={showProcessView}
                      toolCallsOnly={toolCallsOnly}
                      collapseProcessSteps={collapseProcessSteps}
                      isVirtual
                      processStatus={isLatestTurnVisitorStopped ? "interrupted" : state.currentTask?.status}
                      taskStatus={state.currentTask?.status}
                      interactions={virtualWaitingInteractions}
                      interactionRequestId={state.currentTask?.status === "waiting_for_user" ? state.currentTask.waitingRequestId : undefined}
                      interactionsActive={virtualWaitingInteractions !== undefined}
                      onOpenExecutionPlan={showDagPreview ? openDagPreview : undefined}
                      onAgentExecutionClick={onAgentExecutionClick}
                      failureTaskId={
                        !isLatestTurnVisitorStopped &&
                        !lastTurnHasFailureReference &&
                        state.currentTask?.id === String(state.taskId) &&
                        state.currentTask.status === "failed"
                          ? state.taskId
                          : undefined
                      }
                      connectionNotice={connectionNotice}
                      agent={agent}
                    />
                  )}
                </>
              )}
              {state.currentTask?.id === String(state.taskId)
                && state.currentTask.status === "completed"
                && !state.isProcessing
                && state.currentTask.completionOutcome && (
                <div role="status" className={cn("flex items-center gap-2 text-sm", state.currentTask.completionOutcome === "completed" ? "text-muted-foreground" : "text-amber-600 dark:text-amber-400")}>
                  {state.currentTask.completionOutcome === "completed" ? <CheckCircle2 className="h-4 w-4" /> : <AlertCircle className="h-4 w-4" />}
                  {t(`taskCompletion.${state.currentTask.completionOutcome}`)}
                </div>
              )}
              {/* Room for the floating orb so the last message stays readable. */}
              {voiceOrbShown && <div className="h-28" aria-hidden="true" />}
              <div ref={messagesEndRef} />
            </div>
          </main>
        </div>

        <div className={cn("relative flex-shrink-0 z-10 glass", mode === "page" ? "pb-2 sm:pb-6" : "border-t bg-card/30 p-4")}>
          <div className={cn("mx-auto px-4", mode === "page" ? "container max-w-4xl" : "max-w-3xl px-0")}>
            {showTaskActions && (
              <div className="mb-2 flex min-w-0 flex-wrap items-center gap-2 sm:mb-4 sm:gap-3">
                <div className="flex min-w-0 items-center gap-2">
                  {showTaskFiles && !filesDisabled && (
                    <TaskFileManager taskId={state.taskId} onPreview={(fileId, fileName) => openFilePreview(fileId, fileName)}>
                      <Button type="button" variant="outline" className="h-9 w-9 shrink-0 rounded-xl bg-card/80 p-0 sm:h-auto sm:w-auto sm:px-3 sm:py-2 text-sm" title={t("files.header.title")} aria-label={t("files.header.title")}>
                        <FolderOpen className="h-4 w-4 sm:mr-1 sm:h-3.5 sm:w-3.5" />
                        <span className="hidden sm:inline">{t("files.header.title")}</span>
                      </Button>
                    </TaskFileManager>
                  )}
                </div>

                {showTokenUsage && (
                  <div className="ml-auto flex min-w-0 items-center gap-2 sm:gap-3">
                    {state.contextUsage && (
                      <div className="inline-flex shrink-0 items-center rounded-xl border bg-card/80 px-2 py-2 text-xs sm:px-3 sm:text-sm">
                        <ContextUsageRing
                          tokens={state.contextUsage.tokens}
                          threshold={state.contextUsage.threshold}
                        />
                      </div>
                    )}
                    <TokenUsageDisplay taskId={state.taskId} isRunning={state.currentTask?.status === "running"} />
                  </div>
                )}
              </div>
            )}

            {voiceConversationEnabled && voiceInputEnabled && taskControlsEnabled && (
              <VoiceConversation
                open={voiceOpen}
                onOpenChange={setVoiceOpen}
                taskId={state.taskId}
                messages={state.messages}
                busy={state.isProcessing || isMessageDeliveryPending || ["running", "pending", "pause_requested", "resume_requested"].includes(state.currentTask?.status || "")}
                waiting={state.currentTask?.status === "waiting_for_user"}
                disabled={!isConnected || isConversationResetPending || isSessionInteractionLocked}
                onInterrupt={() => {
                  if (state.isProcessing || state.currentTask?.status === "running") { pauseTask(); return true }
                  return false
                }}
                onSend={async (text, clientMessageId) => {
                  await sendMessage(text, {
                    clientMessageId,
                    metadata: state.currentTask?.status === "waiting_for_user" && state.currentTask.waitingRequestId
                      ? { request_id: state.currentTask.waitingRequestId } : undefined,
                  }, [])
                }}
              />
            )}
            {/* Floats over the message area above the actions row, so it takes
                no space and pushes nothing up. */}
            {voiceOrbCall && (
              <div className="pointer-events-none absolute bottom-full left-1/2 mb-3 -translate-x-1/2">
                <VoiceOrb call={voiceOrbCall} className="h-[88px] w-[88px]" />
              </div>
            )}
            {messageQueue && (
              <QueuedMessageList
                queue={messageQueue}
                canContinue={newTurnDelivery === "supported" && sessionConversationState === "bound"}
                canSendNow={
                  newTurnDelivery === "supported"
                  && sendNowDelivery === "supported"
                  && sessionConversationState === "bound"
                  && sessionConversationAttachment !== "pending"
                }
              />
            )}
            <ChatInput
              onSend={handleSend}
              currentInteractionRequestId={
                state.currentTask?.status === "waiting_for_user" &&
                state.currentTask.id === String(state.taskId)
                  ? state.currentTask.waitingRequestId
                  : undefined
              }
              isLoading={
                state.isProcessing
                || isConversationResetPending
                || isMessageDeliveryPending
                || isSessionInteractionLocked
                || attachmentsBusy
              }
              files={filesBlocked ? [] : selectedFiles}
              onFilesChange={filesBlocked ? undefined : updateFiles}
              showModeToggle={false}
              hideConfig={hideConfig}
              taskStatus={state.currentTask?.status}
              onPause={taskControlsEnabled ? pauseTask : undefined}
              onResume={taskControlsEnabled && !isSupersededAutoResume ? resumeTask : undefined}
              onStop={canStopTask ? stopTask : undefined}
              stopState={stopState}
              taskConfig={state.currentTask ? {
                model: state.currentTask.modelId || state.currentTask.modelName,
                smallFastModel: state.currentTask.smallFastModelId,
                visualModel: state.currentTask.visualModelId,
                compactModel: state.currentTask.compactModelId,
                executionMode: state.currentTask.executionMode,
              } : undefined}
              readOnlyConfig={true}
              filesDisabled={filesDisabled}
              attachments={attachments}
              attachmentStatuses={attachmentStatuses}
              onRetryAttachment={onRetryAttachment}
              attachmentsBusy={attachmentsBusy}
              voiceInputEnabled={voiceInputEnabled}
              onVoiceConversation={onProvidedVoiceConversation
                ?? (voiceConversationEnabled && taskControlsEnabled ? () => setVoiceOpen(true) : undefined)}
              voiceConversationSource={onProvidedVoiceConversation ? "provided" : "account"}
              voiceConversationDisabled={!isConnected || isConversationResetPending || isSessionInteractionLocked}
              hideFileUpload={hideFileUpload || filesBlocked}
              compact={compactInput}
              minHeightClass={compactInput ? "min-h-[44px]" : mode === "page" ? "min-h-[104px] sm:min-h-[130px]" : undefined}
              autoFocus={autoFocusInput}
              uploadFile={uploadFile}
              deferFileUpload={deferFileUpload}
            />
          </div>
        </div>
      </div>

      {anyPreviewOpen && (
        <div
          onMouseDown={handleMouseDown}
          className={cn("relative w-1 cursor-col-resize group z-[100] flex-shrink-0 hover:bg-primary/20 active:bg-primary/40 transition-colors", isDragging ? "bg-primary/40" : "bg-transparent")}
        >
          <div className="absolute inset-y-0 left-1/2 -translate-x-1/2 w-[1px] bg-border group-hover:bg-primary group-hover:w-[2px] transition-all" />
          <div className="absolute inset-y-0 -left-2 -right-2" />
        </div>
      )}

      {anyPreviewOpen && (
        <div
          style={{ width: `${100 - leftWidth}%`, pointerEvents: isDragging ? "none" : "auto" }}
          className="flex-shrink-0 px-2 py-6 overflow-hidden relative"
        >
          <PreviewSheet
            open={isFilePreviewOpen || dagPreviewOpen}
            onOpenChange={(open) => {
              if (!open) {
                closeFilePreview()
                setDagPreviewOpen(false)
              }
            }}
            title={isFilePreviewOpen ? <>{state.filePreview.fileName}</> : t("chatPage.executionPlan.title")}
            actions={isFilePreviewOpen ? (
              <FilePreviewActionButtons
                viewMode={state.filePreview.viewMode}
                onViewModeChange={(mode) => dispatch({ type: "SET_FILE_PREVIEW_MODE", payload: mode })}
                fileName={state.filePreview.fileName || ""}
                onDownload={handleDownload}
                showText={true}
              />
            ) : null}
          >
            <div className="w-full h-full">
              {isFilePreviewOpen ? (
                <FilePreviewContent open={isFilePreviewOpen} />
              ) : (
                <CenterPanel
                  dagExecution={state.dagExecution}
                  dagNodes={dagNodes}
                  dagEdges={dagEdges as any}
                  dagLayout={dagLayout}
                  onLayoutChange={setDagLayout}
                  isPlanning={isPlanning}
                  hasError={hasError}
                  currentTaskStatus={state.currentTask?.status}
                  onRefresh={() => requestStatus()}
                  onFileClick={filesDisabled ? undefined : openFilePreview}
                />
              )}
            </div>
          </PreviewSheet>
        </div>
      )}

      {isDragging && <div className="fixed inset-0 z-[99] cursor-col-resize" />}
    </div>
  )
}
