"use client"

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Loader2, MessageSquarePlus } from "lucide-react"
import { ChatStartScreen } from "@/components/chat/ChatStartScreen"
import { WidgetVoiceConversation } from "@/components/chat/widget-voice-conversation"
import { TaskConversationPanel } from "@/components/task/task-conversation-panel"
import { WidgetChatStartScreen, WidgetWelcomeMessage } from "@/components/widget/widget-chat-start"
import {
  iconButtonClassName,
  tintedIconButtonClassName,
  WidgetChromeControls,
} from "@/components/widget/widget-chrome-controls"
import { AppProvider, useApp, type AppProviderTransportConfig } from "@/contexts/app-context-chat"
import { useWidgetInitialMessage } from "@/hooks/use-widget-initial-message"
import { useWidgetOpenMessage, W_SEND_FAILED } from "@/hooks/use-widget-open-message"
import { resolveReportedTimezone } from "@/hooks/use-websocket"
import { usePublicFileAccessPolicy } from "@/contexts/file-access-context"
import { VoiceCallStoreProvider } from "@/contexts/voice-call-store"
import { classifyWidgetVoiceEvent, WIDGET_BUSY_TASK_STATUSES, widgetAnswerRequestId } from "@/hooks/use-widget-voice-call"
import { useI18n } from "@/contexts/i18n-context"
import { uploadPublicChatFile } from "@/lib/public-chat-file-upload"
import { normalizeUploadFileIds } from "@/lib/upload-file-ids"
import { clientErrorTranslationKey } from "@/lib/client-errors"
import { notifySendFailure } from "@/lib/send-failure-notice"
import { isStreamingFinalAnswerMessage } from "@/lib/streaming-final-answer"
import { pageMayUseMicrophone } from "@/lib/widget-microphone"
import { normalizeTaskStatus } from "@/lib/task-status"
import { requestPromptContext } from "@/lib/widget-parent-message"
import {
  DEFAULT_WIDGET_CHAT_APPEARANCE,
  parseWidgetChatAppearance,
  readableTextColor,
  type WidgetChatAppearance,
} from "@/lib/widget-appearance"
import {
  getApiUrl,
  getWsUrl,
} from "@/lib/utils"
import type { VoiceAudioTransport } from "@/lib/voice-audio"
import { websocketAuthProtocols } from "@/lib/websocket-auth"

interface PublicAgentChatPageProps {
  authMode: "widget" | "share"
  routeToken: string
  guestId?: string | null
  searchAgentId?: number | null
  embedTicket?: string | null
  widgetKey?: string | null
  showToolProcess?: boolean
}

type PublicAuthResult = {
  access_token: string
  agent_id?: number | null
  agent_name?: string | null
  agent_logo?: string | null
  agent_description?: string | null
  suggested_prompts?: string[] | null
  // Set instead of agent_id when the share token exposes a workforce.
  workforce_id?: number | null
  // The server offers voice calls to this widget visitor. Missing means no.
  voice_enabled?: boolean | null
  // The owner-set widget appearance; see parseWidgetChatAppearance.
  appearance?: unknown
}

// A voice call is offered only to an embedded widget whose server said so, and
// only where the page can use the microphone: as a top-level page, or in an
// iframe widget.js delegated the microphone to (it adds voice=1 unless the
// site set data-voice="false"), and only where pageMayUseMicrophone() finds
// the page secure and not blocked by a permissions policy. voice=1 is an
// unsigned hint that any page can add to the URL itself and is not a
// permission: whether voice calls are offered is decided by the server
// (voice_enabled in the login response), and the voice endpoints check again
// on every request.
function widgetVoiceCallOffered(authMode: "widget" | "share", voiceEnabled: boolean | null | undefined): boolean {
  if (authMode !== "widget" || voiceEnabled !== true) return false
  let topLevel = false
  try { topLevel = window.self === window.top } catch { topLevel = false }
  const delegated = topLevel || new URLSearchParams(window.location.search).get("voice") === "1"
  return delegated && pageMayUseMicrophone()
}

interface PublicConversationContentProps {
  authMode: "widget" | "share"
  routeToken: string
  normalizedGuestId?: string | null
  accessToken: string
  agentId: number | null
  workforceId: number | null
  agentName: string | null
  agentLogo: string | null
  agentDescription: string | null
  suggestedPrompts: string[]
  // Only the embedded widget has one; share links keep the default look.
  appearance?: WidgetChatAppearance
  onAuthInvalidated?: () => void
  voiceCallOffered?: boolean
  showToolProcess?: boolean
}

// WS-close reasons that mean "this session isn't usable as-is" rather than a
// transport failure — used to distinguish a recoverable auth/isolation denial
// (recoverable by dropping the stale task/token and starting fresh) from a
// generic connection drop (must not wipe the session). #973. NOT the
// non-recoverable causes: "Share link is unavailable" is emitted when the owner
// disabled the link, unpublished the agent/workforce, or the channel
// mismatches, so treating it as recoverable would trigger a pointless clear +
// re-auth round-trip that still lands on the terminal error.
//   - "Task not found or access denied": the per-guest isolation denial — a
//     returning visitor's persisted taskId belongs to another (or a pre-#973)
//     guest — or a deleted task; both recover the same way. The backend
//     deliberately reuses its not-found detail for guest mismatches so task
//     ids can't be enumerated (see _require_share_guest_owns_task). Backend
//     HTTPException.detail surfaced as event.reason on a 4003.
//   - "Access denied": use-websocket.ts's fallback when a 4003 carries no
//     reason.
//   - "Invalid share token": the persisted guest JWT no longer validates
//     server-side (e.g. a mid-session secret rotation; plain expiry is already
//     caught proactively at mount by isShareTokenExpired). Recovery here drops
//     only the stale *task-id* key and lands the visitor on the start screen;
//     the token/auth-blob key is cleared separately by onAuthInvalidated when
//     the first send hits a task-create 401, which then re-auths. Without this,
//     the WS-resume path would strand the visitor with no send to trigger that.
const SHARE_ACCESS_DENIED_REASONS = new Set([
  "Task not found or access denied",
  "Access denied",
  "Invalid share token",
])

// localStorage.removeItem can throw in restricted contexts (private mode /
// sandboxed iframe). Every share-recovery path that clears a key must survive
// that so the in-memory session reset still proceeds. #973.
const safeRemoveItem = (key: string) => {
  try {
    localStorage.removeItem(key)
  } catch {
    // Non-fatal: the caller's state reset recovers the session regardless.
  }
}

// Decode a JWT's payload segment WITHOUT verifying its signature — a read-only
// liveness/identity pre-filter for client-side routing only. Every security
// decision (signature, expiry-on-use, isolation) stays server-side. Returns
// null on any malformed input so callers fall back to their safe default. #973.
const decodeJwtClaims = (token: string): Record<string, unknown> | null => {
  try {
    const payload = token.split(".")[1]
    if (!payload) {
      return null
    }
    const claims = JSON.parse(atob(payload.replace(/-/g, "+").replace(/_/g, "/")))
    return typeof claims === "object" && claims !== null ? claims : null
  } catch {
    return null
  }
}

// A persisted guest JWT past its exp (30-day TTL) is dead on arrival: reusing
// it fails every request, and over the WS-resume path it strands the visitor on
// a session that can never re-auth on its own. Treat an expired token as absent
// so the mount re-auths fresh, instead of relying on a failed connect to
// recover. Any parse failure falls through to the server (which fails closed).
const isShareTokenExpired = (token: string): boolean => {
  const exp = decodeJwtClaims(token)?.exp
  return typeof exp === "number" && exp * 1000 <= Date.now()
}

// The server-minted guest_id (#973) that scopes every piece of per-guest client
// state. It lives only inside the signed guest JWT, so derive it here to scope
// the persisted task-id key: a task-id minted under guest A can then never be
// read back under guest B's token (two-tab race, post-expiry re-auth, or a
// pre-#973 legacy token), which would otherwise leave that task permanently
// unreachable. Falls back to a stable bucket on any decode failure.
const guestIdFromToken = (token: string, fallback = "anonymous"): string => {
  const guestId = decodeJwtClaims(token)?.guest_id
  return typeof guestId === "string" && guestId ? guestId : fallback
}

type PublicMessageConfig = Record<string, unknown>

function PublicConversationContent({
  authMode,
  showToolProcess = false,
  routeToken,
  normalizedGuestId,
  accessToken,
  agentId,
  workforceId,
  agentName,
  agentLogo,
  agentDescription,
  suggestedPrompts,
  appearance = DEFAULT_WIDGET_CHAT_APPEARANCE,
  onAuthInvalidated,
  voiceCallOffered = false,
}: PublicConversationContentProps) {
  const {
    state,
    dispatch,
    sendMessage,
    requestStatus,
    runningSnapshotCount,
    setTaskId,
    connectionError,
    connectionPhase,
    isConnected,
    isMessageDeliveryPending,
    voiceInputEnabled,
    isSendInFlight,
    isTurnStarting,
  } = useApp()
  const { t } = useI18n()
  const [createTaskError, setCreateTaskError] = useState<string | null>(null)
  const [draftMessage, setDraftMessage] = useState("")
  const [draftFiles, setDraftFiles] = useState<File[]>([])
  const [isBootstrappingTask, setIsBootstrappingTask] = useState(false)
  const [hasResolvedStoredTask, setHasResolvedStoredTask] = useState(false)
  const openingTaskCreatedRef = useRef(false)
  const storageKey = authMode === "share"
    // Scope the persisted task-id by guest_id (decoded from the guest JWT) so a
    // task minted under one guest is never read back under another's token — a
    // two-tab race, a post-expiry re-auth, or a pre-#973 legacy token would
    // otherwise leave that task permanently unreachable. #973.
    ? `${authMode}_task_${routeToken}_${agentId ?? "anonymous"}_${guestIdFromToken(accessToken)}`
    // Include the owner id so two different widgets embedded on the same site
    // (which share a guest id) don't collide on one stored task. A workforce
    // widget has no agentId, so fall back to its workforceId.
    : `${authMode}_task_${agentId ?? (workforceId ? `wf${workforceId}` : "anonymous")}_${normalizedGuestId ?? "anonymous"}`
  const publicApiPrefix = authMode === "share" ? "/api/share" : "/api/widget"

  useEffect(() => {
    setHasResolvedStoredTask(false)
    const savedTaskId = localStorage.getItem(storageKey)
    if (!savedTaskId) {
      setTaskId(null, { navigate: false })
      setHasResolvedStoredTask(true)
      return
    }

    const parsedTaskId = parseInt(savedTaskId, 10)
    if (Number.isNaN(parsedTaskId)) {
      setTaskId(null, { navigate: false })
      setHasResolvedStoredTask(true)
      return
    }

    setTaskId(parsedTaskId, { navigate: false })
    setHasResolvedStoredTask(true)
  }, [setTaskId, storageKey])

  useEffect(() => {
    if (!hasResolvedStoredTask) {
      return
    }

    if (state.taskId) {
      localStorage.setItem(storageKey, state.taskId.toString())
      return
    }

    safeRemoveItem(storageKey)
  }, [hasResolvedStoredTask, state.taskId, storageKey])

  // Backstop recovery for a share session the server rejects mid-flight. The
  // guest-scoped storageKey above already makes a *foreign* taskId structurally
  // unreadable, so this covers the residual case where an otherwise-valid
  // session is denied at the WS layer — e.g. "Invalid share token" from a
  // mid-session secret rotation. The backend accepts the socket before its
  // auth check, so this close arrives as a real 4003 with its reason intact
  // (a pre-accept close would collapse to a bare 403 the browser reports as
  // code 1006). Drop the stale taskId and fall back to the start screen instead
  // of stranding the visitor on an error. Scoped to access-denied reasons so a
  // transient transport drop never wipes a live session. #973.
  useEffect(() => {
    if (authMode !== "share" || !connectionError || !state.taskId) {
      return
    }
    if (!SHARE_ACCESS_DENIED_REASONS.has(connectionError.message)) {
      return
    }
    safeRemoveItem(storageKey)
    setTaskId(null, { navigate: false })
  }, [authMode, connectionError, state.taskId, storageKey, setTaskId])

  // Ending a conversation is purely client-side: drop the persisted id and the
  // active taskId, and the visitor is back on the start screen; the next
  // message creates a fresh task through handleSend. #1039
  const handleNewConversation = useCallback(() => {
    safeRemoveItem(storageKey)
    setTaskId(null, { navigate: false })
    // Nulling taskId closes the socket, so no terminal WS event will ever
    // reset these. Left stale mid-run, currentTask pins the header on
    // "Connecting...", and isHistoryLoading (cleared by an onConnect timer
    // that may never have been scheduled) pins it on "Initializing".
    dispatch({ type: "SET_CURRENT_TASK", payload: null })
    dispatch({ type: "SET_HISTORY_LOADING", payload: false })
    setDraftMessage("")
    setDraftFiles([])
    setCreateTaskError(null)
  }, [dispatch, storageKey, setTaskId])

  const handleSend = useCallback(async (
    message: string,
    config?: PublicMessageConfig,
    files?: File[],
  ) => {
    if (state.taskId) {
      await sendMessage(message, config, files)
      return
    }

    // For a workforce share the first turn starts inside task creation, which
    // rejects an empty message server-side (400) — AFTER any files uploaded
    // above would already be orphaned. Guard the empty case here so files are
    // never uploaded for a turn that cannot start.
    if (workforceId && !message.trim()) {
      return
    }

    setIsBootstrappingTask(true)
    try {
      const taskPayload: Record<string, unknown> = {
        title: message,
        description: message,
      }
      if (authMode === "widget") {
        const promptContext = await requestPromptContext()
        if (promptContext && Object.keys(promptContext).length > 0) {
          taskPayload.prompt_context = promptContext
        }
      }
      // Workforce opening turns start inside this request and never reach
      // sendChatMessage, so the zone has to ride along here or the first
      // answer is rendered against UTC.
      const openingTimezone = resolveReportedTimezone()
      if (openingTimezone) {
        taskPayload.timezone = openingTimezone
      }
      if (agentId) {
        taskPayload.agent_id = agentId
      }

      setCreateTaskError(null)

      // Workforce shares start their first turn inside task creation, so any
      // opening-message attachments must be uploaded (task-lessly — no task
      // exists yet) and threaded in as file ids BEFORE the run begins;
      // otherwise the first turn never sees them.
      if (workforceId && files?.length) {
        const uploaded = await Promise.all(files.map((file) => uploadPublicChatFile({
          url: `${getApiUrl()}${publicApiPrefix}/files/upload`,
          accessToken,
          file,
          taskType: "task",
          fallbackError: t("files.uploadFailed"),
          formatError: (code) => t(clientErrorTranslationKey(code)),
        })))
        const uploadedFileIds = normalizeUploadFileIds(
          uploaded.map(item => item.file_id),
          files.length,
        )
        if (!uploadedFileIds) {
          throw new Error(t("clientErrors.uploadFailed"))
        }
        taskPayload.files = uploadedFileIds
      }

      const response = await fetch(`${getApiUrl()}${publicApiPrefix}/chat/task/create`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": `Bearer ${accessToken}`,
        },
        body: JSON.stringify(taskPayload),
      })

      if (!response.ok) {
        // A share task-create carries no task id, so 401/403 here means the
        // guest token itself is no longer valid (rotated/disabled link, or a
        // legacy token rejected post-#973). Drop the persisted token and force
        // a fresh auth rather than leaving the visitor on a dead session.
        if (authMode === "share" && (response.status === 401 || response.status === 403)) {
          safeRemoveItem(storageKey)
          onAuthInvalidated?.()
        }
        const errorData = await response.json().catch(() => null)
        const errorMessage = errorData?.detail || t("widgetChat.messages.error_init")
        setCreateTaskError(errorMessage)
        throw new Error(errorMessage)
      }

      const taskData = await response.json()
      const newTaskId = taskData.task_id
      if (typeof newTaskId !== "number") {
        throw new Error("Task creation failed")
      }

      setTaskId(newTaskId, { navigate: false })
      openingTaskCreatedRef.current = true
      dispatch({
        type: "SET_CURRENT_TASK",
        payload: {
          id: newTaskId.toString(),
          title: taskData.title || message,
          status: normalizeTaskStatus(taskData.status) || "pending",
          description: taskData.description || message,
          createdAt: taskData.created_at || new Date().toISOString(),
          updatedAt:
            taskData.updated_at
            || taskData.created_at
            || new Date().toISOString(),
          agentId: taskData.agent_id ?? agentId ?? undefined,
          agentName: taskData.agent_name || agentName || undefined,
          agentLogoUrl: taskData.agent_logo_url || agentLogo || undefined,
        },
      })

      if (!workforceId) {
        await sendMessage(message, { ...config, targetTaskId: newTaskId }, files)
      }
      // Workforce share sessions already started their first turn (with the
      // files threaded in above) inside task creation — the connection
      // replays it from history, so re-sending over the websocket would
      // duplicate the turn.
      setDraftMessage("")
      setDraftFiles([])
    } catch (error) {
      setIsBootstrappingTask(false)
      throw error
    }
  }, [accessToken, agentId, agentLogo, agentName, authMode, dispatch, onAuthInvalidated, publicApiPrefix, sendMessage, setTaskId, state.taskId, storageKey, t, workforceId])

  useEffect(() => {
    if (state.taskId || createTaskError) {
      setIsBootstrappingTask(false)
    }
  }, [createTaskError, state.taskId])

  useWidgetInitialMessage({
    ready: authMode === "widget" && hasResolvedStoredTask,
    hasConversation: state.taskId !== null,
    onMessage: (message) => {
      openingTaskCreatedRef.current = false
      return handleSend(message, undefined, []).catch(() => {
        if (openingTaskCreatedRef.current) return
        setCreateTaskError((current) => current ?? t("widgetChat.messages.error_init"))
      })
    },
  })

  const { request: openRequest, take: takeOpenRequest, failAllWaiting } = useWidgetOpenMessage({
    enabled: authMode === "widget",
  })
  // The conversation this driver last ended for an open message, so a taskId
  // is ended once while that reset is still being applied.
  const resetIssuedForTaskIdRef = useRef<number | null>(null)

  const taskStatus = state.currentTask?.status || ""
  // Whether words that must not enter the turn in progress have to wait.
  const turnBusy = state.taskId === null
    ? isBootstrappingTask || isSendInFlight
    : state.isProcessing || isMessageDeliveryPending || !isConnected || isSendInFlight
      || WIDGET_BUSY_TASK_STATUSES.includes(taskStatus)

  // A running snapshot can restore "running" after the answer rendered.
  // Remember that turn across probes and retries, never across a new turn.
  const runningTurn = state.taskId !== null && state.currentTask?.controlState === "running"
    ? `${state.taskId}:${state.currentTask.stateVersion}` : null
  const awaitingCompletion = taskStatus === "completed" && runningTurn !== null
  // V2 completes the streamed bubble without changing the task status.
  // A result already present during replay or a prior turn is not a new answer.
  // Live guidance can follow the stream bubble before it finishes in place.
  const latestAnswer = state.messages?.findLast(isStreamingFinalAnswerMessage)
  const resultId = latestAnswer?.status === "completed" ? latestAnswer.id : null
  const previousResultId = useRef(resultId)
  const [answeredTurn, setAnsweredTurn] = useState<string | null>(null)
  useEffect(() => {
    const newResult = resultId !== null && resultId !== previousResultId.current && !state.isHistoryLoading
    previousResultId.current = resultId
    if (runningTurn === null || awaitingCompletion || newResult) setAnsweredTurn(runningTurn)
  }, [awaitingCompletion, resultId, runningTurn, state.isHistoryLoading])

  // Bound silence, not settlement time. Each accepted running snapshot starts
  // a fresh probe window even if it confirms exactly the same task version.
  // A reconnect alone does not. requestStatus uses only the current open socket.
  const waitingSeq = openRequest?.continueConversation && runningTurn !== null
    && answeredTurn === runningTurn
    ? openRequest.seq : null
  useEffect(() => {
    if (waitingSeq === null) return
    const probe = () => {
      try {
        requestStatus()
      } catch {
        // A socket can close between the ready check and send. Keep the deadline.
      }
    }
    const first = window.setTimeout(probe, 5_000)
    const retry = window.setTimeout(probe, 10_000)
    const deadline = window.setTimeout(() => {
      if (!failAllWaiting(waitingSeq)) return
      console.warn(W_SEND_FAILED)
      notifySendFailure(null, t, { suppressConnectionLost: false })
    }, 15_000)
    return () => {
      window.clearTimeout(first)
      window.clearTimeout(retry)
      window.clearTimeout(deadline)
    }
  }, [failAllWaiting, requestStatus, runningSnapshotCount, t, waitingSeq])

  // XagentWidget.open(message) from the host page starts a new conversation,
  // one message at a time. A message waits in the hook while any send is in
  // flight: a task being created (isBootstrappingTask) or a send anywhere on the
  // page that has not settled (isSendInFlight), whose queued delivery a reset
  // would fail. With a conversation open it is first ended the way the "new
  // conversation" control ends it, and the send runs in a later render. The
  // taskId read here and the handleSend called here belong to the same render,
  // so that handleSend already sees no conversation.
  // With continueConversation an open conversation is kept instead. The server
  // would put a message sent during a turn into the answer being written, so the
  // message waits until no turn runs or is about to start, and until a new
  // connection has replayed the conversation, which is what shows its status.
  // It is then sent as a typed one is, also as the answer when the task waits on
  // a question. With the connection gone for good nothing more will show: the
  // send fails and the visitor is told.
  useEffect(() => {
    if (!openRequest) return
    if (!hasResolvedStoredTask || isBootstrappingTask || isSendInFlight) return
    const continued = openRequest.continueConversation && state.taskId !== null
    if (continued && connectionPhase !== "lost") {
      if (turnBusy || isTurnStarting || state.isHistoryLoading) return
      // ai_message can finish the visible answer before task_completed advances
      // the version. Sending now would let that old version change release the next question.
      if (awaitingCompletion) return
    }
    if (!continued && state.taskId !== null) {
      if (resetIssuedForTaskIdRef.current !== state.taskId) {
        resetIssuedForTaskIdRef.current = state.taskId
        handleNewConversation()
      }
      return
    }
    resetIssuedForTaskIdRef.current = null
    if (!takeOpenRequest(openRequest.seq)) return
    openingTaskCreatedRef.current = false
    const requestId = widgetAnswerRequestId(state.currentTask, state.taskId)
    handleSend(openRequest.message, requestId ? { metadata: { request_id: requestId } } : undefined, []).catch((error: unknown) => {
      console.warn(W_SEND_FAILED)
      // The notice the chat's input raises for its own failed send, from the
      // same helper. Once this message's own task exists the start screen's
      // input has been replaced, so a lost connection shows nothing; every other
      // failure raises the toast. A header error, when there is one, is
      // handleSend's own.
      notifySendFailure(error, t, { suppressConnectionLost: openingTaskCreatedRef.current })
    })
  }, [
    awaitingCompletion,
    connectionPhase,
    handleNewConversation,
    handleSend,
    hasResolvedStoredTask,
    isBootstrappingTask,
    isSendInFlight,
    isTurnStarting,
    openRequest,
    state.currentTask,
    state.isHistoryLoading,
    state.taskId,
    t,
    takeOpenRequest,
    turnBusy,
  ])

  const [voiceOpen, setVoiceOpen] = useState(false)
  const voiceTransport = useMemo<VoiceAudioTransport>(() => ({
    // Same handshake credential as the chat socket; the server picks the models.
    openAsrSocket: () => new WebSocket(`${getWsUrl().replace(/\/$/, "")}/api/widget/voice/asr`, websocketAuthProtocols(accessToken)),
    startFrame: { type: "start", format: "pcm", sample_rate: 16000 },
    requestTts: (text, signal) => fetch(`${getApiUrl()}/api/widget/voice/tts`, {
      method: "POST", signal,
      headers: { Authorization: `Bearer ${accessToken}`, "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    }),
    classify: classifyWidgetVoiceEvent,
  }), [accessToken])
  // Not connected yet, or a first message still in flight, only holds the
  // words back (turnBusy); a lost connection is what ends the call.
  const voiceDisabled = state.taskId !== null && connectionPhase === "lost"
  // Spoken words are sent exactly as the composer sends typed ones: with the
  // call's client message id, and answering the question the task is waiting
  // on (the same request id the conversation panel hands the composer).
  const sendSpoken = useCallback((text: string, clientMessageId: string) => {
    const requestId = widgetAnswerRequestId(state.currentTask, state.taskId)
    return handleSend(text, { clientMessageId, ...(requestId ? { metadata: { request_id: requestId } } : {}) }, [])
  }, [handleSend, state.currentTask, state.taskId])
  const openVoiceCall = useCallback(() => setVoiceOpen(true), [])
  const VoiceScope = voiceCallOffered ? VoiceCallStoreProvider : React.Fragment

  const resolvedAgentName = state.currentTask?.agentName || agentName || t("widgetChat.title")
  const resolvedAgentLogo = state.currentTask?.agentLogoUrl || agentLogo || null
  const resolvedAgentLogoSrc = resolvedAgentLogo
    ? resolvedAgentLogo.startsWith("http") ? resolvedAgentLogo : `${getApiUrl()}${resolvedAgentLogo.startsWith("/") ? "" : "/"}${resolvedAgentLogo}`
    : null
  // The owner's header logo stands for the agent in the header and beside the
  // welcome message; without one the agent's own logo does.
  // An owner logo that fails to load (deleted, unreachable) falls back to the
  // agent's own logo rather than a broken image.
  const [ownerLogoFailed, setOwnerLogoFailed] = useState(false)
  const ownerLogoSrc = appearance.headerLogoPath && !ownerLogoFailed
    ? `${getApiUrl()}${appearance.headerLogoPath}`
    : null
  const avatarSrc = ownerLogoSrc ?? resolvedAgentLogoSrc
  const handleAvatarError = ownerLogoSrc ? () => setOwnerLogoFailed(true) : undefined
  const headerColor = appearance.headerColor
  const headerStyle = headerColor
    ? { backgroundColor: headerColor, color: readableTextColor(headerColor) }
    : undefined
  const welcomeMessage = appearance.welcomeMessage || t("widgetChat.messages.welcome")
  const chatStyle = authMode === "widget"
  const shouldShowStartScreen = !state.taskId && hasResolvedStoredTask
  const showStatus = !createTaskError
  const statusText = state.isHistoryLoading
    ? t("widgetChat.status.initializing")
    : state.currentTask?.status === "running" || state.isProcessing || isBootstrappingTask
      ? t("widgetChat.status.connecting")
      : t("widgetChat.status.online")

  return (
    <div className="h-screen flex flex-col bg-background">
      <div
        className={headerStyle
          ? "flex-none p-4 shadow-sm z-10"
          : "flex-none p-4 border-b bg-card text-card-foreground shadow-sm z-10"}
        style={headerStyle}
        data-testid="widget-chat-header"
      >
        <div className="flex items-center gap-3">
          <div className="flex items-center justify-center w-8 h-8 rounded-full bg-primary/10 text-primary overflow-hidden">
            {avatarSrc ? (
              <img
                src={avatarSrc}
                alt={resolvedAgentName}
                className="w-full h-full object-cover"
                onError={handleAvatarError}
              />
            ) : (
              <div className="w-5 h-5 rounded-full bg-primary/20" />
            )}
          </div>
          <div>
            <h1 className="text-sm font-semibold">{resolvedAgentName}</h1>
            {showStatus ? (
              // Full text color on an owner header: the contrast choice only
              // just clears AA on a mid-tone color, with nothing to spare.
              <p className={headerStyle ? "text-xs" : "text-xs text-muted-foreground"}>{statusText}</p>
            ) : (
              // On a header in the owner's color the error keeps the header's
              // text color, so it stays readable whatever the color is.
              <p className={headerStyle ? "text-xs font-medium" : "text-xs text-destructive"}>{createTaskError}</p>
            )}
          </div>
          {/* A standalone share link has no parent widget.js to signal, so
              it keeps its own visible reset button instead of the "..."
              menu -- the embedded widget is the only mode that can be
              hidden from a host page. */}
          {authMode === "share" ? (
            state.taskId && (
              <button
                type="button"
                onClick={handleNewConversation}
                title={t("widgetChat.newConversation")}
                aria-label={t("widgetChat.newConversation")}
                className={`ml-auto ${iconButtonClassName}`}
              >
                <MessageSquarePlus className="w-4 h-4" />
              </button>
            )
          ) : (
            <WidgetChromeControls
              newConversation={state.taskId ? {
                label: t("widgetChat.newConversation"),
                onClick: handleNewConversation,
              } : undefined}
              buttonClassName={headerStyle ? tintedIconButtonClassName : undefined}
            />
          )}
        </div>
      </div>

      <VoiceScope>
      {voiceCallOffered && (
        <WidgetVoiceConversation
          transport={voiceTransport}
          taskId={state.taskId}
          messages={state.messages}
          busy={turnBusy}
          waiting={taskStatus === "waiting_for_user"}
          disabled={voiceDisabled}
          onSend={sendSpoken}
          // The widget socket accepts no pause: talking over the answer stops
          // the speech, and the words go once the current run has finished.
          onInterrupt={() => false}
          hostStart={hasResolvedStoredTask && (state.taskId === null || (isConnected && !state.isHistoryLoading))
            ? openVoiceCall : undefined}
          open={voiceOpen}
          onOpenChange={setVoiceOpen}
        />
      )}
      <div className="flex-1 min-h-0">
        {!hasResolvedStoredTask && !state.taskId ? (
          <div className="flex h-full items-center justify-center">
            <Loader2 className="w-6 h-6 animate-spin text-muted-foreground" />
          </div>
        ) : shouldShowStartScreen && chatStyle ? (
          <WidgetChatStartScreen
            welcomeMessage={welcomeMessage}
            agentName={resolvedAgentName}
            avatarUrl={avatarSrc}
            onAvatarError={handleAvatarError}
            prompts={suggestedPrompts}
            onSend={(message, files, config) => handleSend(message, config, files)}
            isSending={isBootstrappingTask || state.isProcessing}
            inputValue={draftMessage}
            onInputChange={setDraftMessage}
            files={draftFiles}
            onFilesChange={setDraftFiles}
            voiceInputEnabled={voiceInputEnabled}
            onVoiceConversation={voiceCallOffered ? openVoiceCall : undefined}
          />
        ) : shouldShowStartScreen ? (
          <div className="h-full overflow-y-auto">
            <main className="container max-w-4xl mx-auto px-4 py-8">
              <ChatStartScreen
                title={resolvedAgentName}
                description={agentDescription || undefined}
                prompts={suggestedPrompts}
                onSend={(message, files, config) => handleSend(message, config, files)}
                isSending={isBootstrappingTask || state.isProcessing}
                inputValue={draftMessage}
                onInputChange={setDraftMessage}
                files={draftFiles}
                onFilesChange={setDraftFiles}
                readOnlyConfig={true}
                hideConfig={true}
                compactInput={true}
                deferFileUpload={true}
                voiceInputEnabled={voiceInputEnabled}
                onVoiceConversation={voiceCallOffered ? openVoiceCall : undefined}
                voiceConversationSource={voiceCallOffered ? "provided" : "account"}
                autoFocus={true}
                inputMinHeightClass="min-h-[44px]"
              />
            </main>
          </div>
        ) : (
          <TaskConversationPanel
            mode="page"
            showTaskActions={false}
            showTokenUsage={false}
            showDagPreview={false}
            showTaskFiles={false}
            // Widgets can opt into tool activity. Share links keep their full trace.
            showProcessView={authMode === "share"}
            toolCallsOnly={showToolProcess}
            hideFileUpload={false}
            hideConfig={true}
            compactInput={true}
            deferFileUpload={true}
            onSend={handleSend}
            onProvidedVoiceConversation={voiceCallOffered ? openVoiceCall : undefined}
            leadingContent={chatStyle ? (
              <WidgetWelcomeMessage
                text={welcomeMessage}
                agentName={resolvedAgentName}
                avatarUrl={avatarSrc}
                onAvatarError={handleAvatarError}
              />
            ) : undefined}
          />
        )}
      </div>
      </VoiceScope>
    </div>
  )
}

export function PublicAgentChatPage({
  authMode,
  routeToken,
  guestId,
  searchAgentId = null,
  embedTicket = null,
  widgetKey = null,
  showToolProcess = false,
}: PublicAgentChatPageProps) {
  const { t } = useI18n()
  const normalizedGuestId = authMode === "widget" ? (guestId || "anonymous") : null
  const [isInitializing, setIsInitializing] = useState(true)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [authResult, setAuthResult] = useState<PublicAuthResult | null>(null)
  // Bumped to force a fresh /api/share/auth when a persisted guest token turns
  // out to be invalid (see onAuthInvalidated below).
  const [reauthNonce, setReauthNonce] = useState(0)

  // The guest token is minted server-side and carries the per-guest isolation
  // credential (#973). Persist it per share link and REUSE it across reloads
  // instead of re-authing every mount: re-authing would mint a new guest_id
  // each time, so a returning visitor's own tasks would fail the per-guest
  // check. Widget keeps its old behavior (its guest_id is client-supplied).
  const shareAuthStorageKey = authMode === "share" ? `share_auth_${routeToken}` : null

  const onAuthInvalidated = useCallback(() => {
    if (shareAuthStorageKey) {
      safeRemoveItem(shareAuthStorageKey)
    }
    setAuthResult(null)
    setIsInitializing(true)
    setReauthNonce((n) => n + 1)
  }, [shareAuthStorageKey])

  useEffect(() => {
    const persistShareAuth = (data: PublicAuthResult) => {
      if (!shareAuthStorageKey) {
        return
      }
      try {
        localStorage.setItem(shareAuthStorageKey, JSON.stringify(data))
      } catch {
        // Non-fatal: without persistence the visitor simply re-auths (and gets
        // a new guest session) on the next reload.
      }
    }

    const readPersistedShareAuth = (): PublicAuthResult | null => {
      if (!shareAuthStorageKey) {
        return null
      }
      try {
        const raw = localStorage.getItem(shareAuthStorageKey)
        if (!raw) {
          return null
        }
        const parsed: unknown = JSON.parse(raw)
        // Reject anything that isn't a well-shaped auth blob so a corrupt or
        // cross-version localStorage entry falls back to a clean re-auth rather
        // than flowing malformed values downstream. agent_id/workforce_id are
        // display/routing hints (never the isolation credential — that lives in
        // the signed guest JWT), but keep their optional-number contract intact.
        const isNullableNumber = (value: unknown) =>
          value === undefined || value === null || typeof value === "number"
        if (
          !parsed
          || typeof parsed !== "object"
          || typeof (parsed as PublicAuthResult).access_token !== "string"
          || !(parsed as PublicAuthResult).access_token
          || !isNullableNumber((parsed as PublicAuthResult).agent_id)
          || !isNullableNumber((parsed as PublicAuthResult).workforce_id)
        ) {
          return null
        }
        // Drop an expired token here so the mount re-auths fresh instead of
        // reusing a dead credential (which the WS-resume path can't recover
        // from on its own). #973.
        if (isShareTokenExpired((parsed as PublicAuthResult).access_token)) {
          return null
        }
        return parsed as PublicAuthResult
      } catch {
        return null
      }
    }

    const initPublicChat = async () => {
      try {
        const persisted = readPersistedShareAuth()
        if (persisted) {
          setAuthResult(persisted)
          setErrorMessage(null)
          return
        }

        const authPath = authMode === "share" ? "/api/share/auth" : "/api/widget/auth"
        const authPayload = authMode === "share"
          ? { share_token: routeToken }
          : {
              guest_id: normalizedGuestId,
              agent_id: searchAgentId,
              embed_ticket: embedTicket || undefined,
              // Direct visits (no embed ticket) authenticate with the widget
              // key carried in the opened URL.
              widget_key: embedTicket ? undefined : widgetKey || undefined,
            }

        const authResponse = await fetch(`${getApiUrl()}${authPath}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(authPayload),
        })

        if (!authResponse.ok) {
          const errorData = await authResponse.json().catch(() => null)
          throw new Error(errorData?.detail || "Widget authentication failed")
        }

        const authData = await authResponse.json()
        persistShareAuth(authData)
        setAuthResult(authData)
        setErrorMessage(null)
      } catch (error) {
        console.error(error)
        setErrorMessage((error as Error).message || t("widgetChat.messages.error_init"))
      } finally {
        setIsInitializing(false)
      }
    }

    initPublicChat()
  }, [authMode, embedTicket, widgetKey, normalizedGuestId, routeToken, searchAgentId, shareAuthStorageKey, reauthNonce, t])

  const publicAccessToken = authResult?.access_token ?? ""
  const fileAccess = usePublicFileAccessPolicy(publicAccessToken)

  const transport = useMemo<AppProviderTransportConfig>(() => ({
    legacyErrorProse: "untrusted",
    capabilities: {
      agentCards: "disabled",
      voice: "disabled",
      // Widget mode covers both the embedded iframe and direct top-level
      // visits to the widget URL; in either case the conversation has no
      // other home, so an in-tab navigation loses it. A "share" visitor has
      // an ordinary full page, where in-tab navigation is expected behavior.
      linksOpenInNewTab: authMode === "widget" ? "enabled" : "disabled",
    },
    // The guest token rides the WebSocket handshake headers (the shared
    // xagent-auth-v1 subprotocol scheme), never the URL.
    buildWebSocketUrl: ({ baseUrl, taskId }) =>
      `${baseUrl}/${authMode === "share" ? "api/share" : "api/widget"}/chat/ws/${taskId}`,
    fileAccess,
    uploadFiles: (files, params) =>
      Promise.all(files.map((file) =>
        uploadPublicChatFile({
          url: `${getApiUrl()}/${authMode === "share" ? "api/share" : "api/widget"}/files/upload`,
          accessToken: publicAccessToken,
          file,
          taskType: params.taskType,
          taskId: params.taskId,
          fallbackError: t("files.uploadFailed"),
          formatError: (code) => t(clientErrorTranslationKey(code)),
        }),
      )),
  }), [authMode, fileAccess, publicAccessToken, t])

  if (isInitializing) {
    return (
      <div className="h-screen flex items-center justify-center bg-background">
        <Loader2 className="w-6 h-6 animate-spin text-muted-foreground" />
      </div>
    )
  }

  if (!authResult || errorMessage) {
    return (
      <div className="h-screen flex items-center justify-center bg-background p-6">
        <div className="max-w-md text-center text-sm text-muted-foreground">
          {errorMessage || t("widgetChat.messages.error_init")}
        </div>
      </div>
    )
  }

  const resolvedAuthResult = authResult

  return (
    <AppProvider token={publicAccessToken} transport={transport}>
      <PublicConversationContent
        authMode={authMode}
        showToolProcess={authMode === "widget" && showToolProcess}
        routeToken={routeToken}
        normalizedGuestId={guestIdFromToken(resolvedAuthResult.access_token, normalizedGuestId ?? "anonymous")}
        accessToken={resolvedAuthResult.access_token}
        agentId={resolvedAuthResult.agent_id ?? searchAgentId ?? null}
        workforceId={resolvedAuthResult.workforce_id ?? null}
        agentName={resolvedAuthResult.agent_name ?? null}
        agentLogo={resolvedAuthResult.agent_logo ?? null}
        agentDescription={resolvedAuthResult.agent_description ?? null}
        suggestedPrompts={resolvedAuthResult.suggested_prompts ?? []}
        appearance={authMode === "widget" ? parseWidgetChatAppearance(resolvedAuthResult.appearance) : undefined}
        onAuthInvalidated={onAuthInvalidated}
        voiceCallOffered={widgetVoiceCallOffered(authMode, resolvedAuthResult.voice_enabled)}
      />
    </AppProvider>
  )
}
