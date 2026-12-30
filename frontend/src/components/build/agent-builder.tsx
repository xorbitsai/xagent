"use client"

import { formatToolCategory, describeToolCategory } from "@/lib/tool-category-labels"

import React, { useState, useEffect, useId, useRef, useMemo, useCallback } from "react"
import { ResizableThreeColumnLayout } from "@/components/layout/resizable-three-column-layout"
import { AgentBuilderChat, type AgentConfig } from "./agent-builder-chat"
import { AgentSaveConflictDialog } from "./agent-save-conflict-dialog"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Switch } from "@/components/ui/switch"
import { apiRequest, isJsonRecord } from "@/lib/api-wrapper"
import {
  getBackgroundJobFailureMessage,
  isBackgroundJobResponse,
  waitForBackgroundJob,
} from "@/lib/background-jobs"
import { getApiUrl } from "@/lib/utils"
import { isBuiltinModel, getModelSourceLabel } from "@/lib/models"
import { PlusCircle, MessageSquare, Upload, Settings2, Check, Zap, Wrench, BookOpen, Gauge, Sparkles, Loader2, X, Trash2, Bot, Brain, Webhook, CalendarClock, Mail, Eye, Workflow, AlertCircle, Copy, History, ListChecks } from "lucide-react"
import { ConnectMcpDialog } from "@/components/mcp/connect-mcp-dialog"
import { OfficialMcpSettingsDialog, type AppIntegration } from "@/components/mcp/official-mcp-settings-dialog"
import { NeedsReconnectBadge } from "@/components/mcp/needs-reconnect-badge"
import { useI18n } from "@/contexts/i18n-context"
import { useApp } from "@/contexts/app-context-chat"
import { useAuth } from "@/contexts/auth-context"
import { useMcpApps } from "@/contexts/mcp-apps-context"
import { renderFileMentionsHtml } from "@/components/chat/FileChip"
import { readSendDisposition, readSendErrorCode, readSendReason } from "@/components/chat/clarification-delivery"
import { clientErrorTranslationKey } from "@/lib/client-errors"
import type { TranslationKey } from "@/i18n/translations"
import { MultiSelect } from "@/components/ui/multi-select"
import { useFileMention } from "@/hooks/use-file-mention"
import { FileMentionDropdown } from "@/components/chat/FileMentionDropdown"
import {
  Select,
  SelectRadix,
  SelectTrigger,
  SelectValue,
  SelectContent,
  SelectItem,
} from "@/components/ui/select"
import {
  InfoTooltip,
} from "@/components/ui/tooltip"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { useRouter, useSearchParams } from "next/navigation"
import { confirmLeave, useLeaveGuard } from "@/lib/leave-guard"
import { KnowledgeBaseCreationDialog } from "@/components/kb/knowledge-base-creation-dialog"
import { toast } from "@/components/ui/sonner"
import { cn } from "@/lib/utils"
import { getBrandingFromEnv } from "@/lib/branding"
import {
  draftsFromDeclarations,
  promptContextFieldsKey,
  toPromptContextFieldsPayload,
  validatePromptContextFields,
  type PromptContextFieldDraft,
} from "@/lib/prompt-context-fields"
import { findMatchingMcpApp, findMatchingMcpServer, mcpNameMatches, resolveMcpToolSelector } from "@/lib/mcp-lookup"
import { isMcpSelectionConnected, needsReconnect, type McpConnectionStatus } from "@/lib/mcp-connection-status"
import { BuildFilePreviewSheet } from "./build-file-preview-sheet"
import { TaskConversationPanel } from "@/components/task/task-conversation-panel"
import { AgentTriggersDialog } from "./agent-triggers-dialog"
import { AgentSshBindings } from "./agent-ssh-bindings"
import { useAgentBuilderSettingsExtension } from "@/lib/agent-builder-settings-extension"
import { getAgentTaskHref } from "@/lib/agent-ui-access"
import { PromptContextFieldsEditor } from "./prompt-context-fields-editor"
import { AgentFlowView } from "./agent-flow-view"
import { AgentHistoryPanel } from "./agent-history-panel"
import { AgentActivityPanel } from "./agent-activity-panel"
import { useBuilderCatalog, type AgentModelConfig, type Model } from "./use-builder-catalog"
import { BuilderListStatus } from "./builder-list-status"
import {
  AgentTrigger,
  AgentTriggerType,
  FailedStagedTrigger,
  StagedTrigger,
  createAgentTrigger,
  createStagedTriggers,
  disableAgentTriggersOfType,
  listAgentTriggers,
  mergeUpdatedTriggers,
  stagedToCreatePayload,
  stagedToPseudoTrigger,
} from "@/lib/agent-triggers-api"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { copyToClipboard } from "@/lib/clipboard"
import {
  sanitizeUnsharedConnectors,
  sanitizeUnsharedKnowledgeBases,
  type UnsharedConnector,
  type UnsharedKnowledgeBase,
} from "@/lib/team-sharing-sanitizers"

interface AgentBuilderProps {
  agentId?: string
}

interface PreviewAttachment {
  file_id: string
  name: string
  size: number
  type?: string
}

interface PreviewRecord {
  taskId: number
  configKey: string | null
  message: string
  files: Array<File | PreviewAttachment>
}

interface TemplateRequirements {
  requiredSkills: string[]
  requiredToolCategories: string[]
  requiredMcpServers: string[]
  requiresKnowledgeBase: boolean
}

// Categories a user may never assign from the builder, mirroring the
// backend's AGENT_CONFIG_UNASSIGNABLE_CATEGORIES (which also strips them on
// write): `agent` (multi-agent delegation) is configured through Workforce
// instead (issue #802), and `other` is an internal fallback bucket.
const isAssignableToolCategory = (c: string) => c !== 'agent' && c !== 'other'

type ToolChoiceSetting = "default" | "required" | "auto"

const TOOL_CHOICE_OPTIONS: { value: ToolChoiceSetting; icon: typeof Zap }[] = [
  { value: "default", icon: Settings2 },
  { value: "required", icon: Wrench },
  { value: "auto", icon: Sparkles },
]

// The agent API reports null for "platform default"; the write API spells it "default".
function toolChoiceFromAgent(value: unknown): ToolChoiceSetting {
  return value === "required" || value === "auto" ? value : "default"
}

type ReasoningEffortSetting = "default" | "off" | "low" | "medium" | "high"

const REASONING_EFFORT_OPTIONS: { value: ReasoningEffortSetting; icon: typeof Zap }[] = [
  { value: "default", icon: Settings2 },
  { value: "off", icon: X },
  { value: "low", icon: Gauge },
  { value: "medium", icon: Gauge },
  { value: "high", icon: Gauge },
]

// The agent API reports null for "platform default"; the write API spells it "default".
function reasoningEffortFromAgent(value: unknown): ReasoningEffortSetting {
  return value === "off" || value === "low" || value === "medium" || value === "high" ? value : "default"
}

// The single extraction every tool_categories -> selectedMcpServers site
// must share: isDirty compares selectedMcpServers against this same
// extraction applied to originalData.tool_categories with a plain string
// compare, no name/id normalization -- so a caller that inlines its own
// copy and drifts from this one silently reintroduces a permanently-dirty
// isDirty state.
function mcpServerNamesFromToolCategories(categories: string[]): string[] {
  return categories
    .filter((c) => c.startsWith('mcp:'))
    .map((c) => c.replace('mcp:', ''))
}

function readNonEmptyString(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value.trim() : null
}

// Reduces a parsed error response body to a string that is safe to render.
// Accepts, in order: a string `detail`, the readable message of an object
// `detail`, the joined readable messages of an array `detail`, and a top-level
// `message`. Anything else — including a body that failed to parse — yields the
// supplied fallback, so an object or an array can never reach toast.error.
function getBuilderErrorMessage(body: unknown, fallback: string): string {
  if (!isJsonRecord(body)) return fallback

  const detail = body.detail
  const detailMessage = readNonEmptyString(detail)
  if (detailMessage) return detailMessage

  if (isJsonRecord(detail)) {
    const message =
      readNonEmptyString(detail.msg) ?? readNonEmptyString(detail.message)
    if (message) return message
  }

  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => {
        const itemMessage = readNonEmptyString(item)
        if (itemMessage) return itemMessage
        if (!isJsonRecord(item)) return null
        return readNonEmptyString(item.msg) ?? readNonEmptyString(item.message)
      })
      .filter((message): message is string => message !== null)
    if (messages.length > 0) return messages.join("; ")
  }

  return readNonEmptyString(body.message) ?? fallback
}

// One-time reveal of auto-generated webhook secrets. Rendered both inside the
// creation success dialog and inline in the config form (retry path / while
// the dialog is closed); only the inline instance is dismissible.
function WebhookSecretsAlert({
  secrets,
  onDismiss,
}: {
  secrets: { name: string; secret: string }[]
  onDismiss?: () => void
}) {
  const { t } = useI18n()
  if (secrets.length === 0) return null
  return (
    <Alert className="border-amber-300 bg-amber-50 text-amber-950 dark:bg-amber-950/30 dark:text-amber-100">
      <AlertCircle className="h-4 w-4" />
      <AlertTitle className="flex items-center justify-between gap-2">
        {t("triggers.secret.title")}
        {onDismiss && (
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="h-6 w-6 shrink-0"
            onClick={onDismiss}
          >
            <X className="h-3.5 w-3.5" />
          </Button>
        )}
      </AlertTitle>
      <AlertDescription>
        <div className="mt-2 space-y-2">
          {secrets.map((item) => (
            <div key={`${item.name}:${item.secret}`} className="flex items-center gap-2">
              <span className="max-w-[160px] shrink-0 truncate text-xs font-medium">{item.name}</span>
              <code className="min-w-0 flex-1 break-all rounded bg-background/70 px-2 py-1.5 text-xs">
                {item.secret}
              </code>
              <Button
                type="button"
                size="icon"
                variant="secondary"
                className="h-7 w-7 shrink-0"
                onClick={async () => {
                  if (await copyToClipboard(item.secret)) {
                    toast.success(t("common.copied"))
                  }
                }}
                title={t("common.copy")}
              >
                <Copy className="h-3.5 w-3.5" />
              </Button>
            </div>
          ))}
        </div>
      </AlertDescription>
    </Alert>
  )
}

export function AgentBuilder({ agentId }: AgentBuilderProps) {
  const { state, setTaskId, sendMessage, dispatch, closeFilePreview } = useApp()
  const { t, locale } = useI18n()
  const { apps: officialApps, getAppIcon, refresh: refreshMcpApps } = useMcpApps()
  const { user, inTeam, teamRole } = useAuth()
  // inTeam gates the whole control (standard xagent has no teams);
  // canSetAdminsOnly gates the "admins" option to team admins.
  const canSetAdminsOnly = teamRole === "admin"
  // Set once loadAgent decides to load an owner-scoped MCP list for an admin
  // cross-user view, so the mount-time self-scoped fetch won't clobber it.
  const ownerScopedMcpRef = useRef(false)
  const seededGeneralRef = useRef<number | null>(null)
  const router = useRouter()
  const searchParams = useSearchParams()
  const templateId = searchParams.get("template")
  const [localAgentId, setLocalAgentId] = useState<string | undefined>(agentId)
  const isEditMode = !!localAgentId
  const branding = getBrandingFromEnv();

  // Config State
  const [name, setName] = useState("")
  const [description, setDescription] = useState("")
  const [instructions, setInstructions] = useState("")
  const [executionMode, setExecutionMode] = useState("balanced") // "flash", "balanced", "think"
  const settingLabelId = useId()
  // "default" = platform decides (stored as null on the agent).
  const [toolChoice, setToolChoice] = useState<ToolChoiceSetting>("default")
  const [reasoningEffort, setReasoningEffort] = useState<ReasoningEffortSetting>("default")
  // The server rejects low/medium/high unless tool use is "Let the model decide" (auto).
  const reasoningEffortConflict =
    (reasoningEffort === "low" || reasoningEffort === "medium" || reasoningEffort === "high") &&
    toolChoice !== "auto"
  const [suggestedPrompts, setSuggestedPrompts] = useState<string[]>([])
  const [promptContextFields, setPromptContextFields] = useState<PromptContextFieldDraft[]>([])
  const [promptContextSaveAttempted, setPromptContextSaveAttempted] = useState(false)
  // The assistant's create_agent stores no declarations, tool use or reasoning effort, so what was
  // set for them on the new-agent page survives the created agent's first successful load, unsaved.
  // A rollback clears it: that reload takes the rolled-back values.
  // Refs: the chat socket keeps the onUpdateConfig closure it opened with.
  const keepUnsentFieldsForAgentRef = useRef<string | null>(null)
  const localAgentIdRef = useRef(localAgentId)
  useEffect(() => {
    localAgentIdRef.current = localAgentId
  }, [localAgentId])
  // Advanced after every successful agent write made from this page; Activity reloads on it.
  const [writeCount, setWriteCount] = useState(0)
  // Advanced after every successful AI-assistant write; History reloads on it as well as on the version number.
  const [assistantWriteCount, setAssistantWriteCount] = useState(0)
  const [visibility, setVisibility] = useState<"team" | "admins">("team")
  // Agent ownership: personal (team_id NULL) is the default; "team" reveals the
  // visibility sub-option and drives promote/demote calls on save.
  const [ownership, setOwnership] = useState<"personal" | "team">("personal")
  const [modelConfig, setModelConfig] = useState<AgentModelConfig>({
    general: null,
    small_fast: null,
    visual: null,
    compact: null,
  })
  const [selectedKbs, setSelectedKbs] = useState<string[]>([])
  const [selectedSkills, setSelectedSkills] = useState<string[]>([])
  const [selectedToolCategories, setSelectedToolCategories] = useState<string[]>([])
  const [selectedMcpServers, setSelectedMcpServers] = useState<string[]>([])
  // Whether this agent has any bound SSH target. Like connectors, an SSH
  // binding auto-enables its tool category ("ssh") at save/preview time
  // without the user picking it in the tool-category selector.
  const [hasSshBindings, setHasSshBindings] = useState(false)
  const handleSshBindingCount = useCallback((n: number) => setHasSshBindings(n > 0), [])
  const [logoFile, setLogoFile] = useState<File | null>(null)
  const [logoUrl, setLogoUrl] = useState<string | null>(null)  // Existing logo URL
  const [logoRemoved, setLogoRemoved] = useState(false)  // User explicitly cleared the logo
  const [isCreating, setIsCreating] = useState(false)
  // From the click on Create (create page only) until the created agent's first
  // load ends, the form cannot be edited: the request already holds the values
  // from the click, and the load replaces the form with the saved agent.
  const [manualCreatePending, setManualCreatePending] = useState(false)
  // Whether the assistant is replying: the chat reports it to the page. On the
  // create page the Create button waits for the reply to end, and for a running
  // instruction optimization to end.
  const [assistantReplying, setAssistantReplying] = useState(false)
  const [isOptimizing, setIsOptimizing] = useState(false)
  const [loadingAgent, setLoadingAgent] = useState(false)
  const [originalData, setOriginalData] = useState<any>(null)
  const [isKbModalOpen, setIsKbModalOpen] = useState(false)
  const [isModelConfigOpen, setIsModelConfigOpen] = useState(false)
  const [isTriggersDialogOpen, setIsTriggersDialogOpen] = useState(false)
  const [triggerDialogInitialType, setTriggerDialogInitialType] = useState<AgentTriggerType | null>(null)
  const [triggerSummary, setTriggerSummary] = useState<AgentTrigger[]>([])
  // Triggers configured before the agent exists (#928). Posted via the
  // trigger API right after the agent is created, then cleared.
  const [stagedTriggers, setStagedTriggers] = useState<StagedTrigger[]>([])
  // Staged triggers whose POST failed after the agent was created. Their
  // config is kept for retry/discard instead of being silently dropped.
  const [failedStagedTriggers, setFailedStagedTriggers] = useState<FailedStagedTrigger[]>([])
  // Auto-generated webhook secrets from staged-trigger creation; shown once.
  const [createdWebhookSecrets, setCreatedWebhookSecrets] = useState<
    { name: string; secret: string }[]
  >([])
  // Creation succeeded but ownership reconciliation opened the
  // share-connectors dialog instead of the success dialog. The success dialog
  // (which reveals generated webhook secrets) must still be shown once that
  // flow resolves, whichever way it resolves.
  const pendingCreationDialogRef = useRef(false)
  const [showAIAssistant, setShowAIAssistant] = useState(false)
  const [viewMode, setViewMode] = useState<"config" | "flow" | "history" | "activity">("config")
  const [configSynced, setConfigSynced] = useState(false)
  const [notFound, setNotFound] = useState(false)
  // Admin viewing another user's agent: writes are owner-only, so the whole
  // builder is locked and Save/Publish/AI-assistant are hidden (#783 follow-up).
  const [readOnly, setReadOnly] = useState(false)
  // The form's own controls (the fieldset, the instructions editor and paste,
  // the logo, the pickers and the flow view) are disabled while this is set: a
  // read-only view, or a create whose saved agent is still being loaded. The
  // dialogs outside the fieldset stay usable.
  const formLocked = readOnly || manualCreatePending
  // Bumped by requestReload() (after a rollback, and by Retry) so the edit-mode
  // load reads the agent again.
  const [agentReloadKey, setAgentReloadKey] = useState(0)
  const isFirstRender = useRef(true)
  const modelSectionRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (isFirstRender.current) {
      isFirstRender.current = false
      return
    }
    setConfigSynced(true)
    const timer = setTimeout(() => setConfigSynced(false), 2000)
    return () => clearTimeout(timer)
  }, [name, description, instructions, executionMode, toolChoice, reasoningEffort, suggestedPrompts, selectedKbs, selectedSkills, selectedToolCategories, modelConfig])

  // Create Success Dialog State
  const [showSuccessDialog, setShowSuccessDialog] = useState(false)
  const [createdAgent, setCreatedAgent] = useState<any>(null)
  // Connectors referenced by an agent that isn't yet team-shared. Populated from
  // a 422 promote-team response so the user can share them and retry.
  const [unsharedConnectors, setUnsharedConnectors] = useState<UnsharedConnector[]>([])
  const [unsharedKnowledgeBases, setUnsharedKnowledgeBases] = useState<
    UnsharedKnowledgeBase[]
  >([])
  const [isSharingConnectors, setIsSharingConnectors] = useState(false)
  const hasUnresolvedConnectors = unsharedConnectors.some((c) => c.reason === "unresolved")
  const [templateRequirements, setTemplateRequirements] = useState<TemplateRequirements | null>(null)

  // Data State: each picker's list loads, fails and retries on its own.
  const {
    models, modelsStatus, retryModels, userDefaultGeneral, modelDefaultsSettled,
    kbs, kbsStatus, reloadKbs,
    skills, skillsStatus, retrySkills,
    tools, toolCategoryDefinitions, intrinsicToolNames, skillLoaderTool, toolsStatus, retryTools,
    mcpServers, setMcpServers, mcpSettled,
  } = useBuilderCatalog({ ownerScopedMcpRef, isEditMode, setModelConfig })
  const [isConnectMcpOpen, setIsConnectMcpOpen] = useState(false)
  // Catalog entry whose settings dialog runs the reconnect login (#2931).
  const [reconnectApp, setReconnectApp] = useState<AppIntegration | null>(null)
  const refreshConnectors = () => {
    refreshMcpApps().catch(console.error)
    // Keep the current list unless the refresh returns one: an error
    // body here would break every connector lookup at render.
    apiRequest(`${getApiUrl()}/api/mcp/servers`)
      .then(res => (res.ok ? res.json() : null))
      .then(data => { if (Array.isArray(data)) setMcpServers(data) })
      .catch(console.error)
  }

  const refreshTriggerSummary = useCallback(async () => {
    if (!localAgentId) {
      setTriggerSummary([])
      return
    }

    try {
      setTriggerSummary(await listAgentTriggers(localAgentId))
    } catch (error) {
      console.error("Failed to load trigger summary:", error)
    }
  }, [localAgentId])

  useEffect(() => {
    void refreshTriggerSummary()
  }, [refreshTriggerSummary])

  // While failed retries (or an unread secret) are on screen, dialog-close
  // handlers skip router.replace to keep this instance mounted; this flag
  // remembers that a navigation is owed once both lists drain.
  const navPendingRef = useRef(false)
  const reconcileDeferredNavigation = (
    nextFailed: FailedStagedTrigger[],
    nextSecrets: { name: string; secret: string }[],
  ) => {
    if (!navPendingRef.current) return
    if (nextFailed.length > 0 || nextSecrets.length > 0) return
    navPendingRef.current = false
    if (createdAgent?.id) {
      router.replace(`/build/${createdAgent.id}`)
    }
  }

  // Retry a staged trigger whose POST failed during agent creation. The agent
  // exists by now, so this goes straight through the live trigger API.
  // Entries are keyed by their stable clientId — a positional index goes
  // stale when another entry is discarded while a retry is in flight.
  const retryFailedTrigger = async (clientId: number) => {
    if (!localAgentId) return
    const entry = failedStagedTriggers.find((item) => item.staged.clientId === clientId)
    if (!entry) return
    try {
      const created = await createAgentTrigger(localAgentId, stagedToCreatePayload(entry.staged))
      const nextFailed = failedStagedTriggers.filter(
        (item) => item.staged.clientId !== clientId,
      )
      let nextSecrets = createdWebhookSecrets
      const secret = created.webhook_secret
      if (secret && !entry.staged.secret) {
        nextSecrets = [...createdWebhookSecrets, { name: entry.staged.name, secret }]
      }
      setFailedStagedTriggers(nextFailed)
      setCreatedWebhookSecrets(nextSecrets)
      void refreshTriggerSummary()
      toast.success(t("triggers.messages.created"))
      reconcileDeferredNavigation(nextFailed, nextSecrets)
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error)
      setFailedStagedTriggers((prev) =>
        prev.map((item) =>
          item.staged.clientId === clientId ? { ...item, error: reason } : item,
        ),
      )
      toast.error(
        t("triggers.messages.stagedCreateFailed", { name: entry.staged.name, error: reason }),
      )
    }
  }

  // Discarding drops the entered config irreversibly, so it uses the same
  // two-click confirm pattern as trigger deletion in the dialog.
  const [discardConfirmClientId, setDiscardConfirmClientId] = useState<number | null>(null)
  const discardFailedTrigger = (clientId: number) => {
    if (discardConfirmClientId !== clientId) {
      setDiscardConfirmClientId(clientId)
      return
    }
    setDiscardConfirmClientId(null)
    const nextFailed = failedStagedTriggers.filter(
      (item) => item.staged.clientId !== clientId,
    )
    setFailedStagedTriggers(nextFailed)
    reconcileDeferredNavigation(nextFailed, createdWebhookSecrets)
  }

  const dismissWebhookSecrets = () => {
    setCreatedWebhookSecrets([])
    reconcileDeferredNavigation(failedStagedTriggers, [])
  }

  // Builder card switch: toggling it off disables every enabled trigger of
  // that type in place — no dialog. The card disappears afterwards because
  // the summary section only lists types with enabled > 0. A Set (not a
  // single value) so two types disabling concurrently keep their own guard.
  const [disablingTriggerTypes, setDisablingTriggerTypes] = useState<ReadonlySet<AgentTriggerType>>(
    new Set(),
  )
  const disableTriggerType = async (type: AgentTriggerType) => {
    if (!localAgentId) {
      setStagedTriggers((prev) =>
        prev.map((item) => (item.type === type ? { ...item, enabled: false } : item)),
      )
      toast.success(t("triggers.messages.disabled"))
      return
    }
    setDisablingTriggerTypes((prev) => new Set(prev).add(type))
    try {
      const updated = await disableAgentTriggersOfType(localAgentId, triggerSummary, type)
      setTriggerSummary((prev) => mergeUpdatedTriggers(prev, updated))
      toast.success(t("triggers.messages.disabled"))
    } catch (error) {
      console.error(error)
      toast.error(error instanceof Error ? error.message : t("triggers.messages.saveFailed"))
      // A partial failure may have disabled some triggers; resync the summary.
      void refreshTriggerSummary()
    } finally {
      setDisablingTriggerTypes((prev) => {
        const next = new Set(prev)
        next.delete(type)
        return next
      })
    }
  }

  // During creation the agent has no server-side triggers yet; the summary
  // sections and flow view render the staged ones instead (#928).
  const effectiveTriggerSummary = useMemo(
    () => (localAgentId ? triggerSummary : stagedTriggers.map(stagedToPseudoTrigger)),
    [localAgentId, triggerSummary, stagedTriggers],
  )

  const triggerStats = useMemo(() => {
    const stats = {
      webhook: { total: 0, enabled: 0 },
      scheduled: { total: 0, enabled: 0 },
      gmail: { total: 0, enabled: 0 },
    }
    effectiveTriggerSummary.forEach((trigger) => {
      if (trigger.type !== "webhook" && trigger.type !== "scheduled" && trigger.type !== "gmail") return
      stats[trigger.type].total += 1
      if (trigger.enabled) {
        stats[trigger.type].enabled += 1
      }
    })
    return stats
  }, [effectiveTriggerSummary])

  const gmailConnection = useMemo(() => {
    const gmailApp = findMatchingMcpApp(officialApps, "gmail")
    return {
      isConnected: Boolean(gmailApp?.is_connected),
      connectedAccount: gmailApp?.connected_account ?? null,
    }
  }, [officialApps])

  // File picker state for Instructions
  const instructionsRef = useRef<HTMLDivElement>(null)
  const containerRef = useRef<HTMLDivElement>(null)
  const [isInstructionsFocused, setIsInstructionsFocused] = useState(false)
  const lastInstructionsRef = useRef(instructions)
  const normalizeLineBreaks = (value: string) => value.replace(/\r\n|\r|\u2028|\u2029/g, "\n")
  const serializeInstructionsContent = (editor: HTMLElement) => {
    const clone = editor.cloneNode(true) as HTMLElement;
    const chips = clone.querySelectorAll('[data-file-path]');

    chips.forEach((chip) => {
      const path = chip.getAttribute('data-file-path');
      const fileId = chip.getAttribute('data-file-id');
      const filename = chip.getAttribute('data-filename') || path?.split('/').pop() || path;
      const id = fileId || path;
      chip.replaceWith(document.createTextNode(`[${filename}](file:${id})`));
    });

    clone.querySelectorAll("br").forEach((lineBreak) => {
      lineBreak.replaceWith(document.createTextNode("\n"));
    });

    clone.querySelectorAll("div, p").forEach((block) => {
      if (block.lastChild?.textContent?.endsWith("\n")) {
        return;
      }
      block.appendChild(document.createTextNode("\n"));
    });

    return normalizeLineBreaks((clone.textContent || ""))
      .replace(/\u200B/g, "")
      .replace(/\n{3,}/g, "\n\n")
      .replace(/\n$/, "");
  };

  // Publishes the editor content to state. Instructions have no length
  // limit: the backend and the agents.instructions column do not cap them.
  const handleInstructionsInput = () => {
    const editor = instructionsRef.current;
    if (!editor) return;

    const text = serializeInstructionsContent(editor);
    lastInstructionsRef.current = text;
    setInstructions(text);

    fileMention.checkTrigger();
  };

  const fileMention = useFileMention(instructionsRef, containerRef, handleInstructionsInput, t);

  // Inserts the clipboard text as plain text with <br> line breaks, in place
  // of the current selection, and leaves the caret after the inserted text.
  const handleInstructionsPaste = (e: React.ClipboardEvent<HTMLDivElement>) => {
    // Same condition as the editor's contentEditable: a locked editor takes no paste.
    if (formLocked || isOptimizing) return;
    e.preventDefault();
    const pastedText = normalizeLineBreaks(e.clipboardData.getData("text/plain"));

    const editor = instructionsRef.current;
    if (editor) {
      editor.focus();
      const selection = window.getSelection();
      const range = selection && selection.rangeCount > 0 ? selection.getRangeAt(0) : null;
      range?.deleteContents();

      if (pastedText) {
        const fragment = document.createDocumentFragment();
        const parts = pastedText.split("\n");
        parts.forEach((part, index) => {
          fragment.appendChild(document.createTextNode(part));
          if (index < parts.length - 1) {
            fragment.appendChild(document.createElement("br"));
          }
        });
        const lastInserted = fragment.lastChild;
        if (range && selection) {
          range.insertNode(fragment);
        } else {
          editor.appendChild(fragment);
        }

        if (range && selection && lastInserted) {
          const caret = document.createRange();
          caret.setStartAfter(lastInserted);
          caret.collapse(true);
          selection.removeAllRanges();
          selection.addRange(caret);
        }
      }
    }
    handleInstructionsInput();
  };

  // Handle click on delete button for chips
  useEffect(() => {
    const editor = instructionsRef.current;
    if (!editor) return;

    const handleClick = (e: MouseEvent) => {
      if (formLocked) return;
      const target = e.target as HTMLElement;
      const deleteBtn = target.closest('.file-chip-delete');
      if (deleteBtn) {
        e.preventDefault();
        e.stopPropagation();
        const chip = deleteBtn.closest('[data-file-path]');
        if (chip) {
          chip.remove();
          // Trigger input handling manually
          handleInstructionsInput();
        }
        return;
      }
    };

    editor.addEventListener('click', handleClick);
    return () => editor.removeEventListener('click', handleClick);
  }, [formLocked]);

  // Sync state -> DOM
  useEffect(() => {
    const editor = instructionsRef.current;
    if (!editor) return;

    if (instructions !== lastInstructionsRef.current) {
      if (!instructions) {
        editor.innerHTML = "";
      } else if (document.activeElement !== editor) {
        let html = renderFileMentionsHtml(normalizeLineBreaks(instructions));
        html = html.replace(/\n/g, "<br>");
        if (html.endsWith("<br>")) {
          html += "<br>";
        }

        editor.innerHTML = html;
      }
      lastInstructionsRef.current = instructions;
    }
  }, [instructions]);

  const fileInputRef = useRef<HTMLInputElement>(null)
  const previewTaskIdRef = useRef<number | null>(null)
  // A reset or new send invalidates in-flight history loads and older sends.
  const previewGenerationRef = useRef(0)
  // Bumped by invalidatePreviewTask on config changes; a mismatch still sends the in-flight message but won't cache its task.
  const previewConfigGenerationRef = useRef(0)
  // Only an accepted send for the current configuration can complete the guide.
  // Keep this reactive: invalidating the cached task must also remove its checkmark.
  const [previewCompletionTaskId, setPreviewCompletionTaskId] = useState<number | null>(null)
  const [lastPreview, setLastPreview] = useState<PreviewRecord | null>(null)
  const lastPreviewRef = useRef<PreviewRecord | null>(null)
  const [previewHistoryLoading, setPreviewHistoryLoading] = useState(false)
  const [previewHistoryError, setPreviewHistoryError] = useState(false)
  const [previewSendError, setPreviewSendError] = useState<string | null>(null)
  const [previewHistoryRetry, setPreviewHistoryRetry] = useState(0)
  const [previewSending, setPreviewSending] = useState(false)
  const previewSendingRef = useRef(false)
  const previewSendSettledRef = useRef<Promise<void> | null>(null)

  const bindPreviewTask = async (agentId: string | number) => {
    // Saving may finish while a new preview is still uploading. Associate
    // the settled record, not a staging task that could be rolled back.
    await previewSendSettledRef.current
    // Builder-chat callbacks can outlive the render that started the chat.
    const record = lastPreviewRef.current
    if (!record) return
    try {
      const binding = await apiRequest(`${getApiUrl()}/api/agents/${agentId}/preview-task`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task_id: record.taskId }),
      })
      if (!binding.ok) throw new Error("Preview association failed")
    } catch (error) {
      console.error("Failed to associate preview:", error)
      toast.error(t("builds.preview.errors.linkFailed"))
    }
  }

  const resetPreviewSession = useCallback(() => {
    previewGenerationRef.current += 1
    previewTaskIdRef.current = null
    setPreviewCompletionTaskId(null)
    setPreviewSendError(null)
    closeFilePreview()
    dispatch({ type: "CLEAR_MESSAGES" })
    dispatch({ type: "SET_TRACE_EVENTS", payload: [] })
    dispatch({ type: "SET_STEPS", payload: [] })
    dispatch({ type: "SET_DAG_EXECUTION", payload: null })
    dispatch({ type: "SET_CURRENT_TASK", payload: null })
    dispatch({ type: "SET_HISTORY_LOADING", payload: false })
    setTaskId(null, { navigate: false })
  }, [closeFilePreview, dispatch, setTaskId])

  const invalidatePreviewTask = useCallback(() => {
    previewConfigGenerationRef.current += 1
    previewTaskIdRef.current = null
    setPreviewCompletionTaskId(null)
    setPreviewSendError(null)
  }, [])

  useEffect(() => {
    resetPreviewSession()
    return () => {
      resetPreviewSession()
    }
  }, [resetPreviewSession])

  // Save/reload re-creates arrays and model objects without necessarily changing
  // execution config. Compare the values sent to preview, not their references.
  const previewConfigKey = JSON.stringify({
    instructions,
    executionMode,
    // Omitted at Default so previews saved before this setting existed stay current.
    ...(toolChoice === "default" ? {} : { toolChoice }),
    ...(reasoningEffort === "default" ? {} : { reasoningEffort }),
    models: [modelConfig.general, modelConfig.small_fast, modelConfig.visual, modelConfig.compact]
      .map(id => id ? String(id) : null),
    knowledgeBases: [...selectedKbs].sort(),
    skills: [...selectedSkills].sort(),
    toolCategories: [...new Set(buildToolCategories())].sort(),
  })

  useEffect(() => {
    invalidatePreviewTask()
  }, [previewConfigKey, invalidatePreviewTask])

  const openPreviewRecord = useCallback((record: PreviewRecord) => {
    closeFilePreview()
    setPreviewSendError(null)
    previewTaskIdRef.current = record.taskId
    setPreviewCompletionTaskId(record.taskId)
    // The normal task socket restores messages, execution status and files.
    setTaskId(record.taskId, { navigate: false })
  }, [closeFilePreview, setTaskId])

  // A chosen file's preview URL is created when the file is chosen and released
  // when it is replaced, removed or saved, so the preview is there in the same
  // commit as the file and never outlives it.
  const [logoPreview, setLogoPreview] = useState<{ file: File; url: string } | null>(null)
  const logoPreviewUrlRef = useRef<string | null>(null)
  const releaseLogoPreview = useCallback(() => {
    if (logoPreviewUrlRef.current) URL.revokeObjectURL(logoPreviewUrlRef.current)
    logoPreviewUrlRef.current = null
  }, [])

  const selectLogo = useCallback((file: File) => {
    releaseLogoPreview()
    const url = URL.createObjectURL(file)
    logoPreviewUrlRef.current = url
    setLogoPreview({ file, url })
    setLogoFile(file)
    setLogoRemoved(false)
  }, [releaseLogoPreview])

  const removeLogo = useCallback(() => {
    releaseLogoPreview()
    setLogoPreview(null)
    setLogoFile(null)
    setLogoUrl(null)
    setLogoRemoved(true)
    if (fileInputRef.current) {
      fileInputRef.current.value = ""
    }
  }, [releaseLogoPreview])

  // A save clears the chosen file without going through removeLogo.
  useEffect(() => {
    if (logoFile) return
    releaseLogoPreview()
    setLogoPreview(null)
  }, [logoFile, releaseLogoPreview])
  useEffect(() => releaseLogoPreview, [releaseLogoPreview])

  const logoSrc = logoFile
    ? (logoPreview?.file === logoFile ? logoPreview.url : null)
    : logoUrl ? `${getApiUrl()}${logoUrl}` : null
  const logoControls = useMemo(
    () => ({ src: logoSrc, select: selectLogo, remove: removeLogo }),
    [logoSrc, selectLogo, removeLogo],
  )

  const loadedAgentId = originalData?.id
  const builderSettings = useAgentBuilderSettingsExtension({
    agentId: localAgentId ? Number(localAgentId) : undefined,
    enabled: !readOnly && (!localAgentId || String(loadedAgentId) === localAgentId),
    saving: isCreating,
    agentName: name,
    logo: logoControls,
  })
  // previewConfigKey reads the model seed and the MCP list; opening a record
  // before either lands would have it invalidated straight away. This waits
  // for the mount-time MCP fetch only, not an admin's owner-scoped reload.
  const previewInputsSettled = modelDefaultsSettled && mcpSettled
  useEffect(() => {
    if (!localAgentId || !previewInputsSettled || String(loadedAgentId) !== localAgentId || readOnly) return
    // Saving a new agent must not replace its currently visible preview.
    if (lastPreview !== null) {
      setPreviewHistoryLoading(false)
      return
    }
    let active = true
    const generation = previewGenerationRef.current
    setPreviewHistoryLoading(true)
    setPreviewHistoryError(false)
    const load = async () => {
      try {
        const response = await apiRequest(`${getApiUrl()}/api/agents/${localAgentId}/preview-task`)
        if (!response.ok) throw new Error("Preview history request failed")
        const data = await response.json()
        if (!active || generation !== previewGenerationRef.current || !data?.task_id) return
        const record: PreviewRecord = {
          taskId: data.task_id,
          configKey: data.config_key,
          message: data.message,
          files: data.attachments,
        }
        lastPreviewRef.current = record
        setLastPreview(record)
        openPreviewRecord(record)
      } catch (error) {
        console.error("Failed to load preview history:", error)
        if (active && generation === previewGenerationRef.current) setPreviewHistoryError(true)
      } finally {
        if (active) setPreviewHistoryLoading(false)
      }
    }
    void load()
    return () => { active = false }
  }, [localAgentId, previewInputsSettled, loadedAgentId, readOnly, previewHistoryRetry, openPreviewRecord, lastPreview])

  // Server-side creation paths persisted no model config, which rendered "--"
  // and tripped the required-model guard on save. Seeds once per load of the
  // agent, once both the viewer's default and a model list containing it have
  // landed.
  useEffect(() => {
    // Not in a read-only cross-user view: the default below is the viewer's,
    // so seeding there would render someone else's model as this agent's.
    if (!isEditMode || readOnly || !originalData) return
    if (seededGeneralRef.current !== null || modelConfig.general) return
    const seeded = userDefaultGeneral
    // Only an id the dropdown can actually show: seeding one that is missing
    // from the fetched list renders an empty Select while counting as dirty.
    if (!seeded || !models.some(m => m.id === seeded)) return
    seededGeneralRef.current = seeded
    setModelConfig(prev => ({ ...prev, general: seeded }))
  }, [isEditMode, readOnly, originalData, modelConfig.general, models, userDefaultGeneral])

  // What the assistant pushes into the form, field by field.
  const applyFormUpdates = (updates: Partial<AgentConfig>) => {
    if (updates.name !== undefined) setName(updates.name);
    if (updates.description !== undefined) setDescription(updates.description);
    if (updates.instructions !== undefined) setInstructions(updates.instructions);
    if (updates.executionMode !== undefined) setExecutionMode(updates.executionMode);
    if (updates.suggestedPrompts !== undefined) setSuggestedPrompts(updates.suggestedPrompts);
    if (updates.modelConfig !== undefined) setModelConfig(updates.modelConfig);
    if (updates.selectedKbs !== undefined) setSelectedKbs(updates.selectedKbs);
    if (updates.selectedSkills !== undefined) setSelectedSkills(updates.selectedSkills);
    const chatCategories = updates.selectedToolCategories
    // Chat never writes connectors: keep a bare "mcp" grant or saving revokes it.
    if (chatCategories !== undefined) setSelectedToolCategories(prev => [...chatCategories, ...prev.filter(c => c === "mcp")]);
  }

  // The assistant's edits to the open agent are not saved by the server: they
  // are pushed into the form and the user saves them with Update. While the
  // page is loading that agent (the first load, a reload after a rollback,
  // the load that follows entering a created agent), saving it, or waiting for
  // a rollback request to answer, the form is about to be replaced, so pushes
  // wait in order. When a load fails and the form belongs to some other agent,
  // or the page itself asked for that load (after a rollback, or Retry) and so
  // knows the form is out of date, they keep waiting for Retry instead of being
  // applied to a form that must not be saved.
  // Each of these has its own flag, cleared only when that one thing ends.
  // Pushes go in only when none of these is pending, whichever of them ends
  // last lets them in.
  const loadInFlightRef = useRef(false)
  const pendingPushesRef = useRef<Partial<AgentConfig>[]>([])
  const loadFailedRef = useRef(false)
  // Update's request is in flight: its response sets the form and the saved
  // baseline, which would swallow a push made meanwhile.
  const saveInFlightRef = useRef(false)
  // A rollback request is in flight: it either ends in a reload (which takes
  // over the wait) or ends without rolling back (which lets the pushes in).
  const rollbackInFlightRef = useRef(false)
  // The page asked to read the agent again (requestReload) and no load has
  // succeeded since: the form holds content the page knows is out of date, so
  // a failed load must not let anything into it or let it be saved.
  const reloadRequestedRef = useRef(false)
  const [loadFailed, setLoadFailed] = useState(false)
  const [saveConflict, setSaveConflict] = useState<{ versionNo: number | null } | null>(null)
  // Counts the loads that replaced the form. A save answer that arrives after
  // one of them belongs to a form that is gone.
  const formLoadsRef = useRef(0)
  const originalDataRef = useRef<{ id?: unknown } | null>(null)
  originalDataRef.current = originalData
  const flushPendingPushes = () => {
    const pending = pendingPushesRef.current
    pendingPushesRef.current = []
    pending.forEach(applyFormUpdates)
  }
  const pageBusy = () => loadInFlightRef.current || loadFailedRef.current || saveInFlightRef.current || rollbackInFlightRef.current
  // The waiting pushes go into the form only once nothing is about to replace
  // it: no load in flight, no failed load waiting for Retry, no save in flight,
  // no rollback request in flight. Whichever of those ends last lets them in.
  const flushPendingPushesIfIdle = () => {
    if (pageBusy()) return
    flushPendingPushes()
  }
  // The rollback request was sent, or has ended. A rollback has already
  // started its reload by the time its end is reported (onRolledBack comes
  // first), so that reload keeps the pushes waiting. An end without a rollback
  // starts no reload: the waiting pushes go into the form as it is, unless a
  // load or a save is still pending (the end of that one lets them in).
  const setRollbackPending = (pending: boolean) => {
    rollbackInFlightRef.current = pending
    if (!pending) flushPendingPushesIfIdle()
  }
  // Set by the load effect: makes the load it started in flight stop counting.
  const cancelLoadRef = useRef(() => {})
  const requestReload = () => {
    // A load already in flight stays valid until the effect cleanup runs after
    // the next render; if it succeeded in that gap it would clear the mark
    // below and let the waiting pushes into a form the reload is about to
    // replace. Invalidate it now.
    cancelLoadRef.current()
    reloadRequestedRef.current = true
    loadInFlightRef.current = true
    loadFailedRef.current = false
    setLoadFailed(false)
    setAgentReloadKey((n) => n + 1)
  }

  // Load agent data in edit mode; requestReload() reads it again (rollback,
  // Retry), and the form then matches a fresh open.
  useEffect(() => {
    if (!isEditMode || !localAgentId) return

    // Discard results of a stale load if the effect re-runs (e.g. switching
    // agents) before its async fetches resolve, so a late response can't
    // clobber the current agent's state.
    let active = true
    cancelLoadRef.current = () => {
      active = false
    }

    const loadAgent = async () => {
      // A failed load leaves the form with its previous content. That content
      // is usable only if it is this agent's and the page did not ask for this
      // load to replace it; otherwise the page waits for Retry.
      const settleFailedLoad = () => {
        loadInFlightRef.current = false
        // The pushes go into the form (unless a save or rollback request is
        // still in flight; the end of the last one lets them in).
        if (!reloadRequestedRef.current && String(originalDataRef.current?.id) === localAgentId) {
          flushPendingPushesIfIdle()
        } else {
          loadFailedRef.current = true
          setLoadFailed(true)
        }
      }
      try {
        loadInFlightRef.current = true
        loadFailedRef.current = false
        setLoadFailed(false)
        setLoadingAgent(true)
        const response = await apiRequest(`${getApiUrl()}/api/agents/${localAgentId}`)
        if (!active) return
        if (response.ok) {
          const agent = await response.json()
          if (!active) return
          reloadRequestedRef.current = false
          formLoadsRef.current += 1
          // The form is fresh again, so a refusal of the replaced one is settled.
          setSaveConflict(null)
          // So is the share dialog of a save. The one a create opened stays:
          // this load is the page entering the agent it created.
          if (!pendingCreationDialogRef.current) {
            setUnsharedConnectors([])
            setUnsharedKnowledgeBases([])
          }
          setOriginalData(agent)
          setReadOnly(agent.can_edit === false)
          // Every load replaces all four slots, an empty `models` included,
          // and re-arms the default-model seed, so a reload after a rollback
          // shows what opening the agent shows. Same synchronous block as
          // originalData: React 18 does not batch across the await below, so
          // leaving this after it lets the seed effect run against a committed
          // originalData and then be clobbered.
          seededGeneralRef.current = null
          setModelConfig({
            general: agent.models?.general || null,
            small_fast: agent.models?.small_fast || null,
            visual: agent.models?.visual || null,
            compact: agent.models?.compact || null,
          })
          setName(agent.name || "")
          setDescription(agent.description || "")
          setInstructions(agent.instructions || "")
          setExecutionMode(agent.execution_mode || "balanced")
          const keepUnsent = keepUnsentFieldsForAgentRef.current === localAgentId
          if (keepUnsent) keepUnsentFieldsForAgentRef.current = null
          setToolChoice(prev => (keepUnsent ? prev : toolChoiceFromAgent(agent.tool_choice)))
          setReasoningEffort(prev => (keepUnsent ? prev : reasoningEffortFromAgent(agent.reasoning_effort)))
          setSuggestedPrompts(agent.suggested_prompts || [])
          const loadedPromptContext = draftsFromDeclarations(agent.prompt_context_fields)
          setPromptContextFields(prev => (keepUnsent ? prev : loadedPromptContext))
          setPromptContextSaveAttempted(false)
          setVisibility(agent.visibility === "admins" ? "admins" : "team")
          setOwnership(agent.team_id == null ? "personal" : "team")
          setSelectedKbs(agent.knowledge_bases || [])
          setSelectedSkills(agent.skills || [])

          // Legacy agents may still have an unassignable category saved —
          // never show or round-trip it.
          const rawToolCategories = agent.tool_categories || []
          setSelectedToolCategories(rawToolCategories.filter((c: string) => !c.startsWith('mcp:') && isAssignableToolCategory(c)))
          setSelectedMcpServers(mcpServerNamesFromToolCategories(rawToolCategories))
          // Seed the SSH auto-category from the saved config so a failed
          // bindings-load (which never fires onCount) can't leave "ssh" unset
          // at save time. A successful load overwrites this with the live count.
          setHasSshBindings(rawToolCategories.includes("ssh"))
          // Same synchronous block: nothing can slip between the form being
          // set and the waiting pushes landing on it. If a save or rollback
          // request is still in flight, the end of the last one lets them in
          // instead.
          loadInFlightRef.current = false
          flushPendingPushesIfIdle()

          // Admin inspecting someone else's agent: the mount-time /api/mcp/servers
          // fetch returned the admin's own servers, so the owner's mcp: entries have
          // no matching row to render. Re-fetch scoped to the owner.
          if (user?.is_admin && agent.user_id != null && String(agent.user_id) !== String(user.id)) {
            ownerScopedMcpRef.current = true
            const ownerMcpRes = await apiRequest(`${getApiUrl()}/api/mcp/servers?user_id=${agent.user_id}`)
            if (!active) return
            if (ownerMcpRes.ok) {
              // A non-list body would break every connector lookup at render.
              const ownerServers = await ownerMcpRes.json()
              if (Array.isArray(ownerServers)) setMcpServers(ownerServers)
            }
          } else if (ownerScopedMcpRef.current) {
            // Switching back to a self-owned agent after an admin cross-user view:
            // reset the guard and reload the admin's own servers, since the
            // mount-time fetch runs only once and won't re-populate them.
            ownerScopedMcpRef.current = false
            const selfMcpRes = await apiRequest(`${getApiUrl()}/api/mcp/servers`)
            if (!active) return
            if (selfMcpRes.ok) {
              const selfServers = await selfMcpRes.json()
              if (Array.isArray(selfServers)) setMcpServers(selfServers)
            }
          }

          setLogoUrl(agent.logo_url || null)
          setLogoRemoved(false)
        } else if (response.status === 404) {
          pendingPushesRef.current = []
          keepUnsentFieldsForAgentRef.current = null
          loadInFlightRef.current = false
          setNotFound(true)
        } else {
          settleFailedLoad()
        }
      } catch (error) {
        console.error("Failed to load agent:", error)
        if (active) settleFailedLoad()
      } finally {
        if (active) {
          setLoadingAgent(false)
          setManualCreatePending(false)
        }
      }
    }

    loadAgent()
    return () => {
      active = false
    }
  }, [isEditMode, localAgentId, user?.id, user?.is_admin, agentReloadKey])

  // Load template data when template parameter is present
  useEffect(() => {
    if (!templateId || isEditMode) return

    const loadTemplate = async () => {
      try {
        setLoadingAgent(true)
        const response = await apiRequest(
          `${getApiUrl()}/api/templates/${templateId}`
        )
        if (response.ok) {
          const template = await response.json()
          if (template.type === "workforce") {
            // This builder only knows how to configure a single agent.
            // A workforce template's agent_config is always null (see
            // TemplateManager._enrich_template) - bail out loudly instead
            // of silently publishing an agent with empty instructions.
            toast.error(t("builds.editor.error.templateIsWorkforce"))
            router.replace("/templates")
            return
          }
          setName(template.name || "")
          setDescription(template.description || "")
          setInstructions(template.agent_config?.instructions || "")
          setExecutionMode(template.agent_config?.execution_mode || "balanced")
          setSelectedSkills(template.agent_config?.skills || [])

          // Separate regular tools from MCP servers
          const allCategories = template.agent_config?.tool_categories || []
          setSelectedToolCategories(allCategories.filter((c: string) => !c.startsWith('mcp:') && isAssignableToolCategory(c)))

          const explicitlyConfiguredMcps = mcpServerNamesFromToolCategories(allCategories)

          // _enrich_template merges connections into tool_categories as mcp: entries, so
          // iterating both explicitlyConfiguredMcps and connections would add each
          // connection-backed server twice (raw name + resolved name). Seed the list with
          // only the explicitly configured MCPs that are NOT covered by connections (e.g.
          // custom MCP servers), then let the connections loop below resolve and add the rest.
          const connectionNames = (template.connections && Array.isArray(template.connections))
            ? template.connections.map((conn: any) => typeof conn === 'string' ? conn : conn.name).filter(Boolean)
            : []

          let connectedMcpApps: string[] = explicitlyConfiguredMcps.filter(
            (mcp: string) => !connectionNames.some((connName: string) => mcpNameMatches(mcp, connName))
          )

          // Use the template's 'connections' to figure out which MCP apps to select
          if (template.connections && Array.isArray(template.connections)) {
            template.connections.forEach((conn: any) => {
              const connName = typeof conn === 'string' ? conn : conn.name;
              if (!connName) return;

              // Find the actual server object to use its exact name, to avoid case mismatches
              const server = findMatchingMcpServer(mcpServers, connName)
              const finalName = server ? server.name : connName;
              if (!connectedMcpApps.some(existing => mcpNameMatches(existing, finalName) || mcpNameMatches(existing, connName))) {
                connectedMcpApps.push(finalName)
              }
            });
          }

          setTemplateRequirements({
            requiredSkills: template.agent_config?.skills || [],
            requiredToolCategories: allCategories.filter((c: string) => !c.startsWith('mcp:')),
            requiredMcpServers: connectedMcpApps,
            requiresKnowledgeBase: allCategories.includes("knowledge"),
          })
          setSelectedMcpServers(connectedMcpApps)
        }
      } catch (error) {
        console.error("Failed to load template:", error)
      } finally {
        setLoadingAgent(false)
      }
    }

    loadTemplate()
  }, [templateId, isEditMode, locale, mcpServers])

  useEffect(() => {
    if (!templateId || isEditMode) {
      setTemplateRequirements(null)
    }
  }, [templateId, isEditMode])

  // Convert kbs to MultiSelect options
  const kbOptions = (Array.isArray(kbs) ? kbs : []).map((kb) => ({
    value: kb.name,
    label: kb.name,
  }))

  // Convert skills to MultiSelect options
  const skillOptions = (Array.isArray(skills) ? skills : []).map((skill) => ({
    value: skill.name,
    label: skill.name,
    description: skill.description || skill.when_to_use || undefined,
  }))

  const modelOptions = [
    { value: "", label: "--" },
    ...(Array.isArray(models) ? models : []).map((model) => ({
      value: model.id.toString(),
      label: model.model_name,
      host: getModelSourceLabel(model),
      description: model.model_id,
      isBuiltin: isBuiltinModel(model),
      isDefault: model.is_default,
      isSmallFast: model.is_small_fast,
      isVisual: model.is_visual,
      isCompact: model.is_compact,
    }))
  ]

  // Group tools by category for category selection. `mcp` has its own
  // server-level selector; unassignable categories never appear.
  const toolCategories = Array.from(
    new Set((Array.isArray(tools) ? tools : []).map(t => t.category).filter(c => c !== 'mcp' && isAssignableToolCategory(c)))
  ).sort()

  const toolCategoryOptions = toolCategories.map(category => {
    const toolsInCategory = (Array.isArray(tools) ? tools : []).filter(tool => tool.category === category)
    const categoryDesc = getCategoryDescription(category)
    return {
      value: category,
      label: getCategoryLabel(category),
      count: toolsInCategory.length,
      description: (categoryDesc ? `**${categoryDesc}**\n\n` : '') + toolsInCategory.map(tool => tool.name).join(', '),
    }
  })

  // Depends on mcpServers/officialApps having loaded: a preview sent earlier
  // falls back to the raw MCP selectors.
  function buildToolCategories(): string[] {
    const categories = [...selectedToolCategories]
    if (selectedKbs.length > 0 && !categories.includes("knowledge")) {
      categories.push("knowledge")
    }
    if (hasSshBindings && !categories.includes("ssh")) {
      categories.push("ssh")
    }

    // Add selected MCP servers back into tool_categories, resolved to the
    // real connected MCPServer row's name -- see resolveMcpToolSelector for
    // why a hard-coded id/name fallback can't work for every app. Deduped:
    // two distinct selectedMcpServers entries can resolve to the same real
    // row, and the backend persists tool_categories verbatim (agents.py),
    // so an unresolved duplicate here lands in the DB and stays there.
    const resolvedMcpSelectors = new Set(
      selectedMcpServers.map(server => resolveMcpToolSelector(server, mcpServers, officialApps))
    )
    resolvedMcpSelectors.forEach(selector => categories.push(`mcp:${selector}`))
    return categories
  }

  // Same as buildToolCategories() being non-empty, without resolving MCP selectors (which warns).
  const hasConfiguredTools =
    selectedToolCategories.length > 0 || selectedKbs.length > 0 || hasSshBindings || selectedMcpServers.length > 0
  // load_skill is appended outside tool selection, so a zero-tool agent still gets it.
  const alwaysAvailableToolNames = [
    ...(hasConfiguredTools ? intrinsicToolNames : []),
    ...(skillLoaderTool && selectedSkills.length > 0 ? [skillLoaderTool] : []),
  ]

  function translateCategory(key: string) {
    return t(key as Parameters<typeof t>[0])
  }

  function getCategoryDescription(category: string): string {
    return describeToolCategory(category, translateCategory)
  }

  function getCategoryLabel(category: string): string {
    const definition = toolCategoryDefinitions.find(item => item.id === category)
    return formatToolCategory(category, translateCategory, definition?.label)
  }

  const handlePreviewSendMessage = async (content: string, config?: any, files?: Array<File | PreviewAttachment>, fresh = false) => {
    if (previewSendingRef.current) {
      // Reject, rather than acknowledge, so ChatInput retains its draft/files.
      throw Object.assign(new Error("Preview send is already pending"), { errorCode: "task_busy" })
    }
    previewSendingRef.current = true
    let settleSend!: () => void
    previewSendSettledRef.current = new Promise<void>(resolve => { settleSend = resolve })
    setPreviewSending(true)
    setPreviewHistoryError(false)
    setPreviewSendError(null)
    const generationAtStart = ++previewGenerationRef.current
    const configGenerationAtStart = previewConfigGenerationRef.current
    const previousTaskId = previewTaskIdRef.current
    setPreviewCompletionTaskId(null)
    let failureKey: TranslationKey = "builds.preview.errors.requestFailed"
    let createdRecord: PreviewRecord | null = null
    let sendStarted = false
    try {
      // Check if general model is selected
      if (!modelConfig.general) {
        failureKey = "builds.preview.errors.noModel"
        throw new Error("Preview requires a general model")
      }

      let previewTaskId = !fresh && lastPreview?.configKey === previewConfigKey
        ? previewTaskIdRef.current : null
      // Uploads are task-bound. A fresh run needs its own copies, never a moved
      // file_id or broader cross-task access. Download checks existing access;
      // the normal send path uploads each copy into the new task's scope.
      const sendFiles = files ? await Promise.all(files.map(async file => {
        if (file instanceof File) {
          return fresh ? new File([file], file.name, { type: file.type }) : file
        }
        const response = await apiRequest(`${getApiUrl()}/api/files/download/${encodeURIComponent(file.file_id)}`)
        if (!response.ok) {
          failureKey = "builds.preview.errors.filesUnavailable"
          throw new Error("Original preview attachment is unavailable")
        }
        return new File([await response.arrayBuffer()], file.name, { type: file.type || "" })
      })) : undefined
      if (previewGenerationRef.current !== generationAtStart) return
      const processedFiles = (sendFiles || []).map(f => ({
        file_id: (f as any).file_id,
        name: f.name,
        size: f.size,
        type: f.type || ''
      }))

      let backendMessage = content
      if (!backendMessage.trim() && processedFiles.length > 0) {
        backendMessage = `Uploaded files: ${processedFiles.map(f => f.name).join(', ')}`
      }

      const finalToolCategories = buildToolCategories()

      if (!previewTaskId) {
        const response = await apiRequest(`${getApiUrl()}/api/chat/task/create`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            title: (backendMessage || "Build preview").slice(0, 80),
            description: backendMessage,
            llm_ids: [
              modelConfig.general ? String(modelConfig.general) : null,
              modelConfig.small_fast ? String(modelConfig.small_fast) : null,
              modelConfig.visual ? String(modelConfig.visual) : null,
              modelConfig.compact ? String(modelConfig.compact) : null,
            ],
            agent_config: {
              instructions,
              knowledge_bases: selectedKbs,
              skills: selectedSkills,
              tool_categories: finalToolCategories,
              is_preview: true,
              // null = platform default, as the agent API reports it.
              tool_choice: toolChoice === "default" ? null : toolChoice,
              reasoning_effort: reasoningEffort === "default" ? null : reasoningEffort,
              preview_agent_id: localAgentId && typeof localAgentId === 'string' ? parseInt(localAgentId) : null,
              // Compare the selected configuration, not resolved default model
              // ids. This is history metadata, never an execution instruction.
              preview_config_key: previewConfigKey,
            },
            execution_mode: executionMode,
            is_visible: false,
          }),
        })

        if (!response.ok) {
          throw new Error(await response.text())
        }

        const taskData = await response.json()
        if (previewGenerationRef.current !== generationAtStart) return
        previewTaskId = Number(taskData.task_id)
        if (!Number.isFinite(previewTaskId)) {
          throw new Error("Preview task creation returned an invalid task id")
        }
        // Config edited mid-create: this message still goes to the pre-edit task, the next send starts a fresh one.
        if (previewConfigGenerationRef.current === configGenerationAtStart) {
          previewTaskIdRef.current = previewTaskId
        }
        const record = { taskId: previewTaskId, configKey: previewConfigKey, message: backendMessage, files: sendFiles || [] }
        createdRecord = record
        lastPreviewRef.current = record
        setLastPreview(record)

        // Close any file preview opened from the previous preview task before switching context.
        closeFilePreview()
        setTaskId(previewTaskId, { navigate: false })
        dispatch({
          type: "SET_CURRENT_TASK",
          payload: {
            id: previewTaskId.toString(),
            title: taskData.title,
            description: taskData.description || backendMessage,
            status: taskData.status,
            createdAt: taskData.created_at,
            updatedAt: taskData.updated_at,
            modelId: taskData.model_id,
            smallFastModelId: taskData.small_fast_model_id,
            visualModelId: taskData.visual_model_id,
            compactModelId: taskData.compact_model_id,
            modelName: taskData.model_name || taskData.modelName,
            smallFastModelName: taskData.small_fast_model_name || taskData.smallFastModelName,
            visualModelName: taskData.visual_model_name,
            compactModelName: taskData.compact_model_name,
            executionMode: taskData.execution_mode,
            isDag: taskData.is_dag,
            agentId: taskData.agent_id,
            waitingQuestion: taskData.waiting_question,
            waitingInteractions: taskData.waiting_interactions,
          }
        })
        dispatch({ type: "TRIGGER_TASK_UPDATE" })
      }

      sendStarted = true
      await sendMessage(backendMessage, {
        force: true,
        targetTaskId: previewTaskId,
        ...(typeof config?.clientMessageId === "string" ? { clientMessageId: config.clientMessageId } : {}),
      }, sendFiles)
      if (
        previewGenerationRef.current === generationAtStart
        && previewConfigGenerationRef.current === configGenerationAtStart
      ) {
        setPreviewCompletionTaskId(previewTaskId)
      }
    } catch (error) {
      console.error("Preview failed:", error)
      const disposition = readSendDisposition(error)
      const notSent = !sendStarted || disposition === "not_sent"
      const rollbackCreatedTask = createdRecord !== null
        && lastPreviewRef.current === createdRecord
        && (notSent || disposition === "rejected")
      if (rollbackCreatedTask) {
        // Only discard this send's new staging record. A rejection on an
        // existing task can follow an accepted/unknown turn and must keep it.
        // Clear invalidates the visible session, not this history rollback.
        lastPreviewRef.current = lastPreview
        setLastPreview(lastPreview)
      }
      if (previewGenerationRef.current === generationAtStart) {
        if (notSent || rollbackCreatedTask) {
          if (rollbackCreatedTask) {
            // Restore via the normal history socket, without deleting tasks
            // or touching earlier uploads. Never reopen a cleared session.
            previewTaskIdRef.current = previewConfigGenerationRef.current === configGenerationAtStart
              ? previousTaskId : null
            setTaskId(state.taskId, { navigate: false })
            dispatch({ type: "SET_CURRENT_TASK", payload: state.currentTask })
            dispatch({ type: "SET_PROCESSING", payload: state.isProcessing })
            if (!state.taskId) dispatch({ type: "SET_HISTORY_LOADING", payload: false })
          }
          if (previewConfigGenerationRef.current === configGenerationAtStart) {
            setPreviewCompletionTaskId(previewCompletionTaskId)
          }
          if (notSent && failureKey === "builds.preview.errors.requestFailed") {
            failureKey = "builds.preview.errors.notSent"
          }
        }
        if (disposition === "outcome_unknown") {
          failureKey = "clientErrors.messageOutcomeUnknown"
        } else if (disposition === "rejected") {
          failureKey = "builds.preview.errors.rejected"
        }
        // A send error is UI state, not an assistant result in the old task.
        const code = readSendErrorCode(error)
        const reason = disposition === "outcome_unknown" ? ""
          : code ? t(clientErrorTranslationKey(code)) : readSendReason(error)
        setPreviewSendError([t(failureKey), reason].filter(Boolean).join(" "))
        // The composer must preserve its draft/attempt ID without a second toast.
        throw Object.assign(typeof error === "object" && error !== null ? error : new Error(String(error)), { notificationHandled: true })
      }
      // ChatInput and TaskConversationPanel clear text/files only on success.
      throw error
    } finally {
      previewSendingRef.current = false
      previewSendSettledRef.current = null
      settleSend()
      setPreviewSending(false)
    }
  }

  const handleLogoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) selectLogo(e.target.files[0])
  }

  const handleRemoveLogo = (e: React.MouseEvent) => {
    e.stopPropagation()
    removeLogo()
  }

  const fileToBase64 = (file: File): Promise<string> => {
    return new Promise((resolve, reject) => {
      const reader = new FileReader()
      reader.onload = () => {
        const result = reader.result as string
        resolve(result)
      }
      reader.onerror = reject
      reader.readAsDataURL(file)
    })
  }

  // Edits to the fields the load effect sets again; a reload (after a rollback, or Retry) discards them.
  const reloadedFieldsDirty = useMemo(() => {
    if (!originalData) return false

    // Helper to normalize arrays for comparison
    const normalize = (arr: any[]) => [...(arr || [])].sort().join(',')

    // Helper to normalize prompts (filter empty)
    const normalizePrompts = (arr: string[]) =>
      [...(arr || [])].filter(p => p.trim()).sort().join(',')

    // Compare basic fields
    if (name !== (originalData.name || "")) return true
    if ((description || "") !== (originalData.description || "")) return true
    if ((instructions || "") !== (originalData.instructions || "")) return true
    if (executionMode !== (originalData.execution_mode || "graph")) return true
    if (toolChoice !== toolChoiceFromAgent(originalData.tool_choice)) return true
    if (reasoningEffort !== reasoningEffortFromAgent(originalData.reasoning_effort)) return true

    // Compare ownership / visibility
    const originalOwnership = originalData.team_id == null ? "personal" : "team"
    if (ownership !== originalOwnership) return true
    if (ownership === "team" && visibility !== (originalData.visibility === "admins" ? "admins" : "team")) return true

    // Compare logo removal. logoRemoved only counts as a change if the agent
    // actually had a logo to remove - e.g. upload-then-remove on a logo-less
    // agent is a net no-op. A chosen logo file is compared outside this memo:
    // a reload (after a rollback, or Retry) keeps it.
    if (logoRemoved && originalData.logo_url) return true

    // Compare arrays
    if (normalizePrompts(suggestedPrompts) !== normalizePrompts(originalData.suggested_prompts)) return true
    if (promptContextFieldsKey(promptContextFields) !== promptContextFieldsKey(draftsFromDeclarations(originalData.prompt_context_fields))) return true
    if (normalize(selectedKbs) !== normalize(originalData.knowledge_bases)) return true
    if (normalize(selectedSkills) !== normalize(originalData.skills)) return true

    // Check MCP servers by extracting them from originalData.tool_categories
    const originalMcpServers = mcpServerNamesFromToolCategories(originalData.tool_categories || [])
    if (normalize(selectedMcpServers) !== normalize(originalMcpServers)) return true

    // Check non-MCP tool categories
    const nonMcpCategories = selectedToolCategories.filter(c => !c.startsWith('mcp:'))
    const originalNonMcpCategories = (originalData.tool_categories || []).filter((c: string) => !c.startsWith('mcp:'))
    if (normalize(nonMcpCategories) !== normalize(originalNonMcpCategories)) return true

    // Compare models. The general slot is compared outside this memo: the
    // seed has to leave Update enabled (that is the only flow that persists
    // it) while not blocking Publish.
    const origModels = originalData.models || {}
    if ((modelConfig.small_fast || null) !== (origModels.small_fast || null)) return true
    if ((modelConfig.visual || null) !== (origModels.visual || null)) return true
    if ((modelConfig.compact || null) !== (origModels.compact || null)) return true

    return false
  }, [name, description, instructions, executionMode, toolChoice, reasoningEffort, ownership, visibility, logoRemoved, suggestedPrompts, promptContextFields, selectedKbs, selectedSkills, selectedToolCategories, selectedMcpServers, modelConfig, originalData])

  // A chosen logo file is uploaded by the next save.
  const isDirtyBeyondGeneralModel = reloadedFieldsDirty || Boolean(logoFile)

  const generalModelDiffers =
    (modelConfig.general || null) !== ((originalData?.models || {}).general || null)
  // Enables Update, so the seeded value has a way into the database: Publish
  // posts no body and never persists models.
  const hostSettings = builderSettings.changes
  const hasHostSettingsChanges = Boolean(hostSettings && Object.keys(hostSettings).length > 0)
  const isDirty = isDirtyBeyondGeneralModel || generalModelDiffers || hasHostSettingsChanges
  // ...but a slot holding the seeded value is not an edit worth blocking
  // Publish over, for the very agents the seed exists to unblock. Picking the
  // seeded model by hand is indistinguishable from the seed itself, which is
  // harmless: either way the delegation resolves the same default. The
  // stored-slot test retires the exemption once an Update has persisted a
  // model, so re-picking the seeded one is then an ordinary unsaved edit.
  const seedStillUnsaved = !(originalData?.models || {}).general
  const generalModelEdited =
    generalModelDiffers &&
    !(seedStillUnsaved && modelConfig.general === seededGeneralRef.current)
  // Until the created agent's first successful load there is no baseline to compare with, so anything
  // set in the fields that load keeps is an unsaved edit.
  const keptFieldsSet =
    keepUnsentFieldsForAgentRef.current !== null &&
    (toolChoice !== "default" || reasoningEffort !== "default" || promptContextFields.length > 0)
  const publishBlockedByEdits =
    isDirtyBeyondGeneralModel || hasHostSettingsChanges || generalModelEdited || keptFieldsSet
  // What Retry warns about: edits its reload discards. A chosen logo file, the
  // host's settings draft and the fields kept for the created agent survive
  // that reload, and the seeded general model is not an edit, as for Publish.
  // The rollback confirmation also counts the kept fields (keptFieldsSet),
  // because its reload replaces them with the rolled-back values.
  const reloadDiscardsEdits = reloadedFieldsDirty || generalModelEdited

  // Same judgement as the publish button: the model seeded into agents stored
  // without one is not an edit. A draft that has no agent yet is not guarded.
  // The browser's back and forward buttons are not covered (see leave-guard).
  const hasUnsavedEdits = isEditMode && !readOnly && publishBlockedByEdits
  useLeaveGuard({
    // Pushes still waiting in the queue are the assistant's unsaved edits too.
    hasUnsaved: () => hasUnsavedEdits || pendingPushesRef.current.length > 0,
    message: () => t("builds.editor.leave.confirm"),
  })

  // The assistant reported a change to an agent other than the open one. The
  // page stays where it is; opening that agent goes through the same leave
  // confirmation as any other navigation away.
  const announcedNoticeIdsRef = useRef(new Set<string>())
  useEffect(() => {
    const announced = announcedNoticeIdsRef.current
    return () => {
      announced.forEach((noticeId) => toast.dismiss(noticeId))
      announced.clear()
    }
  }, [])
  const announceOtherAgentUpdate = (
    otherId: number | string,
    reportedName: string | undefined,
    created: boolean,
  ) => {
    const id = String(otherId)
    const noticeId = `builder-agent-updated-${id}`
    announcedNoticeIdsRef.current.add(noticeId)
    const key = created ? "builds.editor.leave.agentCreated" : "builds.editor.leave.agentUpdated"
    toast(t(key, { name: reportedName || `#${id}` }), {
      id: noticeId,
      duration: Infinity,
      closeButton: true,
      action: {
        label: t("builds.editor.leave.openAgent"),
        onClick: (event) => {
          if (!confirmLeave()) {
            event.preventDefault()
            return
          }
          router.push(`/build/${id}`)
        },
      },
    })
  }

  // Whether the chosen ownership differs from the saved one (``savedTeamId``).
  const wantsOwnershipChange = (savedTeamId: unknown) =>
    ownership === "team" ? savedTeamId == null : savedTeamId != null

  // After a successful save, align server-side ownership with the chosen control:
  // promote a personal agent to team (with visibility) or demote a team agent back
  // to personal. Returns the ownership fields to fold into originalData, or null if
  // a promote was blocked by unshared connectors (dialog opened for the retry).
  const reconcileOwnership = async (
    agentId: string,
    savedTeamId: unknown,
    formWasReplaced: () => boolean = () => false,
  ): Promise<{ team_id: number | null; visibility: string } | null> => {
    if (ownership === "team" && wantsOwnershipChange(savedTeamId)) {
      const res = await apiRequest(`${getApiUrl()}/api/agents/${agentId}/promote-team`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ visibility }),
      })
      if (res.status === 422) {
        const body = await res.json().catch(() => ({}))
        const connectors = sanitizeUnsharedConnectors(body?.detail?.unshared_connectors)
        const knowledgeBases = sanitizeUnsharedKnowledgeBases(
          body?.detail?.unshared_knowledge_bases,
        )
        if (connectors.length > 0 || knowledgeBases.length > 0) {
          // The dialog shares what the replaced form had selected, so it is not
          // opened for the form that took its place.
          if (formWasReplaced()) return null
          setUnsharedConnectors(connectors)
          setUnsharedKnowledgeBases(knowledgeBases)
          return null
        }
        throw new Error(body?.detail?.message ?? body?.detail ?? t("builds.editor.error.unknown"))
      }
      if (!res.ok) {
        const body = await res.json().catch(() => ({}))
        throw new Error(body?.detail?.message ?? body?.detail ?? t("builds.editor.error.unknown"))
      }
      const agent = await res.json().catch(() => ({}))
      toast.success(t("builds.configForm.promoteTeam.success"))
      setWriteCount((n) => n + 1)
      return { team_id: agent?.team_id ?? null, visibility: agent?.visibility ?? visibility }
    }

    if (ownership === "personal" && wantsOwnershipChange(savedTeamId)) {
      const res = await apiRequest(`${getApiUrl()}/api/agents/${agentId}/demote-personal`, {
        method: "POST",
      })
      if (!res.ok) {
        const body = await res.json().catch(() => ({}))
        throw new Error(body?.detail?.message ?? body?.detail ?? t("builds.editor.error.unknown"))
      }
      setWriteCount((n) => n + 1)
      return { team_id: null, visibility: "team" }
    }

    // No ownership change; keep saved values.
    return { team_id: (savedTeamId as number | null) ?? null, visibility }
  }

  // Share every listed connector, then retry the promote-team flow.
  const handleShareConnectorsAndContinue = async () => {
    if (!localAgentId) return
    // A load that replaces the form ends this flow: the listed resources and the
    // ownership change belong to the form that was saved. The load that enters a
    // created agent does not.
    const creating = pendingCreationDialogRef.current
    const formLoads = formLoadsRef.current
    const formWasReplaced = () => !creating && formLoadsRef.current !== formLoads
    setIsSharingConnectors(true)
    try {
      for (const c of unsharedConnectors) {
        if (formWasReplaced()) break
        if (c.reason === "unresolved" || c.id == null) continue
        const res = await apiRequest(
          `${getApiUrl()}/api/connectors/${c.type}/${c.id}/share`,
          { method: "POST" },
        )
        if (!res.ok) {
          const body = await res.json().catch(() => ({}))
          throw new Error(body?.detail?.message ?? body?.detail ?? t("builds.editor.error.unknown"))
        }
      }
      for (const kb of unsharedKnowledgeBases) {
        if (formWasReplaced()) break
        const res = await apiRequest(
          `${getApiUrl()}/api/knowledge-bases/${encodeURIComponent(kb.name)}/promote-team`,
          { method: "POST" },
        )
        if (!res.ok) {
          const body = await res.json().catch(() => ({}))
          throw new Error(body?.detail?.message ?? body?.detail ?? t("builds.editor.error.unknown"))
        }
        // 202 means the transfer runs as a durable background job. Agent
        // promotion below requires the KB to already be team-owned, so wait for
        // the job instead of racing it. Backends without a job queue send 204.
        if (res.status === 202) {
          const job = await res.json().catch(() => null)
          // An unreadable 202 body leaves the transfer untrackable, so the KB
          // may still be personal. Continuing would race the agent promotion
          // that this wait exists to order.
          if (!isBackgroundJobResponse(job)) {
            throw new Error(t("builds.editor.error.unknown"))
          }
          const finished = await waitForBackgroundJob(getApiUrl(), job)
          if (finished.status !== "succeeded") {
            throw new Error(
              getBackgroundJobFailureMessage(finished, t("builds.editor.error.unknown")),
            )
          }
        }
      }
      if (formWasReplaced()) {
        toast.warning(t("builds.editor.conflict.savedButReloadedOwnership"))
        return
      }
      setUnsharedConnectors([])
      setUnsharedKnowledgeBases([])
      const result = await reconcileOwnership(localAgentId, null, formWasReplaced)
      if (formWasReplaced()) {
        toast.warning(
          t(result ? "builds.editor.conflict.savedButReloaded" : "builds.editor.conflict.savedButReloadedOwnership")
        )
        return
      }
      if (result) {
        setOriginalData((current: any) => ({ ...current, ...result }))
        pendingCreationDialogRef.current = false
        setShowSuccessDialog(true)
      }
    } catch (error) {
      console.error("Failed to share connectors:", error)
      toast.error(error instanceof Error ? error.message : t("builds.editor.error.unknown"))
    } finally {
      setIsSharingConnectors(false)
    }
  }

  const handleCancelShareConnectors = () => {
    // User declined to share: stay personal.
    setUnsharedConnectors([])
    setUnsharedKnowledgeBases([])
    setOwnership("personal")
    // If this share flow interrupted agent creation, the success dialog was
    // deferred; show it now so generated webhook secrets are still revealed.
    if (pendingCreationDialogRef.current) {
      pendingCreationDialogRef.current = false
      setShowSuccessDialog(true)
    }
  }

  const handleCreate = async () => {
    if (loadFailed) return
    // Validation
    if (reasoningEffortConflict) return
    if (!name.trim()) {
      toast.error(t("builds.editor.validation.nameRequired"))
      return
    }

    if (!instructions.trim()) {
      toast.error(t("builds.editor.validation.instructionsRequired"))
      return
    }

    if (!modelConfig.general) {
      toast.error(t("builds.editor.validation.modelRequired"))
      return
    }

    if (!validatePromptContextFields(promptContextFields).valid) {
      setPromptContextSaveAttempted(true)
      toast.error(t("builds.configForm.promptContextFields.invalid"))
      return
    }
    const promptContextPayload = toPromptContextFieldsPayload(promptContextFields)

    const finalToolCategories = buildToolCategories()
    const submittedHostSettings = hasHostSettingsChanges ? hostSettings : undefined

    setIsCreating(true)
    if (!isEditMode) setManualCreatePending(true)
    saveInFlightRef.current = isEditMode
    const loadsBeforeSave = formLoadsRef.current
    const formWasReplaced = () => isEditMode && formLoadsRef.current !== loadsBeforeSave
    // Set when the server accepted the save, and when the ownership request
    // that follows it was skipped because the form had been replaced. The
    // ``finally`` below reports a save whose form was replaced from these.
    let saveAccepted = false
    let ownershipSkipped = false
    // Set once the created agent's id is handed to the load effect, which then
    // owns clearing manualCreatePending.
    let enteredCreatedAgent = false

    try {
      // Convert logo to base64 if provided; an empty string tells the
      // backend to clear an existing logo (vs. undefined, meaning "no change").
      let logo_base64: string | undefined
      if (logoFile) {
        logo_base64 = await fileToBase64(logoFile)
      } else if (logoRemoved) {
        logo_base64 = ""
      }

      const url = isEditMode && localAgentId
        ? `${getApiUrl()}/api/agents/${localAgentId}`
        : `${getApiUrl()}/api/agents`

      const method = isEditMode ? "PUT" : "POST"

      const response = await apiRequest(url, {
        method,
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: name.trim(),
          description: description.trim() || undefined,
          instructions: instructions.trim() || undefined,
          execution_mode: executionMode,
          tool_choice: toolChoice,
          reasoning_effort: reasoningEffort,
          suggested_prompts: suggestedPrompts.filter(p => p.trim()),
          prompt_context_fields: promptContextPayload,
          models: modelConfig,
          knowledge_bases: selectedKbs,
          skills: selectedSkills,
          tool_categories: finalToolCategories,
          // Only meaningful for team agents; sending it for a personal agent
          // could trip the team-admin visibility guard on an ordinary save.
          // Ownership transitions go through promote-team/demote-personal.
          ...(ownership === "team" ? { visibility } : {}),
          logo_base64,
          host_settings: submittedHostSettings,
          // The newest version the page saw (loaded, saved or reloaded). The
          // server refuses the save when the agent has a newer one, unless this
          // request applied to that version gives the agent's current content.
          // Omitted for a create and for an agent whose detail carried no number.
          ...(isEditMode && typeof originalData?.current_version_no === "number"
            ? { base_version_no: originalData.current_version_no }
            : {}),
        }),
      })

      if (response.ok) {
        saveAccepted = true
        setWriteCount((n) => n + 1)
        // The status already says the save is stored, and a replaced form does
        // not use the body, so failing to read it is no error then.
        const savedAgent = await response.json().catch((error: unknown) => {
          if (formWasReplaced()) return null
          throw error
        })
        if (submittedHostSettings) builderSettings.markSaved?.(submittedHostSettings)
        // The form, the saved baseline and the version number all come from the
        // load that replaced them. Mixing this answer in would pair that form
        // with this save's number, and the next Update would pass the check
        // while writing the loaded content over this save.
        if (formWasReplaced()) {
          // The ownership change below is not made for a replaced form.
          ownershipSkipped = Boolean(localAgentId) && wantsOwnershipChange(originalData?.team_id)
          return
        }
        setPromptContextFields(draftsFromDeclarations(promptContextPayload))
        setPromptContextSaveAttempted(false)
        if (isEditMode) {
          // The save is stored even if the ownership change below fails, so record its version now.
          setOriginalData((current: any) => ({ ...current, current_version_no: savedAgent.current_version_no }))
          const trimmedName = name.trim()
          const trimmedDesc = description.trim()
          const trimmedInstr = instructions.trim()
          const trimmedPrompts = suggestedPrompts.filter(p => p.trim())

          // Update local state to match saved data
          setName(trimmedName)
          setDescription(trimmedDesc)
          setInstructions(trimmedInstr)
          setSuggestedPrompts(trimmedPrompts)

          // Reconcile team/personal ownership (may open the share-connectors dialog).
          const ownershipResult = localAgentId
            ? await reconcileOwnership(localAgentId, originalData?.team_id, formWasReplaced)
            : { team_id: originalData?.team_id ?? null, visibility }
          // The ownership request has been answered; its result is not applied to a replaced form.
          if (formWasReplaced()) {
            ownershipSkipped = ownershipResult === null
            return
          }

          // Update original data to reflect saved state
          setOriginalData({
            ...originalData,
            name: trimmedName,
            description: trimmedDesc || undefined,
            instructions: trimmedInstr || undefined,
            execution_mode: executionMode,
            tool_choice: toolChoice === "default" ? null : toolChoice,
            reasoning_effort: reasoningEffort === "default" ? null : reasoningEffort,
            suggested_prompts: trimmedPrompts,
            prompt_context_fields: promptContextPayload,
            models: modelConfig,
            knowledge_bases: selectedKbs,
            skills: selectedSkills,
            tool_categories: finalToolCategories,
            logo_url: savedAgent.logo_url,
            current_version_no: savedAgent.current_version_no,
            ...(ownershipResult ?? {}),
          })
          // Re-seed selectedMcpServers to match: see
          // mcpServerNamesFromToolCategories's comment for why (isDirty
          // would otherwise compare a resolved name against the
          // display name the user picked, forever).
          setSelectedMcpServers(mcpServerNamesFromToolCategories(finalToolCategories))
          // Sync the saved logo URL so the preview doesn't fall back to the
          // stale URL captured at initial load once logoFile is cleared below.
          setLogoUrl(savedAgent.logo_url || null)
          setLogoFile(null)
          setLogoRemoved(false)
        } else {
          setCreatedAgent(savedAgent)
          // Preview uploads must not block saving triggers or ownership.
          void bindPreviewTask(savedAgent.id)

          // Staged triggers (configured before the agent existed, #928) go
          // through the regular trigger API now that a real agent id exists.
          // Failures don't roll back the agent; failed configs are kept in
          // failedStagedTriggers for retry/discard instead of being dropped.
          if (stagedTriggers.length > 0) {
            const outcome = await createStagedTriggers(savedAgent.id, stagedTriggers)
            outcome.failed.forEach((entry) => {
              toast.error(
                t("triggers.messages.stagedCreateFailed", {
                  name: entry.staged.name,
                  error: entry.error,
                }),
              )
            })
            setStagedTriggers([])
            setFailedStagedTriggers(outcome.failed)
            setCreatedWebhookSecrets(outcome.generatedSecrets)
            try {
              setTriggerSummary(await listAgentTriggers(savedAgent.id))
            } catch (error) {
              console.error("Failed to refresh trigger summary:", error)
            }
          }

          // Newly created agents are always personal; promote if the user chose Team.
          const ownershipResult = await reconcileOwnership(savedAgent.id.toString(), savedAgent.team_id)
          // tool_categories: finalToolCategories explicitly, not whatever
          // savedAgent.tool_categories echoes back -- matches the edit-mode
          // branch above, which sources both originalData and the reseed
          // below from the same local value rather than mixing a server
          // response with a local one.
          setOriginalData({ ...savedAgent, tool_categories: finalToolCategories, prompt_context_fields: promptContextPayload, ...(ownershipResult ?? {}) })
          // Same re-seed as the edit-mode branch above, and for the same
          // reason: selectedMcpServers must hold the resolved selectors
          // this request submitted, not the possibly-unresolved values it
          // still held from before save.
          setSelectedMcpServers(mcpServerNamesFromToolCategories(finalToolCategories))
          // Only confirm success once ownership resolved. If a promote was blocked
          // (the share-connectors dialog opened, ownershipResult is null), don't
          // stack a "created" dialog on top of it — but remember to show it when
          // that flow resolves, or generated webhook secrets would never surface.
          if (ownershipResult) {
            setShowSuccessDialog(true)
          } else {
            pendingCreationDialogRef.current = true
          }
          enteredCreatedAgent = true
          setLocalAgentId(savedAgent.id.toString())

          // Silently update URL to include ID so refreshing works
          // We don't want to trigger a full navigation that might close the dialog or reset state if not handled carefully
          // But since we are setting state, a replace might be fine.
          // Let's use history API to be safe and avoid component remount
          window.history.pushState({}, '', `/build/${savedAgent.id}`)

          // Also update internal state so "Edit Mode" logic kicks in effectively if we were to re-render
          // Note: agentId comes from searchParams which won't update until router.push/replace
          // But for the dialog purpose, we have what we need.
        }
      } else {
        const error: unknown = await response.json().catch(() => null)
        if (
          response.status === 409 &&
          isJsonRecord(error) &&
          isJsonRecord(error.detail) &&
          error.detail.code === "version_conflict"
        ) {
          if (formWasReplaced()) {
            // The form already holds a later load; there is nothing to reload.
            toast.error(t("builds.editor.conflict.title"))
            return
          }
          // The form, the queued assistant edits and the base stay as they
          // are: the user keeps editing or reloads on purpose.
          setSaveConflict({
            versionNo:
              typeof error.detail.current_version_no === "number"
                ? error.detail.current_version_no
                : null,
          })
          return
        }
        toast.error(
          getBuilderErrorMessage(error, t("builds.editor.error.unknown"))
        )
      }
    } catch (error) {
      console.error("Failed to save agent:", error)
      toast.error(t("builds.editor.error.unknown"))
    } finally {
      // The save is stored but the form now belongs to a later load, so none of
      // it was applied. The logo it uploaded is stored and no longer pending,
      // and the user is told once, since the page shows no sign of the save.
      // First, so that a failed ownership request (the catch above) is covered
      // too; it only sets state and shows a toast, so it does not depend on the
      // pushes and the busy flag handled next.
      if (saveAccepted && formWasReplaced()) {
        setLogoFile((current) => (current === logoFile ? null : current))
        toast.warning(
          t(ownershipSkipped ? "builds.editor.conflict.savedButReloadedOwnership" : "builds.editor.conflict.savedButReloaded")
        )
      }
      // Whatever the assistant pushed during the save goes in after the
      // response was applied (or into the current form if the save failed),
      // so it stays unsaved. If a load or a rollback request is still pending
      // then, they wait for it to end before going into the form.
      if (saveInFlightRef.current) {
        saveInFlightRef.current = false
        flushPendingPushesIfIdle()
      }
      setIsCreating(false)
      if (!enteredCreatedAgent) setManualCreatePending(false)
    }
  }

  const handlePublish = async () => {
    if (!localAgentId) return

    setLoadingAgent(true)

    try {
      const response = await apiRequest(`${getApiUrl()}/api/agents/${localAgentId}/publish`, {
        method: "POST",
      })

      if (response.ok) {
        setWriteCount((n) => n + 1)
        setOriginalData((current: Record<string, unknown> | null) => ({ ...current, status: "published" }))
        toast.success(t("builds.editor.success.published"))
      } else {
        const error: unknown = await response.json().catch(() => null)
        toast.error(
          getBuilderErrorMessage(error, t("builds.publication.publishFailed"))
        )
      }
    } catch (error) {
      console.error("Failed to publish agent:", error)
      toast.error(t("builds.editor.error.unknown"))
    } finally {
      setLoadingAgent(false)
    }
  }

  const handleUnpublish = async () => {
    if (!localAgentId) return

    setLoadingAgent(true)

    try {
      const response = await apiRequest(`${getApiUrl()}/api/agents/${localAgentId}/unpublish`, {
        method: "POST",
      })

      if (response.ok) {
        setWriteCount((n) => n + 1)
        setOriginalData((current: Record<string, unknown> | null) => ({ ...current, status: "draft" }))
        toast.success(t("builds.editor.success.unpublished"))
      } else {
        const error: unknown = await response.json().catch(() => null)
        toast.error(
          getBuilderErrorMessage(error, t("builds.publication.unpublishFailed"))
        )
      }
    } catch (error) {
      console.error("Failed to unpublish agent:", error)
      toast.error(t("builds.editor.error.unknown"))
    } finally {
      setLoadingAgent(false)
    }
  }

  const handleDialogPublish = async () => {
    if (!createdAgent?.id) return

    setLoadingAgent(true)
    try {
      const response = await apiRequest(`${getApiUrl()}/api/agents/${createdAgent.id}/publish`, {
        method: "POST",
      })

      if (response.ok) {
        setWriteCount((n) => n + 1)
        toast.success(t("builds.editor.success.published"))
        setShowSuccessDialog(false)
        if (failedStagedTriggers.length === 0) {
          router.replace(`/build/${createdAgent.id}`)
        } else {
          navPendingRef.current = true
        }
      } else {
        const error: unknown = await response.json().catch(() => null)
        toast.error(
          getBuilderErrorMessage(error, t("builds.publication.publishFailed"))
        )
      }
    } catch (error) {
      console.error("Failed to publish agent:", error)
      toast.error(t("builds.editor.error.unknown"))
    } finally {
      setLoadingAgent(false)
    }
  }

  const handleDialogClose = () => {
    setShowSuccessDialog(false)
    // router.replace remounts the builder and would drop the failed-trigger
    // retry list. The URL was already pushState'd to /build/{id} at creation,
    // so staying on this instance is safe while retries are pending; the
    // deferred navigation runs once the failed list drains.
    if (!createdAgent?.id) return
    if (failedStagedTriggers.length === 0) {
      router.replace(`/build/${createdAgent.id}`)
    } else {
      navPendingRef.current = true
    }
  }

  const handleOptimizeInstructions = async () => {
    if (!instructions.trim()) {
      toast.error(t("builds.editor.validation.instructionsRequired"))
      return
    }

    setIsOptimizing(true)
    try {
      const response = await apiRequest(`${getApiUrl()}/api/agents/optimize-instructions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          instructions,
          model_id: modelConfig.general
        }),
      })

      if (response.ok) {
        const data = await response.json()
        setInstructions(data.optimized_instructions)
        toast.success(t("builds.configForm.instructions.optimizeSuccess"))
      } else {
        const error: unknown = await response.json().catch(() => null)
        toast.error(
          getBuilderErrorMessage(
            error,
            t("builds.configForm.instructions.optimizeError")
          )
        )
      }
    } catch (error) {
      console.error("Failed to optimize instructions:", error)
      toast.error(t("builds.configForm.instructions.optimizeError"))
    } finally {
      setIsOptimizing(false)
    }
  }

  type McpSelectionEntry = {
    connection_status?: McpConnectionStatus | null
  }
  type McpSelectionApp = {
    id?: string
    provider?: string
    auth_type?: string
    is_connected?: boolean
  }
  // The builder's credential-only Gmail disconnect keeps the connector's
  // server link (the association and definition stay), so the saved row can
  // outlive its Gmail grant and report no persisted status. Only in this
  // personal, editable view, for the exact builtin google/gmail catalog entry
  // the listing already reports as not connected, does the linked row mean
  // "no ordinary Gmail grant" and keep its reconnect entry. Every other
  // connector, owner-scoped view and the existing readOnly gate is unchanged.
  const selectionWithoutGmailGrant = (
    server: McpSelectionEntry | null | undefined,
    catalogApp: McpSelectionApp | null | undefined
  ): boolean =>
    Boolean(server)
    && server?.connection_status == null
    && catalogApp?.id === "gmail"
    && catalogApp.provider === "google"
    && catalogApp.auth_type === "builtin_oauth"
    && catalogApp.is_connected === false
  const mcpSelectionNeedsReconnect = (
    server: McpSelectionEntry | null | undefined,
    catalogApp: McpSelectionApp | null | undefined
  ): boolean =>
    needsReconnect(server)
    || (!ownerScopedMcpRef.current
      && !readOnly
      && selectionWithoutGmailGrant(server, catalogApp))
  const mcpSelectionConnected = (
    server: McpSelectionEntry | null | undefined,
    catalogApp: McpSelectionApp | null | undefined
  ): boolean =>
    isMcpSelectionConnected(server, catalogApp)
    && !mcpSelectionNeedsReconnect(server, catalogApp)

  const isTemplateEntry = Boolean(templateId) && !isEditMode
  // Of the catalog lists, only MCP feeds the requirement checks below.
  const isTemplateRequirementsPending = isTemplateEntry && (!mcpSettled || loadingAgent || !templateRequirements)
  const isTemplateBuildFlow = isTemplateEntry && !isTemplateRequirementsPending
  const templateMissingKb = Boolean(
    isTemplateBuildFlow &&
    templateRequirements?.requiresKnowledgeBase &&
    selectedKbs.length === 0
  )
  const templateMissingSkills = Boolean(
    isTemplateBuildFlow &&
    templateRequirements?.requiredSkills.some((skill) => !selectedSkills.includes(skill))
  )
  const templateMissingTools = Boolean(
    isTemplateBuildFlow &&
    templateRequirements?.requiredToolCategories.some((category) => !selectedToolCategories.includes(category))
  )
  const templateMissingMcp = Boolean(
    isTemplateBuildFlow &&
    templateRequirements?.requiredMcpServers.some((serverName) => {
      const isSelected = selectedMcpServers.some((name) => mcpNameMatches(name, serverName))
      const connectedServer = findMatchingMcpServer(mcpServers, serverName)
      const connectedApp = findMatchingMcpApp(officialApps, serverName)
      const isConnected = mcpSelectionConnected(connectedServer, connectedApp)
      return !isSelected || !isConnected
    })
  )
  const describeStepCompleted = Boolean(name.trim() && description.trim() && instructions.trim())
  // Plain agents need a model, not an arbitrary optional tool or connector.
  // Templates still require their declared capabilities before this step completes.
  // A tool-use and reasoning-effort pair the server rejects blocks Create, so the
  // step is not complete while it is selected (Preview stays available).
  const configStepCompleted = Boolean(modelConfig.general)
    && !reasoningEffortConflict
    && !isTemplateRequirementsPending
    && (!isTemplateBuildFlow || (
      !templateMissingKb && !templateMissingSkills && !templateMissingTools && !templateMissingMcp
    ))
  const previewStepCompleted = previewCompletionTaskId !== null
    && lastPreview?.configKey === previewConfigKey
    && state.taskId === previewCompletionTaskId
    && state.currentTask?.id === String(previewCompletionTaskId)
    && state.currentTask?.status === "completed"
    && state.currentTask.completionOutcome !== "partial"
    && state.currentTask.completionOutcome !== "blocked"
    && !state.isProcessing

  const buildSteps = [
    {
      key: "describe",
      label: t("builds.editor.stepGuide.describe"),
      status: describeStepCompleted ? "complete" : "current" as "complete" | "current" | "upcoming",
    },
    {
      key: "configure",
      label: t("builds.editor.stepGuide.configure"),
      status: configStepCompleted
        ? "complete"
        : describeStepCompleted
          ? "current"
          : "upcoming" as "complete" | "current" | "upcoming",
    },
    {
      key: "preview",
      label: t("builds.editor.stepGuide.preview"),
      status: previewStepCompleted
        ? "complete"
        : describeStepCompleted && configStepCompleted
          ? "current"
          : "upcoming" as "complete" | "current" | "upcoming",
    },
  ]
  const allStepsCompleted = buildSteps.every((step) => step.status === "complete")
  const shouldShowCompletedBanner = allStepsCompleted && !localAgentId

  const getStepStatusClasses = (status: "complete" | "current" | "upcoming") =>
    status === "complete"
      ? "border-green-500 bg-green-500 text-white"
      : status === "current"
        ? "border-primary bg-primary text-primary-foreground shadow-sm"
        : "border-border bg-background text-muted-foreground"

  const getStepLabelClasses = (status: "complete" | "current" | "upcoming") =>
    status === "complete"
      ? "text-green-700 dark:text-green-400"
      : status === "current"
        ? "text-foreground"
        : "text-muted-foreground"

  const getStepConnectorClasses = (status: "complete" | "current" | "upcoming") =>
    status === "complete" ? "bg-green-500" : status === "current" ? "bg-primary/40" : "bg-border"

  const getConfigSectionClasses = (highlight: boolean) =>
    cn(
      "space-y-2 transition-all duration-200",
      highlight && "rounded-xl border border-primary/30 bg-primary/5 p-4 shadow-sm"
    )

  const scrollToModelSection = () => {
    modelSectionRef.current?.scrollIntoView({
      behavior: "smooth",
      block: "start",
    })
  }

  const generalModelLabel = useMemo(
    () => models.find((m) => m.id === modelConfig.general)?.model_name || "—",
    [models, modelConfig.general],
  )

  const connectorDisplayNames = useMemo(
    () =>
      selectedMcpServers.map((serverName) => {
        const connectedServer = findMatchingMcpServer(mcpServers, serverName)
        const matchingApp = findMatchingMcpApp(officialApps, serverName)
        // matchingApp?.name (the catalog display name, e.g. "Chrome") first,
        // not connectedServer?.name (the real MCPServer row name, e.g.
        // "chrome-devtools"): this is a *display* label. Preferring the row
        // name here made the chip flip from "Chrome" to "chrome-devtools"
        // the instant selectedMcpServers gets re-seeded with the resolved
        // name after a save (see mcpServerNamesFromToolCategories).
        return matchingApp?.name || connectedServer?.name || serverName
      }),
    [selectedMcpServers, mcpServers, officialApps],
  )

  const flowTriggerRows = useMemo(
    () =>
      ([
        { type: "webhook", titleKey: "triggers.cards.webhook.title", descKey: "triggers.cards.webhook.description" },
        { type: "scheduled", titleKey: "triggers.cards.scheduled.title", descKey: "triggers.cards.scheduled.description" },
        { type: "gmail", titleKey: "triggers.cards.gmail.title", descKey: "triggers.cards.gmail.description" },
      ] as const)
        .filter((item) => triggerStats[item.type].enabled > 0)
        .map((item) => ({ key: item.type as string, label: t(item.titleKey), description: t(item.descKey) })),
    [triggerStats, t],
  )

  const LeftPanel = (
    <div className="p-6 space-y-8 min-h-full bg-card/50">
      {/* The form belongs to another agent (or to none), or holds content the page knows is out of date: saving it would write the wrong content. */}
      {loadFailed && (
        <div role="alert" className="flex items-center justify-between gap-3 rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm">
          <span>{t("builds.editor.loadFailed.message")}</span>
          <Button
            size="sm"
            variant="outline"
            onClick={() => {
              if (reloadDiscardsEdits && !window.confirm(t("builds.editor.loadFailed.discardConfirm"))) return
              requestReload()
            }}
          >
            {t("builds.editor.loadFailed.retry")}
          </Button>
        </div>
      )}
      {/* Header moved to middle panel */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-[240px] flex-1">
          <h1 className="mb-0.5 text-[20px] font-bold break-words leading-tight">{name || t("builds.editor.header.title")}</h1>
          <p className="text-[13px] text-muted-foreground">{t("builds.editor.header.subtitle")}</p>
        </div>
        <div
          className="inline-flex shrink-0 items-center gap-0.5 rounded-lg border bg-muted p-0.5"
          title={t("builds.editor.flow.hintBar")}
        >
          <button
            type="button"
            onClick={() => setViewMode("config")}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors",
              viewMode === "config" ? "bg-background text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground",
            )}
          >
            <Settings2 className="h-3 w-3" />
            {t("builds.editor.viewTabs.configure")}
          </button>
          <button
            type="button"
            onClick={() => setViewMode("flow")}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors",
              viewMode === "flow" ? "bg-background text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground",
            )}
          >
            <Workflow className="h-3 w-3" />
            {t("builds.editor.viewTabs.flow")}
          </button>
          {/* History and activity exist only for a saved agent; read-only viewers see them too. */}
          {isEditMode && (
            <>
              <button
                type="button"
                onClick={() => setViewMode("history")}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors",
                  viewMode === "history" ? "bg-background text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground",
                )}
              >
                <History className="h-3 w-3" />
                {t("builds.editor.viewTabs.history")}
              </button>
              <button
                type="button"
                onClick={() => setViewMode("activity")}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors",
                  viewMode === "activity" ? "bg-background text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground",
                )}
              >
                <ListChecks className="h-3 w-3" />
                {t("builds.editor.viewTabs.activity")}
              </button>
            </>
          )}
        </div>
        <div className="flex max-w-full flex-1 flex-wrap items-center justify-end gap-2 xl:gap-4">
          {readOnly ? (
            <div className="flex items-center gap-2 rounded-full border border-amber-300 bg-amber-50 px-3 py-1.5 text-sm font-medium text-amber-700 dark:border-amber-500/40 dark:bg-amber-500/10 dark:text-amber-400">
              <Eye className="h-4 w-4" />
              {t("builds.editor.header.readOnly")}
            </div>
          ) : (
            <>
              <Button
                variant="outline"
                className={cn(
                  "flex items-center gap-2 transition-colors",
                  showAIAssistant
                    ? "bg-primary/10 text-primary border-primary/20 hover:bg-primary/20 hover:text-primary"
                    : "text-muted-foreground hover:text-foreground"
                )}
                onClick={() => setShowAIAssistant(!showAIAssistant)}
              >
                <Bot className="h-4 w-4" />
                {t("builds.editor.aiAssistant", { appName: branding.appName })}
              </Button>

              <Button
                onClick={handleCreate}
                disabled={isCreating || loadingAgent || loadFailed || reasoningEffortConflict || (isEditMode ? !isDirty : assistantReplying || isOptimizing)}
              >
                {isCreating
                  ? isEditMode
                    ? t("builds.editor.header.updating")
                    : t("builds.editor.header.creating")
                  : isEditMode
                    ? t("builds.editor.header.update")
                    : t("builds.editor.header.create")}
              </Button>

              {isEditMode && (
                originalData?.status === "published" ? (
                  <Button
                    variant="outline"
                    onClick={handleUnpublish}
                    disabled={isCreating || loadingAgent}
                  >
                    {t("builds.editor.header.unpublish")}
                  </Button>
                ) : (
                  <Button
                    variant="secondary"
                    onClick={handlePublish}
                    disabled={isCreating || loadingAgent || publishBlockedByEdits}
                  >
                    {t("builds.editor.header.publish")}
                  </Button>
                )
              )}
              {isEditMode && originalData?.status === "published" && (
                <Button
                  variant="secondary"
                  onClick={() => {
                    if (!confirmLeave()) return
                    router.push(getAgentTaskHref(localAgentId))
                  }}
                  disabled={isCreating || loadingAgent || publishBlockedByEdits || failedStagedTriggers.length > 0 || createdWebhookSecrets.length > 0}
                  title={publishBlockedByEdits ? t("builds.editor.header.saveBeforeChat") : undefined}
                >
                  <MessageSquare className="mr-2 h-4 w-4" />
                  {t("builds.editor.header.startChat")}
                </Button>
              )}
            </>
          )}
        </div>
      </div>

      {/* Step guide stays interactive in read-only mode: it only scrolls. Only relevant to the Configure form. */}
      {viewMode === "config" && (
        <div className="rounded-xl border border-primary/15 bg-primary/5 px-4 py-4">
          <div className="mb-3 text-sm font-semibold text-primary">
            {t("builds.editor.stepGuide.title")}
          </div>
          <div className="overflow-x-auto pb-1">
            <div className="flex min-w-max items-center gap-3">
              {buildSteps.map((step, index) => (
                <React.Fragment key={step.key}>
                  <button
                    type="button"
                    className={cn(
                      "flex items-center gap-3 rounded-md transition-colors",
                      step.key === "configure" && "cursor-pointer hover:bg-primary/5 px-1 py-1"
                    )}
                    onClick={step.key === "configure" ? scrollToModelSection : undefined}
                  >
                    <div
                      className={cn(
                        "flex h-7 w-7 shrink-0 items-center justify-center rounded-full border text-xs font-semibold",
                        getStepStatusClasses(step.status)
                      )}
                    >
                      {step.status === "complete" ? <Check className="h-4 w-4" /> : index + 1}
                    </div>
                    <span className={cn("text-sm font-medium whitespace-nowrap", getStepLabelClasses(step.status))}>
                      {step.label}
                    </span>
                  </button>
                  {index < buildSteps.length - 1 && (
                    <div className={cn("h-px min-w-10 flex-1", getStepConnectorClasses(step.status))} />
                  )}
                </React.Fragment>
              ))}
            </div>
          </div>
        </div>
      )}

      {viewMode === "config" && shouldShowCompletedBanner && (
        <div className="rounded-lg border border-green-200 bg-green-50 px-4 py-3 text-sm text-green-700 dark:border-green-900/40 dark:bg-green-900/20 dark:text-green-400">
          <div className="flex items-center gap-2">
            <Check className="h-4 w-4 shrink-0" />
            <span>{t("builds.editor.stepGuide.completed")}</span>
          </div>
        </div>
      )}

      <fieldset disabled={formLocked} className={viewMode === "config" ? "contents" : "hidden"}>
      <div className="space-y-6">
        {/* Logo Upload: a distribution's avatar panel stands in for it. */}
        {builderSettings.avatarPanel ?? (
        <div className="space-y-2">
          <Label>{t("builds.configForm.logo.label")}</Label>
          <div className="flex items-center gap-4">
            <div className="relative h-16 w-16">
              <div
                className={`h-16 w-16 rounded-lg border border-dashed border-muted-foreground/50 flex items-center justify-center bg-background overflow-hidden transition-colors ${formLocked ? "cursor-default" : "cursor-pointer hover:bg-muted/50"}`}
                onClick={formLocked ? undefined : () => fileInputRef.current?.click()}
              >
                {logoSrc ? (
                  <img src={logoSrc} alt="Logo" className="h-full w-full object-cover" />
                ) : (
                  <Upload className="h-6 w-6 text-muted-foreground" />
                )}
              </div>
              {!formLocked && (logoFile || logoUrl) && (
                <button
                  type="button"
                  onClick={handleRemoveLogo}
                  aria-label={t("builds.configForm.logo.remove")}
                  className="absolute -top-2 -right-2 flex h-5 w-5 items-center justify-center rounded-full border border-border bg-background text-muted-foreground shadow-sm hover:bg-muted hover:text-foreground"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
            <input
              type="file"
              accept="image/*"
              className="hidden"
              ref={fileInputRef}
              onChange={handleLogoUpload}
            />
          </div>
        </div>
        )}

        {/* Name */}
        <div className="space-y-2">
          <Label htmlFor="name">
            {t("builds.configForm.name.label")} <span className="text-destructive">*</span>
          </Label>
          <Input
            id="name"
            placeholder={t("builds.configForm.name.placeholder")}
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
        </div>

        {/* Description */}
        <div className="space-y-2">
          <Label htmlFor="description">{t("builds.configForm.description.label")}</Label>
          <Textarea
            id="description"
            placeholder={t("builds.configForm.description.placeholder")}
            value={description}
            onChange={(e) => setDescription(e.target.value)}
          />
        </div>

        {/* Instructions */}
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <Label htmlFor="instructions">
              {t("builds.configForm.instructions.label")} <span className="text-destructive">*</span>
            </Label>
            <Button
              variant="ghost"
              size="sm"
              className="h-6 text-xs text-muted-foreground hover:text-primary"
              onClick={handleOptimizeInstructions}
              disabled={isOptimizing || !instructions.trim()}
            >
              {isOptimizing ? (
                <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="mr-1.5 h-3.5 w-3.5" />
              )}
              {isOptimizing ? t("builds.configForm.instructions.optimizing") : t("builds.configForm.instructions.optimize")}
            </Button>
          </div>
          <div className="relative" ref={containerRef}>
            <FileMentionDropdown
              show={fileMention.showFilePicker && !formLocked}
              isLoading={fileMention.isLoadingFiles}
              filteredFiles={fileMention.filteredFiles}
              selectedFileIndex={fileMention.selectedFileIndex}
              onInsert={fileMention.insertFile}
              t={t}
              position={fileMention.dropdownPosition}
            />

            <div
              className={cn(
                "relative rounded-md border shadow-sm transition-all duration-300 bg-background",
                isInstructionsFocused ? "border-primary ring-1 ring-primary" : "border-input hover:border-border",
                isOptimizing ? "opacity-50 pointer-events-none" : ""
              )}
            >
              <div
                ref={instructionsRef}
                contentEditable={!isOptimizing && !formLocked}
                className="h-[220px] min-h-[150px] max-h-[520px] w-full rounded-md bg-transparent px-3 py-2 font-mono text-sm outline-none overflow-y-auto resize-y break-words whitespace-pre-wrap text-left"
                onInput={handleInstructionsInput}
                onKeyDown={fileMention.handleKeyDown}
                onPaste={handleInstructionsPaste as any}
                onFocus={() => setIsInstructionsFocused(true)}
                onBlur={() => setIsInstructionsFocused(false)}
                role="textbox"
                aria-multiline="true"
              />
              {!instructions && (
                <div className="absolute top-2 left-3 text-muted-foreground pointer-events-none text-sm font-mono">
                  {t("builds.configForm.instructions.placeholder")}
                </div>
              )}
            </div>
            <div className="mt-1 text-right text-xs text-muted-foreground">
              {t("builds.configForm.instructions.charCount", {
                count: instructions.length.toLocaleString(),
              })}
            </div>
          </div>
        </div>

        {/* Execution Mode */}
        <div className="space-y-2">
          <Label>{t("builds.configForm.executionMode.label")}</Label>
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-2">
            <button
              type="button"
              className={`px-3 py-2 text-sm border rounded-md transition-colors ${executionMode === "flash"
                ? "bg-primary text-primary-foreground border-primary"
                : "bg-background hover:bg-accent"
                }`}
              onClick={() => setExecutionMode("flash")}
            >
              <div className="flex items-center justify-center gap-1 mb-1">
                <Zap className="h-3.5 w-3.5" />
                <div className="font-medium">{t("builds.configForm.executionMode.flash.title")}</div>
              </div>
              <div className="text-xs opacity-80">{t("builds.configForm.executionMode.flash.description")}</div>
            </button>
            <button
              type="button"
              className={`px-3 py-2 text-sm border rounded-md transition-colors ${executionMode === "balanced"
                ? "bg-primary text-primary-foreground border-primary"
                : "bg-background hover:bg-accent"
                }`}
              onClick={() => setExecutionMode("balanced")}
            >
              <div className="flex items-center justify-center gap-1 mb-1">
                <Gauge className="h-3.5 w-3.5" />
                <div className="font-medium">{t("builds.configForm.executionMode.balanced.title")}</div>
              </div>
              <div className="text-xs opacity-80">{t("builds.configForm.executionMode.balanced.description")}</div>
            </button>
            <button
              type="button"
              className={`px-3 py-2 text-sm border rounded-md transition-colors ${executionMode === "think"
                ? "bg-primary text-primary-foreground border-primary"
                : "bg-background hover:bg-accent"
                }`}
              onClick={() => setExecutionMode("think")}
            >
              <div className="flex items-center justify-center gap-1 mb-1">
                <Brain className="h-3.5 w-3.5" />
                <div className="font-medium">{t("builds.configForm.executionMode.think.title")}</div>
              </div>
              <div className="text-xs opacity-80">{t("builds.configForm.executionMode.think.description")}</div>
            </button>
          </div>
        </div>

        {/* Tool Use */}
        <div className="space-y-2">
          <Label id={`${settingLabelId}-tool-choice`}>{t("builds.configForm.toolChoice.label")}</Label>
          <div role="group" aria-labelledby={`${settingLabelId}-tool-choice`} className="grid grid-cols-1 lg:grid-cols-3 gap-2" data-testid="tool-choice-options">
            {TOOL_CHOICE_OPTIONS.map(({ value, icon: Icon }) => (
              <button
                key={value}
                type="button"
                aria-pressed={toolChoice === value}
                data-testid={`tool-choice-${value}`}
                className={`px-3 py-2 text-sm border rounded-md transition-colors ${toolChoice === value
                  ? "bg-primary text-primary-foreground border-primary"
                  : "bg-background hover:bg-accent"
                  }`}
                onClick={() => setToolChoice(value)}
              >
                <div className="flex items-center justify-center gap-1 mb-1">
                  <Icon className="h-3.5 w-3.5" />
                  <div className="font-medium">{t(`builds.configForm.toolChoice.${value}.title`)}</div>
                </div>
                <div className="text-xs opacity-80">{t(`builds.configForm.toolChoice.${value}.description`)}</div>
              </button>
            ))}
          </div>
          {toolChoice === "auto" && (
            <p className="text-xs text-muted-foreground">{t("builds.configForm.toolChoice.autoHelp")}</p>
          )}
          {toolChoice === "required" && (
            <p className="text-xs text-muted-foreground">{t("builds.configForm.toolChoice.requiredHelp")}</p>
          )}
        </div>

        {/* Reasoning Effort */}
        <div className="space-y-2">
          <Label id={`${settingLabelId}-reasoning-effort`}>{t("builds.configForm.reasoningEffort.label")}</Label>
          <div role="group" aria-labelledby={`${settingLabelId}-reasoning-effort`} className="grid grid-cols-[repeat(auto-fit,minmax(7.5rem,1fr))] gap-2" data-testid="reasoning-effort-options">
            {REASONING_EFFORT_OPTIONS.map(({ value, icon: Icon }) => (
              <button
                key={value}
                type="button"
                aria-pressed={reasoningEffort === value}
                data-testid={`reasoning-effort-${value}`}
                className={`px-3 py-2 text-sm border rounded-md transition-colors ${reasoningEffort === value
                  ? "bg-primary text-primary-foreground border-primary"
                  : "bg-background hover:bg-accent"
                  }`}
                onClick={() => setReasoningEffort(value)}
              >
                <div className="flex items-center justify-center gap-1 mb-1">
                  <Icon className="h-3.5 w-3.5" />
                  <div className="font-medium">{t(`builds.configForm.reasoningEffort.${value}.title`)}</div>
                </div>
                <div className="text-xs opacity-80">{t(`builds.configForm.reasoningEffort.${value}.description`)}</div>
              </button>
            ))}
          </div>
          <p className="text-xs text-muted-foreground">{t("builds.configForm.reasoningEffort.note")}</p>
          <p className="text-xs text-muted-foreground" data-testid="model-call-settings-scope">
            {t("builds.configForm.modelCallSettingsScope")}
          </p>
          {reasoningEffortConflict && (
            <p className="text-xs text-destructive" role="alert" data-testid="reasoning-effort-conflict">
              {t("builds.configForm.reasoningEffort.conflict")}
            </p>
          )}
        </div>

        {/* Model Selection */}
        <div ref={modelSectionRef} className={cn(getConfigSectionClasses(!modelConfig.general), "space-y-4")}>
          <div className="flex items-center justify-between">
            <Label>{t("builds.configForm.model.label")}</Label>
            <Button
              variant="ghost"
              size="sm"
              className="h-6 text-xs text-muted-foreground hover:text-foreground"
              onClick={() => setIsModelConfigOpen(true)}
            >
              <Settings2 className="h-3.5 w-3.5 md:mr-1.5" />
              <span className="hidden md:inline">{t("builds.configForm.model.configure")}</span>
            </Button>
          </div>

          {models.length > 0 ? (
            <div className="space-y-1">
              <div className="flex items-center gap-1.5">
                <Label className="text-xs text-muted-foreground">
                  {t("builds.configForm.model.types.general")}
                </Label>
                <InfoTooltip content={t("builds.configForm.model.tips.general")} />
              </div>
              <Select
                value={modelConfig.general?.toString() || ""}
                disabled={formLocked}
                onValueChange={(value) => setModelConfig(prev => ({
                  ...prev,
                  general: value ? Number(value) : null
                }))}
                options={modelOptions}
                placeholder="--"
              />
            </div>
          ) : (
            <BuilderListStatus status={modelsStatus} onRetry={retryModels}>
              <div className="text-sm text-muted-foreground">
                {t("builds.configForm.model.noData")}
              </div>
            </BuilderListStatus>
          )}

          <Dialog open={isModelConfigOpen} onOpenChange={setIsModelConfigOpen}>
            <DialogContent>
              <DialogHeader>
                <DialogTitle>{t("builds.configForm.model.configure")}</DialogTitle>
                <DialogDescription className="flex items-center gap-1.5">
                  {t("builds.configForm.model.configureDescription")}
                  <a
                    href="https://docs.xagent.co/models/overview"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center text-muted-foreground hover:text-primary transition-colors"
                    title="View Documentation"
                  >
                    <BookOpen className="h-3.5 w-3.5" />
                  </a>
                </DialogDescription>
              </DialogHeader>
              <div className="space-y-4 py-4">
                {/* Small & Fast Model */}
                <div className="space-y-1">
                  <div className="flex items-center gap-1.5">
                    <Label className="text-xs text-muted-foreground">
                      {t("builds.configForm.model.types.smallFast")}
                    </Label>
                    <InfoTooltip content={t("builds.configForm.model.tips.smallFast")} />
                  </div>
                  <Select
                    value={modelConfig.small_fast?.toString() || ""}
                    disabled={formLocked}
                    onValueChange={(value) => setModelConfig(prev => ({
                      ...prev,
                      small_fast: value ? Number(value) : null
                    }))}
                    options={modelOptions}
                    placeholder="--"
                  />
                </div>

                {/* Visual Model */}
                <div className="space-y-1">
                  <div className="flex items-center gap-1.5">
                    <Label className="text-xs text-muted-foreground">
                      {t("builds.configForm.model.types.visual")}
                    </Label>
                    <InfoTooltip content={t("builds.configForm.model.tips.visual")} />
                  </div>
                  <Select
                    value={modelConfig.visual?.toString() || ""}
                    disabled={formLocked}
                    onValueChange={(value) => setModelConfig(prev => ({
                      ...prev,
                      visual: value ? Number(value) : null
                    }))}
                    options={modelOptions}
                    placeholder="--"
                  />
                </div>

                {/* Compact Model */}
                <div className="space-y-1">
                  <div className="flex items-center gap-1.5">
                    <Label className="text-xs text-muted-foreground">
                      {t("builds.configForm.model.types.compact")}
                    </Label>
                    <InfoTooltip content={t("builds.configForm.model.tips.compact")} />
                  </div>
                  <Select
                    value={modelConfig.compact?.toString() || ""}
                    disabled={formLocked}
                    onValueChange={(value) => setModelConfig(prev => ({
                      ...prev,
                      compact: value ? Number(value) : null
                    }))}
                    options={modelOptions}
                    placeholder="--"
                  />
                </div>
              </div>
              <DialogFooter>
                <Button onClick={() => setIsModelConfigOpen(false)}>
                  {t("common.confirm")}
                </Button>
              </DialogFooter>
            </DialogContent>
          </Dialog>
        </div>

        {/* Knowledge Base - Multi Select */}
        <div className={getConfigSectionClasses(templateMissingKb)}>
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5">
              <Label>{t("builds.configForm.knowledgeBase.label")}</Label>
              <InfoTooltip content={t("builds.configForm.model.tips.knowledgeBase")} />
              {kbs.length > 0 && (
                <div className="ml-2 flex items-center gap-1.5 border-l pl-2 border-border">
                  <Switch
                    id="selectAllKbs"
                    checked={selectedKbs.length === kbOptions.length && kbOptions.length > 0}
                    onCheckedChange={(checked: boolean) => {
                      if (checked) {
                        const allValues = kbOptions.map((item) => item.value)
                        setSelectedKbs(allValues)
                        if (!selectedToolCategories.includes("knowledge")) {
                          setSelectedToolCategories(prev => [...prev, "knowledge"])
                        }
                      } else {
                        setSelectedKbs([])
                      }
                    }}
                    className="scale-75"
                  />
                  <Label htmlFor="selectAllKbs" className="text-xs text-muted-foreground cursor-pointer">
                    {t("builds.configForm.knowledgeBase.selectAll")}
                  </Label>
                </div>
              )}
            </div>
            <Button
              variant="ghost"
              size="sm"
              className="h-6 text-xs text-muted-foreground hover:text-foreground"
              onClick={() => setIsKbModalOpen(true)}
            >
              <PlusCircle className="h-4 w-4 md:mr-2" />
              <span className="hidden md:inline">{t("builds.configForm.knowledgeBase.create")}</span>
            </Button>
          </div>

          <MultiSelect
            values={selectedKbs || []}
            onValuesChange={(newValues) => {
              setSelectedKbs(newValues)
              if (newValues.length > 0 && !selectedToolCategories.includes("knowledge")) {
                setSelectedToolCategories(prev => [...prev, "knowledge"])
              }
            }}
            options={kbOptions}
            placeholder={t("builds.configForm.knowledgeBase.placeholder")}
            disabled={formLocked}
          />
          {/* The picker stays mounted so saved KBs remain visible; a reload
              after creating a KB keeps the loaded list without a status line. */}
          {kbs.length === 0 && kbsStatus !== "ready" && (
            <BuilderListStatus status={kbsStatus} onRetry={reloadKbs}>{null}</BuilderListStatus>
          )}
        </div>

        {/* Skills - Multi Select */}
        <div className={getConfigSectionClasses(templateMissingSkills)}>
          <div className="flex items-center gap-1.5">
            <Label>{t("builds.configForm.skills.label")}</Label>
            <InfoTooltip content={t("builds.configForm.model.tips.skills")} />
            {skills.length > 0 && (
              <div className="ml-2 flex items-center gap-1.5 border-l pl-2 border-border">
                <Switch
                  id="selectAllSkills"
                  checked={selectedSkills.length === skillOptions.length && skillOptions.length > 0}
                  onCheckedChange={(checked: boolean) => {
                    if (checked) {
                      const allValues = skillOptions.map((item: any) => item.value)
                      setSelectedSkills(allValues)
                    } else {
                      setSelectedSkills([])
                    }
                  }}
                  className="scale-75"
                />
                <Label htmlFor="selectAllSkills" className="text-xs text-muted-foreground cursor-pointer">
                  {t("builds.configForm.skills.selectAll")}
                </Label>
              </div>
            )}
          </div>
          {skills.length > 0 ? (
            <MultiSelect
              values={selectedSkills || []}
              onValuesChange={setSelectedSkills}
              options={skillOptions}
              placeholder={t("builds.configForm.skills.placeholder")}
              disabled={formLocked}
            />
          ) : (
            <BuilderListStatus status={skillsStatus} onRetry={retrySkills}>
              <div className="text-sm text-muted-foreground">
                {t("builds.configForm.skills.noData")}
              </div>
            </BuilderListStatus>
          )}
        </div>

        {/* Tools - Multi Select by Category */}
        <div className={getConfigSectionClasses(templateMissingTools)}>
          <div className="flex items-center gap-1.5">
            <Label>{t("builds.configForm.tools.label")}</Label>
            <InfoTooltip content={t("builds.configForm.model.tips.tools")} />
            {toolCategories.length > 0 && (
              <div className="ml-2 flex items-center gap-1.5 border-l pl-2 border-border">
                <Switch
                  id="selectAllTools"
                  checked={selectedToolCategories.length === toolCategoryOptions.length && toolCategoryOptions.length > 0}
                  onCheckedChange={(checked: boolean) => {
                    if (checked) {
                      const allValues = toolCategoryOptions.map((item: any) => item.value)
                      setSelectedToolCategories(allValues)
                    } else {
                      setSelectedToolCategories([])
                    }
                  }}
                  className="scale-75"
                />
                <Label htmlFor="selectAllTools" className="text-xs text-muted-foreground cursor-pointer">
                  {t("builds.configForm.tools.selectAll")}
                </Label>
              </div>
            )}
          </div>
          {toolCategories.length > 0 ? (
            <MultiSelect
              values={selectedToolCategories || []}
              onValuesChange={setSelectedToolCategories}
              options={toolCategoryOptions}
              placeholder={t("builds.configForm.tools.placeholder")}
              disabled={formLocked}
            />
          ) : (
            <BuilderListStatus status={toolsStatus} onRetry={retryTools}>
              <div className="text-sm text-muted-foreground">
                {t("builds.configForm.tools.noData")}
              </div>
            </BuilderListStatus>
          )}
          {/* The tool count is meaningless until the tools list has loaded. */}
          {toolsStatus === "ready" && selectedToolCategories.length > 0 && (
            <div className="text-xs text-muted-foreground">
              {t("builds.configForm.tools.selectedCount", {
                count: selectedToolCategories.length,
                tools: tools.filter(tool => selectedToolCategories.includes(tool.category)).length
              })}
            </div>
          )}
          {alwaysAvailableToolNames.length > 0 && (
            <div className="text-xs text-muted-foreground">
              {t("builds.configForm.tools.alwaysAvailable", {
                tools: alwaysAvailableToolNames.join(", "),
              })}
            </div>
          )}
        </div>

        {failedStagedTriggers.length > 0 && (
          <Alert variant="destructive">
            <AlertCircle className="h-4 w-4" />
            <AlertTitle>{t("triggers.staging.failedTitle")}</AlertTitle>
            <AlertDescription>
              <div className="mt-2 space-y-2">
                {failedStagedTriggers.map((entry) => (
                  <div key={entry.staged.clientId} className="flex flex-wrap items-center gap-2">
                    <span className="min-w-0 flex-1 truncate text-xs">
                      <span className="font-medium">{entry.staged.name}</span>
                      {` — ${entry.error}`}
                    </span>
                    <Button
                      type="button"
                      size="sm"
                      variant="secondary"
                      className="h-7 px-2 text-xs"
                      onClick={() => void retryFailedTrigger(entry.staged.clientId)}
                    >
                      {t("triggers.actions.retry")}
                    </Button>
                    <Button
                      type="button"
                      size="sm"
                      variant={
                        discardConfirmClientId === entry.staged.clientId
                          ? "destructive"
                          : "ghost"
                      }
                      className="h-7 px-2 text-xs"
                      onClick={() => discardFailedTrigger(entry.staged.clientId)}
                    >
                      {discardConfirmClientId === entry.staged.clientId
                        ? t("triggers.actions.confirmDiscard")
                        : t("triggers.actions.discard")}
                    </Button>
                  </div>
                ))}
              </div>
            </AlertDescription>
          </Alert>
        )}

        {/* One-time reveal for webhook secrets generated outside the creation
            success dialog (e.g. a retried staged trigger). Hidden while the
            dialog is open — it shows the same list itself. */}
        {!showSuccessDialog && (
          <WebhookSecretsAlert secrets={createdWebhookSecrets} onDismiss={dismissWebhookSecrets} />
        )}

        {effectiveTriggerSummary.some((trigger) => trigger.enabled) && (
          <div className="space-y-2">
            <div className="flex items-center gap-1.5">
              <Label>{t("triggers.builder.title")}</Label>
              <InfoTooltip content={t("triggers.builder.tooltip")} />
            </div>
            <div className="grid gap-2 sm:grid-cols-2">
              {([
                {
                  type: "webhook" as const,
                  icon: Webhook,
                  title: t("triggers.cards.webhook.title"),
                  iconClass: "bg-fuchsia-50 text-fuchsia-600 dark:bg-fuchsia-950/40 dark:text-fuchsia-300",
                },
                {
                  type: "scheduled" as const,
                  icon: CalendarClock,
                  title: t("triggers.cards.scheduled.title"),
                  iconClass: "bg-amber-50 text-amber-600 dark:bg-amber-950/40 dark:text-amber-300",
                },
                {
                  type: "gmail" as const,
                  icon: Mail,
                  title: t("triggers.cards.gmail.title"),
                  iconClass: "bg-rose-50 text-rose-600 dark:bg-rose-950/40 dark:text-rose-300",
                },
              ])
                .filter((item) => triggerStats[item.type].enabled > 0)
                .map((item) => {
                  const stat = triggerStats[item.type]
                  const openDialog = () => {
                    setTriggerDialogInitialType(item.type)
                    setIsTriggersDialogOpen(true)
                  }
                  return (
                    <div
                      key={item.type}
                      className="flex min-w-0 items-center gap-2 rounded-md border border-primary/40 bg-primary/[0.03] px-2.5 py-2 text-left"
                    >
                      <button
                        type="button"
                        onClick={openDialog}
                        className="flex min-w-0 flex-1 items-center gap-2 text-left"
                      >
                        <div className={cn("flex h-6 w-6 shrink-0 items-center justify-center rounded", item.iconClass)}>
                          <item.icon className="h-4 w-4" />
                        </div>
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-2">
                            <span className="truncate text-sm font-medium">{item.title}</span>
                            <span className="rounded-full bg-emerald-50 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700 dark:bg-emerald-950/40 dark:text-emerald-300">
                              {t("triggers.cards.activeCount", { count: stat.enabled })}
                            </span>
                          </div>
                        </div>
                      </button>
                      <Switch
                        checked
                        disabled={disablingTriggerTypes.has(item.type)}
                        onCheckedChange={(checked) => {
                          if (!checked) void disableTriggerType(item.type)
                        }}
                        className="scale-75"
                      />
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon"
                        onClick={openDialog}
                        className="h-7 w-7 text-muted-foreground hover:text-foreground"
                        title={t("triggers.builder.configure")}
                      >
                        <Settings2 className="h-3.5 w-3.5" />
                      </Button>
                    </div>
                  )
                })}
            </div>
          </div>
        )}

        <div className={getConfigSectionClasses(templateMissingMcp)}>
          <div className="flex items-center gap-1.5">
            <Label>{t("tools.mcp.dialog.connector")}</Label>
          </div>
          <div className="flex flex-col gap-2">
            {selectedMcpServers.map((serverName, index) => {
              const connectedServer = findMatchingMcpServer(mcpServers, serverName)
              const matchingApp = findMatchingMcpApp(officialApps, serverName)
              // The row stays listed after its grant stops working, so its
              // presence alone is not "connected". Display only: the row must
              // stay in mcpServers, which resolves the saved mcp: selector.
              const reconnectNeeded = mcpSelectionNeedsReconnect(connectedServer, matchingApp)
              const isConnected = mcpSelectionConnected(connectedServer, matchingApp)
              const isSupported = Boolean(matchingApp)
              // An admin viewing another user's agent sees the owner's rows; a
              // login started here would reconnect the admin's own account.
              // builtin_oauth matches the gate the reconnect dialog applies.
              const canReconnect = reconnectNeeded
                && matchingApp?.auth_type === "builtin_oauth"
                && !readOnly
                && !ownerScopedMcpRef.current

              let statusDesc = ""

              if (reconnectNeeded) {
                statusDesc = t("tools.mcp.needsReconnectDescription")
              } else if (connectedServer) {
                statusDesc = connectedServer.description || ""
              } else if (matchingApp?.is_connected) {
                statusDesc = matchingApp.description || ""
              } else if (isSupported) {
                statusDesc = t("tools.mcp.notConnected")
              } else {
                statusDesc = t("tools.mcp.notSupported")
              }

              // Display label: matchingApp?.name first, same reasoning as
              // connectorDisplayNames above.
              const server = { name: matchingApp?.name || connectedServer?.name || serverName, description: statusDesc }
              const icon = getAppIcon(server.name)
              return (
                <div key={index} className={cn("flex items-center gap-3 p-2 rounded-md border", !isConnected && !reconnectNeeded && "opacity-50 bg-muted/50")}>
                  <div className="bg-slate-100 p-1.5 rounded">
                    {icon ? (
                      <img src={icon} alt={server.name} className={cn("h-5 w-5 object-contain", !isConnected && !reconnectNeeded && "grayscale")} />
                    ) : (
                      <span className="text-xl">🔌</span>
                    )}
                  </div>
                  <div>
                    <div className="text-sm font-medium flex items-center gap-2">
                      {server.name}
                      {reconnectNeeded ? (
                        <NeedsReconnectBadge />
                      ) : !isConnected && (
                        <span className="text-[10px] bg-yellow-100 text-yellow-700 px-1.5 py-0.5 rounded font-normal whitespace-nowrap">
                          {t("tools.mcp.mcpUnavailable")}
                        </span>
                      )}
                    </div>
                    <div className="text-xs text-muted-foreground">{server.description}</div>
                  </div>
                  <div className="ml-auto flex items-center gap-1">
                    {canReconnect && matchingApp && (
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        className="h-8 text-xs"
                        onClick={() => setReconnectApp({
                          ...matchingApp,
                          // The builder's own Gmail row can lose its grant and
                          // keep a null status; the dialog still opens as a
                          // reconnect rather than a first connect.
                          connection_status: reconnectNeeded
                            ? (connectedServer.connection_status ?? "needs_reconnect")
                            : connectedServer.connection_status,
                        })}
                      >
                        {t("tools.mcp.dialog.reconnect")}
                      </Button>
                    )}
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className="h-8 w-8 p-0 text-red-500 hover:text-red-600 hover:bg-red-50"
                      onClick={() => setSelectedMcpServers(prev => prev.filter(name => !mcpNameMatches(name, serverName)))}
                    >
                      <X className="h-4 w-4" />
                    </Button>
                  </div>
                </div>
              )
            })}
          </div>
        </div>

        {/* Connector + Triggers — shared integration buttons row */}
        <div className="flex flex-wrap gap-2">
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => setIsConnectMcpOpen(true)}
            className="h-7 border-dashed border-primary/45 bg-primary/5 px-2 text-xs text-primary hover:border-primary hover:bg-primary/10"
          >
            <PlusCircle className="mr-1 h-3.5 w-3.5" />
            {t('tools.mcp.dialog.connector')}
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => {
              setTriggerDialogInitialType(null)
              setIsTriggersDialogOpen(true)
            }}
            className="h-7 border-dashed border-primary/45 bg-primary/5 px-2 text-xs text-primary hover:border-primary hover:bg-primary/10"
          >
            <Zap className="mr-1 h-3.5 w-3.5" />
            {t("triggers.builder.open")}
          </Button>
        </div>

        {/* SSH targets — per-agent bindings (SaaS; managed inline, needs a saved agent) */}
        <div className={getConfigSectionClasses(false)}>
          <AgentSshBindings
            agentId={localAgentId}
            readOnly={formLocked}
            onCount={handleSshBindingCount}
          />
        </div>

        {/* Suggested Prompts */}
        <div className="space-y-2">
          <Label>{t("builds.configForm.suggestedPrompts.label")}</Label>
          <div className="text-xs text-muted-foreground mb-2">
            {t("builds.configForm.suggestedPrompts.description")}
          </div>
          <div className="space-y-3">
            {(suggestedPrompts || []).map((prompt, index) => (
              <div key={index} className="flex gap-2 items-start">
                <Input
                  value={prompt}
                  onChange={(e) => {
                    const newPrompts = [...suggestedPrompts]
                    newPrompts[index] = e.target.value
                    setSuggestedPrompts(newPrompts)
                  }}
                  placeholder={t("builds.configForm.suggestedPrompts.placeholder", { index: index + 1 })}
                  className="flex-1"
                />
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    const newPrompts = suggestedPrompts.filter((_, i) => i !== index)
                    setSuggestedPrompts(newPrompts)
                  }}
                >
                  {t("builds.configForm.suggestedPrompts.delete")}
                </Button>
              </div>
            ))}
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => setSuggestedPrompts([...suggestedPrompts, ""])}
            >
              {t("builds.configForm.suggestedPrompts.add")}
            </Button>
          </div>
        </div>

        <PromptContextFieldsEditor
          value={promptContextFields}
          onChange={setPromptContextFields}
          revealEmpty={promptContextSaveAttempted}
        />

        {/* Ownership + team visibility (SaaS team context only) */}
        {inTeam && (
          <div className="space-y-2">
            <Label>{t("builds.configForm.ownership.label")}</Label>
            <div className="text-xs text-muted-foreground mb-2">
              {t("builds.configForm.ownership.hint")}
            </div>
            <SelectRadix disabled={formLocked} value={ownership} onValueChange={(v) => setOwnership(v as "personal" | "team")}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="personal">{t("builds.configForm.ownership.personal")}</SelectItem>
                <SelectItem value="team">{t("builds.configForm.ownership.team")}</SelectItem>
              </SelectContent>
            </SelectRadix>

            {ownership === "team" && (
              <div className="space-y-2 pt-2">
                <Label>{t("builds.configForm.visibility.label")}</Label>
                <div className="text-xs text-muted-foreground mb-2">
                  {t("builds.configForm.visibility.desc")}
                </div>
                <SelectRadix disabled={formLocked} value={visibility} onValueChange={(v) => setVisibility(v as "team" | "admins")}>
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="team">{t("builds.configForm.visibility.team")}</SelectItem>
                    {/* Admins-only is an admin-controlled setting; non-admins
                        never see the option (the backend also gates it). */}
                    {canSetAdminsOnly && (
                      <SelectItem value="admins">
                        {t("builds.configForm.visibility.admins")}
                      </SelectItem>
                    )}
                  </SelectContent>
                </SelectRadix>
              </div>
            )}
          </div>
        )}
        {builderSettings.panel}
      </div>
    </fieldset>

      {viewMode === "history" && localAgentId && (
        <AgentHistoryPanel
          agentId={localAgentId}
          refreshKey={`${originalData?.current_version_no ?? ""}:${assistantWriteCount}`}
          canEdit={!readOnly}
          hasUnsavedChanges={reloadDiscardsEdits || keptFieldsSet}
          // The reload that starts here lets the waiting pushes in when it ends.
          onRolledBack={() => {
            keepUnsentFieldsForAgentRef.current = null
            requestReload()
          }}
          // Pushes made while the request is in flight wait for its answer,
          // whatever else is loading at the same time.
          onRollbackPendingChange={setRollbackPending}
        />
      )}

      {viewMode === "activity" && localAgentId && (
        <AgentActivityPanel agentId={localAgentId} refreshKey={writeCount} />
      )}

      {viewMode === "flow" && (
        <div className="flex flex-col overflow-hidden rounded-xl border bg-background" style={{ height: "min(76vh, 980px)" }}>
          <AgentFlowView
            name={name}
            modelLabel={generalModelLabel}
            executionMode={executionMode as "flash" | "balanced" | "think"}
            instructions={instructions}
            onInstructionsChange={setInstructions}
            readOnly={formLocked}
            kbSelected={selectedKbs}
            kbOptions={kbOptions}
            onKbChange={(values) => {
              setSelectedKbs(values)
              if (values.length > 0 && !selectedToolCategories.includes("knowledge")) {
                setSelectedToolCategories((prev) => [...prev, "knowledge"])
              }
            }}
            skillsSelected={selectedSkills}
            skillOptions={skillOptions}
            onSkillsChange={setSelectedSkills}
            toolsSelected={selectedToolCategories}
            toolOptions={toolCategoryOptions}
            onToolsChange={setSelectedToolCategories}
            connectorNames={connectorDisplayNames}
            onOpenConnectors={() => setIsConnectMcpOpen(true)}
            triggerRows={flowTriggerRows}
            onOpenTriggers={() => {
              setTriggerDialogInitialType(null)
              setIsTriggersDialogOpen(true)
            }}
            promptCount={suggestedPrompts.length}
          />
        </div>
      )}
    </div>
  )

  const RightPanel = (
    <div className="flex flex-col flex-1 min-h-0 h-full bg-background border-l">
      <div className="h-14 border-b flex items-center px-4 gap-2 bg-card/30">
        <MessageSquare className="h-5 w-5 text-muted-foreground" />
        <span className="font-medium">{t("builds.preview.title")}</span>
        <div className={`ml-2 px-2 py-0.5 rounded-full text-xs font-medium flex items-center gap-1 transition-all duration-300 ${configSynced
          ? "bg-green-100 text-green-700 dark:bg-green-900/30 dark:text-green-400"
          : "bg-muted text-muted-foreground"
          }`}>
          {configSynced ? <Check className="h-3 w-3" /> : <Zap className="h-3 w-3" />}
          <span>{configSynced ? t("builds.preview.synced") : t("builds.preview.live")}</span>
        </div>
        <div className="ml-auto flex items-center gap-2">
          <Button
            variant="ghost"
            size="icon"
            className="h-8 w-8 text-muted-foreground hover:text-foreground"
            onClick={resetPreviewSession}
            title={t("common.clear") || "Clear"}
          >
            <Trash2 className="h-4 w-4" />
          </Button>
        </div>
      </div>
      {previewHistoryLoading && (
        <div className="px-4 py-2 text-xs text-muted-foreground" role="status">{t("builds.preview.historyLoading")}</div>
      )}
      {previewHistoryError && (
        <div className="flex items-center gap-2 border-b px-4 py-2 text-xs" role="alert">
          <span>{t("builds.preview.errors.historyFailed")}</span>
          <Button size="sm" variant="ghost" onClick={() => setPreviewHistoryRetry(value => value + 1)}>{t("common.retry")}</Button>
        </div>
      )}
      {previewSendError && (
        <div className="border-b px-4 py-2 text-xs text-destructive" role="alert">{previewSendError}</div>
      )}
      {lastPreview && (
        <div className="space-y-2 border-b px-4 py-3 text-xs">
          {/* The server drops a reasoning effort that conflicts with the tool use setting, so a preview of the current configuration then ran without it. */}
          <p role="status" className={lastPreview.configKey !== previewConfigKey || reasoningEffortConflict ? "text-amber-700 dark:text-amber-400" : "text-muted-foreground"}>
            {t(lastPreview.configKey === null
              ? "builds.preview.configUnknown"
              : lastPreview.configKey !== previewConfigKey
                ? "builds.preview.configChanged"
                : reasoningEffortConflict
                  ? "builds.preview.currentConfigWithoutEffort"
                  : "builds.preview.currentConfig")}
          </p>
          <div className="flex flex-wrap gap-2">
            {state.taskId !== lastPreview.taskId && (
              <Button size="sm" variant="outline" disabled={previewSending} onClick={() => openPreviewRecord(lastPreview)}>{t("builds.preview.viewLast")}</Button>
            )}
            <Button size="sm" variant="outline"
              disabled={previewSending || state.isProcessing || state.isHistoryLoading || previewHistoryLoading || loadingAgent || !modelConfig.general || !lastPreview.message}
              onClick={() => void handlePreviewSendMessage(lastPreview.message, undefined, lastPreview.files, true)
                .catch(error => {
                  if (error?.errorCode === "task_busy") toast.error(t("clientErrors.taskBusy"))
                })}>
              {t("builds.preview.rerunSample")}
            </Button>
          </div>
        </div>
      )}
      <div className="flex-1 min-h-0">
        <TaskConversationPanel
          mode="embedded-preview"
          showTaskActions={true}
          showTokenUsage={false}
          showDagPreview={false}
          showTaskFiles={true}
          autoFocusInput={false}
          deferFileUpload={true}
          onSend={handlePreviewSendMessage}
        />
      </div>
    </div>
  )

  if (notFound) {
    return (
      <div className="flex h-full min-h-[calc(100dvh-4rem)] w-full flex-col items-center justify-center bg-background p-4 text-center">
        <Bot className="w-16 h-16 text-muted-foreground mb-4 opacity-20" />
        <h2 className="text-2xl font-bold mb-2">{t("builds.editor.error.notFound")}</h2>
        <p className="text-muted-foreground max-w-md mb-6">
          {t("builds.editor.error.notFoundDesc")}
        </p>
        <Button onClick={() => router.push("/build/new")}>
          {t("builds.editor.header.create")}
        </Button>
      </div>
    )
  }

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <div className="flex-1 min-h-0 w-full overflow-y-auto md:overflow-hidden">
        <ResizableThreeColumnLayout
          showLeftPanel={showAIAssistant && !readOnly}
          leftPanel={<AgentBuilderChat
            agentConfig={{
              id: localAgentId ? parseInt(localAgentId) : undefined,
              name, description, instructions, executionMode, suggestedPrompts,
              modelConfig, selectedKbs, selectedSkills, selectedToolCategories
            }}
            onReplyingChange={setAssistantReplying}
            sendBlocked={isCreating && !isEditMode}
            onUpdateConfig={(updates) => {
              const openAgentId = localAgentIdRef.current
              // Only an agent the assistant created is entered from the create
              // page; every other agent it names gets a notice and nothing moves.
              // This mirrors BuilderPageAgent.follow_created on the server. The
              // two stay in step because the user's own Create never runs while
              // a reply is running on this page.
              const namesOtherAgent =
                updates.id !== undefined &&
                (openAgentId ? String(updates.id) !== openAgentId : !updates.created)
              if (namesOtherAgent) {
                announceOtherAgentUpdate(
                  updates.id as number | string,
                  updates.reportedAgentName ?? updates.name,
                  Boolean(updates.created),
                )
                return
              }
              // Only a stored update changes what Activity and History show; a proposal wrote nothing.
              if (updates.saved) {
                setWriteCount((n) => n + 1)
                setAssistantWriteCount((n) => n + 1)
              }
              if (updates.id !== undefined && String(updates.id) !== openAgentId) {
                // The create page entering the agent the assistant created.
                void bindPreviewTask(updates.id)
                const id = String(updates.id)
                keepUnsentFieldsForAgentRef.current = id
                localAgentIdRef.current = id
                // The page now loads that agent; later pushes wait for it.
                pendingPushesRef.current = []
                loadInFlightRef.current = true
                setLocalAgentId(id)
                // The address follows the page: it changes exactly when the
                // create page enters the agent the assistant created.
                const path = window.location.pathname
                if (path === "/build/new" || path === "/build") {
                  window.history.replaceState(null, "", `/build/${id}`)
                }
                applyFormUpdates(updates)
                return
              }
              if (pageBusy()) {
                pendingPushesRef.current.push(updates)
                return
              }
              applyFormUpdates(updates)
            }}
            availableOptions={{
              models: (Array.isArray(models) ? models : []).map(m => ({ id: m.id, name: m.model_name || m.model_id })),
              knowledgeBases: (Array.isArray(kbs) ? kbs : []).map(k => ({ name: k.name })),
              skills: (Array.isArray(skills) ? skills : []).map(s => ({ name: s.name })),
              toolCategories: Array.from(new Set((Array.isArray(tools) ? tools : []).map(t => t.category)))
            }}
          />}
          middlePanel={LeftPanel}
          rightPanel={RightPanel}
          initialLeftWidth={20}
          initialMiddleWidth={50}
          initialRightWidth={30}
          minLeftWidth={15}
          minMiddleWidth={45}
          minRightWidth={20}
        />
      </div>
      {/* Success Dialog */}
      <Dialog open={showSuccessDialog} onOpenChange={handleDialogClose}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>{t("builds.editor.success.created")}</DialogTitle>
            <DialogDescription>
              {t("builds.editor.success.createdDesc", { name: createdAgent?.name })}
            </DialogDescription>
          </DialogHeader>
          {/* One-time reveal of webhook secrets generated for staged triggers
              (#928). Closing this dialog usually navigates away and remounts
              the builder, so this is the moment to copy them. */}
          <WebhookSecretsAlert secrets={createdWebhookSecrets} />
          <DialogFooter className="gap-2 sm:justify-end">
            <div className="flex w-full sm:w-auto gap-2 justify-end">
              <Button variant="outline" onClick={handleDialogClose}>
                {t("builds.editor.success.keepEditing")}
              </Button>
              <Button onClick={handleDialogPublish}>
                {t("builds.editor.header.publish")}
              </Button>
            </div>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Share-connectors-first prompt (promote-team 422) */}
      <Dialog
        open={unsharedConnectors.length > 0 || unsharedKnowledgeBases.length > 0}
        onOpenChange={(open) => { if (!open) handleCancelShareConnectors() }}
      >
        <DialogContent>
          <DialogHeader>
            <DialogTitle>{t("builds.configForm.connectorNotShared.title")}</DialogTitle>
            <DialogDescription>
              {t(
                hasUnresolvedConnectors
                  ? "builds.configForm.connectorNotShared.unresolvedDesc"
                  : "builds.configForm.connectorNotShared.desc",
              )}
            </DialogDescription>
          </DialogHeader>
          <ul className="list-disc pl-5 text-sm space-y-1">
            {unsharedConnectors.map((c) => (
              <li key={`${c.type}:${c.id ?? c.name}`}>
                {c.name}
                {c.reason === "unresolved" && ` — ${t("builds.configForm.connectorNotShared.unresolved")}`}
              </li>
            ))}
            {unsharedKnowledgeBases.map((kb) => (
              <li key={`kb:${kb.name}`}>{kb.name}</li>
            ))}
          </ul>
          <DialogFooter className="gap-2 sm:justify-end">
            <div className="flex w-full sm:w-auto gap-2 justify-end">
              <Button variant="outline" onClick={handleCancelShareConnectors} disabled={isSharingConnectors}>
                {t("builds.configForm.connectorNotShared.cancel")}
              </Button>
              {!hasUnresolvedConnectors && (
                <Button onClick={handleShareConnectorsAndContinue} disabled={isSharingConnectors}>
                  {isSharingConnectors && <Loader2 className="h-4 w-4 mr-2 animate-spin" />}
                  {t("builds.configForm.connectorNotShared.shareAndContinue")}
                </Button>
              )}
            </div>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <KnowledgeBaseCreationDialog
        open={isKbModalOpen}
        onOpenChange={setIsKbModalOpen}
        onSuccess={(createdCollections) => {
          void reloadKbs()
          if (createdCollections && createdCollections.length > 0) {
            setSelectedKbs(prev => {
              const newKbs = Array.from(new Set([...prev, ...createdCollections]))
              return newKbs
            })
            if (!selectedToolCategories.includes("knowledge")) {
              setSelectedToolCategories(prev => [...prev, "knowledge"])
            }
          }
        }}
      />

      <AgentTriggersDialog
        agentId={localAgentId ? Number(localAgentId) : null}
        staged={localAgentId ? null : { triggers: stagedTriggers, onChange: setStagedTriggers }}
        agentName={name}
        open={isTriggersDialogOpen}
        onOpenChange={(dialogOpen) => {
          setIsTriggersDialogOpen(dialogOpen)
          // No refetch here: every mutation inside the dialog already calls
          // onChanged (refreshTriggerSummary) as it happens, so closing the
          // dialog has nothing left to resync — doing it anyway doubled the
          // request for every Done/dismiss that just committed an edit.
          if (!dialogOpen) setTriggerDialogInitialType(null)
        }}
        onChanged={refreshTriggerSummary}
        initialType={triggerDialogInitialType}
        gmailConnection={gmailConnection}
        onConnectGmail={() => {
          setIsTriggersDialogOpen(false)
          setIsConnectMcpOpen(true)
        }}
      />

      {state.filePreview.isOpen && (
        <div className="absolute inset-y-0 right-0 z-50 w-full max-w-[720px] p-4 pointer-events-none">
          <div className="h-full pointer-events-auto">
            <BuildFilePreviewSheet />
          </div>
        </div>
      )}
      <AgentSaveConflictDialog
        open={saveConflict !== null}
        versionNo={saveConflict?.versionNo ?? null}
        onKeepEditing={() => setSaveConflict(null)}
        onReload={() => {
          // Reading the agent again replaces the form: ask what Retry asks.
          if (reloadDiscardsEdits && !window.confirm(t("builds.editor.loadFailed.discardConfirm"))) return
          setSaveConflict(null)
          requestReload()
        }}
      />
      {!readOnly && !loadingAgent && (
        <ConnectMcpDialog
          open={isConnectMcpOpen}
          teamAgent={originalData?.team_id != null || ownership === "team"}
          onOpenChange={setIsConnectMcpOpen}
          selectedMcpServers={selectedMcpServers}
          onConnectSelected={(selectedApps) => {
            setSelectedMcpServers(selectedApps)
          }}
          onSuccess={refreshConnectors}
          builderGmail
        />
      )}
      {!readOnly && !loadingAgent && (
        <OfficialMcpSettingsDialog
          open={reconnectApp !== null}
          onOpenChange={(nextOpen) => { if (!nextOpen) setReconnectApp(null) }}
          app={reconnectApp}
          onSuccess={refreshConnectors}
          builderGmail
        />
      )}
    </div>
  )
}
