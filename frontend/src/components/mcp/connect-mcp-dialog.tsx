import { mcpAuthorizationURL } from "@/lib/oauth-bootstrap"
import React, { useState } from "react"
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs"
import { SearchInput } from "@/components/ui/search-input"
import { Card, CardContent } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { getApiUrl } from "@/lib/utils"
import {
  Loader2,
  LayoutTemplate,
  Link2,
  Globe,
  Home,
  CheckCircle2,
  LayoutGrid,
  Users,
  MessageSquare,
  LifeBuoy,
  Megaphone,
  Calendar,
  CreditCard,
  BarChart3,
  Plug,
  Zap,
  Settings,
  Trash2,
  Plus,
  Info,
} from "lucide-react"
import { useI18n } from "@/contexts/i18n-context"
import { useAuth } from "@/contexts/auth-context"
import { useMcpApps } from "@/contexts/mcp-apps-context"
import { apiRequest, RequestNotSentError } from "@/lib/api-wrapper"
import { isOAuthSuccessMessage, openOAuthAuthorizationPopup } from "@/lib/oauth-launch"
import { toast } from "@/components/ui/sonner"
import { Input } from "@/components/ui/input"
import { Select } from "@/components/ui/select"
import { Textarea } from "@/components/ui/textarea"
import { Label } from "@/components/ui/label"
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group"
import { useEffect } from "react"
import { sanitizeAppIntegrations, sanitizeConnectorStatus } from "@/lib/team-sharing-sanitizers"

import {
  isValidMcpName,
  parseMcpOAuthErrorMessage,
  MCP_OAUTH_POPUP_WINDOW_NAME,
  type McpOAuthConnectResponse,
  buildCustomApiPayload,
  buildMcpServerPayload,
  customApiDetailToEditState,
  mcpServerDetailToEditState,
  parseCustomApiDetail,
  parseMcpServerDetail,
  type CustomApiDetail,
  type McpServerDetail,
} from "@/lib/mcp-utils"

// Matches the backend mask; a masked value submitted unchanged keeps the stored secret.
const MASKED_SECRET_VALUE = "********"

// Upper bound on a catalog connect POST (connectCatalogApp below). Without
// this, a hung request left catalogConnectsInFlight stuck above zero forever
// — silently blocking every future dialog close with no explanation
// (round-6 MAJOR-1).
const CATALOG_CONNECT_TIMEOUT_MS = 30_000
const EMPTY_SELECTED_MCP_SERVERS: string[] = []

// A connector's (type, numeric id) for the /api/connectors sharing endpoints.
// Only connected connectors carry a numeric server_id; catalog entries without
// one can't be shared/statused, so return null.
const connectorRef = (app: unknown) =>
  app !== null &&
  typeof app === "object" &&
  Number.isInteger((app as { server_id?: unknown }).server_id)
    ? {
        type:
          (app as { transport?: unknown }).transport === "custom_api" ? "custom_api" : "mcp",
        id: (app as { server_id: number }).server_id,
      }
    : null

export type { AppIntegration } from "./types"
import type { AppIntegration } from "./types"

import {
  catalogServerIdentity,
  matchesPersonalCatalogApp,
  personalCatalogConnection,
  personalCatalogTarget,
  type PersonalCatalogTarget,
} from "./personal-catalog"
import { OfficialMcpSettingsDialog } from "./official-mcp-settings-dialog"
import { useOAuthAccountStep } from "./oauth-account-dialog"
import { CustomApiForm, MCPServerFormData } from "./custom-api-form"
import { CustomMcpForm } from "./custom-mcp-form"
import {
  getRuntimeConfigError,
  type RuntimeConfigErrorKey,
} from "./runtime-inputs-form"

interface ConnectMcpDialogProps {
  // A shortcut from a shared connector to the viewer's own catalog sign-in.
  initialPersonalApp?: PersonalCatalogTarget
  // The agent being edited already belongs to a team or is being shared.
  teamAgent?: boolean
  open: boolean
  onOpenChange: (open: boolean) => void
  onConnectCustom?: () => void
  selectedMcpServers?: string[]
  onConnectSelected?: (selectedApps: string[]) => void
  customContent?: React.ReactNode
  onSuccess?: () => void
  // True only when the agent builder opened this picker. It switches the
  // exact google/gmail connect to the builder's dedicated endpoint (the
  // shared popup helper keeps its ordinary POST for every other app) and
  // lets the settings sub-dialog use the credential-only Gmail disconnect.
  builderGmail?: boolean
}

export function ConnectMcpDialog({
  initialPersonalApp,
  teamAgent = false,
  open,
  onOpenChange,
  onConnectCustom,
  selectedMcpServers = EMPTY_SELECTED_MCP_SERVERS,
  onConnectSelected,
  customContent,
  onSuccess,
  builderGmail = false
}: ConnectMcpDialogProps) {
  const { t } = useI18n()
  const { inTeam, teamNotFound } = useAuth()
  const { apps: officialApps } = useMcpApps()
  const { requestAccount, accountDialog } = useOAuthAccountStep()
  const pendingPersonalApp = React.useRef(initialPersonalApp)
  // Only the exact sign-in dialog opened by this shortcut carries the card's
  // identity. A later manual selection of the same catalog app is independent.
  const signInOnly = React.useRef<{ app: AppIntegration; target: PersonalCatalogTarget } | null>(null)
  const catalogRequest = React.useRef(0)
  const [searchQuery, setSearchQuery] = useState("")
  const [debouncedSearch, setDebouncedSearch] = useState("")
  // Per-app-id in-flight set, not a single shared slot: every connect
  // mechanism (keyless, key-based, mcp_oauth, builtin_oauth) reads/clears
  // this by app id, and a single `string | null` slot let one app's cleanup
  // clobber another app's in-flight state whenever two connects overlapped
  // across different mechanisms — reported three times (round 3 MINOR-6,
  // round 4, round 5 M1) because per-call-site match-guards on a shared slot
  // don't compose; this retires all of them at once.
  const [loadingApps, setLoadingApps] = useState<Set<string>>(new Set())
  // #1330: synchronous shadow of loadingApps. Every connect handler's first
  // statement is markAppLoading — a setState — and the only guard on the
  // triggers is `disabled={isConnecting}`, fed from loadingApps, so it lags a
  // commit cycle behind two clicks landing in the same tick.
  // A shadow of the shared slot rather than a per-handler in-flight ref: the
  // mcp_oauth flow holds its loading state for the entire 5-minute popup wait,
  // and clearMcpOauthPollState() drops loadingApps wholesale on dialog close
  // without knowing about any bespoke ref — an app whose connect was released
  // only by its own handler's six exit points would stay unconnectable until a
  // page reload if the dialog was closed mid-flow. Writing it from the same
  // three functions that write loadingApps (here, clearAppLoading, and
  // clearMcpOauthPollState) is one invariant instead of six, matching the
  // argument the comment above already makes for the shared slot itself.
  const loadingAppsRef = React.useRef<Set<string>>(new Set())
  const markAppLoading = (appId: string) => {
    loadingAppsRef.current.add(appId)
    setLoadingApps(prev => (prev.has(appId) ? prev : new Set(prev).add(appId)))
  }
  const clearAppLoading = (appId: string) => {
    loadingAppsRef.current.delete(appId)
    setLoadingApps(prev => {
      if (!prev.has(appId)) return prev
      const next = new Set(prev)
      next.delete(appId)
      return next
    })
  }
  // Claim this app's connect slot, synchronously. Returns false when a connect
  // for it is already in flight, so the caller can bail before issuing any
  // request. The case that justifies it is the mcp_oauth (DCR) path: with no
  // configured client_id, two concurrent POSTs both find no MCPOAuthClient row
  // and both call register_mcp_oauth_public_client, so two dynamic client
  // registrations are really created at the third-party authorization server.
  // _upsert_mcp_oauth_client's registration_lookup_hash IntegrityError
  // fallback then discards one — but only the local row; the registration at
  // the provider is a side effect nothing here can withdraw.
  const beginAppConnect = (appId: string) => {
    if (loadingAppsRef.current.has(appId)) return false
    markAppLoading(appId)
    return true
  }
  const [isLoadingApps, setIsLoadingApps] = useState(false)
  const [activeCategory, setActiveCategory] = useState("All")
  const [activeLocation, setActiveLocation] = useState("remote")
  const [activeStatus, setActiveStatus] = useState("all")
  const [apps, setApps] = useState<AppIntegration[]>([])
  const [selectedApp, setSelectedApp] = useState<AppIntegration | null>(null)
  const [isGooglePickerOpen, setIsGooglePickerOpen] = useState(false)
  // Key-based (non-oauth) catalog connect: only the required secret(s) are editable.
  const [connectingKeyApp, setConnectingKeyApp] = useState<AppIntegration | null>(null)
  const [keyEnvValues, setKeyEnvValues] = useState<Record<string, string>>({})
  const [keyEnvSource, setKeyEnvSource] = useState<"own" | "shared" | "platform">("own")
  const [isConnectingKey, setIsConnectingKey] = useState(false)
  // Number of catalog connect POSTs (key-based or keyless) currently in
  // flight — deliberately narrower than loadingApps, which also stays set for
  // the whole builtin-OAuth popup wait (up to 5 minutes): the main dialog's
  // close guard reads this, and must not lock the dialog for that long.
  // A counter, not a boolean: with overlapping requests a boolean is cleared
  // by the first finally while the second is still pending, silently
  // reopening the guard window.
  const [catalogConnectsInFlight, setCatalogConnectsInFlight] = useState(0)
  // Ownership choice at connect/create; "team" triggers a share call after success.
  const [shareChoice, setShareChoice] = useState<"private" | "team">("private")
  const [localSelectedServers, setLocalSelectedServers] = useState<string[]>([])
  const [activeTab, setActiveTab] = useState("library")
  const [editingCustomServerId, setEditingCustomServerId] = useState<number | null>(null)
  const [customApiEditBaseline, setCustomApiEditBaseline] = useState<CustomApiDetail | null>(null)
  const [mcpEditBaseline, setMcpEditBaseline] = useState<McpServerDetail | null>(null)
  const connectorEditRequestRef = React.useRef(0)
  const sharingStatusRequestRef = React.useRef(0)
  // Once we see sharing in this opening, even on a previous sign-in
  // attempt, a stale private card cannot stand in for a fresh check.
  const seenShared = React.useRef(new Set<string>())
  // The team is read after sign-in and again after every access token refresh,
  // so it can become known while a list read that started without it is still
  // in flight. That read checks this, not the team it started with.
  const inTeamRef = React.useRef(inTeam)
  inTeamRef.current = inTeam
  const teamNotFoundRef = React.useRef(teamNotFound)
  teamNotFoundRef.current = teamNotFound
  // Popup-closed poll intervals for in-flight mcp_oauth/builtin_oauth
  // connects, so they can be cleared on unmount or dialog-close instead of
  // leaking (N3: the poll otherwise has no unmount cleanup, unlike
  // custom-mcp-form's equivalent).
  const mcpOauthPollTimersRef = React.useRef<Set<number>>(new Set())
  // The builtin_oauth flow's postMessage listener, tracked the same way so a
  // dialog-close or unmount removes it too — otherwise a genuinely
  // successful auth completed after the user closed the dialog would still
  // fire onSuccess/auto-select via a listener nothing else was going to
  // remove (its own interval, the only thing that used to remove it, is
  // itself cleared by the same close/unmount cleanup).
  const mcpOauthMessageListenersRef = React.useRef<Set<(event: MessageEvent) => void>>(new Set())
  // F5: this component instance is commonly kept mounted by the parent
  // across dialog open/close (only the Radix Dialog's own content
  // unmounts), so the unmount-only cleanup above never fires on an ordinary
  // close. Checked after every await in handleConnectMcpOAuthApp so an
  // in-flight connect POST that resolves after the dialog (or the whole
  // component) is gone doesn't register a poll nothing will ever clear.
  const isMountedRef = React.useRef(true)
  // F5 (close case): isMountedRef only flips on unmount, but both consumers
  // of this dialog keep the component mounted across open/close — only the
  // `open` prop changes. Checking `open` itself would be decorative here:
  // it's a prop captured in handleConnectMcpOAuthApp's per-render closure,
  // so by the time the async function resumes after the connect POST it's
  // reading a stale value, same as the `|| !open` checks above. Instead this
  // generation counter is bumped every time clearMcpOauthPollState() tears
  // down poll state (dialog-close branch and unmount cleanup alike), so a
  // connect POST that resolves after either teardown can tell its captured
  // generation is stale and bail out before registering a poll nothing will
  // ever clear.
  const mcpOauthPollGenerationRef = React.useRef(0)
  // One object per opening and per closing of the dialog, replaced in the
  // render that changes `open`. Work started for an opening counts only while
  // isCurrentOpening holds for it: once the dialog is closed, closed and
  // opened again, or unmounted, no list or status answer from that opening
  // changes anything here, and no status request is sent for it, retries and
  // replays included.
  const openingRef = React.useRef<{ readonly open: boolean }>({ open })
  if (openingRef.current.open !== open) openingRef.current = { open }
  const isCurrentOpening = (opening: { readonly open: boolean }) =>
    opening.open && opening === openingRef.current && isMountedRef.current

  // Custom MCP Server state
  const [isSavingCustom, setIsSavingCustom] = useState(false)
  const [customApiEnv, setCustomApiEnv] = useState<{ key: string, value: string }[]>([{ key: "", value: "" }])
  const [mcpFormData, setMcpFormData] = useState<MCPServerFormData>({
    name: "",
    transport: "stdio",
    description: "",
    config: {} as Record<string, any>
  })
  const [runtimeValidationError, setRuntimeValidationError] = useState<RuntimeConfigErrorKey | null>(null)

  const isAppConnected = (app: AppIntegration) =>
    Boolean(app.is_connected) && !personalCatalogConnection(app)?.needs_config

  // Whether select mode may toggle this entry into the agent's selection.
  //
  // Read straight off the listing, never re-derived (#1347). The decision
  // depends on facts only the backend holds — whether the runtime will see the
  // connector (an active association, or a team link the runtime overlays) and
  // whether its credentials will plausibly resolve (an active MCPOAuthGrant,
  // or a deployment-installed OAuth token resolver hook that supplies tokens
  // out of band). This predicate previously reconstructed all of that from
  // is_connected + is_custom + auth_type, which made three unstated backend
  // emission rules load-bearing here and still got two populations wrong: a
  // never-authorized custom mcp_oauth server attached and then failed at run
  // time, and a team-owned one was refused for want of an auth_type hint.
  //
  // Entries with can_attach false keep their card-click route to the detail
  // modal, where Connect starts the flow repaired in #1323 — for the entries
  // that carry an auth_type to dispatch on. One population does not: an
  // association deactivated *before* any consent completed is listed with
  // is_connected: false and no auth_type, so the modal's Connect falls through
  // handleConnectApp's dispatch to the mis-authored-entry toast, and nothing
  // in the frontend calls the toggle endpoint that would re-enable it. That
  // dead end predates this gate (the backend withholds auth_type there because
  // "a deactivated server needs re-enabling, not re-authorization") and is
  // tracked separately; keep it recorded here so it stays discoverable.
  const isAttachable = (app: AppIntegration) => Boolean(app.can_attach)

  // Whether the card may advertise interactive authorization. Separate from
  // isAttachable because the two genuinely diverge: a connector can be
  // attachable with no card-level consent. A deployment whose tokens come from
  // a resolver hook (#1332) offers none for any connector; the backend reports
  // false there, and a team-owned connector is then authorized only through the
  // per-server route from the connector settings dialog. Without that hook, a
  // team-owned connector the team has opened to member authorization (#1338)
  // reports true and gets the card button; one it has not opened reports false.
  const canAuthorize = (app: AppIntegration) => Boolean(app.can_authorize)

  // Whether this viewer may open this entry's configuration surface, decided
  // by the backend (list_mcp_apps.can_configure) rather than re-derived from
  // is_connected. A connector whose tokens arrive through a
  // deployment-installed resolver hook is never "connected" for its own
  // creator -- no personal grant row is ever written -- so the connected gate
  // hid the edit route from the one person entitled to it.
  //
  // The `??` default reproduces the pre-field gate and exists only for a
  // rolling deploy of the multi-container layout, where a new frontend
  // container can briefly talk to an older backend. It is a UI hint, never a
  // permission: the routes behind it enforce access themselves -- PUT
  // /api/mcp/servers/{id} answers 404 without a personal association row,
  // while its GET and /api/custom-apis/{id} also accept a team access verdict.
  // Producer-side coverage is not in question -- all three emitting branches
  // are pinned to emit a bool by
  // test_every_listed_entry_carries_all_three_decisions (tests/web, which CI
  // runs) -- so dropping this default needs no repository audit, only a
  // decision that the supported backend floor emits the field.
  const canConfigure = (app: AppIntegration) => Boolean(app.can_configure ?? app.is_connected)

  useEffect(() => {
    const timer = setTimeout(() => setDebouncedSearch(searchQuery), 300)
    return () => clearTimeout(timer)
  }, [searchQuery])

  // A shortcut belongs only to the untouched remote view. Cancel at the
  // view change, before a debounced search or a new request can take over.
  React.useLayoutEffect(() => {
    if (!open || activeTab !== "library" || searchQuery || activeLocation !== "remote" ||
        activeCategory !== "All" || activeStatus !== "all") {
      pendingPersonalApp.current = undefined
    }
  }, [open, activeTab, searchQuery, activeLocation, activeCategory, activeStatus])

  const loadApps = async () => {
    const opening = openingRef.current
    const request = ++catalogRequest.current
    const current = () => request === catalogRequest.current && isCurrentOpening(opening)
    setIsLoadingApps(true)
    try {
      const params = new URLSearchParams()
      if (debouncedSearch) params.append("search", debouncedSearch)
      if (activeCategory && activeCategory !== "All") params.append("category", activeCategory)
      if (activeLocation) params.append("location", activeLocation)
      if (activeStatus === "verified") params.append("status", "verified")

      const response = await apiRequest(`${getApiUrl()}/api/mcp/apps?${params.toString()}`)
      if (response.ok) {
        const data = sanitizeAppIntegrations(await response.json())
        if (!current()) return
        setApps(data)
        const target = pendingPersonalApp.current
        if (target) {
          const app = data.find(entry => matchesPersonalCatalogApp(entry, target))
          if (app) {
            // Omit the server reference so a library status refresh cannot
            // add admin actions to a personal sign-in, even on grant renewal.
            const shortcut = { ...app, server_id: undefined, is_connected: false, can_configure: false }
            signInOnly.current = { app: shortcut, target }
            setSelectedApp(shortcut)
          }
        }
        void loadSharingStatus(data, opening)
      }
    } catch (error) {
      console.error("Failed to load apps:", error)
    } finally {
      if (current()) {
        pendingPersonalApp.current = undefined
        setIsLoadingApps(false)
      }
    }
  }

  // One-off listing read for a single location, independent of the sidebar
  // filters loadApps() sends and of the `apps` state it writes. Both callers
  // need one specific entry that the *current* filters routinely exclude: the
  // post-consent recheck runs against whichever branch the entry came from
  // while the user may have narrowed the catalog, and the post-create lookup
  // in handleSaveResponse runs while activeLocation is still the tab the form
  // was opened from ("remote" by default). Null on any failure, so callers can
  // tell "the backend did not answer" apart from "answered, entry absent".
  //
  // Bounded, unlike the sidebar's own loadApps(): both callers have work
  // sequenced behind this request rather than merely rendering its result — a
  // post-create save that still owes the user its spinner teardown and form
  // reset, and a post-consent poll callback that owes an apps refresh. A
  // never-settling GET would strand either one indefinitely, so it fails as a
  // null answer on the same 30s bound the catalog connect POST uses.
  const fetchAppsByLocation = async (
    location: string,
  ): Promise<AppIntegration[] | null> => {
    try {
      const response = await apiRequest(`${getApiUrl()}/api/mcp/apps?location=${location}`, {
        signal: AbortSignal.timeout(CATALOG_CONNECT_TIMEOUT_MS),
      })
      if (!response.ok) return null
      return sanitizeAppIntegrations(await response.json())
    } catch (error) {
      console.error("Failed to load apps:", error)
      return null
    }
  }

  // A single-app consent check must neither supersede nor be superseded by
  // an independent refresh of the whole catalog.
  const fetchSharingStatus = async (
    refs: { type: string; id: number }[], opening: { readonly open: boolean },
  ) => {
    // A popup may return while a token refresh is reloading team membership.
    // Only the background list read below needs to wait for that membership.
    if (!isCurrentOpening(opening)) return
    try {
      const response = await apiRequest(`${getApiUrl()}/api/connectors/status`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refs }),
        signal: AbortSignal.timeout(CATALOG_CONNECT_TIMEOUT_MS),
      }, undefined, { shouldSend: () => isCurrentOpening(opening) })
      // Standalone has no status route. With the frontend mounted, its
      // GET-only catch-all answers an unmatched POST with 405 instead.
      if (response.status === 404 ||
          (response.status === 405 && response.headers.get("Allow") === "GET")) return null
      // Also the original 401 when the opening no longer wanted a replay.
      if (!response.ok) return
      const status = sanitizeConnectorStatus(await response.json())
      if (isCurrentOpening(opening)) return status
    } catch (error) {
      // A retry the opening no longer wanted: nothing was sent, nothing to report.
      if (error instanceof RequestNotSentError) return
      console.error("Failed to load connector sharing status:", error)
    }
  }

  const loadSharingStatus = async (list: AppIntegration[], opening: { readonly open: boolean }) => {
    if (!isCurrentOpening(opening) || !inTeamRef.current) return
    const refs = list.map(connectorRef).filter((r): r is { type: string; id: number } => r !== null)
    if (refs.length === 0) return
    const request = ++sharingStatusRequestRef.current
    const status = await fetchSharingStatus(refs, opening)
    if (!status || request !== sharingStatusRequestRef.current || !isCurrentOpening(opening)) return
    for (const [key, entry] of Object.entries(status)) {
      if (entry.shared) seenShared.current.add(key)
    }
    const withStatus = (app: AppIntegration): AppIntegration => {
      const ref = connectorRef(app)
      const s = ref ? status[`${ref.type}:${ref.id}`] : undefined
      return s
        ? {
            ...app,
            shared: s.shared,
            is_owner: s.is_owner,
            needs_config: s.needs_config,
            can_unshare: s.can_unshare,
            personal_app_id: s.personal_app_id,
          }
        : app
    }
    setApps((prev) => prev.map(withStatus))
    // The settings dialog may have been opened before this answer arrived.
    setSelectedApp((prev) => prev && withStatus(prev))
  }

  // Share a just-connected/created connector with the team. Returns false (and
  // toasts) when the caller isn't the owner/admin (403), so callers don't fail
  // silently — the connector simply stays private.
  const shareConnector = async (ref: { type: string; id: number }): Promise<boolean> => {
    try {
      // Round-7: callers await this from inside connectCatalogApp's success
      // branch, ahead of the finally that clears catalogConnectsInFlight — an
      // unbounded hang here would wedge the dialog's close guard open forever,
      // one layer below the timeout that already bounds the connect POST
      // itself. Same bound, so a hang here fails exactly as visibly.
      const response = await apiRequest(`${getApiUrl()}/api/connectors/${ref.type}/${ref.id}/share`, {
        method: "POST",
        signal: AbortSignal.timeout(CATALOG_CONNECT_TIMEOUT_MS),
      })
      if (response.ok) return true
      toast.error(
        response.status === 403
          ? t("tools.mcp.sharing.onlyOwnerOrAdmin")
          : t("tools.mcp.alerts.saveFailed"),
      )
      return false
    } catch (error) {
      console.error("Failed to share connector:", error)
      // Round-8 N4: a share timeout must not claim the *connection* timed
      // out — by the time this runs, the connect POST already succeeded and
      // its success toast already fired. Telling the user to "try again"
      // would prompt them to retry an already-established connection.
      const timedOut = error instanceof DOMException && error.name === "TimeoutError"
      toast.error(timedOut ? t('tools.mcp.alerts.shareTimedOut') : t("tools.mcp.alerts.saveFailed"))
      return false
    }
  }

  // Shared by the dialog-close branch below and the unmount cleanup effect:
  // stop any in-flight OAuth popup poll and remove the builtin_oauth flow's
  // postMessage listener (F6) — leaving the listener attached would let a
  // genuinely successful auth, completed after the user closed the dialog,
  // still fire onSuccess/auto-select via a listener the (now-cleared)
  // interval was the only thing that used to remove.
  const clearMcpOauthPollState = React.useCallback(() => {
    mcpOauthPollTimersRef.current.forEach((timer) => window.clearInterval(timer))
    mcpOauthPollTimersRef.current.clear()
    mcpOauthMessageListenersRef.current.forEach((listener) =>
      window.removeEventListener('message', listener)
    )
    mcpOauthMessageListenersRef.current.clear()
    // This teardown abandons every timer/listener tracked above regardless
    // of which app(s) they belonged to, so it clears every in-flight app,
    // not just one. The synchronous shadow has to be released here too
    // (#1330), or an app whose OAuth flow was abandoned by a dialog close
    // would keep its claimed slot and never be connectable again.
    loadingAppsRef.current.clear()
    seenShared.current.clear()
    setLoadingApps((current) => current.size === 0 ? current : new Set())
    // F5 (close case): bump so any handleConnectMcpOAuthApp call that
    // captured the generation before this teardown ran can detect it's
    // stale and skip registering a new poll.
    mcpOauthPollGenerationRef.current += 1
  }, [])

  useEffect(() => {
    if (open) {
      setMcpFormData({
        name: "",
        transport: "stdio",
        description: "",
        config: {},
        user_env: {},
        can_edit_global: true
      })
      setLocalSelectedServers(selectedMcpServers || [])
      setActiveTab("library")
      setEditingCustomServerId(null)
      setCustomApiEditBaseline(null)
      setMcpEditBaseline(null)
      setRuntimeValidationError(null)
      setShareChoice("private")
    } else {
      connectorEditRequestRef.current += 1
      signInOnly.current = null
      // F6: closing the dialog (not just unmounting it) must also stop any
      // in-flight OAuth popup poll — otherwise it can later fire
      // onSuccess/auto-select against a closed dialog, and leaves a stale
      // spinner on the card if the dialog is reopened.
      clearMcpOauthPollState()
    }
  }, [open, selectedMcpServers, clearMcpOauthPollState])

  useEffect(() => () => {
    connectorEditRequestRef.current += 1
  }, [])

  useEffect(() => {
    isMountedRef.current = true
    return () => {
      isMountedRef.current = false
    }
  }, [])

  useEffect(() => () => {
    clearMcpOauthPollState()
  }, [clearMcpOauthPollState])

  useEffect(() => {
    if (open) {
      loadApps()
    }
  }, [open, debouncedSearch, activeCategory, activeLocation, activeStatus])

  // The status is read with the list, and is skipped while no team is known.
  // When the team becomes known, read it for the list already shown;
  // loadSharingStatus sends nothing while the dialog is closed.
  useEffect(() => {
    if (inTeam) void loadSharingStatus(apps, openingRef.current)
    // Only a change of team: opening the dialog reads the status with the list.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [inTeam])

  const openCustomApiEditor = async (serverId: number): Promise<boolean> => {
    const requestId = connectorEditRequestRef.current + 1
    connectorEditRequestRef.current = requestId

    try {
      const response = await apiRequest(`${getApiUrl()}/api/custom-apis/${serverId}`)
      if (!response.ok) throw new Error(`Custom API detail request failed (${response.status})`)

      const detail = parseCustomApiDetail(await response.json())
      if (detail.id !== serverId) throw new Error("Custom API detail response ID mismatch")
      if (requestId !== connectorEditRequestRef.current || !open) return false

      const editState = customApiDetailToEditState(detail)
      setSelectedApp(null)
      setEditingCustomServerId(detail.id)
      setCustomApiEditBaseline(detail)
      setMcpEditBaseline(null)
      setRuntimeValidationError(null)
      setMcpFormData(editState.formData)
      setCustomApiEnv(editState.env)
      setActiveTab("custom_api")
      return true
    } catch (error) {
      if (requestId !== connectorEditRequestRef.current || !open) return false
      console.error("Failed to load Custom API detail:", error)
      toast.error(t('tools.mcp.dialog.customApiDetailFetchError'))
      return false
    }
  }

  const openMcpServerEditor = async (serverId: number): Promise<boolean> => {
    const requestId = connectorEditRequestRef.current + 1
    connectorEditRequestRef.current = requestId

    try {
      const response = await apiRequest(`${getApiUrl()}/api/mcp/servers/${serverId}`)
      if (!response.ok) throw new Error(`MCP server detail request failed (${response.status})`)

      const detail = parseMcpServerDetail(await response.json())
      if (detail.id !== serverId) throw new Error("MCP server detail response ID mismatch")
      if (requestId !== connectorEditRequestRef.current || !open) return false

      const editState = mcpServerDetailToEditState(detail)
      setSelectedApp(null)
      setEditingCustomServerId(detail.id)
      setCustomApiEditBaseline(null)
      setMcpEditBaseline(detail)
      setRuntimeValidationError(null)
      setMcpFormData(editState.formData)
      setActiveTab("custom")
      return true
    } catch (error) {
      if (requestId !== connectorEditRequestRef.current || !open) return false
      console.error("Failed to load MCP server detail:", error)
      toast.error(t('tools.mcp.dialog.mcpDetailFetchError'))
      return false
    }
  }

  // Shared close path for every "close this dialog" action — the Dialog's
  // own Escape/outside-click dismissal AND every Cancel/footer button, which
  // previously called the raw onOpenChange(false) prop directly and so
  // bypassed the in-flight guard entirely (round-6 MAJOR-1): starting a
  // catalog connect on the Library tab, then switching to the Custom API/MCP
  // tab and hitting Cancel (or successfully saving), closed the dialog out
  // from under a still-pending POST. Anything that wants to close this
  // dialog must call this, not the raw onOpenChange prop.
  const requestClose = () => {
    // Don't let a close action go through while a catalog connect POST is in
    // flight, or its success/error toast fires after the user already
    // believes they dismissed it. Scoped to the POST itself (not
    // loadingApps, which also spans OAuth popup waits).
    if (catalogConnectsInFlight > 0) {
      // Round-9: Escape, outside-click, and the header X all route through
      // this same function (see the Dialog's onOpenChange below), so a
      // blocked attempt previously no-op'd with zero feedback for up to the
      // full connect timeout — the only in-flight signal is a small per-card
      // spinner that's easy to miss. Surface it explicitly instead.
      toast.warning(t('tools.mcp.alerts.closeBlockedWhileConnecting'))
      return
    }
    connectorEditRequestRef.current += 1
    setCustomApiEditBaseline(null)
    setMcpEditBaseline(null)
    onOpenChange(false)
    setRuntimeValidationError(null)
  }

  const handleSaveCustomMcp = async () => {
    if (!mcpFormData.name.trim()) {
      toast.error(t('tools.mcp.alerts.nameRequired'))
      return
    }

    if (!isValidMcpName(mcpFormData.name)) {
      toast.error(t('tools.mcp.alerts.nameInvalidFormat') || "Name can only contain letters, numbers, hyphens and underscores");
      return;
    }

    const formPayload = { ...mcpFormData };
    let payload: object = formPayload;
    let url = "";
    const method = editingCustomServerId ? 'PUT' : 'POST';
    const connectorType = formPayload.transport === "custom_api" ? "custom_api" : "mcp";
    const runtimeError = runtimeValidationError || getRuntimeConfigError(formPayload, connectorType);
    if (runtimeError) {
      toast.error(t(runtimeError));
      return;
    }

    if (formPayload.transport === "custom_api") {
      if (!mcpFormData.url?.trim()) {
        toast.error(t('tools.mcp.alerts.urlRequired'));
        return;
      }

      if (editingCustomServerId && !customApiEditBaseline) {
        toast.error(t('tools.mcp.dialog.customApiDetailFetchError'))
        return
      }
      const buildResult = buildCustomApiPayload(
        payload,
        customApiEnv,
        editingCustomServerId ? customApiEditBaseline ?? undefined : undefined,
      );
      if (!buildResult.isValid) {
        toast.error(t(buildResult.errorKey || 'tools.mcp.alerts.atLeastOneSecret'));
        return;
      }
      payload = buildResult.payload;

      url = editingCustomServerId
        ? `${getApiUrl()}/api/custom-apis/${editingCustomServerId}`
        : `${getApiUrl()}/api/custom-apis`;

      setIsSavingCustom(true)
      try {
        const response = await apiRequest(url, {
          method,
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        })
        await handleSaveResponse(response);
      } catch (error) {
        console.error("Failed to save custom API:", error)
        toast.error(t('tools.mcp.alerts.saveFailed'))
        setIsSavingCustom(false)
      }
      return;
    }

    // Regular MCP logic
    if (editingCustomServerId && !mcpEditBaseline) {
      toast.error(t('tools.mcp.dialog.mcpDetailFetchError'))
      return
    }
    payload = buildMcpServerPayload(
      formPayload,
      editingCustomServerId ? mcpEditBaseline ?? undefined : undefined,
    )
    setIsSavingCustom(true)
    try {
      url = editingCustomServerId
        ? `${getApiUrl()}/api/mcp/servers/${editingCustomServerId}`
        : `${getApiUrl()}/api/mcp/servers`

      const response = await apiRequest(url, {
        method,
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload)
      })
      await handleSaveResponse(response);
    } catch (error) {
      console.error("Failed to save custom MCP server:", error)
      toast.error(t('tools.mcp.alerts.saveFailed'))
      setIsSavingCustom(false)
    }
  }

  const handleSaveResponse = async (response: any) => {
    if (response.ok) {
      toast.success(t('tools.mcp.buttons.save'))
      // Newly created self-owned connector + "Share with team" chosen: share it.
      // Skip on edit (the connector already exists and keeps its sharing state).
      if (!editingCustomServerId && shareChoice === "team") {
        try {
          const created = await response.json()
          const type = mcpFormData.transport === "custom_api" ? "custom_api" : "mcp"
          if (Number.isInteger(created?.id)) await shareConnector({ type, id: created.id })
        } catch (error) {
          console.error("Failed to read created connector for sharing:", error)
        }
      }
      if (onSuccess) onSuccess()
      loadApps()

      // If in select mode (agent builder), switch to local tab and select the new server
      if (isSelectMode) {
        // Both view switches run before the lookup below, not after it: they
        // are what the user is waiting to see once a save succeeds, and
        // sequencing them behind an unbounded GET would leave them staring at
        // the form (spinner and all) for as long as that request takes. Only
        // the selection decision genuinely needs the listing.
        setActiveTab("library");
        if (!editingCustomServerId) {
          setActiveLocation("local");
          const newServerName = mcpFormData.name;
          // #1390: this used to append the name unconditionally, while the
          // card-click path gates on the backend's can_attach — and the two
          // disagreed on exactly one shape. create_mcp_server writes an active
          // server row with no MCPOAuthGrant (only the OAuth callback writes
          // one), so a custom mcp_oauth connector lists with can_attach false
          // the moment it is created; auto-selecting it produced the run-time
          // "MCP server credentials are unavailable" failure that #1347 added
          // the field to prevent, reached through the create path rather than
          // the click path. Not a dead end: the same entry carries
          // can_authorize, so its card offers Authorize, whose completion
          // flips can_attach and makes it selectable.
          //
          // Looked up through its own location=local read rather than the
          // loadApps() refresh above: that one sends the library sidebar's
          // filters, whose location was still "remote" by default when it
          // fired, plus any search/category narrowing — and the refresh the
          // switch above triggers carries the same search/category narrowing.
          // Either response routinely omits the very entry this
          // has to decide on. Matching on name is what the listing supports: a
          // local entry's id *is* its name, and both create endpoints store
          // the submitted name verbatim (neither side trims). Name alone is
          // not unique across the two halves of that listing though — the MCP
          // and Custom API tables enforce uniqueness separately, and MCP rows
          // are appended first — so the same transport discriminator this
          // function already dispatched the POST on narrows it to one row.
          //
          // Silence (request failed, or an entry the listing does not show)
          // leaves the connector created-but-unselected, same as an explicit
          // false. The click path also requires an affirmative can_attach, and
          // the local tab this switches to puts the card one click away.
          const createdCustomApi = mcpFormData.transport === "custom_api";
          const listing = await fetchAppsByLocation("local");
          const created = listing?.find(entry =>
            entry.name === newServerName
            && (entry.transport === "custom_api") === createdCustomApi
          );
          if (created && isAttachable(created)) {
            setLocalSelectedServers(prev => prev.includes(newServerName) ? prev : [...prev, newServerName]);
          }
        }
      } else {
        // If in standalone tools page, just close the dialog
        requestClose();
      }

      setEditingCustomServerId(null)
      setCustomApiEditBaseline(null)
      setMcpEditBaseline(null)
      setMcpFormData({ name: "", transport: "stdio", description: "", config: {}, user_env: {}, can_edit_global: true })
    } else {
      const error = await response.json()
      toast.error(error.detail || t('tools.mcp.alerts.saveFailed'))
    }
    setIsSavingCustom(false)
  }

  const isSelectMode = !!onConnectSelected;

  // Key-based (non-oauth) catalog app: collect only the required secret(s), then
  // POST to the connect endpoint (command/args/description come from the catalog,
  // not the user). Users can never edit the shared server config this way.
  const openKeyConnect = (app: AppIntegration) => {
    const required = app.launch_config?.required_env || []
    const initial: Record<string, string> = {}
    // Pre-fill masked when the user already has a key, so submitting without
    // retyping preserves it (the backend restores masked values) instead of
    // silently clearing it.
    required.forEach((k) => { initial[k] = app.user_env_configured ? MASKED_SECRET_VALUE : "" })
    setKeyEnvValues(initial)
    // Default the source selector to the user's current pick — but only if that
    // source is still available (a stored "shared"/"platform" can go away when
    // its key is removed, and its radio would then not render). Else fall back to
    // whichever option is usable, preferring "own" when they already have a key.
    const defaultSource: "own" | "shared" | "platform" =
      (app.env_source === "shared" && app.shared_env_available ? "shared" : null)
        || (app.env_source === "platform" && app.platform_env_available ? "platform" : null)
        || (app.env_source === "own" ? "own" : null)
        || (app.user_env_configured ? "own" : null)
        || (app.shared_env_available ? "shared" : null)
        || (app.platform_env_available ? "platform" : null)
        || "own"
    setKeyEnvSource(defaultSource)
    setShareChoice("private")
    setConnectingKeyApp(app)
  }

  // Shared POST to /apps/{id}/connect for both catalog-connect paths (key-based
  // and keyless): same request shape, same success/error/loading handling.
  // Callers own their own loading-state setter and any path-specific
  // post-success work (closing their own dialog state, sharing with team) via
  // the onSuccess callback, which receives the raw response so it can still
  // read the connected server's id when needed.
  const connectCatalogApp = async (
    app: AppIntegration,
    body: Record<string, unknown>,
    options: {
      autoSelect: boolean
      setLoading: (loading: boolean) => void
      onSuccess?: (response: Response) => Promise<void> | void
    }
  ) => {
    options.setLoading(true)
    setCatalogConnectsInFlight(count => count + 1)
    try {
      // Bounded so a hung request can't wedge the dialog's close guard
      // (round-6 MAJOR-1) indefinitely — apiRequest forwards this signal
      // straight through to fetch, no shared-wrapper change needed.
      const response = await apiRequest(`${getApiUrl()}/api/mcp/apps/${app.id}/connect`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(CATALOG_CONNECT_TIMEOUT_MS),
      })
      if (response.ok) {
        toast.success(t('tools.mcp.dialog.connectSuccess', { name: app.name }))
        // Path-specific follow-up runs before the loadApps() refresh below so
        // its effects (e.g. the key path's team share) are already reflected
        // in the reloaded list.
        if (options.onSuccess) await options.onSuccess(response)
        if (options.autoSelect && onConnectSelected) {
          setLocalSelectedServers(prev => prev.includes(app.name) ? prev : [...prev, app.name])
        }
        if (onSuccess) onSuccess()
        loadApps()
        // Same clobber risk as loadingApps above: selectedApp is shared
        // across the whole catalog too. If the user closed this app's
        // settings and opened a different app while this request was still
        // in flight, selectedApp now points at that other app — clearing it
        // unconditionally would close whatever the user is currently
        // looking at instead of just this (already-closed) dialog.
        setSelectedApp(current => current?.id === app.id ? null : current)
      } else {
        const error = await response.json()
        toast.error(error.detail || t('tools.mcp.alerts.saveFailed'))
      }
    } catch (error) {
      console.error("Failed to connect app:", error)
      const timedOut = error instanceof DOMException && error.name === "TimeoutError"
      toast.error(timedOut ? t('tools.mcp.alerts.connectTimedOut') : t('tools.mcp.alerts.saveFailed'))
    } finally {
      options.setLoading(false)
      setCatalogConnectsInFlight(count => count - 1)
    }
  }

  const submitKeyConnect = async (autoSelect: boolean) => {
    if (!connectingKeyApp) return
    const app = connectingKeyApp
    // Only the "own" source sends a per-user key. For shared/platform we omit
    // env entirely (undefined drops from the JSON) so the backend leaves the
    // stored own key untouched — an empty {} would clear it, forcing re-entry
    // when switching back to "own".
    const env = keyEnvSource === "own" ? keyEnvValues : undefined
    await connectCatalogApp(app, { env, env_source: keyEnvSource }, {
      autoSelect,
      setLoading: setIsConnectingKey,
      onSuccess: async (response) => {
        // "Share with team" chosen: catalog connect users are usually not the
        // owner, so shareConnector toasts a clear 403 message and stays private.
        if (shareChoice === "team") {
          try {
            const connected = await response.json()
            if (Number.isInteger(connected?.id)) await shareConnector({ type: "mcp", id: connected.id })
          } catch (error) {
            console.error("Failed to read connected app for sharing:", error)
          }
        }
        setConnectingKeyApp(null)
      },
    })
  }

  // Keyless catalog app (e.g. Chrome): no secrets to collect, so skip the key
  // dialog entirely and POST straight to the connect endpoint. is_active is
  // sent explicitly (not omitted) so re-connecting after a dormant
  // association (is_active=false) reactivates it instead of silently staying
  // disconnected — the backend only flips is_active when told to.
  // The ref guard (round-8 N6) covers the one window the disabled buttons
  // can't: loadingApps is React state, so disabled={} lags a commit cycle,
  // and a double-click landing in the same tick would fire two POSTs. The
  // backend recovers idempotently, so this only saves a wasted duplicate
  // request — a ref is synchronous, closing the window outright. It used to
  // be a keyless-only ref; #1330 needed the same guard on two more handlers,
  // so it is now the shared loadingAppsRef claim. connectCatalogApp's finally
  // always runs setLoading(false), which releases the slot on every exit path.
  const submitKeylessConnect = async (app: AppIntegration, autoSelect: boolean) => {
    if (!beginAppConnect(app.id)) return
    await connectCatalogApp(app, { is_active: true }, {
      autoSelect,
      setLoading: (loading) => (loading ? markAppLoading(app.id) : clearAppLoading(app.id)),
    })
  }

  // A user-added (custom) MCP server is authorized per server row, not per
  // catalog app id: /api/mcp/apps/{id}/oauth/connect resolves the catalog and
  // nothing else, so custom servers must drive the per-server endpoint the
  // custom MCP edit form already uses (#1313). Null for catalog apps.
  const customMcpServerId = (app: AppIntegration): number | null =>
    app.is_custom && Number.isInteger(app.server_id) ? (app.server_id as number) : null

  // Remote-MCP OAuth app: the backend ensures the server row + this user's
  // association, runs Dynamic Client Registration when the provider has no
  // static client, and returns the authorization URL. Mirrors
  // custom-mcp-form's handleConnectMcpOAuth. Serves both a catalog app
  // (e.g. Granola), keyed by app_id, and a custom server, keyed by server id.
  const handleConnectMcpOAuthApp = async (app: AppIntegration, autoSelect: boolean) => {
    // #1330: claim the slot before anything else — this is the DCR path, so a
    // second same-tick call would register a second client at the provider.
    if (!beginAppConnect(app.id)) return
    // F5 (close case): captured before the popup opens and before any await,
    // so it reflects poll state as of this click — not a stale closure value
    // read after the dialog has since closed and reopened.
    const pollGeneration = mcpOauthPollGenerationRef.current
    const serverId = customMcpServerId(app)
    // Save the server identity for verification. The sharing response
    // may still be in flight when the user clicks Configure.
    const shortcut = signInOnly.current?.app === app ? signInOnly.current.target : undefined
    const originalId = shortcut?.server_id ?? app.server_id
    const catalog = !app.is_custom
    const wasShared = !!shortcut || app.shared === true
    const connectUrl = serverId === null
      ? `${getApiUrl()}/api/mcp/apps/${app.id}/oauth/connect`
      : `${getApiUrl()}/api/mcp/${serverId}/oauth/connect`
    // The post-consent recheck below has to query the same listing branch the
    // entry came from: a custom server only appears under location=local, so
    // asking for remote would report every custom connect as a failure.
    const refreshLocation = serverId === null ? "remote" : "local"
    // Open the popup synchronously on the click, before any await — popup
    // blockers reject windows opened outside direct user-gesture handling.
    // The window-features string matters: without it, browsers open a full
    // new tab instead of the small centered popup the builtin OAuth flow uses.
    const width = 600
    const height = 700
    const left = window.screenX + (window.outerWidth - width) / 2
    const top = window.screenY + (window.outerHeight - height) / 2
    const popup = window.open(
      "about:blank",
      MCP_OAUTH_POPUP_WINDOW_NAME,
      `width=${width},height=${height},left=${left},top=${top},scrollbars=yes`,
    )
    if (!popup) {
      toast.error("Popup blocked. Please allow popups for this site to connect.")
      clearAppLoading(app.id)
      return
    }
    popup.opener = null
    try {
      const response = await apiRequest(connectUrl, {
        method: "POST",
        credentials: "include",
        headers: {
          "Accept": "application/json", "X-XAgent-OAuth-Launch-Version": "2",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ redirect_after: "/tools?tab=mcp" }),
      })
      if (!response.ok) {
        popup.close()
        const message = await parseMcpOAuthErrorMessage(response, t('tools.mcp.dialog.oauthConnectFailed'))
        toast.error(message)
        clearAppLoading(app.id)
        return
      }
      const data = await response.json() as McpOAuthConnectResponse
      if (!data.authorization_url) {
        popup.close()
        toast.error(t('tools.mcp.dialog.oauthConnectFailed'))
        clearAppLoading(app.id)
        return
      }
      popup.location.href = await mcpAuthorizationURL(data)
    } catch (error) {
      console.error("Failed to start MCP OAuth connect:", error)
      popup.close()
      toast.error(t('tools.mcp.dialog.oauthConnectFailed'))
      clearAppLoading(app.id)
      return
    }
    // F5: don't register a poll after the cleanup effects have already run
    // — it would never get cleared. isMountedRef only covers the unmount
    // case (the whole component gone); it stays true across an ordinary
    // dialog close since both consumers keep this component mounted and
    // only toggle the `open` prop. The close case — including a
    // close-then-reopen while this POST was in flight — is instead covered
    // by comparing the generation captured above against the counter, which
    // clearMcpOauthPollState() bumps on every teardown (close branch and
    // unmount alike). The popup itself is left navigating to the
    // authorization URL either way; the user can still complete auth in it,
    // and the next apps refresh (e.g. reopening the dialog) will reflect it.
    if (!isMountedRef.current || pollGeneration !== mcpOauthPollGenerationRef.current) return

    // The popup's opener link is severed (popup.opener = null), so unlike the
    // builtin flow there is no postMessage channel — and a closed popup can
    // mean success OR a cancelled/denied/failed authorization (the error
    // redirect leaves the popup open for the user to read, then they close it
    // by hand). So on close, ask the backend which one actually happened and
    // gate the success actions on the app really being connected; is_connected
    // for mcp_oauth apps requires a completed grant, not just the association.
    const startedAt = Date.now()
    const maxWaitMs = 5 * 60 * 1000
    const checkPopup = window.setInterval(() => {
      const expired = Date.now() - startedAt >= maxWaitMs
      if (!popup.closed && !expired) return
      window.clearInterval(checkPopup)
      mcpOauthPollTimersRef.current.delete(checkPopup)
      // Keep catalog sign-in claimed until the sharing check settles.
      if (!catalog || !popup.closed) clearAppLoading(app.id)
      if (!popup.closed) {
        // Timed out with the popup still open: stop the spinner. If the user
        // eventually finishes, the next apps refresh shows the connection.
        return
      }
      void (async () => {
        // A failed recheck reads as "not connected", same as before this
        // shared helper existed: the success actions below stay gated on a
        // positive answer, never on the absence of a negative one.
        const listing = await fetchAppsByLocation(refreshLocation)
        if (!isMountedRef.current || pollGeneration !== mcpOauthPollGenerationRef.current) return
        const connected = listing?.find(candidate => candidate.id === app.id && candidate.is_connected === true)
        if (catalog) {
          // Connecting can reactivate an old association before consent. Its
          // ID may first appear on the post-popup list, even after cancellation.
          const identity = catalogServerIdentity(app.id, originalId ?? connected?.server_id, app.transport)
          if (!connected || !identity || !matchesPersonalCatalogApp(connected, identity)) return

          const id = identity.server_id
          const key = `mcp:${id}`
          if (wasShared || seenShared.current.has(key) || inTeam || !teamNotFoundRef.current) {
            const status = await fetchSharingStatus([{ type: "mcp", id }], openingRef.current)
            if (!isMountedRef.current || pollGeneration !== mcpOauthPollGenerationRef.current) return
            const current = status?.[key]
            if (!current) {
              if (wasShared || seenShared.current.has(key)) return
              const noRoute = status === null && !inTeam && !inTeamRef.current
              if (app.shared !== false && !noRoute) return
            } else if (current.shared) {
              seenShared.current.add(key)
              if (current.needs_config || !personalCatalogTarget(app.id, id, app.transport, current)) return
            } else if (wasShared || current.needs_config) {
              return
            }
          }
        }
        loadApps()
        if (!connected) return
        if (onSuccess) onSuccess()
        if (autoSelect && onConnectSelected) {
          setLocalSelectedServers(prev => prev.includes(app.name) ? prev : [...prev, app.name])
        }
        // Same clobber class as connectCatalogApp above: only close this
        // app's settings dialog if the user hasn't since opened another one.
        setSelectedApp(current => current?.id === app.id ? null : current)
      })().finally(() => {
        if (catalog && isMountedRef.current && pollGeneration === mcpOauthPollGenerationRef.current) {
          clearAppLoading(app.id)
        }
      })
    }, 500)
    mcpOauthPollTimersRef.current.add(checkPopup)
  }

  // A provider hosted on the customer's own account needs the account label
  // before the popup; the label comes back into handleConnectApp below.
  const requestAppAccount = (app: AppIntegration, autoSelect: boolean, retry = false) => {
    if (!app.oauth_account_input) return
    requestAccount(
      {
        key: app.id,
        name: app.name,
        icon: app.icon,
        input: app.oauth_account_input,
        onSubmit: (account) => handleConnectApp(app, autoSelect, account),
      },
      { retry },
    )
  }

  const handleConnectApp = (app: AppIntegration, autoSelect: boolean = false, account?: string) => {
    if (app.auth_type !== "builtin_oauth") {
      // Key-based catalog app: collect the key; keyless app: connect directly;
      // remote-MCP OAuth app (catalog or user-added custom server): start the
      // per-user OAuth (DCR) flow. Anything else is a mis-authored entry.
      if (app.auth_type === "api_key") {
        openKeyConnect(app);
      } else if (app.auth_type === "keyless") {
        void submitKeylessConnect(app, autoSelect);
      } else if (app.auth_type === "mcp_oauth") {
        handleConnectMcpOAuthApp(app, autoSelect);
      } else {
        toast.error(t('tools.mcp.alerts.notConfigured'));
      }
      return;
    }

    const provider = app.provider;
    if (!provider) {
      // Mis-authored OAuth entry: transport says oauth but no provider to
      // build the auth URL. Fail clearly instead of opening a broken popup.
      toast.error(t('tools.mcp.alerts.providerNotDefined'));
      return;
    }

    if (app.oauth_account_input && account === undefined) {
      requestAppAccount(app, autoSelect)
      return
    }

    // #1330: same same-tick window as the mcp_oauth handler above. There is no
    // provider-side registration here (the client is static), but two calls
    // would open two provider popups and register two postMessage listeners,
    // each firing its own onSuccess/loadApps.
    if (!beginAppConnect(app.id)) return
    // Open OAuth in a popup window to handle the callback smoothly
    const width = 600;
    const height = 700;
    const left = window.screenX + (window.outerWidth - width) / 2;
    const top = window.screenY + (window.outerHeight - height) / 2;

    const popup = openOAuthAuthorizationPopup({
      provider, appId: app.id, account,
      builderGmail: builderGmail && provider === "google" && app.id === "gmail",
      name: `${provider} OAuth`,
      features: `width=${width},height=${height},left=${left},top=${top},scrollbars=yes`,
    });

    if (!popup) {
      toast.error("Popup blocked. Please allow popups for this site to connect.");
      clearAppLoading(app.id);
      return;
    }

    // Listen for the postMessage from the popup
    const handleMessage = (event: MessageEvent) => {
      if (isOAuthSuccessMessage(event, popup, app.id)) {
        clearAppLoading(app.id)
        window.removeEventListener('message', handleMessage)
        mcpOauthMessageListenersRef.current.delete(handleMessage)
        window.clearInterval(checkPopup)
        mcpOauthPollTimersRef.current.delete(checkPopup)

        loadApps();
        if (onSuccess) onSuccess();

        if (autoSelect && onConnectSelected) {
          // If it was just connected, it is not selected yet, so add it to local selection
          setLocalSelectedServers(prev => prev.includes(app.name) ? prev : [...prev, app.name]);
        }

        // Same clobber class as connectCatalogApp above: only close this
        // app's settings dialog if the user hasn't since opened another one.
        setSelectedApp(current => current?.id === app.id ? null : current);
      }
    };

    window.addEventListener('message', handleMessage);
    mcpOauthMessageListenersRef.current.add(handleMessage)

    // Fallback: check if popup was closed without success message, or give up
    // after a timeout (N3: this poll previously had neither an unmount-safe
    // cleanup nor a timeout cap, unlike the mcp_oauth handler above and
    // custom-mcp-form.tsx's equivalent flow).
    const startedAt = Date.now()
    const maxWaitMs = 5 * 60 * 1000
    const checkPopup: number = window.setInterval(() => {
      const expired = Date.now() - startedAt >= maxWaitMs
      if (!popup?.closed && !expired) return
      window.clearInterval(checkPopup);
      mcpOauthPollTimersRef.current.delete(checkPopup)
      window.removeEventListener('message', handleMessage);
      mcpOauthMessageListenersRef.current.delete(handleMessage)
      clearAppLoading(app.id);
      // Closed without connecting: the server's own error page, if any, was
      // shown in the popup, so offer the account step again.
      if (account !== undefined && popup?.closed) requestAppAccount(app, autoSelect, true)
    }, 500);
    mcpOauthPollTimersRef.current.add(checkPopup)
  }

  // The one id-OR-name selection check, previously written out at three
  // sites. List-taking rather than closing over localSelectedServers, because
  // the toggle below runs inside a functional updater and must read `prev`,
  // not the render-time value. Deliberately does not absorb onDisconnect's
  // case-insensitive variant, which is a different comparison.
  const selectionMatches = (list: string[], app: AppIntegration) =>
    list.some(name => name === app.id || name === app.name)

  const isLocallySelected = (app: AppIntegration) =>
    selectionMatches(localSelectedServers, app)

  const handleCardClick = (app: AppIntegration) => {
    // Deselection is not gated on can_attach (#1347). An entry can become
    // unattachable while it is already in the selection -- a connector
    // disabled on the Tools page after being attached, or one attached before
    // this gate existed -- and the card still renders selected, because
    // isSelected is computed from the selection alone. Refusing the click
    // there would leave a visibly-selected card that clicking only ever opens
    // a modal for, the same un-removable state #1280 was filed for. Attaching
    // stays gated; only removing is always allowed.
    if (isSelectMode && (isAttachable(app) || isLocallySelected(app))) {
      // Match isSelected's own check (id OR name) below, not just name: a
      // consumer (e.g. agent-builder.tsx re-seeding after save) can store
      // this connector's id instead of its display name once resolved to
      // its real server row. Toggling off by name only left an id-only
      // selection un-removable -- the card looked selected, clicking it
      // matched neither branch's name-only check, so it appended the name
      // instead of removing the id, leaving both present (duplicated,
      // still selected, and clicking again just oscillated between the two
      // states without ever reaching "deselected").
      setLocalSelectedServers(prev =>
        selectionMatches(prev, app)
          ? prev.filter(name => name !== app.id && name !== app.name)
          : [...prev, app.name]
      );
    } else {
      setSelectedApp(app);
    }
  }

  // Ownership radio shared by the three connect/create flows (key connect,
  // custom MCP, custom API). Hidden on edit — sharing is managed in settings.
  const ownershipRadio = editingCustomServerId || !inTeam ? null : (
    <div className="space-y-1.5">
      <Label>{t('tools.mcp.dialog.ownership.label')}</Label>
      <RadioGroup value={shareChoice} onValueChange={(v) => setShareChoice(v as "private" | "team")}>
        <div className="flex items-center space-x-2">
          <RadioGroupItem value="private" id="ownership-private" />
          <Label htmlFor="ownership-private" className="font-normal cursor-pointer">
            {t('tools.mcp.dialog.ownership.private')}
          </Label>
        </div>
        <div className="flex items-center space-x-2">
          <RadioGroupItem value="team" id="ownership-team" />
          <Label htmlFor="ownership-team" className="font-normal cursor-pointer">
            {t('tools.mcp.dialog.ownership.team')}
          </Label>
        </div>
      </RadioGroup>
      <p className="text-xs text-muted-foreground">
        {t('teamReferences.shareHint')}
      </p>
    </div>
  )

  const selectedRemoteCount = localSelectedServers.filter(name =>
    officialApps.some(app => app.name.toLowerCase() === name.toLowerCase() || app.id.toLowerCase() === name.toLowerCase())
  ).length;
  const selectedLocalCount = localSelectedServers.length - selectedRemoteCount;

  return (
    <>
    <Dialog
      open={open}
      modal={!isGooglePickerOpen}
      onOpenChange={(nextOpen) => {
        // Radix's own Escape/outside-click dismissal — route it through the
        // same requestClose() every explicit close action uses, so this is
        // the only place the guard logic lives.
        if (!nextOpen) {
          if (isGooglePickerOpen) return
          requestClose()
          return
        }
        onOpenChange(nextOpen)
      }}
    >
      <DialogContent
        className="sm:max-w-5xl md:max-w-6xl w-[95vw] h-[85vh] flex flex-col p-0 overflow-hidden gap-0 bg-slate-50"
        onInteractOutside={(event) => {
          if (isGooglePickerOpen) event.preventDefault()
        }}
      >
        <DialogHeader className="px-6 py-4 border-b bg-white shrink-0 pr-10">
          <DialogTitle className="text-xl flex items-center gap-2 font-bold text-left">
            <Plug className="h-5 w-5 text-blue-600 shrink-0" /> {t('tools.mcp.dialog.connector')}
          </DialogTitle>
        </DialogHeader>

        <Tabs value={activeTab} onValueChange={setActiveTab} className="flex-1 flex flex-col overflow-hidden bg-white">
          <div className="px-6 border-b shrink-0 bg-white overflow-x-auto overflow-y-hidden">
            <TabsList className="bg-transparent h-14 p-0 border-b-0 space-x-6 min-w-max">
              <TabsTrigger
                value="library"
                className="data-[state=active]:bg-transparent data-[state=active]:shadow-none data-[state=active]:border-b-2 data-[state=active]:border-blue-600 data-[state=active]:text-blue-600 rounded-none h-full px-0 font-semibold flex items-center gap-2"
              >
                <LayoutTemplate className="h-4 w-4" /> {t('tools.mcp.dialog.browseLibrary')}
              </TabsTrigger>
              <TabsTrigger
                value="custom_api"
                className="data-[state=active]:bg-transparent data-[state=active]:shadow-none data-[state=active]:border-b-2 data-[state=active]:border-blue-600 data-[state=active]:text-blue-600 rounded-none h-full px-0 font-semibold flex items-center gap-2 text-slate-500"
                onClick={() => {
                  connectorEditRequestRef.current += 1
                  setEditingCustomServerId(null)
                  setCustomApiEditBaseline(null)
                  setMcpEditBaseline(null)
                  setRuntimeValidationError(null)
                  setMcpFormData({
                    name: "",
                    transport: "custom_api",
                    description: "",
                    config: { env: {} }
                  })
                  setCustomApiEnv([{ key: "", value: "" }])
                }}
              >
                <Globe className="h-4 w-4" /> {t('tools.mcp.dialog.customApi')}
              </TabsTrigger>
              <TabsTrigger
                value="custom"
                className="data-[state=active]:bg-transparent data-[state=active]:shadow-none data-[state=active]:border-b-2 data-[state=active]:border-blue-600 data-[state=active]:text-blue-600 rounded-none h-full px-0 font-semibold flex items-center gap-2 text-slate-500"
                onClick={(e) => {
                  connectorEditRequestRef.current += 1
                  if (onConnectCustom) {
                    e.preventDefault()
                    onConnectCustom()
                  } else {
                    setEditingCustomServerId(null)
                    setCustomApiEditBaseline(null)
                    setMcpEditBaseline(null)
                    setRuntimeValidationError(null)
                    setMcpFormData({
                      name: "",
                      transport: "stdio",
                      description: "",
                      config: {},
                      user_env: {},
                      can_edit_global: true
                    })
                  }
                }}
              >
                <Link2 className="h-4 w-4" /> {t('tools.mcp.dialog.customMcp')}
              </TabsTrigger>
            </TabsList>
          </div>

          <TabsContent value="library" className="flex-1 overflow-hidden m-0 flex flex-col md:flex-row bg-slate-50/50">
            {/* Sidebar */}
            <div className="w-full md:w-56 shrink-0 border-r bg-slate-50/30 overflow-y-auto hidden md:block">
              <div className="p-4 space-y-6">
                <div>
                  <h4 className="text-xs font-bold tracking-wider text-slate-500 uppercase mb-3 px-2">{t('tools.mcp.dialog.location')}</h4>
                  <div className="space-y-1">
                    <button
                      className={`w-full flex items-center justify-between px-2 py-1.5 text-sm font-medium rounded-md ${activeLocation === 'remote' ? 'bg-blue-100/50 text-blue-700' : 'text-slate-600 hover:bg-slate-100'}`}
                      onClick={() => setActiveLocation('remote')}
                    >
                      <div className="flex items-center gap-3">
                        <Globe className="h-4 w-4" /> {t('tools.mcp.dialog.remote')}
                      </div>
                      {isSelectMode && selectedRemoteCount > 0 && (
                        <Badge variant="secondary" className="h-5 px-1.5 min-w-5 flex items-center justify-center bg-blue-100 text-blue-700 border-none">{selectedRemoteCount}</Badge>
                      )}
                    </button>
                    <button
                      className={`w-full flex items-center justify-between px-2 py-1.5 text-sm font-medium rounded-md ${activeLocation === 'local' ? 'bg-blue-100/50 text-blue-700' : 'text-slate-600 hover:bg-slate-100'}`}
                      onClick={() => setActiveLocation('local')}
                    >
                      <div className="flex items-center gap-3">
                        <Home className="h-4 w-4" /> {t('tools.mcp.dialog.local')}
                      </div>
                      {isSelectMode && selectedLocalCount > 0 && (
                        <Badge variant="secondary" className="h-5 px-1.5 min-w-5 flex items-center justify-center bg-blue-100 text-blue-700 border-none">{selectedLocalCount}</Badge>
                      )}
                    </button>
                  </div>
                </div>

                <div>
                  <h4 className="text-xs font-bold tracking-wider text-slate-500 uppercase mb-3 px-2">{t('tools.mcp.dialog.status')}</h4>
                  <div className="space-y-1">
                    <button
                      className={`w-full flex items-center gap-3 px-2 py-1.5 text-sm font-medium rounded-md ${activeStatus === 'verified' ? 'bg-blue-100/50 text-blue-700' : 'text-slate-600 hover:bg-slate-100'}`}
                      onClick={() => setActiveStatus(activeStatus === 'verified' ? 'all' : 'verified')}
                    >
                      <CheckCircle2 className="h-4 w-4" /> {t('tools.mcp.dialog.verified')}
                    </button>
                  </div>
                </div>

                <div>
                  <h4 className="text-xs font-bold tracking-wider text-slate-500 uppercase mb-3 px-2">{t('tools.mcp.dialog.categories')}</h4>
                  <div className="space-y-1">
                    <button
                      className={`w-full flex items-center gap-3 px-2 py-1.5 text-sm font-medium rounded-md ${activeCategory === 'All' ? 'bg-blue-100/50 text-blue-700' : 'text-slate-600 hover:bg-slate-100'}`}
                      onClick={() => setActiveCategory('All')}
                    >
                      <LayoutGrid className="h-4 w-4" /> {t('tools.mcp.dialog.all')}
                    </button>
                    <button
                      className={`w-full flex items-center gap-3 px-2 py-1.5 text-sm font-medium rounded-md ${activeCategory === 'CRM' ? 'bg-blue-100/50 text-blue-700' : 'text-slate-600 hover:bg-slate-100'}`}
                      onClick={() => setActiveCategory('CRM')}
                    >
                      <Users className="h-4 w-4" /> CRM
                    </button>
                    <button
                      className={`w-full flex items-center gap-3 px-2 py-1.5 text-sm font-medium rounded-md ${activeCategory === 'Communication' ? 'bg-blue-100/50 text-blue-700' : 'text-slate-600 hover:bg-slate-100'}`}
                      onClick={() => setActiveCategory('Communication')}
                    >
                      <MessageSquare className="h-4 w-4" /> Communication
                    </button>
                    <button
                      className={`w-full flex items-center gap-3 px-2 py-1.5 text-sm font-medium rounded-md ${activeCategory === 'Support' ? 'bg-blue-100/50 text-blue-700' : 'text-slate-600 hover:bg-slate-100'}`}
                      onClick={() => setActiveCategory('Support')}
                    >
                      <LifeBuoy className="h-4 w-4" /> Support
                    </button>
                    <button
                      className={`w-full flex items-center gap-3 px-2 py-1.5 text-sm font-medium rounded-md ${activeCategory === 'Marketing' ? 'bg-blue-100/50 text-blue-700' : 'text-slate-600 hover:bg-slate-100'}`}
                      onClick={() => setActiveCategory('Marketing')}
                    >
                      <Megaphone className="h-4 w-4" /> Marketing
                    </button>
                    <button
                      className={`w-full flex items-center gap-3 px-2 py-1.5 text-sm font-medium rounded-md ${activeCategory === 'Scheduling' ? 'bg-blue-100/50 text-blue-700' : 'text-slate-600 hover:bg-slate-100'}`}
                      onClick={() => setActiveCategory('Scheduling')}
                    >
                      <Calendar className="h-4 w-4" /> Scheduling
                    </button>
                    <button
                      className={`w-full flex items-center gap-3 px-2 py-1.5 text-sm font-medium rounded-md ${activeCategory === 'Payments' ? 'bg-blue-100/50 text-blue-700' : 'text-slate-600 hover:bg-slate-100'}`}
                      onClick={() => setActiveCategory('Payments')}
                    >
                      <CreditCard className="h-4 w-4" /> Payments
                    </button>
                    <button
                      className={`w-full flex items-center gap-3 px-2 py-1.5 text-sm font-medium rounded-md ${activeCategory === 'Analytics' ? 'bg-blue-100/50 text-blue-700' : 'text-slate-600 hover:bg-slate-100'}`}
                      onClick={() => setActiveCategory('Analytics')}
                    >
                      <BarChart3 className="h-4 w-4" /> Analytics
                    </button>
                    <button
                      className={`w-full flex items-center gap-3 px-2 py-1.5 text-sm font-medium rounded-md ${activeCategory === 'Operations' ? 'bg-blue-100/50 text-blue-700' : 'text-slate-600 hover:bg-slate-100'}`}
                      onClick={() => setActiveCategory('Operations')}
                    >
                      <Settings className="h-4 w-4" /> Operations
                    </button>
                  </div>
                </div>
              </div>
            </div>

            {/* Main Content Area */}
            <div className="flex-1 flex flex-col overflow-hidden bg-white">
              <div className="p-6 pb-2 shrink-0">
                <div className="mb-4 flex md:hidden items-center gap-2">
                  <button
                    className={`flex-1 flex items-center justify-center gap-2 px-3 py-2 text-sm font-medium rounded-md border transition-colors ${activeLocation === 'remote'
                      ? 'bg-blue-50 text-blue-700 border-blue-200'
                      : 'bg-background text-slate-600 border-slate-200 hover:bg-slate-50'}`}
                    onClick={() => setActiveLocation('remote')}
                  >
                    <Globe className="h-4 w-4" />
                    <span>{t('tools.mcp.dialog.remote')}</span>
                    {isSelectMode && selectedRemoteCount > 0 && (
                      <Badge variant="secondary" className="h-5 px-1.5 min-w-5 flex items-center justify-center bg-blue-100 text-blue-700 border-none">
                        {selectedRemoteCount}
                      </Badge>
                    )}
                  </button>
                  <button
                    className={`flex-1 flex items-center justify-center gap-2 px-3 py-2 text-sm font-medium rounded-md border transition-colors ${activeLocation === 'local'
                      ? 'bg-blue-50 text-blue-700 border-blue-200'
                      : 'bg-background text-slate-600 border-slate-200 hover:bg-slate-50'}`}
                    onClick={() => setActiveLocation('local')}
                  >
                    <Home className="h-4 w-4" />
                    <span>{t('tools.mcp.dialog.local')}</span>
                    {isSelectMode && selectedLocalCount > 0 && (
                      <Badge variant="secondary" className="h-5 px-1.5 min-w-5 flex items-center justify-center bg-blue-100 text-blue-700 border-none">
                        {selectedLocalCount}
                      </Badge>
                    )}
                  </button>
                </div>
                <SearchInput
                  placeholder={t('tools.mcp.dialog.searchPlaceholder')}
                  value={searchQuery}
                  onChange={setSearchQuery}
                  className="w-full max-w-full bg-slate-50/50"
                />
                <div className="mt-4 text-sm text-slate-500 font-medium flex items-center h-5">
                  {isLoadingApps ? (
                    <div className="h-4 bg-slate-200 rounded animate-pulse w-24" />
                  ) : (
                    t('tools.mcp.dialog.serversFound', { count: apps.length })
                  )}
                </div>
              </div>

              <div className="flex-1 overflow-y-auto p-6 pt-4">
                {isLoadingApps ? (
                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                    {Array.from({ length: 6 }).map((_, i) => (
                      <Card key={i} className="p-[0] shadow-sm border-slate-200">
                        <CardContent className="p-5 flex flex-col h-full">
                          <div className="flex items-start gap-3 mb-3">
                            <div className="w-10 h-10 rounded-md bg-slate-200 animate-pulse shrink-0" />
                            <div className="flex-1 min-w-0 space-y-2 py-1">
                              <div className="h-4 bg-slate-200 rounded animate-pulse w-3/4" />
                              <div className="h-3 bg-slate-200 rounded animate-pulse w-1/2" />
                            </div>
                          </div>
                          <div className="space-y-2 mb-4 mt-2">
                            <div className="h-3 bg-slate-200 rounded animate-pulse w-full" />
                            <div className="h-3 bg-slate-200 rounded animate-pulse w-5/6" />
                          </div>
                          <div className="flex items-center justify-between mt-auto pt-2">
                            <div className="h-5 w-16 bg-slate-200 rounded animate-pulse" />
                            <div className="h-5 w-12 bg-slate-200 rounded animate-pulse" />
                          </div>
                        </CardContent>
                      </Card>
                    ))}
                  </div>
                ) : apps.length === 0 ? (
                  <div className="flex flex-col items-center justify-center h-full text-slate-500 py-12">
                    <LayoutGrid className="h-12 w-12 mb-4 text-slate-200" />
                    <p>{t('tools.mcp.dialog.noServersFound')}</p>
                  </div>
                ) : (
                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                    {apps.map(app => {
                      const isGloballyConnected = isAppConnected(app)
                      const isSelected = isLocallySelected(app)
                      const isLoading = loadingApps.has(app.id)
                      return (
                        <Card
                          key={app.id}
                          data-testid={`connector-card-${app.id}`}
                          data-selected={isSelectMode && isSelected}
                          className={`p-[0] cursor-pointer transition-colors shadow-sm relative ${isSelectMode && isSelected ? 'border-blue-500 bg-blue-50/30 ring-1 ring-blue-500' : 'hover:border-slate-300 border-slate-200'}`}
                          onClick={() => handleCardClick(app)}
                        >
                          {isGloballyConnected && (
                            <div data-testid="connected-check" className="absolute top-4 right-4 text-green-500">
                              <CheckCircle2 className="h-5 w-5 fill-green-100" />
                            </div>
                          )}
                          <CardContent className="p-5 flex flex-col h-full">
                            <div className="flex items-start gap-3 mb-3">
                              {app.icon ? (
                                <img
                                  src={app.icon}
                                  alt={app.name}
                                  className="w-10 h-10 rounded-md object-contain bg-white p-1 border shadow-sm shrink-0"
                                  onError={(e) => {
                                    (e.target as HTMLImageElement).src = `https://ui-avatars.com/api/?name=${encodeURIComponent(app.name)}&background=random&color=fff&size=128`
                                  }}
                                />
                              ) : (
                                <div className="w-10 h-10 rounded-md bg-blue-50 text-blue-600 border shadow-sm flex items-center justify-center font-bold text-lg shrink-0">
                                  {app.name.charAt(0).toUpperCase()}
                                </div>
                              )}
                              <div className="flex-1 min-w-0">
                                <h3 className="font-bold text-base text-slate-900 truncate">{app.name}</h3>
                                <p className="text-xs text-slate-500 truncate">{app.id}</p>
                              </div>
                            </div>
                            <p className="text-sm text-slate-600 line-clamp-2 flex-1 mb-4 leading-relaxed">
                              {app.description}
                            </p>
                            <div className="flex items-center justify-between mt-auto">
                              <div className="flex items-center gap-2">
                                <Badge variant="secondary" className="bg-slate-100 text-slate-600 font-medium px-2 py-0.5 rounded-md border border-slate-200 shadow-none">
                                  {app.is_local ? <Home className="h-3 w-3 mr-1.5 text-slate-400" /> : <Globe className="h-3 w-3 mr-1.5 text-slate-400" />}
                                  {app.is_local ? t('tools.mcp.dialog.local') : t('tools.mcp.dialog.remote')}
                                </Badge>
                                {/* The ownership badge reports team-sharing status, which is not a
                                    credential fact, so it does not gate on isGloballyConnected.
                                    connectorRef(app) requires the entry to have a sharing identity
                                    at all (a numeric server_id); without it an unconnected catalog
                                    entry would render "Private" from a shared field nobody set.
                                    typeof app.shared === "boolean" holds for a well-formed answer
                                    from the sharing route (the merge above only ever writes the
                                    sanitized sharing fields), or for a shared field the /api/mcp/apps
                                    listing itself chose to supply -- sanitizeAppIntegrations does
                                    not strip unknown fields. connectorRef(app) is what keeps that
                                    second case from rendering a badge on an entry with no sharing
                                    identity at all. */}
                                {inTeam && connectorRef(app) && typeof app.shared === "boolean" && (
                                  <Badge variant="secondary" className={`font-medium px-2 py-0.5 rounded-md border shadow-none ${app.shared ? 'bg-blue-50 text-blue-700 border-blue-200' : 'bg-slate-100 text-slate-600 border-slate-200'}`}>
                                    {!app.shared
                                      ? t('tools.mcp.sharing.private')
                                      : app.is_owner
                                        ? t('tools.mcp.sharing.shared')
                                        : t('tools.mcp.sharing.teamTool')}
                                  </Badge>
                                )}
                                {app.needs_config && (
                                  <Badge variant="secondary" className="font-medium px-2 py-0.5 rounded-md border border-amber-200 bg-amber-50 text-amber-700 shadow-none">
                                    {t('tools.mcp.sharing.needsConfig')}
                                  </Badge>
                                )}
                              </div>
                              <div className="flex items-center gap-2 flex-wrap">
                                {isLoading ? (
                                  <Loader2 className="h-4 w-4 animate-spin text-blue-500" />
                                ) : (
                                  <>
                                    {isSelectMode && canAuthorize(app) && !isGloballyConnected && (
                                      // One-click entry to the per-server OAuth
                                      // flow repaired in #1323, kept from #1332
                                      // where the card click stopped reaching the
                                      // detail modal it is started from.
                                      //
                                      // Driven by can_authorize alone (#1347), not
                                      // by the attach gate: those two now select
                                      // disjoint populations. An entry that is
                                      // attachable-but-unconnected got there
                                      // through hook-supplied credentials or a team
                                      // link, and has no consent this editor could
                                      // complete — the button asserted "needs
                                      // authorization" and opened a popup that
                                      // could never finish. What is left is the
                                      // connector whose consent was never started:
                                      // not attachable until it is, so its card
                                      // click still opens the modal, and this
                                      // labels that route rather than leaving the
                                      // one card in a grid of toggles unexplained.
                                      //
                                      // !isGloballyConnected keeps a connected
                                      // entry showing Configure only, never
                                      // Authorize: re-consenting an already
                                      // granted server is legitimate (can_authorize
                                      // can be true here too), but the picker
                                      // suppresses the trigger on connected state
                                      // itself. It has to be spelled out because
                                      // this block and Configure below are
                                      // independent: both can apply at once -- a
                                      // connector can need a URL fix and consent.
                                      <Button
                                        variant="ghost"
                                        size="sm"
                                        className="h-7 text-xs text-blue-600 hover:text-blue-700 px-2 bg-blue-50 hover:bg-blue-100"
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          setSelectedApp(app);
                                        }}
                                      >
                                        <Plug className="h-3 w-3 mr-1" /> {t('tools.mcp.dialog.authorize')}
                                      </Button>
                                    )}
                                    {canConfigure(app) && (
                                      // Independent of the Authorize block above:
                                      // whether the edit route resolves for this
                                      // viewer (list_mcp_apps.can_configure) has
                                      // nothing to do with whether consent is
                                      // outstanding.
                                      <Button
                                        variant="ghost"
                                        size="sm"
                                        className="h-7 text-xs text-slate-600 hover:text-slate-900 px-2 bg-slate-100 hover:bg-slate-200"
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          setSelectedApp(app);
                                        }}
                                      >
                                        <Settings className="h-3 w-3 mr-1" /> {t('tools.mcp.dialog.configure')}
                                      </Button>
                                    )}
                                  </>
                                )}
                              </div>
                            </div>
                          </CardContent>
                        </Card>
                      )
                    })}
                  </div>
                )}
              </div>
              {/* Microsoft tenants often block user consent for third-party
                  apps, so connecting Outlook/Teams/OneDrive can stop at
                  Microsoft's "Need admin approval" screen. Kept outside the
                  scrolling grid so it stays visible however many apps load. */}
              <div
                data-testid="microsoft-admin-approval-note"
                className="shrink-0 border-t bg-slate-50/60 px-6 py-2.5 flex items-start gap-2 text-xs text-slate-500"
              >
                <Info className="h-3.5 w-3.5 mt-0.5 shrink-0 text-slate-400" />
                <span>{t('tools.mcp.dialog.microsoftAdminApprovalNote')}</span>
              </div>
            </div>
          </TabsContent>
          <TabsContent value="custom_api" className="flex-1 overflow-y-auto p-6 m-0 bg-slate-50/50">
            <div className="max-w-2xl mx-auto w-full">
              <div className="mb-6">
                <h2 className="text-xl font-bold">{editingCustomServerId ? t('tools.mcp.dialog.editCustomApi') : t('tools.mcp.dialog.addCustomApi')}</h2>
                <p className="text-sm text-slate-500 mt-1">{t('tools.mcp.dialog.customApiDescription')}</p>
              </div>

              <div className="space-y-4">
                <CustomApiForm
                  key={editingCustomServerId || 'new'}
                  mcpFormData={mcpFormData}
                  setMcpFormData={setMcpFormData}
                  customApiEnv={customApiEnv}
                  setCustomApiEnv={setCustomApiEnv}
                  onRuntimeValidationErrorChange={setRuntimeValidationError}
                  originalEnvObj={
                    editingCustomServerId ? customApiEditBaseline?.env ?? {} : {}
                  }
                />
                {ownershipRadio}
              </div>

              <div className="flex justify-end gap-3 mt-8 pt-4 border-t">
                {/* Round-8 N2: requestClose silently refuses while a catalog
                    connect is in flight — disable the trigger so the blocked
                    state is visible instead of the button appearing dead. */}
                <Button variant="outline" onClick={requestClose} disabled={catalogConnectsInFlight > 0}>
                  {t('tools.mcp.buttons.cancel')}
                </Button>
                <Button
                  onClick={handleSaveCustomMcp}
                  // Round-9: Save was missed when the Cancel/footer-Connect
                  // buttons got this treatment in round 8 -- reachable by
                  // starting a keyless connect on the Library tab, switching
                  // to this tab (no tab-switch guard exists), and saving:
                  // the save succeeds and toasts, but requestClose() no-ops
                  // while catalogConnectsInFlight > 0, leaving the dialog
                  // silently stuck open with no explanation.
                  disabled={
                    isSavingCustom ||
                    catalogConnectsInFlight > 0 ||
                    !mcpFormData.name?.trim() ||
                    !mcpFormData.url?.trim() ||
                    (customApiEnv.length > 0 && customApiEnv.some(env => env.key.trim() && !env.value.trim()))
                  }
                >
                  {isSavingCustom && <Loader2 className="h-4 w-4 mr-2 animate-spin" />}
                  {t('tools.mcp.buttons.save')}
                </Button>
              </div>
            </div>
          </TabsContent>

          <TabsContent value="custom" className="flex-1 overflow-y-auto p-6 m-0 bg-slate-50/50">
            {customContent ? customContent : (
              <div className="max-w-2xl mx-auto w-full">
                <div className="mb-6">
                  <h2 className="text-xl font-bold">{editingCustomServerId ? t('tools.mcp.dialog.editTitle') : t('tools.mcp.dialog.addTitle')}</h2>
                  <p className="text-sm text-slate-500 mt-1">{t('tools.mcp.dialog.description')}</p>
                </div>

                <div className="space-y-4">
                  <CustomMcpForm
                    key={editingCustomServerId || 'new'}
                    mcpFormData={mcpFormData}
                    setMcpFormData={setMcpFormData}
                    serverId={editingCustomServerId}
                    onOAuthStatusChange={loadApps}
                    onRuntimeValidationErrorChange={setRuntimeValidationError}
                  />
                  {ownershipRadio}
                </div>
                <div className="flex justify-end gap-3 mt-8">
                  {/* Round-8 N2: same rationale as the Custom API tab's
                      Cancel above. */}
                  <Button variant="outline" onClick={requestClose} disabled={catalogConnectsInFlight > 0}>
                    {t('tools.mcp.buttons.cancel')}
                  </Button>
                  {/* Round-9: same rationale as the Custom API tab's Save. */}
                  <Button onClick={handleSaveCustomMcp} disabled={isSavingCustom || catalogConnectsInFlight > 0}>
                    {isSavingCustom && <Loader2 className="h-4 w-4 mr-2 animate-spin" />}
                    {t('tools.mcp.buttons.save')}
                  </Button>
                </div>
              </div>
            )}
          </TabsContent>
        </Tabs>

        {/* Footer Actions */}
        {isSelectMode && activeTab === "library" && (
          <div className="p-4 border-t bg-slate-50/80 flex items-center justify-between shrink-0 mt-auto">
            <div className="flex items-center gap-4">
              {localSelectedServers.length > 0 && (
                <div className="flex items-center gap-2 bg-blue-100 text-blue-700 px-3 py-1.5 rounded-md font-medium text-sm">
                  <CheckCircle2 className="h-4 w-4" /> {t('tools.mcp.dialog.selected', { count: localSelectedServers.length })}
                </div>
              )}
            </div>
            <Button
              className="font-medium bg-blue-600 hover:bg-blue-700 text-white shadow-sm px-6"
              // Round-7: onConnectSelected commits localSelectedServers to the
              // parent as a one-shot snapshot, with no later reconciliation.
              // If a catalog connect is still in flight, that snapshot can be
              // stale (missing the app the in-flight connect will add via
              // autoSelect once it succeeds) — and requestClose()'s own guard
              // wouldn't even close the dialog after committing it. Disable
              // the trigger instead of letting it commit early; same signal
              // requestClose already gates on.
              //
              // isSavingCustom is the same hazard reached the other way
              // (#1390): a select-mode save switches back to this tab as soon
              // as it succeeds, so the footer is on screen while the
              // attachability lookup that decides whether to add the new
              // connector is still in flight. Committing there would snapshot
              // the selection one entry short. Not extended to requestClose,
              // which handleSaveResponse itself calls while this flag is still
              // set (the tools-page self-close) — that path must keep working.
              disabled={catalogConnectsInFlight > 0 || isSavingCustom}
              onClick={() => {
                if (onConnectSelected) {
                  onConnectSelected(localSelectedServers);
                }
                requestClose();
              }}
            >
              <Zap className="h-4 w-4 mr-2" /> {t('tools.mcp.dialog.connect')}
            </Button>
          </div>
        )}
      </DialogContent>

      {/* App Details Sub-Dialog */}
      <OfficialMcpSettingsDialog
        open={!!selectedApp}
        onOpenChange={(nextOpen) => {
          // Deliberately NOT gated on catalogConnectsInFlight, unlike the
          // parent dialog's requestClose (round-8 N5): closing this per-app
          // sub-dialog mid-connect is tolerated by design — in-flight state
          // is tracked per app id, completion clears selectedApp only if it
          // still points at the same app, and the cross-app regression
          // tests pin exactly this sequence. Blocking it would trap the
          // user inside the sub-dialog for the full request bound instead.
          if (!nextOpen) {
            connectorEditRequestRef.current += 1
            setSelectedApp(null)
          }
        }}
        app={selectedApp}
        isGloballyConnected={selectedApp ? isAppConnected(selectedApp) : false}
        canConfigure={selectedApp ? canConfigure(selectedApp) : false}
        builderGmail={builderGmail}
        isConnecting={!!selectedApp && loadingApps.has(selectedApp.id)}
        onSuccess={() => {
          if (onSuccess) onSuccess();
          loadApps();
        }}
        onDisconnect={(disconnectedApp) => {
          // Dropping my credentials must not edit the shared agent or commit
          // unrelated pending choices. The team overlay can still be loading.
          if (teamAgent && !disconnectedApp.is_custom && disconnectedApp.shared !== false) return
          setLocalSelectedServers(prev => {
            const newSelection = prev.filter(name =>
              name.toLowerCase() !== disconnectedApp.name.toLowerCase() &&
              name.toLowerCase() !== disconnectedApp.id.toLowerCase()
            );
            // Use setTimeout to move the parent state update out of the render cycle
            // This prevents React "setState in render" warning and potential crashes
            if (onConnectSelected) {
              setTimeout(() => onConnectSelected(newSelection), 0);
            }
            return newSelection;
          });
        }}
        onConnectStart={(appToConnect) => handleConnectApp(appToConnect, isSelectMode)}
        onManageKey={(appToManage) => {
          setSelectedApp(null);
          openKeyConnect(appToManage);
        }}
        onPickerOpenChange={setIsGooglePickerOpen}
        onConfigure={(appToConfigure) => {
          if (!appToConfigure.is_custom || !Number.isInteger(appToConfigure.server_id)) {
            return
          }
          if (appToConfigure.transport === "custom_api") {
            void openCustomApiEditor(appToConfigure.server_id as number)
          } else {
            void openMcpServerEditor(appToConfigure.server_id as number)
          }
        }}
      />
    </Dialog>

    {/* Key-based (non-oauth) connect: only the required secret(s) are editable. */}
    <Dialog open={!!connectingKeyApp} onOpenChange={(o) => { if (!o && !isConnectingKey) setConnectingKeyApp(null) }}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            {connectingKeyApp?.icon && (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={connectingKeyApp?.icon} alt="" className="h-5 w-5" />
            )}
            {t('tools.mcp.dialog.connect')} {connectingKeyApp?.name}
          </DialogTitle>
        </DialogHeader>
        <div className="space-y-4 py-2">
          {/* Source selector: only show options that are actually usable. */}
          <RadioGroup
            value={keyEnvSource}
            onValueChange={(v) => setKeyEnvSource(v as "own" | "shared" | "platform")}
          >
            <div className="flex items-center space-x-2">
              <RadioGroupItem value="own" id="env-source-own" />
              <Label htmlFor="env-source-own" className="font-normal cursor-pointer">
                {t('tools.mcp.dialog.envSource.own')}
              </Label>
            </div>
            {connectingKeyApp?.shared_env_available && (
              <div className="flex items-center space-x-2">
                <RadioGroupItem value="shared" id="env-source-shared" />
                <Label htmlFor="env-source-shared" className="font-normal cursor-pointer">
                  {t('tools.mcp.dialog.envSource.shared')}
                </Label>
              </div>
            )}
            {connectingKeyApp?.platform_env_available && (
              <div className="flex items-center space-x-2">
                <RadioGroupItem value="platform" id="env-source-platform" />
                <Label htmlFor="env-source-platform" className="font-normal cursor-pointer">
                  {t('tools.mcp.dialog.envSource.platform')}
                </Label>
              </div>
            )}
          </RadioGroup>

          {keyEnvSource === "own" && (
            <>
              {(connectingKeyApp?.launch_config?.required_env || []).map((k) => (
                <div key={k} className="space-y-1.5">
                  <Label htmlFor={`key-${k}`}>{k}</Label>
                  <Input
                    id={`key-${k}`}
                    type="password"
                    autoComplete="off"
                    value={keyEnvValues[k] || ""}
                    onFocus={(e) => {
                      // Select the mask so typing replaces it, but clicking/tabbing away
                      // keeps it — submitting the mask unchanged preserves the stored key.
                      if (keyEnvValues[k] === MASKED_SECRET_VALUE) {
                        e.currentTarget.select()
                      }
                    }}
                    onChange={(e) => setKeyEnvValues(prev => ({ ...prev, [k]: e.target.value }))}
                  />
                </div>
              ))}
              <p className="text-xs text-slate-500">{t('tools.mcp.dialog.apiKeyOptionalHint')}</p>
            </>
          )}
          {ownershipRadio}
        </div>
        <div className="flex justify-end gap-2">
          <Button variant="outline" onClick={() => setConnectingKeyApp(null)} disabled={isConnectingKey}>
            {t('common.cancel')}
          </Button>
          <Button onClick={() => submitKeyConnect(isSelectMode)} disabled={isConnectingKey}>
            {isConnectingKey ? t('tools.mcp.dialog.connecting') : t('tools.mcp.dialog.connect')}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
    {accountDialog}
    </>
  )
}
