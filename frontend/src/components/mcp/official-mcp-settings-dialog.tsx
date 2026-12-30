import React, { useEffect, useRef, useState } from "react"
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog"
import { Button } from "@/components/ui/button"
import { getApiUrl } from "@/lib/utils"
import { Settings, Unlink, Plus, Users, UserMinus, Loader2, RefreshCw, AlertTriangle } from "lucide-react"
import { api, apiRequest } from "@/lib/api-wrapper"
import { toast } from "@/components/ui/sonner"
import { useAuth } from "@/contexts/auth-context"
import { useI18n } from "@/contexts/i18n-context"
import { needsReconnect } from "@/lib/mcp-connection-status"
import { isOAuthSuccessMessage, openOAuthAuthorizationPopup } from "@/lib/oauth-launch"
import {
  classifyTeamReferenceResponse,
  isConnectorWouldBeDeletedRefusal,
  isLegacyConnectorReferenceRefusal,
  type TeamReferenceConflict,
} from "@/lib/team-reference-conflict"
import { TeamReferenceConflictDialog } from "@/components/team/team-reference-conflict-dialog"
import { TeamResourceUsage } from "@/components/team/team-resource-usage"
import type { ConnectorUsageType } from "@/lib/team-resource-usage"

import type { AppIntegration } from "./types"
import { personalCatalogConnection } from "./personal-catalog"
import { GoogleDrivePickerButton } from "./google-drive-picker-button"
import { DeleteWithUnshareDialog, StopSharingDialog } from "./connector-unshare-dialogs"
import { useOAuthAccountStep } from "./oauth-account-dialog"

export type { AppIntegration }

// A sub-dialog stays locked while its request is in flight, so that request
// gets a deadline: the same 30s the picker gives its connect request.
const SUB_DIALOG_REQUEST_TIMEOUT_MS = 30_000

// The one confirmation or list shown over this dialog while a connector is
// being unshared; at most one is open at a time. Each carries the connector it
// was opened for, whose name titles it and which the request is sent for.
type UnshareSubDialog =
  | { kind: "stop"; app: AppIntegration }
  | { kind: "references"; app: AppIntegration; conflict: TeamReferenceConflict }
  // `detachAgentIds` is the list the admin already confirmed, kept so the
  // request that confirms the deletion removes the same agents.
  | { kind: "delete"; app: AppIntegration; detachAgentIds?: number[] }

interface UnshareOptions {
  // Agent ids from a confirmed reference list: asks the server to remove the
  // connector from exactly those agents as part of the unshare.
  detachAgentIds?: number[]
  // Only the delete confirmation sets this: it is the one place that agrees to
  // the connector being deleted.
  allowDelete?: boolean
  // The request was sent from one of the sub-dialogs, which stay disabled
  // until it settles.
  fromSubDialog?: boolean
}

interface OfficialMcpSettingsDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  app: AppIntegration | null
  onSuccess?: () => void
  onDisconnect?: (app: AppIntegration) => void
  isGloballyConnected?: boolean
  // Whether this viewer's Configure route would resolve — a backend fact
  // (list_mcp_apps.can_configure), passed in like isGloballyConnected rather
  // than read off `app`, because the call sites answer it differently: the
  // connector picker reads the listing field, while the Tools page hands this
  // dialog a hand-built entry that carries no listing fields at all. The agent
  // builder's reconnect omits this prop and isGloballyConnected, so Configure
  // stays hidden and the Connect button runs the login. Omitted means "use the
  // connection state", which is exactly the gate this replaced.
  canConfigure?: boolean
  onConnectStart?: (app: AppIntegration) => void
  onConfigure?: (app: AppIntegration) => void
  onManageKey?: (app: AppIntegration) => void
  onPickerOpenChange?: (open: boolean) => void
  // True while the parent-owned connect request for this app is in flight
  // (e.g. a keyless connect fired via onConnectStart). Disables the Connect
  // trigger so rapid double-clicks can't fire overlapping POSTs, and gives
  // the flow its only visible progress state — the catalog card spinner is
  // occluded by this dialog.
  isConnecting?: boolean
  // True only when the agent builder owns this dialog. For the exact
  // google/gmail pair it sends the connect to the builder's dedicated
  // endpoint, and a connected Composio-backed Gmail grant is disconnected by
  // the credential-only route instead of the generic server DELETE (which
  // would remove the association and its definition).
  builderGmail?: boolean
}

export function OfficialMcpSettingsDialog({
  open,
  onOpenChange,
  app,
  onSuccess,
  onDisconnect,
  isGloballyConnected = false,
  canConfigure,
  onConnectStart,
  onConfigure,
  onManageKey,
  onPickerOpenChange,
  isConnecting = false,
  builderGmail = false
}: OfficialMcpSettingsDialogProps) {
  const { inTeam, teamRole } = useAuth()
  const { t } = useI18n()
  const { requestAccount, accountDialog } = useOAuthAccountStep()
  // The confirmation or reference list open over this dialog, if any. Which
  // refusals open which one is decided in handleToggleShare.
  const [subDialog, setSubDialog] = useState<UnshareSubDialog | null>(null)
  // Mirrors the latest render for callbacks whose closure outlives the render
  // that started them: the OAuth popup poll and the unshare response below.
  const liveRef = useRef({ open, appId: app?.id, serverId: app?.server_id })
  liveRef.current = { open, appId: app?.id, serverId: app?.server_id }
  // Numbers the unshare requests. Each unshare request takes the next number,
  // and so does closing this dialog or moving it to another connector, so only
  // the latest unshare request sent since the dialog last opened on its
  // connector still holds the current number.
  const shareRequestRef = useRef(0)
  // True while a request sent from a sub-dialog is in flight.
  const [detaching, setDetaching] = useState(false)
  // Part of the usage list's key: raising it makes the list request again.
  const [usageVersion, setUsageVersion] = useState(0)

  // Closing this dialog or moving it to another connector supersedes every
  // unshare request still in flight and drops a sub-dialog that is still
  // showing, so neither reappears for a later opening.
  useEffect(() => {
    shareRequestRef.current += 1
    setSubDialog(null)
    setDetaching(false)
  }, [open, app?.id, app?.server_id])

  // Only reached without onConnectStart (the Tools page and the agent
  // builder's reconnect): a provider hosted
  // on the customer's own account needs the account label before the popup.
  const requestAppAccount = (appToConnect: AppIntegration, retry = false) => {
    if (!appToConnect.oauth_account_input) return
    requestAccount(
      {
        key: appToConnect.id,
        name: appToConnect.name,
        icon: appToConnect.icon,
        input: appToConnect.oauth_account_input,
        onSubmit: (account) => handleConnectApp(appToConnect, account),
      },
      { retry },
    )
  }

  const handleConnectApp = (appToConnect: AppIntegration, account?: string) => {
    if (appToConnect.is_custom && onConnectStart) {
      onConnectStart(appToConnect);
      return;
    } else if (!appToConnect.is_custom && onConnectStart) {
      // If we provided onConnectStart for official apps, we might still want to call it
      // But in our case we want to fall through to OAuth if it's official
      // Let's just say if it's not custom, we only call onConnectStart if we explicitly want to bypass OAuth
      // Actually, existing code:
      if (onConnectStart && !appToConnect.is_custom) {
        onConnectStart(appToConnect);
        return;
      }
    }

    if (appToConnect.oauth_account_input && account === undefined) {
      requestAppAccount(appToConnect)
      return
    }

    const provider = appToConnect.provider || "linkedin"

    // Open OAuth in a popup window to handle the callback smoothly
    const width = 600;
    const height = 700;
    const left = window.screenX + (window.outerWidth - width) / 2;
    const top = window.screenY + (window.outerHeight - height) / 2;

    const popup = openOAuthAuthorizationPopup({
      provider, appId: appToConnect.id, account,
      builderGmail: builderGmail && provider === "google" && appToConnect.id === "gmail",
      name: `${provider} OAuth`,
      features: `width=${width},height=${height},left=${left},top=${top},scrollbars=yes`,
    });
    if (!popup) {
      toast.error("Popup blocked. Please allow popups for this site to connect.");
      return;
    }

    // Listen for the postMessage from the popup
    const handleMessage = (event: MessageEvent) => {
      if (isOAuthSuccessMessage(event, popup, appToConnect.id)) {
        window.removeEventListener('message', handleMessage)
        // Stop the closed-popup poll too, so a popup that closes itself after
        // success is not read as a failed attempt below.
        clearInterval(checkPopup)

        if (onSuccess) onSuccess();
        onOpenChange(false);
      }
    };

    window.addEventListener('message', handleMessage);

    // Fallback: check if popup was closed without success message
    const checkPopup = setInterval(() => {
      if (popup?.closed) {
        clearInterval(checkPopup);
        window.removeEventListener('message', handleMessage);
        // Closed without connecting: the server's own error page, if any,
        // was shown in the popup, so offer the account step again. The Tools
        // page keeps this dialog mounted, so only reopen while it is still
        // open for the same app.
        if (
          account !== undefined &&
          liveRef.current.open &&
          liveRef.current.appId === appToConnect.id
        ) {
          requestAppAccount(appToConnect, true)
        }
      }
    }, 500);
  }

  // Toggle team-sharing for the connector. server_id is the numeric connector
  // id. Unshare is offered to whoever the backend says may stop sharing (see
  // canUnshare below); the owner's button sends it directly, anyone else's
  // first asks for confirmation. The response decides what opens next.
  // A reference list or delete confirmation is opened only for the latest
  // unshare request: its number must still be current, so no later request was
  // sent and the dialog was not closed or moved to another connector meanwhile.
  // The open/connector check covers a response that arrives after the render
  // that closes or moves the dialog but before the effect above takes a new
  // number.
  // A request sent from a sub-dialog has a deadline; when it passes the
  // sub-dialog unlocks and says the outcome is unknown. A success, or an
  // unshare answered 404, always shows its toast and refreshes the list, but
  // closes this dialog and the sub-dialog only while they are still showing the
  // connector it was sent for.
  // The body states allow_delete: false whenever the button was shown on the
  // backend's own can_unshare answer, so a backend that cannot honour the field
  // refuses the request instead of deleting without the confirmation. A button
  // shown on the fallback rule sends what it always sent.
  // The usage list is requested again after a reference list, or after a
  // request carrying agent ids that did not succeed, since it may be out of date.
  const handleToggleShare = async (
    appToShare: AppIntegration,
    share: boolean,
    { detachAgentIds, allowDelete = false, fromSubDialog = false }: UnshareOptions = {},
  ) => {
    if (!Number.isInteger(appToShare.server_id)) return
    const request = share ? null : ++shareRequestRef.current
    const type = appToShare.transport === "custom_api" ? "custom_api" : "mcp"
    const action = share ? "share" : "unshare"
    const isOwner = appToShare.is_owner === true
    let usageMayBeStale = detachAgentIds !== undefined
    const signal = fromSubDialog ? AbortSignal.timeout(SUB_DIALOG_REQUEST_TIMEOUT_MS) : undefined
    // Whether the dialog is open on the connector this request was sent for.
    const isShowing = () =>
      liveRef.current.open &&
      liveRef.current.appId === appToShare.id &&
      liveRef.current.serverId === appToShare.server_id
    if (fromSubDialog) setDetaching(true)
    try {
      const url = `${getApiUrl()}/api/connectors/${type}/${appToShare.server_id}/${action}`
      const stated = !share && appToShare.can_unshare === true
      const body =
        stated || detachAgentIds || allowDelete
          ? {
              ...(stated || allowDelete ? { allow_delete: allowDelete } : {}),
              ...(detachAgentIds ? { detach_agent_ids: detachAgentIds } : {}),
            }
          : null
      const response = body
        ? await api.post(url, body, { signal })
        : await apiRequest(url, { method: "POST", signal })
      if (response.ok || (!share && response.status === 404)) {
        usageMayBeStale = false
        toast.success(
          share
            ? t('tools.mcp.sharing.shared')
            : response.ok
              ? t(isOwner ? 'tools.mcp.sharing.private' : 'tools.mcp.sharing.stop.success')
              : t('tools.mcp.sharing.stop.alreadyStopped'),
        )
        if (onSuccess) onSuccess()
        // A late answer must not close the dialog of another connector.
        if (isShowing()) {
          setSubDialog(null)
          onOpenChange(false)
        }
      } else if (!share) {
        const responseBody = await response.json().catch(() => null)
        // A body cut off by the deadline is not a refusal.
        signal?.throwIfAborted()
        const classified = classifyTeamReferenceResponse(response.status, responseBody)
        const isCurrent = () => request === shareRequestRef.current && isShowing()
        if (classified.kind === "references") {
          if (isCurrent()) {
            setSubDialog({ kind: "references", app: appToShare, conflict: classified })
            usageMayBeStale = true
          }
        } else if (isConnectorWouldBeDeletedRefusal(response.status, responseBody)) {
          if (isCurrent()) setSubDialog({ kind: "delete", app: appToShare, detachAgentIds })
        } else if (isLegacyConnectorReferenceRefusal(response.status, responseBody)) {
          toast.error(t('tools.mcp.sharing.stillUsedByAgent'))
        } else if (response.status === 403) {
          toast.error(t(isOwner ? 'tools.mcp.sharing.onlyAdminMakePersonal' : 'tools.mcp.sharing.stop.adminsOnly'))
        } else {
          toast.error(t('tools.mcp.alerts.saveFailed'))
        }
      } else if (response.status === 403) {
        toast.error(t('tools.mcp.sharing.onlyOwnerOrAdmin'))
      } else {
        toast.error(t('tools.mcp.alerts.saveFailed'))
      }
    } catch (error) {
      console.error("Failed to toggle connector sharing:", error)
      // Giving up on the answer does not undo what the server may have done.
      // Trying again is safe: a share that did stop answers 404.
      toast.error(t(signal?.aborted ? 'tools.mcp.sharing.stop.timedOut' : 'tools.mcp.alerts.saveFailed'))
    } finally {
      // A superseded request changes nothing here: closing or moving the dialog
      // already cleared the flag, and the usage list now on screen belongs to
      // the reopened dialog or to the newer request.
      if (request === shareRequestRef.current) {
        if (fromSubDialog) setDetaching(false)
        if (usageMayBeStale) setUsageVersion((version) => version + 1)
      }
    }
  }

  const handleDisconnectApp = async (appToDisconnect: any) => {
    try {
      const serverId = appToDisconnect.server_id || appToDisconnect.id; // Use server_id if available
      const isCustomApi = appToDisconnect.transport === 'custom_api';
      // The builder's Gmail row is an ordinary Composio grant, not a
      // connector to delete: the generic server DELETE would take the
      // association and its definition with it. Drop only that credential,
      // and only when the listing says the exact connected Gmail grant is
      // Composio-backed; a native credential keeps the existing path.
      const builderGmailCredential = builderGmail
        && !appToDisconnect.is_custom
        && appToDisconnect.provider === "google"
        && appToDisconnect.id === "gmail"
        && appToDisconnect.connected_credential_backend === "composio";

      const url = builderGmailCredential
        ? `${getApiUrl()}/api/mcp/apps/gmail/builder-credential`
        : isCustomApi
          ? `${getApiUrl()}/api/custom-apis/${serverId}`
          : `${getApiUrl()}/api/mcp/servers/${serverId}`;

      const response = await apiRequest(url, {
        method: 'DELETE',
      });

      if (response.ok) {
        if (appToDisconnect.is_custom) {
          toast.success(t('tools.mcp.dialog.deleteSuccess', { name: appToDisconnect.name }))
        } else {
          toast.success(t('tools.mcp.dialog.disconnectSuccess', { name: appToDisconnect.name }))
        }
        if (onDisconnect) onDisconnect(appToDisconnect)
        if (onSuccess) onSuccess()
        onOpenChange(false)
      } else {
        if (appToDisconnect.is_custom) {
          toast.error(t('tools.mcp.dialog.deleteFailed', { name: appToDisconnect.name }))
        } else {
          toast.error(t('tools.mcp.dialog.disconnectFailed', { name: appToDisconnect.name }))
        }
      }
    } catch (error) {
      console.error("Failed to disconnect app:", error)
      toast.error(t('tools.mcp.dialog.errorDisconnecting', { name: appToDisconnect.name }))
    }
  }

  if (!app) return null;

  // configurable answers "would the edit route resolve for this viewer",
  // independent of connection state: a connector whose tokens arrive through a
  // deployment-installed resolver hook is never "connected" for its own
  // creator, yet its owner holds the association the edit routes require.
  // The `??` fallback exists only for the callers that omit the prop entirely
  // (the Tools page's hand-built entry and the agent builder's reconnect) and
  // reproduces the pre-field gate.
  const configurable = Boolean(canConfigure ?? isGloballyConnected)
  const isKeyBased = app.auth_type === "api_key"
  // Keyless apps have no key and no editable config — once connected,
  // disconnect is the only sensible action.
  const isKeyless = app.auth_type === "keyless"
  // A team link by itself never grants edit or delete rights. Stopping
  // sharing has its own check below.
  const isNonOwnedTeamTool = Boolean(app.shared) && app.is_owner === false
  // A member may disconnect their own catalog association without editing
  // the definition or removing the team's link.
  const canDisconnectPersonal = personalCatalogConnection(app)?.needs_config === false
  // Whether to offer stopping the team's sharing. The backend states it per
  // viewer (can_unshare); a backend that does not state it, or states it as
  // anything but a boolean, falls back to the rule this dialog applied before
  // the field existed: the owner, when a team admin.
  const statedCanUnshare = typeof app.can_unshare === "boolean" ? app.can_unshare : undefined
  const canUnshare =
    app.shared === true &&
    (statedCanUnshare ?? (app.is_owner === true && teamRole === "admin"))
  // The owner's button sends the unshare at once. Anyone else is stopping a
  // connector somebody else shared, so their button asks first.
  const isOwner = app.is_owner === true
  const usageConnectorType: ConnectorUsageType =
    app.transport === "custom_api" ? "custom_api" : "mcp"
  // A builtin OAuth row whose grant needs a reconnect (#2931). Connect and
  // Configure keep their own gates and both already re-run the app's login;
  // only their label changes, so the action reads as what it does.
  const reconnectNeeded = app.auth_type === "builtin_oauth" && needsReconnect(app)
  const reconnectButtonContent = <><RefreshCw className="h-4 w-4 mr-2" /> {t('tools.mcp.dialog.reconnect')}</>

  return (
    <>
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md text-center p-0 max-h-[85vh] overflow-y-auto bg-white shadow-xl">
        <div className="relative pt-12 pb-8 px-8 flex flex-col items-center">
          <div className="absolute top-0 left-0 w-full h-24 bg-gradient-to-b from-slate-50 to-white -z-10" />

          <div className="h-20 w-20 bg-white rounded-2xl shadow-sm border border-slate-100 flex items-center justify-center mb-6 overflow-hidden relative group">
            {app.icon ? (
              <img
                src={app.icon}
                alt={`${app.name} logo`}
                className="w-12 h-12 object-contain group-hover:scale-110 transition-transform duration-300"
                onError={(e) => {
                  (e.target as HTMLImageElement).src = `https://ui-avatars.com/api/?name=${encodeURIComponent(app.name)}&background=random&color=fff&size=128`
                }}
              />
            ) : (
              <div className="w-12 h-12 flex items-center justify-center bg-blue-50 text-blue-600 rounded-xl font-bold text-2xl shrink-0">
                {app.name.charAt(0).toUpperCase()}
              </div>
            )}
          </div>

          <DialogTitle className="text-2xl font-bold text-slate-900 mb-3 tracking-tight">
            {app.name}
          </DialogTitle>

          {isGloballyConnected && app.connected_account && (
            <div className="mb-4 inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-50 border border-blue-100 text-blue-700 text-sm font-medium">
              <span className="w-2 h-2 rounded-full bg-blue-500 animate-pulse"></span>
              {app.connected_account}
            </div>
          )}

          {reconnectNeeded && (
            <div role="status" className="mb-4 flex w-full items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-left text-sm text-amber-800">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{t('tools.mcp.dialog.reconnectNotice', { name: app.name })}</span>
            </div>
          )}

          {/* The ownership badge reports team-sharing status, which is not a
              credential fact, so it does not gate on isGloballyConnected.
              Number.isInteger(app.server_id) requires the entry to have a
              sharing identity at all; without it an entry with no connector id
              would render "Private" from a shared field nobody set.
              typeof app.shared === "boolean" holds for a well-formed answer
              from the sharing route -- the picker's merge and the Tools page's
              own lookup both only ever write the sanitized sharing fields -- or for a
              shared field the /api/mcp/apps listing itself chose to supply
              (sanitizeAppIntegrations does not strip unknown fields).
              Number.isInteger(app.server_id) is what keeps that second case
              from rendering a badge on an entry with no sharing identity at
              all. The button gate below (isNonOwnedTeamTool) deliberately
              keeps reading app.shared for truthiness rather than matching
              this boolean check -- that gate only needs to know whether
              sharing is active at all, not whether the field is well-formed,
              so the mismatch with this badge condition is intentional. */}
          {inTeam && Number.isInteger(app.server_id) && typeof app.shared === "boolean" && (
            <div className={`mb-4 inline-flex items-center px-3 py-1 rounded-full text-sm font-medium border ${app.shared ? 'bg-blue-50 border-blue-100 text-blue-700' : 'bg-slate-50 border-slate-200 text-slate-600'}`}>
              {!app.shared
                ? t('tools.mcp.sharing.private')
                : app.is_owner
                  ? t('tools.mcp.sharing.shared')
                  : t('tools.mcp.sharing.teamTool')}
              {app.needs_config && ` · ${t('tools.mcp.sharing.needsConfig')}`}
            </div>
          )}

          {/* Only a connector already shared with the viewer's team has a
              usage list; a personal one has none and is never requested. */}
          {inTeam && Number.isInteger(app.server_id) && app.shared === true && (
            <div className="mb-4 w-full max-w-sm">
              <TeamResourceUsage
                key={`${usageConnectorType}:${app.server_id}:${usageVersion}`}
                source={{
                  kind: "connector",
                  connectorType: usageConnectorType,
                  connectorId: app.server_id as number,
                }}
              />
            </div>
          )}

          <p className="text-slate-500 mb-8 max-w-sm leading-relaxed">
            {app.description}
          </p>

          <div className="flex flex-col items-center justify-center gap-3 w-full">
            {/* The Picker authorizes with the grant's token, which a reconnect-needed grant no longer has. */}
            {isGloballyConnected && !isNonOwnedTeamTool && !reconnectNeeded && app.id === "google-drive" && app.picker_configured !== false && (
              <GoogleDrivePickerButton
                connectedAccount={app.connected_account}
                // Radix's modal focus trap/pointer lock can interfere with
                // Picker's iframe, which is mounted outside DialogContent.
                // Close this settings dialog before the browser Picker opens.
                onBeforeOpen={() => onOpenChange(false)}
                onPickerOpenChange={onPickerOpenChange}
              />
            )}
            {!isGloballyConnected &&
              app.is_custom &&
              app.auth_type === "mcp_oauth" &&
              app.url_host && (
                <p className="text-sm text-slate-500 max-w-sm">
                  {t('tools.mcp.memberOAuth.destination', { host: app.url_host })}
                </p>
              )}
            {!isGloballyConnected && (
              <Button
                className="w-full max-w-[200px] rounded-full h-11 font-medium bg-blue-600 text-white hover:bg-blue-700"
                onClick={() => handleConnectApp(app)}
                disabled={isConnecting}
              >
                {isConnecting ? (
                  <><Loader2 className="h-4 w-4 mr-2 animate-spin" /> {t('tools.mcp.dialog.connecting')}</>
                ) : reconnectNeeded ? (
                  reconnectButtonContent
                ) : (
                  <><Plus className="h-4 w-4 mr-2" /> {t('tools.mcp.dialog.connect')}</>
                )}
              </Button>
            )}

            {/* Configure / manage-my-key: gated on configurable, not on
                isGloballyConnected. It is the one button here whose
                availability answers a different question than the two below —
                "does the edit route resolve for this viewer" rather than "is
                this entry connected". */}
            {configurable && !isNonOwnedTeamTool && !isKeyless && (
              <Button
                className="w-full max-w-[200px] rounded-full h-11 font-medium bg-slate-900 text-white hover:bg-slate-800"
                onClick={() => {
                  // Key-based apps: users only manage their own key, never the
                  // shared server config. Route to the key dialog, not the form.
                  if (isKeyBased && onManageKey) {
                    onManageKey(app);
                  } else if (app.is_custom && onConfigure) {
                    onConfigure(app);
                  } else {
                    handleConnectApp(app);
                  }
                }}
              >
                {reconnectNeeded ? (
                  reconnectButtonContent
                ) : (
                  <>
                    <Settings className="h-4 w-4 mr-2" />
                    {isKeyBased ? t('tools.mcp.dialog.manageKey') : t('tools.mcp.dialog.configure')}
                  </>
                )}
              </Button>
            )}
            {/* "Make team": the owner can make a personal connector a team
                one. Unlike Configure, this route lives entirely in the overlay
                layer, whose precondition upstream cannot answer, so it keeps
                reading isGloballyConnected. */}
            {isGloballyConnected && inTeam && Number.isInteger(app.server_id) && !isNonOwnedTeamTool && !app.shared && (
              <Button
                variant="outline"
                className="w-full max-w-[200px] rounded-full h-11 font-medium"
                onClick={() => handleToggleShare(app, true)}
              >
                <Users className="h-4 w-4 mr-2" /> {t('tools.mcp.sharing.share')}
              </Button>
            )}
            {/* Stop sharing, offered to whoever canUnshare allows. The owner
                sees "Make personal" and keeps today's gate, including the
                connection check. Anyone else sees "Stop sharing with team",
                which asks first, and needs no connection of their own: the
                backend does not look at it, and a team connector the viewer
                has not signed in to is still theirs to stop sharing. */}
            {inTeam && Number.isInteger(app.server_id) && canUnshare && (isOwner ? isGloballyConnected : true) && (
              <Button
                variant="outline"
                className="w-full max-w-[200px] rounded-full h-11 font-medium"
                onClick={() =>
                  isOwner
                    ? handleToggleShare(app, false)
                    : setSubDialog({ kind: "stop", app })
                }
              >
                <UserMinus className="h-4 w-4 mr-2" /> {isOwner ? t('tools.mcp.sharing.unshare') : t('tools.mcp.sharing.stop.action')}
              </Button>
            )}
            {isGloballyConnected && inTeam && Number.isInteger(app.server_id) && !isNonOwnedTeamTool && !app.shared && (
              <p className="max-w-xs text-xs text-slate-500">
                {t('teamReferences.shareHint')}
              </p>
            )}
            {/* Disconnect deletes the row outright (DELETE .../servers/{id} or
                .../custom-apis/{id}), so it is meaningful even with zero
                grants — unlike Configure it keeps its own is_connected-based
                door, which is a separate, pre-existing gate mismatch tracked
                on its own and not addressed here. */}
            {isGloballyConnected && (!isNonOwnedTeamTool || canDisconnectPersonal) && (
              <Button
                variant="outline"
                className="w-full max-w-[200px] rounded-full h-11 font-medium text-red-600 hover:text-red-700 hover:bg-red-50 border-red-200"
                onClick={() => handleDisconnectApp(app)}
              >
                <Unlink className="h-4 w-4 mr-2" /> {(app.is_custom && !isKeyBased) ? t('tools.mcp.dialog.deleteService') : t('tools.mcp.dialog.disconnect')}
              </Button>
            )}
          </div>
        </div>
      </DialogContent>
    </Dialog>
    {accountDialog}
    <StopSharingDialog
      connectorName={subDialog?.kind === "stop" ? subDialog.app.name : null}
      isSubmitting={detaching}
      onCancel={() => setSubDialog(null)}
      onConfirm={() => {
        if (subDialog?.kind === "stop") {
          void handleToggleShare(subDialog.app, false, { fromSubDialog: true })
        }
      }}
    />
    <TeamReferenceConflictDialog
      conflict={subDialog?.kind === "references" ? subDialog.conflict : null}
      resourceKind="connector"
      resourceName={subDialog?.kind === "references" ? subDialog.app.name : ""}
      variant={subDialog?.kind === "references" && !subDialog.app.is_owner ? "stop" : "personal"}
      isSubmitting={detaching}
      onOpenChange={(next) => {
        if (!next) setSubDialog(null)
      }}
      onConfirmDetach={(agentIds) => {
        // Sent for the connector the list was refused for, which the guard in
        // handleToggleShare compares with the connector now showing.
        if (subDialog?.kind === "references") {
          void handleToggleShare(subDialog.app, false, {
            detachAgentIds: agentIds,
            fromSubDialog: true,
          })
        }
      }}
    />
    <DeleteWithUnshareDialog
      connectorName={subDialog?.kind === "delete" ? subDialog.app.name : null}
      isSubmitting={detaching}
      onCancel={() => setSubDialog(null)}
      onConfirm={() => {
        if (subDialog?.kind === "delete") {
          void handleToggleShare(subDialog.app, false, {
            detachAgentIds: subDialog.detachAgentIds,
            allowDelete: true,
            fromSubDialog: true,
          })
        }
      }}
    />
    </>
  )
}
