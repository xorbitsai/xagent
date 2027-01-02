import type { ComponentType, ReactNode } from "react"

// Embedding distributions may replace default implementation modules during frontend composition.
// For the Home extension module (`home-page-extension.tsx`), `HomePageExtension` is the
// required export; `homeGetStartedDestinationOverrides` is OPTIONAL — a replacement module
// that omits it still builds and falls back to all canonical defaults (see page.tsx, which
// reads it through the module namespace rather than a static named import). A replacement
// module that omits the optional export will produce a benign webpack "Attempted import
// error" WARNING at compile time (not an error), so distributions with warnings-as-errors
// gates should expect it.
export type HomePageExtensionComponent = ComponentType

/**
 * Per-key override for the "Get started" card destinations on the home page.
 * Each key is resolved independently with three-state semantics:
 * - `undefined` (key omitted, or the whole `homeGetStartedDestinationOverrides`
 *   export is missing from a replacement module): the canonical OSS default
 *   destination is used. For `video`, the canonical OSS default is itself
 *   `null` — the card plays its inline tutorial video without linking out.
 * - `null` (or a non-string / blank value): the card renders as a
 *   non-interactive card — no anchor, no tab stop, no pointer cursor, and no
 *   link-only hover styling. A `video` card still autoplays its inline video
 *   in this state; only the link wrapper is affected.
 * - a string that is non-empty after trimming: used as the destination
 *   verbatim, including any surrounding whitespace, which is deliberately
 *   not trimmed from the emitted href.
 */
export interface HomeGetStartedDestinationOverrides {
  video?: string | null
  docs?: string | null
  guides?: string | null
  whatsNew?: string | null
}

// The page guarantees a stable Provider lifetime and agentId join key.
// The paired replacement implementation owns data loading, sharing, and invalidation.
export interface BuildAgentCardExtensionProps {
  // Stable key for joining Provider-owned page data to an Agent card.
  agentId: number
}

export interface BuildPageExtensionProviderProps {
  children: ReactNode
}

export type BuildPageExtensionProviderComponent =
  ComponentType<BuildPageExtensionProviderProps>

export type BuildAgentCardExtensionComponent =
  ComponentType<BuildAgentCardExtensionProps>

/** What an avatar is drawn from. `agentId` names the Agent a persona stands
 * for, when it stands for one: a distribution that lets people style an
 * Agent's avatar looks the style up by it. The OSS avatar does not read it. */
export interface AvatarPersona {
  name: string
  avatar?: string | null
  agentId?: number | null
}

/** An avatar's own color as an [r, g, b] triple, each 0-255. */
export type AvatarAccentColor = readonly [number, number, number]

export interface AgentBuilderSettingsExtensionOptions {
  /** Undefined when creating an Agent. */
  agentId?: number
  /** True when the Builder can render editable settings. */
  enabled: boolean
  /** True while an Agent save is in progress. */
  saving: boolean
  /** The name as currently typed; an avatar drawn from it changes with it. */
  agentName: string
  /** The Agent's logo image, which is the one thing its avatar can be besides a drawn one. */
  logo: AgentBuilderLogoControls
}

export interface AgentBuilderLogoControls {
  /** Where the current logo can be shown (a chosen file's preview or the saved image), or null. */
  src: string | null
  /** Use this image as the logo; it is uploaded when the Agent is saved. */
  select: (file: File) => void
  /** Clear the logo, saved or just chosen. */
  remove: () => void
}

export interface AgentBuilderSettingsExtension {
  panel?: ReactNode
  /** Replaces the built-in logo upload at the top of the form in every state,
   * read-only and loading included: while `enabled` is false return it with
   * its control disabled instead of leaving it out, or the built-in logo
   * upload would show in its place. A distribution that draws avatars shows
   * the logo and its avatar as one control through it, driving the logo with
   * `logo` from the options. */
  avatarPanel?: ReactNode
  /** Immutable JSON settings to submit. Omit or return an empty object when clean. */
  changes?: Record<string, unknown>
  /** Acknowledge the submitted settings after a successful save. Keep newer edits dirty. */
  markSaved?: (submitted: Record<string, unknown>) => void
}

// Wraps the Deploy dialog's key-based embed snippet. A replacement may render
// `children` alongside alternative embed instructions; the OSS default renders only `children`.
export interface DeployAgentEmbedExtensionProps {
  agentId: number
  // Origin the generated widget script loads from; empty until deployment config loads.
  widgetOrigin: string
  children: ReactNode
}

export type DeployAgentEmbedExtensionComponent =
  ComponentType<DeployAgentEmbedExtensionProps>

// Agent the channel extension acts on; a subset of the chat header's agent.
// The header only renders its action once the agent details have loaded, and
// the Deploy dialog receives the caller's agent, so these are real values.
export interface AgentChannelAgent {
  id: number
  name: string
  description: string
  logo_url: string | null
  status: string
}

// Extra deployment channels (for example chat integrations) offered by the
// agent chat header and the Deploy dialog. One extension may offer several
// channels and identifies each by a key of its own choosing (for example
// "slack"); the host only passes the key through. The OSS default renders
// nothing.
export interface AgentChannelExtensionProps {
  agent: AgentChannelAgent
}

// Opens the Deploy dialog on the channel view for `channel`. The bare form
// stays valid so `onClick={onOpen}` keeps working: the host treats a
// non-string argument, such as a click event, as no key.
export interface AgentChannelOpen {
  (): void
  (channel: string): void
}

// Header action rendered next to Routines.
export interface AgentChannelHeaderActionProps extends AgentChannelExtensionProps {
  onOpen: AgentChannelOpen
}
export type AgentChannelHeaderActionComponent =
  ComponentType<AgentChannelHeaderActionProps>

// Option card(s) rendered first in the Deploy dialog's options grid.
export interface AgentChannelOptionProps extends AgentChannelExtensionProps {
  onOpen: AgentChannelOpen
}
export type AgentChannelOptionComponent = ComponentType<AgentChannelOptionProps>

// Full replacement for the Deploy dialog's `DialogContent` while the channel
// view is active. Contract:
// - render the view for `channel`, the key it was opened with (undefined when
//   opened without one);
// - render its own `DialogContent` (or portal/overlay/content equivalent);
// - include a `DialogTitle` and `DialogDescription`, so Radix does not warn and
//   screen readers get a dialog name;
// - own the back (`onBack`) and close (`onClose`) controls;
// - own any deployment-config error UI it needs: the dialog's default
//   `DeploymentConfigErrorAlert` is not rendered in this view.
export interface AgentChannelViewProps extends AgentChannelExtensionProps {
  channel?: string
  onBack: () => void
  onClose: () => void
}
export type AgentChannelViewComponent = ComponentType<AgentChannelViewProps>

// Deploy dialog views a section outside the dialog can open directly.
// `webhook` has no view of its own: the host opens its routines dialog.
export type AgentDeployView = "options" | "channel" | "embed" | "api" | "share" | "webhook"

// Section rendered inside the agent profile dialog (the phone-sized entry to
// deployment options). `onOpenDeploy` closes the profile and opens `view`;
// for the "channel" view, `channel` names which channel to open.
export interface AgentChannelProfileSectionProps extends AgentChannelExtensionProps {
  onOpenDeploy: (view: AgentDeployView, channel?: string) => void
}
export type AgentChannelProfileSectionComponent =
  ComponentType<AgentChannelProfileSectionProps>

// ---------------------------------------------------------------------------
// Connecting an app from chat (`connect_connector` cards)
//
// The `connector` payload of the interaction and the types below are a
// contract between a host and this frontend; the backend forwards the payload
// as-is and defines no type for it.
//
// The module `lib/connector-connect.ts` is the extension point. It must export
// the functions of `ConnectorConnectExtension` as named exports. The OSS
// default has no host service behind it and answers every call with
// `state: "unavailable"` without calling any endpoint; a distribution that
// provides the service replaces the module. `parseConnectorConnectResult`
// (lib/connector-connect-response.ts) is available to a replacement for
// turning a response body into a `ConnectorConnectResult`.
//
// Saving or skipping makes the host settle the interaction, which continues the
// task through the normal event stream; the card never sends a chat message.
// `taskResumed` says whether the host already queued the task to continue.
// `resumeConnector` queues it again and must be idempotent on the host.
// ---------------------------------------------------------------------------

export type ConnectorConnectState = "pending" | "connected" | "failed" | "skipped" | "unavailable"

export type ConnectorErrorCode =
  | "auth_failed"
  | "unreachable"
  | "timeout"
  | "no_tools"
  | "invalid_field"
  /** The server offers no sign-in this card can use (no OAuth metadata, or no dynamic client registration). */
  | "oauth_unsupported"
  /** The sign-in popup closed but the host finds no usable sign-in for this server. */
  | "oauth_incomplete"

export interface ConnectorToolSummary {
  name: string
  label: string
}

export interface ConnectorConnectResult {
  state: ConnectorConnectState
  errorCode: ConnectorErrorCode | null
  /** Key of the field the error is about; the card ignores one that matches no field. */
  errorField: string | null
  /** Masked tail of the saved secret, e.g. "•••• •••• fdsf". Never a field value. */
  secretMasked: string | null
  scope: string | null
  agentName: string | null
  tools: ConnectorToolSummary[]
  /** Whether the host has queued the task to continue; null when it does not say. */
  taskResumed: boolean | null
}

/** What the user typed to reach their own MCP server (`custom_mcp` cards). */
export type CustomMcpAuth =
  | { type: "none" }
  | { type: "bearer"; token: string }
  | { type: "header"; headerName: string; headerValue: string }

export interface CustomMcpServerInput {
  /** Typed by the user in the card; never taken from the model or a payload. */
  url: string
  auth: CustomMcpAuth
}

/** A tool a custom MCP server lists. `readOnlyHint` is server-declared and untrusted. */
export interface CustomMcpTool {
  name: string
  description: string
  readOnlyHint: boolean
}

export interface CustomMcpTestResult {
  state: "ok" | "failed" | "unavailable"
  errorCode: ConnectorErrorCode | null
  tools: CustomMcpTool[]
}

/** Answer of `startCustomMcpOAuth`: the host's server row the sign-in popup connects. */
export interface CustomMcpOAuthStartResult {
  state: "ok" | "failed" | "unavailable"
  errorCode: ConnectorErrorCode | null
  /** The id the card passes to the OAuth connect endpoint; null unless `state` is `ok`. */
  serverId: number | null
}

export interface ConnectorConnectExtension {
  /** Field values go only in the request body, and are never echoed back. */
  saveConnector(interactionId: string, appId: string, values: Record<string, string>): Promise<ConnectorConnectResult>
  skipConnector(interactionId: string): Promise<ConnectorConnectResult>
  /** The stored state of the interaction, to restore a card after a reload. */
  getConnectorState(interactionId: string): Promise<ConnectorConnectResult>
  resumeConnector(interactionId: string): Promise<ConnectorConnectResult>
  /**
   * Native cards: called after the sign-in popup reports success. The host must
   * check on its own that the connection is usable; the popup is not trusted.
   * A `connected` result settles the interaction like a save does; any other
   * state leaves the card pending.
   */
  completeConnector(interactionId: string): Promise<ConnectorConnectResult>
  /**
   * `custom_mcp` cards: connects to the server with the user's address and
   * credentials and lists its tools. Credentials go only in the request body,
   * are never echoed back, and the host must not store anything yet.
   *
   * The card checks the address only for display; the host must enforce it:
   * https only and no embedded credentials, the same public-network-only,
   * redirect-pinned connection policy as `/api/mcp/test-connection` (on both
   * test and save), no reserved or hop-by-hop header names for `header` auth,
   * and that `interactionId` is a pending `custom_mcp` interaction owned by the
   * caller. The card sends no transport: the host tries `streamable_http`,
   * falls back to `sse`, and must persist the one that worked, so test and
   * save agree. Tool names should be unique and non-blank; the card drops
   * any that are not.
   */
  testCustomMcpServer(interactionId: string, input: CustomMcpServerInput): Promise<CustomMcpTestResult>
  /**
   * `custom_mcp` cards: saves the server with only `allowedTools` enabled. The
   * host re-checks the connection and that the names are tools the server
   * lists; a `connected` result settles the interaction like `saveConnector`.
   *
   * The card promises "only added to <agent>" and "only you can use it": the
   * host MUST save the server private to the caller (never shared with a team
   * or anyone else) and attach it only to the interaction's agent. The checks
   * listed for `testCustomMcpServer` apply here too.
   */
  saveCustomMcpServer(
    interactionId: string, input: CustomMcpServerInput & { allowedTools: string[] },
  ): Promise<ConnectorConnectResult>
  /**
   * `custom_mcp` cards, OAuth: checks that the server at `url` can sign the
   * user in (https only, public addresses only, OAuth metadata with dynamic
   * client registration) and, if so, holds a provisional server for the
   * caller's own sign-in. Nothing is shown in Tools and apps and nothing is
   * added to the agent. The card then opens the popup on
   * `POST /api/mcp/{serverId}/oauth/connect`. The same `interactionId` checks
   * as `testCustomMcpServer` apply.
   *
   * A card holds at most one provisional server. The host must delete it,
   * together with the sign-in grants made for it, when the card is skipped,
   * when it is settled by anything but `saveCustomMcpOAuth` (another auth type
   * saved, the task abandoned or cancelled), and when a later start names a
   * different address; a start for the same address may reuse it. It must also
   * expire one the user walked away from.
   */
  startCustomMcpOAuth(interactionId: string, input: { url: string }): Promise<CustomMcpOAuthStartResult>
  /**
   * `custom_mcp` cards, OAuth: called after the popup closed. `serverId` is the
   * one `startCustomMcpOAuth` answered; the host must refuse any other (it is
   * only a check against a stale card, never the source of the server). The
   * host checks on its own that the caller holds a usable sign-in (the popup is
   * not trusted) and lists the server's tools; `errorCode: "oauth_incomplete"`
   * when there is none. Writes nothing the user could see.
   */
  listCustomMcpOAuthTools(interactionId: string, input: { serverId: number }): Promise<CustomMcpTestResult>
  /**
   * `custom_mcp` cards, OAuth: makes the provisional server `serverId` a normal
   * one with only `allowedTools` enabled, adds it to the interaction's agent
   * and settles the interaction. The server and the sign-in belong to the
   * caller alone; the same promises and `serverId` check as above hold.
   */
  saveCustomMcpOAuth(interactionId: string, input: { serverId: number; allowedTools: string[] }): Promise<ConnectorConnectResult>
}
