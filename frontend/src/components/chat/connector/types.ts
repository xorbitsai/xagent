import { isJsonRecord } from "@/lib/api-wrapper"
import type { OAuthAccountInput } from "@/lib/oauth-account"

export interface ConnectorLogoData {
  mark: string
  bg: string
  fg: string
  icon_url?: string | null
}

export type ConnectorRoute = "native" | "mcp" | "api" | "custom_mcp"

export interface ConnectorField {
  key: string
  label: string
  placeholder?: string
  secret?: boolean
}

/**
 * The `connector` object of a `connect_connector` interaction (display data
 * only). Its shape is a contract between the host and this frontend, not a
 * backend type: the backend forwards it as-is.
 */
export interface ConnectorInfo {
  /** The interaction item's `interaction_id`, which the host endpoints key on. */
  interaction_id: string
  app_id: string
  name: string
  logo: ConnectorLogoData
  route: ConnectorRoute
  what: string
  key_label: string
  how: string[]
  fields: ConnectorField[]
  probe?: { checks: string[]; found: Exclude<ConnectorRoute, "custom_mcp"> }
  agent_name?: string | null
  /**
   * Route `native` only: what the in-card sign-in needs. The popup runs the
   * same builtin OAuth login as Tools and apps, scoped to `app_id`.
   */
  provider?: string
  /** Button text, e.g. "Sign in with Google". */
  sign_in_label?: string
  /** Set when the provider needs the customer's account label first (Zendesk). */
  oauth_account_input?: OAuthAccountInput
}

/** `metadata.result_card` of an assistant message with `display: "result_card"`. */
export interface ResultCardData {
  title: string
  source: { name: string; logo: ConnectorLogoData }
  items: string[]
  footnote?: string | null
  created_at?: string | null
}

const MAX_CUSTOM_NAME = 60
const text = (v: unknown): string => (typeof v === "string" ? v : "")
const strings = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : []

// Logo data comes from a host payload, so only plain colour values and image
// URLs are accepted; anything else falls back to the default colour or the
// letter mark.
const HEX_COLOR = /^#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/
const FUNCTIONAL_COLOR = /^(?:rgb|rgba|hsl|hsla)\([0-9\s,.%/-]+\)$/i
const NAMED_COLOR = /^[a-zA-Z]{3,20}$/
const DATA_IMAGE = /^data:image\/[a-z0-9.+-]+[;,]/i

export function safeColor(value: unknown, fallback: string): string {
  const color = typeof value === "string" ? value.trim() : ""
  return HEX_COLOR.test(color) || FUNCTIONAL_COLOR.test(color) || NAMED_COLOR.test(color) ? color : fallback
}

export function safeIconUrl(value: unknown): string | null {
  if (typeof value !== "string") return null
  if (DATA_IMAGE.test(value)) return value
  try {
    return new URL(value).protocol === "https:" ? value : null
  } catch {
    return null
  }
}

function logo(v: unknown): ConnectorLogoData {
  const l = isJsonRecord(v) ? v : {}
  return {
    mark: text(l.mark) || "•",
    bg: safeColor(l.bg, "#3D3D46"),
    fg: safeColor(l.fg, "#fff"),
    icon_url: safeIconUrl(l.icon_url),
  }
}

/**
 * Defensive parse of untrusted wire data; null when unusable. The interaction
 * id is the `interaction_id` of the interaction item itself (`interactionId`),
 * not a field of `connector`. A card with no id cannot be used, nor can a key card with no fields or a native card with no provider or app.
 */
export function parseConnectorInfo(raw: unknown, interactionId: string | undefined): ConnectorInfo | null {
  if (!isJsonRecord(raw) || !interactionId || !text(raw.name)) return null
  const route: ConnectorRoute =
    raw.route === "native" || raw.route === "api" || raw.route === "custom_mcp" ? raw.route : "mcp"
  const custom = route === "custom_mcp"
  const probe = isJsonRecord(raw.probe) ? raw.probe : null
  const fields: ConnectorField[] = Array.isArray(raw.fields)
    ? raw.fields.flatMap((f) =>
        isJsonRecord(f) && text(f.key)
          ? [{ key: text(f.key), label: text(f.label) || text(f.key), placeholder: text(f.placeholder), secret: f.secret === true }]
          : [],
      )
    : []
  // A native card signs in through a popup instead of taking fields.
  const provider = text(raw.provider)
  // A custom MCP card takes no host-provided fields or address: the user types the server address.
  if (route === "native" ? !provider || !text(raw.app_id) : !custom && fields.length === 0) return null
  const accountRaw = isJsonRecord(raw.oauth_account_input) ? raw.oauth_account_input : null
  const oauth_account_input: OAuthAccountInput | undefined =
    route === "native" && accountRaw && text(accountRaw.label) && text(accountRaw.suffix)
      ? { label: text(accountRaw.label), placeholder: text(accountRaw.placeholder), help: text(accountRaw.help), suffix: text(accountRaw.suffix) }
      : undefined
  return {
    interaction_id: interactionId,
    app_id: custom ? "" : text(raw.app_id),
    // For a custom MCP card the name is only what the model called the app.
    name: custom ? text(raw.name).slice(0, MAX_CUSTOM_NAME) : text(raw.name),
    // A model-written icon address is never loaded for a custom card: only the letter mark.
    logo: custom ? { ...logo(raw.logo), icon_url: null } : logo(raw.logo),
    route,
    what: custom ? "" : text(raw.what),
    key_label: custom ? "" : text(raw.key_label),
    how: custom ? [] : strings(raw.how),
    fields: custom ? [] : fields,
    probe: probe && !custom
      ? { checks: strings(probe.checks), found: probe.found === "native" || probe.found === "api" ? probe.found : "mcp" }
      : undefined,
    agent_name: typeof raw.agent_name === "string" ? raw.agent_name : null,
    ...(route === "native" ? { provider, sign_in_label: text(raw.sign_in_label), oauth_account_input } : {}),
  }
}

export function parseResultCard(raw: unknown): ResultCardData | null {
  if (!isJsonRecord(raw) || !text(raw.title)) return null
  const source = isJsonRecord(raw.source) ? raw.source : {}
  return {
    title: text(raw.title),
    source: { name: text(source.name), logo: logo(source.logo) },
    items: strings(raw.items),
    footnote: typeof raw.footnote === "string" && raw.footnote ? raw.footnote : null,
    created_at: typeof raw.created_at === "string" ? raw.created_at : null,
  }
}
