import { apiRequest } from "@/lib/api-wrapper"
import { getApiUrl } from "@/lib/utils"

export interface AgentWidgetConfigUpdates {
  widget_enabled?: boolean
  allowed_domains?: string[]
}

export function buildWidgetSnippet(widgetKey: string, appOrigin: string, showToolCalls = false): string {
  if (!widgetKey || !appOrigin) return ""
  const toolCallsAttribute = showToolCalls ? '\n  data-show-tool-calls="true"' : ""
  return `<script
  src="${appOrigin}/widget.js"
  data-widget-key="${widgetKey}"${toolCallsAttribute}
  data-button-size="60px"
  data-button-color="#000"
  data-icon-color="#fff"
  data-panel-bg-color="#fff">
</script>`
}

export function normalizeAllowedDomain(value: string): string {
  return value.trim().toLowerCase()
}

// The backend compares Origin/Referer netloc against stored entries, so only a
// bare host[:port] (or the "*" catch-all) can ever match. Entries with a
// scheme, path, or wildcard label would be stored but silently never allow
// anything, so reject them up front.
const HOST_PATTERN =
  /^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*(:\d{1,5})?$/

export function isValidAllowedDomain(domain: string): boolean {
  return domain === "*" || HOST_PATTERN.test(domain)
}

export async function parseAgentUpdateError(
  response: Response,
  fallbackMessage: string,
): Promise<Error> {
  try {
    const data = await response.json()
    if (typeof data?.detail === "string" && data.detail.trim()) {
      return new Error(data.detail)
    }
  } catch {
    // Use the fallback below.
  }
  return new Error(fallbackMessage)
}

export async function updateAgentWidgetConfig(
  agentId: number | string,
  updates: AgentWidgetConfigUpdates,
  fallbackErrorMessage: string,
): Promise<Record<string, unknown>> {
  const response = await apiRequest(`${getApiUrl()}/api/agents/${agentId}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(updates),
  })
  if (!response.ok) {
    throw await parseAgentUpdateError(response, fallbackErrorMessage)
  }
  return response.json()
}

export interface AgentWidgetKeyState {
  agent_id: number
  widget_enabled: boolean
  widget_key: string
}

export async function fetchAgentWidgetKey(
  agentId: number | string,
  fallbackErrorMessage: string,
): Promise<AgentWidgetKeyState> {
  const response = await apiRequest(`${getApiUrl()}/api/agents/${agentId}/widget-key`)
  if (!response.ok) {
    throw await parseAgentUpdateError(response, fallbackErrorMessage)
  }
  return response.json()
}

export async function rotateAgentWidgetKey(
  agentId: number | string,
  fallbackErrorMessage: string,
): Promise<AgentWidgetKeyState> {
  const response = await apiRequest(
    `${getApiUrl()}/api/agents/${agentId}/widget-key/rotate`,
    { method: "POST" },
  )
  if (!response.ok) {
    throw await parseAgentUpdateError(response, fallbackErrorMessage)
  }
  return response.json()
}

export type WidgetVoiceUnavailableReason =
  | "voice_models_not_configured"
  | "voice_models_unavailable"

// `available` and `reason` are null while the switch is off: nothing was
// checked, which is not the same as "unavailable".
export interface WidgetVoiceSetting {
  enabled: boolean
  available: boolean | null
  reason: WidgetVoiceUnavailableReason | null
}

export async function getAgentWidgetVoice(
  agentId: number | string,
): Promise<WidgetVoiceSetting> {
  const response = await apiRequest(`${getApiUrl()}/api/agents/${agentId}/widget-voice`)
  if (!response.ok) {
    throw await parseAgentUpdateError(response, "Failed to load widget voice setting")
  }
  return response.json()
}

export async function setAgentWidgetVoice(
  agentId: number | string,
  enabled: boolean,
): Promise<WidgetVoiceSetting> {
  const response = await apiRequest(`${getApiUrl()}/api/agents/${agentId}/widget-voice`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  })
  if (!response.ok) {
    throw await parseAgentUpdateError(response, "Failed to update widget voice setting")
  }
  return response.json()
}

// The owner-set widget appearance (GET/PUT /api/{agents|workforces}/{id}/
// widget-appearance). A null field means the widget's default.
export type WidgetLauncherAnimation = "none" | "pulse"

export interface WidgetAppearance {
  welcome_message: string | null
  launcher_color: string | null
  launcher_icon_color: string | null
  launcher_animation: WidgetLauncherAnimation | null
  launcher_icon_url: string | null
  header_color: string | null
  header_logo_url: string | null
}

export const EMPTY_WIDGET_APPEARANCE: WidgetAppearance = {
  welcome_message: null,
  launcher_color: null,
  launcher_icon_color: null,
  launcher_animation: null,
  launcher_icon_url: null,
  header_color: null,
  header_logo_url: null,
}

// Every field the server leaves out reads as its default.
export function normalizeWidgetAppearance(raw: unknown): WidgetAppearance {
  const value = raw && typeof raw === "object" ? raw as Record<string, unknown> : {}
  const text = (key: keyof WidgetAppearance) =>
    typeof value[key] === "string" && value[key] ? value[key] as string : null
  const animation = value.launcher_animation
  return {
    welcome_message: text("welcome_message"),
    launcher_color: text("launcher_color"),
    launcher_icon_color: text("launcher_icon_color"),
    launcher_animation: animation === "none" || animation === "pulse" ? animation : null,
    launcher_icon_url: text("launcher_icon_url"),
    header_color: text("header_color"),
    header_logo_url: text("header_logo_url"),
  }
}

// A failed widget-appearance request. `serverMessage` is the server's own
// explanation (a text `detail`); it is null for anything else (a validation
// list, a non-JSON error page), so the form shows its own localized message.
export class WidgetAppearanceRequestError extends Error {
  readonly serverMessage: string | null

  constructor(fallbackMessage: string, serverMessage: string | null) {
    super(serverMessage ?? fallbackMessage)
    this.name = "WidgetAppearanceRequestError"
    this.serverMessage = serverMessage
  }
}

async function widgetAppearanceRequestError(
  response: Response,
  fallbackMessage: string,
): Promise<WidgetAppearanceRequestError> {
  let serverMessage: string | null = null
  try {
    const data = await response.json()
    if (typeof data?.detail === "string" && data.detail.trim()) serverMessage = data.detail
  } catch {
    // Not JSON: no server message.
  }
  return new WidgetAppearanceRequestError(fallbackMessage, serverMessage)
}

export async function readWidgetAppearance(
  response: Response,
  fallbackMessage: string,
): Promise<WidgetAppearance> {
  if (!response.ok) {
    throw await widgetAppearanceRequestError(response, fallbackMessage)
  }
  return normalizeWidgetAppearance(await response.json())
}

export async function readWidgetAppearanceImage(
  response: Response,
  fallbackMessage: string,
): Promise<string> {
  if (!response.ok) {
    throw await widgetAppearanceRequestError(response, fallbackMessage)
  }
  const data = await response.json()
  if (typeof data?.url !== "string" || !data.url) {
    throw new WidgetAppearanceRequestError(fallbackMessage, null)
  }
  return data.url
}

function widgetAppearanceImageForm(file: File): FormData {
  const form = new FormData()
  form.append("file", file)
  return form
}

export function widgetAppearanceApi(ownerPath: string) {
  const base = `${getApiUrl()}/api/${ownerPath}/widget-appearance`
  return {
    load: async () =>
      readWidgetAppearance(await apiRequest(base), "Failed to load the widget appearance"),
    save: async (appearance: WidgetAppearance) =>
      readWidgetAppearance(
        await apiRequest(base, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(appearance),
        }),
        "Failed to save the widget appearance",
      ),
    upload: async (file: File) =>
      readWidgetAppearanceImage(
        await apiRequest(`${base}/images`, { method: "POST", body: widgetAppearanceImageForm(file) }),
        "Failed to upload the image",
      ),
  }
}

export function agentWidgetAppearanceApi(agentId: number | string) {
  return widgetAppearanceApi(`agents/${encodeURIComponent(String(agentId))}`)
}

export function workforceWidgetAppearanceApi(workforceId: number | string) {
  return widgetAppearanceApi(`workforces/${encodeURIComponent(String(workforceId))}`)
}
