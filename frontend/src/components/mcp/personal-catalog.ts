import { isHttpMcpOAuthTransport } from "@/lib/mcp-utils"
import { sanitizeConnectorStatusEntry } from "@/lib/team-sharing-sanitizers"
import type { AppIntegration } from "./types"

// A shared server may exist before the viewer has a personal catalog row.
// Only a matching status from the team can supply that server identity.
export function personalCatalogTarget(
  id: string, serverId: number | undefined, transport: string | undefined, status: unknown,
) {
  const entry = sanitizeConnectorStatusEntry(status)
  if (!entry?.shared || entry.is_owner || entry.personal_app_id !== id ||
      typeof serverId !== "number" || !Number.isInteger(serverId) || serverId <= 0 ||
      !transport || !isHttpMcpOAuthTransport(transport)) return undefined
  return { id, server_id: serverId, transport, ...entry }
}

export type PersonalCatalogTarget = NonNullable<ReturnType<typeof personalCatalogTarget>>

export function personalCatalogConnection(app: AppIntegration) {
  if (app.is_custom || app.auth_type !== "mcp_oauth") return undefined
  return personalCatalogTarget(app.id, app.server_id, app.transport, app)
}

export function matchesPersonalCatalogApp(app: AppIntegration, target: PersonalCatalogTarget) {
  // A connected catalog entry must identify the exact server on the card.
  return !app.is_custom && app.auth_type === "mcp_oauth" &&
    app.id === target.id && app.transport === target.transport &&
    (app.server_id === target.server_id || (!app.is_connected && app.server_id == null))
}
