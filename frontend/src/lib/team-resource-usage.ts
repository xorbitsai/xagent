/**
 * Reads which team agents use a resource that is shared with the caller's team.
 *
 * Both routes answer 200 with `{ references, has_hidden_references }`. A caller
 * who is not a team administrator only receives the agents they may see;
 * `has_hidden_references` is true when others use the resource too. Any other
 * outcome (non-200, network error, a body of the wrong shape) is a failure the
 * caller must show as "could not load", never as an empty list.
 */

import { apiRequest } from "@/lib/api-wrapper"
import {
  isRecord,
  parseAll,
  parseReference,
  type TeamAgentReference,
} from "@/lib/team-reference-conflict"
import { getApiUrl } from "@/lib/utils"

export interface TeamResourceUsageData {
  references: TeamAgentReference[]
  hasHiddenReferences: boolean
}

export type TeamResourceUsageResult =
  | { ok: true; usage: TeamResourceUsageData }
  | { ok: false }

export type ConnectorUsageType = "mcp" | "custom_api"

export type TeamResourceUsageSource =
  | { kind: "connector"; connectorType: ConnectorUsageType; connectorId: number }
  | { kind: "knowledge_base"; collectionName: string }

/** The usage route for a resource, with path segments encoded. */
export function teamResourceUsagePath(source: TeamResourceUsageSource): string {
  return source.kind === "connector"
    ? `/api/connectors/${encodeURIComponent(source.connectorType)}/${source.connectorId}/usage`
    : `/api/knowledge-bases/${encodeURIComponent(source.collectionName)}/usage`
}

const FAILED: TeamResourceUsageResult = { ok: false }

/**
 * @param status HTTP status of the response.
 * @param body The parsed JSON body.
 */
export function parseTeamResourceUsage(
  status: number,
  body: unknown,
): TeamResourceUsageResult {
  if (status !== 200) return FAILED
  if (!isRecord(body)) return FAILED
  const { references, has_hidden_references } = body
  if (!Array.isArray(references) || typeof has_hidden_references !== "boolean") {
    return FAILED
  }
  // A malformed entry would make the count wrong, so the whole answer fails.
  const parsed = parseAll(references, parseReference)
  if (parsed === null) return FAILED
  return {
    ok: true,
    usage: { references: parsed, hasHiddenReferences: has_hidden_references },
  }
}

/** Any failure, including a body that is not valid JSON, yields a failed result. */
export async function fetchTeamResourceUsage(
  path: string,
): Promise<TeamResourceUsageResult> {
  try {
    const response = await apiRequest(`${getApiUrl()}${path}`)
    const body: unknown = await response.json()
    return parseTeamResourceUsage(response.status, body)
  } catch {
    return FAILED
  }
}

export function fetchConnectorUsage(
  connectorType: ConnectorUsageType,
  connectorId: number,
): Promise<TeamResourceUsageResult> {
  return fetchTeamResourceUsage(
    teamResourceUsagePath({ kind: "connector", connectorType, connectorId }),
  )
}

export function fetchKnowledgeBaseUsage(
  collectionName: string,
): Promise<TeamResourceUsageResult> {
  return fetchTeamResourceUsage(
    teamResourceUsagePath({ kind: "knowledge_base", collectionName }),
  )
}
