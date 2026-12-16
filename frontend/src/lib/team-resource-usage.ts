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
import { parseReference, type TeamAgentReference } from "@/lib/team-reference-conflict"
import { getApiUrl } from "@/lib/utils"

export interface TeamResourceUsage {
  references: TeamAgentReference[]
  hasHiddenReferences: boolean
}

export type TeamResourceUsageResult =
  | { ok: true; usage: TeamResourceUsage }
  | { ok: false }

const FAILED: TeamResourceUsageResult = { ok: false }

/**
 * @param status HTTP status of the response.
 * @param body The parsed JSON body, or anything else when it could not be parsed.
 */
export function parseTeamResourceUsage(
  status: number,
  body: unknown,
): TeamResourceUsageResult {
  if (status !== 200) return FAILED
  if (typeof body !== "object" || body === null || Array.isArray(body)) {
    return FAILED
  }
  const { references, has_hidden_references } = body as Record<string, unknown>
  if (!Array.isArray(references) || typeof has_hidden_references !== "boolean") {
    return FAILED
  }
  const parsed: TeamAgentReference[] = []
  for (const item of references) {
    const reference = parseReference(item)
    // A malformed entry would make the count wrong, so the whole answer fails.
    if (reference === null) return FAILED
    parsed.push(reference)
  }
  return {
    ok: true,
    usage: { references: parsed, hasHiddenReferences: has_hidden_references },
  }
}

async function fetchUsage(path: string): Promise<TeamResourceUsageResult> {
  try {
    const response = await apiRequest(`${getApiUrl()}${path}`)
    const body: unknown = await response.json().catch(() => null)
    return parseTeamResourceUsage(response.status, body)
  } catch {
    return FAILED
  }
}

export function fetchConnectorUsage(
  connectorType: string,
  connectorId: number,
): Promise<TeamResourceUsageResult> {
  return fetchUsage(
    `/api/connectors/${encodeURIComponent(connectorType)}/${connectorId}/usage`,
  )
}

export function fetchKnowledgeBaseUsage(
  collectionName: string,
): Promise<TeamResourceUsageResult> {
  return fetchUsage(
    `/api/knowledge-bases/${encodeURIComponent(collectionName)}/usage`,
  )
}
