/**
 * Classifies the refusal a team resource receives when it cannot be made
 * personal because team agents still reference it.
 *
 * Connector unshare and knowledge-base demote-personal share one refusal body:
 * HTTP 409 with `detail` an object carrying `code`, `message`, `references`,
 * `has_hidden_references` and, when a same-named team connector blocks a bulk
 * removal, `same_name_connectors`. A 409 whose `detail` is a plain string is a
 * different conflict (for example a knowledge-base transfer conflict) and is
 * never classified here, so callers keep their own handling for it.
 */

export type TeamReferenceConflictCode =
  | "team_agents_still_reference"
  | "team_agent_references_changed"

export interface TeamAgentReference {
  id: number
  name: string
  status: string
  visibility: string
  origin: string | null
  leavesNoTools: boolean
}

export interface SameNameConnector {
  type: string
  id: number
  name: string
}

export interface TeamReferenceConflict {
  kind: "references"
  code: TeamReferenceConflictCode
  message: string
  references: TeamAgentReference[]
  hasHiddenReferences: boolean
  sameNameConnectors: SameNameConnector[]
}

export type TeamReferenceClassification =
  | TeamReferenceConflict
  | { kind: "other" }

const CONFLICT_CODES: readonly string[] = [
  "team_agents_still_reference",
  "team_agent_references_changed",
]

/** The 403 `detail` string older backends use for the connector reference refusal. */
const LEGACY_CONNECTOR_REFERENCE_DETAIL = "connector still used by a team agent"

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

function isId(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value)
}

function parseReference(value: unknown): TeamAgentReference | null {
  if (!isRecord(value)) return null
  const { id, name, status, visibility, origin, leaves_no_tools } = value
  if (
    !isId(id) ||
    typeof name !== "string" ||
    typeof status !== "string" ||
    typeof visibility !== "string" ||
    !(origin === undefined || origin === null || typeof origin === "string")
  ) {
    return null
  }
  return {
    id,
    name,
    status,
    visibility,
    origin: origin ?? null,
    leavesNoTools: leaves_no_tools === true,
  }
}

function parseSameNameConnector(value: unknown): SameNameConnector | null {
  if (!isRecord(value)) return null
  const { type, id, name } = value
  if (typeof type !== "string" || !isId(id) || typeof name !== "string") {
    return null
  }
  return { type, id, name }
}

function parseList<T>(
  value: unknown,
  parseItem: (item: unknown) => T | null,
): T[] {
  if (!Array.isArray(value)) return []
  const parsed: T[] = []
  for (const item of value) {
    const entry = parseItem(item)
    if (entry !== null) parsed.push(entry)
  }
  return parsed
}

/**
 * @param status HTTP status of the refusal response.
 * @param body The parsed JSON body, or anything else when it could not be parsed.
 */
export function classifyTeamReferenceResponse(
  status: number,
  body: unknown,
): TeamReferenceClassification {
  if (status !== 409 || !isRecord(body) || !isRecord(body.detail)) {
    return { kind: "other" }
  }
  const detail = body.detail
  const code = detail.code
  if (typeof code !== "string" || !CONFLICT_CODES.includes(code)) {
    return { kind: "other" }
  }
  return {
    kind: "references",
    code: code as TeamReferenceConflictCode,
    message: typeof detail.message === "string" ? detail.message : "",
    references: parseList(detail.references, parseReference),
    hasHiddenReferences: detail.has_hidden_references === true,
    sameNameConnectors: parseList(
      detail.same_name_connectors,
      parseSameNameConnector,
    ),
  }
}

/**
 * Whether a connector unshare refusal is the reference refusal of a backend
 * that still answers 403 with a plain string. Any other 403 is a permission
 * refusal.
 */
export function isLegacyConnectorReferenceRefusal(
  status: number,
  body: unknown,
): boolean {
  return (
    status === 403 &&
    isRecord(body) &&
    body.detail === LEGACY_CONNECTOR_REFERENCE_DETAIL
  )
}
