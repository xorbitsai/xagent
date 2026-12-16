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
 *
 * Parsing is all-or-nothing: a body whose `references` is missing, empty or
 * holds any malformed item, or whose `same_name_connectors` holds any
 * malformed item, is classified as "other". Dropping bad items would make the
 * ids a caller submits fewer than the server expects, and the server would
 * keep answering "changed".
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

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

function isId(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value)
}

export function parseReference(value: unknown): TeamAgentReference | null {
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

/** Parses every item, or returns null when any item is malformed. */
export function parseAll<T>(
  value: unknown[],
  parseItem: (item: unknown) => T | null,
): T[] | null {
  const parsed: T[] = []
  for (const item of value) {
    const entry = parseItem(item)
    if (entry === null) return null
    parsed.push(entry)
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
  if (!Array.isArray(detail.references) || detail.references.length === 0) {
    return { kind: "other" }
  }
  const references = parseAll(detail.references, parseReference)
  if (references === null) return { kind: "other" }

  const rawSameName = detail.same_name_connectors
  let sameNameConnectors: SameNameConnector[] = []
  if (rawSameName !== undefined && rawSameName !== null) {
    if (!Array.isArray(rawSameName)) return { kind: "other" }
    const parsed = parseAll(rawSameName, parseSameNameConnector)
    if (parsed === null) return { kind: "other" }
    sameNameConnectors = parsed
  }

  return {
    kind: "references",
    code: code as TeamReferenceConflictCode,
    message: typeof detail.message === "string" ? detail.message : "",
    references,
    hasHiddenReferences: detail.has_hidden_references === true,
    sameNameConnectors,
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

/**
 * Request options for the unshare / demote-personal POST that also removes the
 * resource from the listed team agents. The ids are exactly the references the
 * administrator was shown; the server refuses with a changed-list conflict when
 * the live list holds an id that is not among them.
 */
export function buildDetachRequestInit(agentIds: readonly number[]): RequestInit {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ detach_agent_ids: agentIds }),
  }
}
