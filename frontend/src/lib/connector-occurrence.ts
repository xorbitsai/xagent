export type ConnectorOccurrenceItem = {
  type?: unknown
  interaction_id?: unknown
}

/**
 * Identity of a connector occurrence: its set of interaction ids, independent
 * of item order. JSON.stringify keeps ids that contain a separator from
 * colliding with each other. Undefined when the interactions carry no
 * connector.
 */
export function connectorOccurrenceIdentity(interactions: unknown): string | undefined {
  if (!Array.isArray(interactions)) {
    return undefined
  }
  const ids = new Set<string>()
  for (const interaction of interactions) {
    if (!interaction || typeof interaction !== "object") {
      continue
    }
    const item = interaction as ConnectorOccurrenceItem
    if (item.type !== "connect_connector" || typeof item.interaction_id !== "string") {
      continue
    }
    const id = item.interaction_id.trim()
    if (id) {
      ids.add(id)
    }
  }
  return ids.size > 0 ? JSON.stringify([...ids].sort()) : undefined
}
