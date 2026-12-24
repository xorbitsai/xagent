// Only a structured model failure can select provider copy. Other error codes
// (including connector authentication) keep their own recovery instructions.
export type ProviderFailureKey =
  | "common.errors.modelAccess"
  | "common.errors.modelUnavailable"
  | "common.errors.taskFailed"

export function providerFailureKey(
  code: unknown,
  details?: Record<string, unknown>,
): ProviderFailureKey | undefined {
  if (code !== "model_error") return undefined
  const status = details?.status_code
  const kind = details?.kind
  if (status === 401 || status === 403 ||
      kind === "authentication_failed" || kind === "access_denied") {
    return "common.errors.modelAccess"
  }
  if (kind === "timeout" || kind === "server_error" || kind === "rate_limited" ||
      kind === "connection_failed" || status === 408 || status === 429 ||
      (typeof status === "number" && status >= 500 && status < 600)) {
    return "common.errors.modelUnavailable"
  }
  return "common.errors.taskFailed"
}

type ChatTrace = { event_type?: string; data?: unknown }

export function traceProviderFailure(event: ChatTrace): ProviderFailureKey | undefined {
  if (event?.event_type !== "trace_error" || !event.data || typeof event.data !== "object") return
  const details = event.data as Record<string, unknown>
  return providerFailureKey(details.error_code, details)
}

// A replayed task_failure row only carries a generic sentence. Use the last
// error of this turn, never a prior turn or an intermediate failed attempt.
export function replayProviderFailure(
  turn: readonly { traceEvents?: ChatTrace[] }[],
): ProviderFailureKey | undefined {
  for (let i = turn.length - 1; i >= 0; i--) {
    const events = turn[i].traceEvents
    if (!events) continue
    for (let j = events.length - 1; j >= 0; j--) {
      const event = events[j]
      if (event?.event_type === "trace_error") return traceProviderFailure(event)
    }
  }
}
