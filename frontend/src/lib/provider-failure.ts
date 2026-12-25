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
  if (status === 401 || status === 403 || status === 404 ||
      kind === "authentication_failed" || kind === "access_denied" || kind === "not_found") {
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
