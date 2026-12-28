import { expect, it } from "vitest"
import { providerFailureKey, traceProviderFailure } from "./provider-failure"

it.each([
  { kind: "not_found" }, { status_code: 404 },
  { kind: "access_denied" }, { status_code: 403 },
])("directs model access failures to an administrator: %o", details => {
  expect(providerFailureKey("model_error", details)).toBe("common.errors.modelAccess")
})

it.each([
  { kind: "rate_limited" }, { kind: "connection_failed" },
  { status_code: 408 }, { status_code: 429 }, { status_code: 500 }, { status_code: 599 },
])("offers a retry for a temporary outage: %o", details => {
  expect(providerFailureKey("model_error", details)).toBe("common.errors.modelUnavailable")
})

it("keeps unknown model failures private without relabeling other errors", () => {
  expect(providerFailureKey("model_error")).toBe("common.errors.taskFailed")
  expect(providerFailureKey("model_error", { kind: "rejected", status_code: 422 })).toBe("common.errors.taskFailed")
  expect(providerFailureKey("quota_exceeded", { status_code: 403 })).toBeUndefined()
})

it("only accepts structured model errors on trace_error events", () => {
  const data = { error_code: "model_error", kind: "unknown", message: "private" }
  expect(traceProviderFailure({ event_type: "trace_error", data })).toBe("common.errors.taskFailed")
  expect(traceProviderFailure({ event_type: "tool_call", data })).toBeUndefined()
  for (const value of [undefined, null, "private", 404, {}]) {
    expect(traceProviderFailure({ event_type: "trace_error", data: value })).toBeUndefined()
  }
})
