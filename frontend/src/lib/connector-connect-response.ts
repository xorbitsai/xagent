import type {
  ConnectorConnectResult,
  ConnectorConnectState,
  ConnectorErrorCode,
  CustomMcpOAuthStartResult,
  CustomMcpTestResult,
} from "@/lib/page-extension-contracts"
import { isJsonRecord } from "@/lib/api-wrapper"

const ERROR_CODES: readonly string[] = [
  "auth_failed", "unreachable", "timeout", "no_tools", "invalid_field", "oauth_unsupported", "oauth_incomplete",
]
const STATES: readonly string[] = ["pending", "connected", "failed", "skipped", "unavailable"]

const str = (value: unknown): string | null =>
  typeof value === "string" && value ? value : null

/** A failed result with nothing else to say (an error the host did not describe). */
export const FAILED_RESULT: ConnectorConnectResult = {
  state: "failed", errorCode: null, errorField: null, secretMasked: null, scope: null,
  agentName: null, tools: [], taskResumed: null,
}

/** The result of an extension that has no host service behind it. */
export const UNAVAILABLE_RESULT: ConnectorConnectResult = { ...FAILED_RESULT, state: "unavailable" }

/**
 * Parses a response body of the connect endpoints; null when it is not one.
 * Keeps only known states and error codes and well-formed tools.
 */
export function parseConnectorConnectResult(data: unknown): ConnectorConnectResult | null {
  if (!isJsonRecord(data) || typeof data.state !== "string" || !STATES.includes(data.state)) return null
  const tools = Array.isArray(data.tools)
    ? data.tools.flatMap((tool) =>
        isJsonRecord(tool) && typeof tool.name === "string"
          ? [{ name: tool.name, label: str(tool.label) ?? tool.name }]
          : [],
      )
    : []
  return {
    state: data.state as ConnectorConnectState,
    errorCode: ERROR_CODES.includes(String(data.error_code)) ? (data.error_code as ConnectorErrorCode) : null,
    errorField: str(data.error_field),
    secretMasked: str(data.secret_masked),
    scope: str(data.scope),
    agentName: str(data.agent_name),
    tools,
    taskResumed: typeof data.task_resumed === "boolean" ? data.task_resumed : null,
  }
}

export const UNAVAILABLE_TEST_RESULT: CustomMcpTestResult = { state: "unavailable", errorCode: null, tools: [] }

export const UNAVAILABLE_OAUTH_START_RESULT: CustomMcpOAuthStartResult = { state: "unavailable", errorCode: null, serverId: null }

/**
 * Parses a response body of the custom MCP OAuth start endpoint; null when it
 * is not one. The server id is kept only for `ok`, and only as a positive integer.
 */
export function parseCustomMcpOAuthStartResult(data: unknown): CustomMcpOAuthStartResult | null {
  if (!isJsonRecord(data) || (data.state !== "ok" && data.state !== "failed" && data.state !== "unavailable")) return null
  const id = data.server_id
  const serverId = data.state === "ok" && typeof id === "number" && Number.isSafeInteger(id) && id > 0 ? id : null
  if (data.state === "ok" && serverId === null) return null
  return {
    state: data.state,
    errorCode: ERROR_CODES.includes(String(data.error_code)) ? (data.error_code as ConnectorErrorCode) : null,
    serverId,
  }
}

/**
 * Parses a response body of a custom MCP test endpoint; null when it is not
 * one. Tool names are unique and non-empty; `readOnlyHint` is true only for a
 * literal `true`.
 */
export function parseCustomMcpTestResult(data: unknown): CustomMcpTestResult | null {
  if (!isJsonRecord(data) || (data.state !== "ok" && data.state !== "failed" && data.state !== "unavailable")) return null
  const seen = new Set<string>()
  const tools: CustomMcpTestResult["tools"] = []
  if (Array.isArray(data.tools)) {
    for (const tool of data.tools) {
      if (!isJsonRecord(tool) || typeof tool.name !== "string" || !tool.name || seen.has(tool.name)) continue
      seen.add(tool.name)
      tools.push({
        name: tool.name,
        description: typeof tool.description === "string" ? tool.description : "",
        readOnlyHint: tool.read_only_hint === true,
      })
    }
  }
  return {
    state: data.state,
    errorCode: ERROR_CODES.includes(String(data.error_code)) ? (data.error_code as ConnectorErrorCode) : null,
    tools,
  }
}
