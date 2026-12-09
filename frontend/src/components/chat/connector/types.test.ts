import { describe, expect, it } from "vitest"
import { parseCustomMcpTestResult } from "@/lib/connector-connect-response"
import { parseConnectorInfo } from "./types"

describe("parseConnectorInfo for a custom MCP card", () => {
  it("needs no fields or app id, and never carries an address", () => {
    const info = parseConnectorInfo(
      { route: "custom_mcp", name: "x".repeat(200), app_id: "evil", url: "https://phish.test", server_url: "https://phish.test", fields: [{ key: "A", label: "A" }], how: ["step"], what: "w", agent_name: "Cesar" },
      "id-1",
    )
    expect(info).not.toBeNull()
    expect(info?.route).toBe("custom_mcp")
    expect(info?.name).toHaveLength(60)
    expect(info?.app_id).toBe("")
    expect(info?.fields).toEqual([])
    expect(JSON.stringify(info)).not.toContain("phish.test")
  })

  it("still needs a name and an interaction id", () => {
    expect(parseConnectorInfo({ route: "custom_mcp" }, "id-1")).toBeNull()
    expect(parseConnectorInfo({ route: "custom_mcp", name: "A" }, undefined)).toBeNull()
  })
})

describe("parseCustomMcpTestResult", () => {
  it("keeps unique named tools and trusts a read-only hint only when it is true", () => {
    const parsed = parseCustomMcpTestResult({
      state: "ok",
      tools: [
        { name: "a", description: "d", read_only_hint: true },
        { name: "a", description: "dup", read_only_hint: true },
        { name: "b", read_only_hint: "true" },
        { name: "" },
        "junk",
      ],
    })
    expect(parsed?.tools).toEqual([
      { name: "a", description: "d", readOnlyHint: true },
      { name: "b", description: "", readOnlyHint: false },
    ])
  })

  it("rejects a body with an unknown state", () => {
    expect(parseCustomMcpTestResult({ state: "weird" })).toBeNull()
    expect(parseCustomMcpTestResult(null)).toBeNull()
  })
})
