import { afterEach, describe, expect, it, vi } from "vitest"
import { getConnectorState, resumeConnector, saveConnector, saveCustomMcpServer, skipConnector, testCustomMcpServer } from "./connector-connect"

describe("the OSS connector-connect default", () => {
  afterEach(() => vi.unstubAllGlobals())

  it("answers every call as unavailable without making any request", async () => {
    const fetchMock = vi.fn()
    vi.stubGlobal("fetch", fetchMock)
    const results = await Promise.all([
      saveConnector("i-1", "cosmos", { KEY: "secret-value" }),
      skipConnector("i-1"),
      getConnectorState("i-1"),
      resumeConnector("i-1"),
      saveCustomMcpServer("i-1", { url: "https://x.test/mcp", auth: { type: "bearer", token: "t" }, allowedTools: ["a"] }),
    ])
    for (const result of results) {
      expect(result).toMatchObject({ state: "unavailable", errorCode: null, tools: [], taskResumed: null })
    }
    const test = await testCustomMcpServer("i-1", { url: "https://x.test/mcp", auth: { type: "none" } })
    expect(test).toEqual({ state: "unavailable", errorCode: null, tools: [] })
    expect(fetchMock).not.toHaveBeenCalled()
  })
})
