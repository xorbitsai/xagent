import { beforeEach, describe, expect, it, vi } from "vitest"

const apiRequestMock = vi.hoisted(() => vi.fn())

vi.mock("@/lib/api-wrapper", () => ({ apiRequest: apiRequestMock }))
vi.mock("@/lib/utils", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/utils")>()),
  getApiUrl: () => "http://api.local",
}))

import {
  fetchConnectorUsage,
  fetchKnowledgeBaseUsage,
  parseTeamResourceUsage,
} from "./team-resource-usage"

const REF = { id: 7, name: "Helper", status: "published", visibility: "team", origin: null }

function response(status: number, body: unknown) {
  return { status, json: vi.fn().mockResolvedValue(body) }
}

describe("parseTeamResourceUsage", () => {
  it("parses a well-formed 200", () => {
    expect(
      parseTeamResourceUsage(200, { references: [REF], has_hidden_references: true }),
    ).toEqual({
      ok: true,
      usage: {
        references: [{ ...REF, leavesNoTools: false }],
        hasHiddenReferences: true,
      },
    })
  })

  it("parses an empty answer as a success with no references", () => {
    expect(
      parseTeamResourceUsage(200, { references: [], has_hidden_references: false }),
    ).toEqual({ ok: true, usage: { references: [], hasHiddenReferences: false } })
  })

  it.each([
    ["a 404", 404, { references: [], has_hidden_references: false }],
    ["a 500", 500, { references: [], has_hidden_references: false }],
    ["a null body", 200, null],
    ["an array body", 200, []],
    ["references that are not a list", 200, { references: {}, has_hidden_references: false }],
    ["a missing hidden flag", 200, { references: [] }],
    ["a non-boolean hidden flag", 200, { references: [], has_hidden_references: "yes" }],
    ["a malformed entry", 200, { references: [REF, { id: "x" }], has_hidden_references: false }],
  ])("fails on %s", (_label, status, body) => {
    expect(parseTeamResourceUsage(status, body)).toEqual({ ok: false })
  })
})

describe("usage requests", () => {
  beforeEach(() => {
    apiRequestMock.mockReset()
  })

  it("requests the connector route with the type and id", async () => {
    apiRequestMock.mockResolvedValue(
      response(200, { references: [], has_hidden_references: false }),
    )
    const result = await fetchConnectorUsage("custom_api", 9)
    expect(apiRequestMock).toHaveBeenCalledWith(
      "http://api.local/api/connectors/custom_api/9/usage",
    )
    expect(result.ok).toBe(true)
  })

  it("encodes the knowledge base name", async () => {
    apiRequestMock.mockResolvedValue(
      response(200, { references: [], has_hidden_references: false }),
    )
    await fetchKnowledgeBaseUsage("a b/c")
    expect(apiRequestMock).toHaveBeenCalledWith(
      "http://api.local/api/knowledge-bases/a%20b%2Fc/usage",
    )
  })

  it("reports a network error as a failure", async () => {
    apiRequestMock.mockRejectedValue(new Error("offline"))
    expect(await fetchConnectorUsage("mcp", 1)).toEqual({ ok: false })
  })

  it("reports a non-JSON body as a failure", async () => {
    apiRequestMock.mockResolvedValue({
      status: 200,
      json: vi.fn().mockRejectedValue(new Error("bad json")),
    })
    expect(await fetchKnowledgeBaseUsage("kb")).toEqual({ ok: false })
  })
})
