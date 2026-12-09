import { describe, expect, it } from "vitest"

import {
  classifyTeamReferenceResponse,
  isLegacyConnectorReferenceRefusal,
} from "./team-reference-conflict"

const reference = {
  id: 12,
  name: "Support Helper",
  status: "published",
  visibility: "team",
  origin: null,
}

function body(detail: Record<string, unknown>) {
  return {
    detail: {
      code: "team_agents_still_reference",
      message: "connector still used by a team agent",
      references: [reference],
      has_hidden_references: false,
      ...detail,
    },
  }
}

describe("classifyTeamReferenceResponse", () => {
  it.each([
    ["409 with an object detail", 409, body({})],
    [
      "409 with same_name_connectors",
      409,
      body({ same_name_connectors: [{ type: "mcp", id: 7, name: "records_mcp" }] }),
    ],
    [
      "409 with the changed code",
      409,
      body({ code: "team_agent_references_changed" }),
    ],
  ])("recognises %s", (_label, status, payload) => {
    expect(classifyTeamReferenceResponse(status, payload).kind).toBe("references")
  })

  it.each([
    ["409 with a string detail", 409, { detail: "knowledge base transfer in progress" }],
    ["409 with an unrelated code", 409, body({ code: "agent_in_use_by_workforce" })],
    ["403 with a string detail", 403, { detail: "connector still used by a team agent" }],
    ["403 with the object detail", 403, body({})],
    ["204 without a body", 204, null],
    ["a body that is not JSON", 409, "<html>gateway</html>"],
    ["a body that is an array", 409, []],
  ])("leaves %s to the caller", (_label, status, payload) => {
    expect(classifyTeamReferenceResponse(status, payload)).toEqual({ kind: "other" })
  })

  it("keeps every field of a reference and of the refusal", () => {
    const result = classifyTeamReferenceResponse(
      409,
      body({
        references: [
          { ...reference, visibility: "admins", origin: "workforce_generated_manager", leaves_no_tools: true },
        ],
        has_hidden_references: true,
        same_name_connectors: [{ type: "custom_api", id: 7, name: "records_mcp" }],
      }),
    )
    expect(result).toEqual({
      kind: "references",
      code: "team_agents_still_reference",
      message: "connector still used by a team agent",
      references: [
        {
          id: 12,
          name: "Support Helper",
          status: "published",
          visibility: "admins",
          origin: "workforce_generated_manager",
          leavesNoTools: true,
        },
      ],
      hasHiddenReferences: true,
      sameNameConnectors: [{ type: "custom_api", id: 7, name: "records_mcp" }],
    })
  })

  it("defaults the optional fields when the backend omits them", () => {
    const result = classifyTeamReferenceResponse(409, body({}))
    expect(result).toMatchObject({
      references: [{ origin: null, leavesNoTools: false }],
      hasHiddenReferences: false,
      sameNameConnectors: [],
    })
  })

  it("drops malformed items without throwing", () => {
    const result = classifyTeamReferenceResponse(
      409,
      body({
        references: [
          reference,
          null,
          "x",
          { ...reference, id: "12" },
          { ...reference, name: 3 },
          { ...reference, origin: 5 },
          { ...reference, id: 13 },
        ],
        same_name_connectors: [{ type: "mcp", id: "7", name: "a" }, { type: "mcp", id: 8, name: "b" }, 4],
      }),
    )
    expect(result.kind).toBe("references")
    if (result.kind !== "references") return
    expect(result.references.map((item) => item.id)).toEqual([12, 13])
    expect(result.sameNameConnectors).toEqual([{ type: "mcp", id: 8, name: "b" }])
  })

  it("treats a non-array references field as an empty list", () => {
    const result = classifyTeamReferenceResponse(409, body({ references: "nope" }))
    expect(result).toMatchObject({ kind: "references", references: [] })
  })
})

describe("isLegacyConnectorReferenceRefusal", () => {
  it.each([
    [403, { detail: "connector still used by a team agent" }, true],
    [403, { detail: "Team admin required" }, false],
    [403, null, false],
    [409, { detail: "connector still used by a team agent" }, false],
  ])("status %s body %j -> %s", (status, payload, expected) => {
    expect(isLegacyConnectorReferenceRefusal(status, payload)).toBe(expected)
  })
})
