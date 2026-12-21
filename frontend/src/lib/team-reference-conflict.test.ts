import { describe, expect, it } from "vitest"

import {
  classifyTeamReferenceResponse,
  isConnectorWouldBeDeletedRefusal,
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
    ["409 with an object detail", 409, body({}), "team_agents_still_reference"],
    [
      "409 with same_name_connectors",
      409,
      body({ same_name_connectors: [{ type: "mcp", id: 7, name: "records_mcp" }] }),
      "team_agents_still_reference",
    ],
    [
      "409 with the changed code",
      409,
      body({ code: "team_agent_references_changed" }),
      "team_agent_references_changed",
    ],
  ])("recognises %s", (_label, status, payload, code) => {
    const result = classifyTeamReferenceResponse(status, payload)
    expect(result.kind).toBe("references")
    if (result.kind !== "references") return
    expect(result.code).toBe(code)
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

  it.each([
    ["a null reference", { references: [reference, null] }],
    ["a string reference", { references: [reference, "x"] }],
    ["a reference with a string id", { references: [reference, { ...reference, id: "12" }] }],
    ["a reference with a numeric name", { references: [reference, { ...reference, name: 3 }] }],
    ["a reference with a numeric origin", { references: [reference, { ...reference, origin: 5 }] }],
    ["a references field that is not an array", { references: "nope" }],
    ["an empty references array", { references: [] }],
    ["a missing references field", { references: undefined }],
    [
      "a malformed same_name_connectors item",
      { same_name_connectors: [{ type: "mcp", id: 8, name: "b" }, { type: "mcp", id: "7", name: "a" }] },
    ],
    ["a non-object same_name_connectors item", { same_name_connectors: [4] }],
    ["a same_name_connectors field that is not an array", { same_name_connectors: "x" }],
  ])("any malformed item makes the whole response other: %s", (_label, detail) => {
    expect(classifyTeamReferenceResponse(409, body(detail))).toEqual({ kind: "other" })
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

describe("isConnectorWouldBeDeletedRefusal", () => {
  it.each([
    [409, { detail: { code: "connector_would_be_deleted", message: "x" } }, true],
    [409, { detail: { code: "team_agents_still_reference" } }, false],
    [409, { detail: "connector_would_be_deleted" }, false],
    [409, { detail: { code: 7 } }, false],
    [409, { detail: {} }, false],
    [409, { detail: null }, false],
    [409, {}, false],
    [409, null, false],
    [409, "connector_would_be_deleted", false],
    [403, { detail: { code: "connector_would_be_deleted" } }, false],
    [422, { detail: { code: "connector_would_be_deleted" } }, false],
    [200, { detail: { code: "connector_would_be_deleted" } }, false],
  ])("status %s body %j -> %s", (status, payload, expected) => {
    expect(isConnectorWouldBeDeletedRefusal(status, payload)).toBe(expected)
  })

  it("is not read as a reference conflict", () => {
    expect(
      classifyTeamReferenceResponse(409, {
        detail: { code: "connector_would_be_deleted", references: [reference] },
      }),
    ).toEqual({ kind: "other" })
  })
})
