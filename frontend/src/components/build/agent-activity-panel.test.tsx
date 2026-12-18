import React from "react"
import { cleanup, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const apiRequestMock = vi.hoisted(() => vi.fn())

vi.mock("@/lib/api-wrapper", () => ({ apiRequest: apiRequestMock }))

vi.mock("@/lib/utils", async () => {
  const actual = await vi.importActual<typeof import("@/lib/utils")>("@/lib/utils")
  return { ...actual, getApiUrl: () => "http://api.local" }
})

vi.mock("@/contexts/auth-context", () => ({
  useAuth: () => ({ user: { id: "1" } }),
}))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    locale: "en",
    t: (key: string, vars?: Record<string, string | number>) =>
      vars ? `${key}:${JSON.stringify(vars)}` : key,
  }),
}))

import { AgentActivityPanel } from "./agent-activity-panel"

const json = (body: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(body), { status }))

function operation(id: number, action: string, overrides: Record<string, unknown> = {}) {
  return {
    id,
    created_at: "2026-11-01T10:00:00Z",
    action,
    target_type: "agent",
    agent_id: 5,
    skill_id: null,
    target_name: "Agent",
    previous_name: null,
    owner_user_id: 1,
    team_id: null,
    version_no: null,
    changed_fields: null,
    actor_kind: "user",
    actor_user_id: 1,
    actor_source: "web",
    ...overrides,
  }
}

beforeEach(() => {
  apiRequestMock.mockReset()
})
afterEach(() => cleanup())

describe("AgentActivityPanel", () => {
  it("lists the recorded operations of the agent", async () => {
    apiRequestMock.mockImplementation(() =>
      json([
        operation(3, "rename", { previous_name: "Old", target_name: "New" }),
        operation(2, "save", { version_no: 2, changed_fields: ["skills"] }),
        operation(1, "create", { actor_kind: "system", actor_user_id: null, actor_source: "baseline" }),
      ]),
    )

    render(<AgentActivityPanel agentId="5" />)

    expect(await screen.findByText("builds.editor.activity.actions.rename")).toBeInTheDocument()
    expect(apiRequestMock).toHaveBeenCalledWith(
      "http://api.local/api/agents/5/operations?page=1&size=50",
    )
    expect(
      screen.getByText('builds.editor.activity.renamed:{"from":"Old","to":"New"}'),
    ).toBeInTheDocument()
    expect(screen.getByText('builds.editor.history.versionLabel:{"n":2}')).toBeInTheDocument()
    expect(
      screen.getByText('builds.editor.history.changed:{"fields":"builds.editor.history.fields.skills"}'),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/builds\.editor\.history\.actors\.system · builds\.editor\.history\.sources\.system/),
    ).toBeInTheDocument()
  })

  it("shows an empty state and a read failure", async () => {
    apiRequestMock.mockImplementationOnce(() => json([]))
    render(<AgentActivityPanel agentId="5" />)
    expect(await screen.findByText("builds.editor.activity.empty")).toBeInTheDocument()
    cleanup()

    apiRequestMock.mockImplementationOnce(() => json({ detail: "boom" }, 500))
    render(<AgentActivityPanel agentId="6" />)
    expect(await screen.findByText("builds.editor.activity.loadFailed")).toBeInTheDocument()
  })
})
