import React from "react"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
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

import { DeletedSkillsSection } from "./deleted-skills-section"

const json = (body: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(body), { status }))

function record(id: number, name: string, overrides: Record<string, unknown> = {}) {
  return {
    id,
    created_at: "2026-11-01T10:00:00Z",
    target_name: name,
    actor_kind: "user",
    actor_user_id: 1,
    actor_source: "web",
    ...overrides,
  }
}

const open = () => fireEvent.click(screen.getByRole("button", { name: "skillHub.deleted.title" }))

beforeEach(() => {
  apiRequestMock.mockReset()
})
afterEach(() => cleanup())

describe("DeletedSkillsSection", () => {
  it("reads nothing until it is opened, then lists each skill with who deleted it", async () => {
    apiRequestMock.mockImplementation(() =>
      json([record(2, "beta", { actor_kind: "api_key", actor_source: "v1" }), record(1, "alpha")]),
    )

    render(<DeletedSkillsSection />)
    expect(apiRequestMock).not.toHaveBeenCalled()

    open()
    expect(await screen.findByText("beta")).toBeTruthy()
    expect(screen.getByText("alpha")).toBeTruthy()
    expect(apiRequestMock.mock.calls[0][0]).toBe(
      "http://api.local/api/skill-hub/deleted-records?page=1&size=50",
    )
    expect(screen.getByText(/builds\.editor\.history\.actors\.you · builds\.editor\.history\.sources\.web$/)).toBeTruthy()
    expect(
      screen.getByText(/builds\.editor\.history\.actors\.youWithKey · builds\.editor\.history\.sources\.api$/),
    ).toBeTruthy()
  })

  it("says when nothing was deleted", async () => {
    apiRequestMock.mockImplementation(() => json([]))

    render(<DeletedSkillsSection />)
    open()

    expect(await screen.findByText("skillHub.deleted.empty")).toBeTruthy()
  })

  it("shows the failure and reads again on retry", async () => {
    apiRequestMock.mockImplementationOnce(() => json({ detail: "x" }, 500))
    apiRequestMock.mockImplementation(() => json([record(1, "alpha")]))

    render(<DeletedSkillsSection />)
    open()

    expect(await screen.findByText("skillHub.deleted.loadFailed")).toBeTruthy()
    expect(screen.queryByText("skillHub.deleted.empty")).toBeNull()

    fireEvent.click(screen.getByRole("button", { name: "skillHub.deleted.retry" }))
    await waitFor(() => expect(screen.getByText("alpha")).toBeTruthy())
    expect(screen.queryByText("skillHub.deleted.loadFailed")).toBeNull()
  })

  it("reads the list again when reloadKey changes", async () => {
    apiRequestMock.mockImplementationOnce(() => json([record(1, "alpha")]))
    apiRequestMock.mockImplementationOnce(() => json([record(2, "beta")]))

    const { rerender } = render(<DeletedSkillsSection reloadKey={1} />)
    open()
    expect(await screen.findByText("alpha")).toBeTruthy()
    expect(apiRequestMock).toHaveBeenCalledTimes(1)

    rerender(<DeletedSkillsSection reloadKey={2} />)

    expect(await screen.findByText("beta")).toBeTruthy()
    expect(apiRequestMock).toHaveBeenCalledTimes(2)
    expect(apiRequestMock.mock.calls[1][0]).toBe(
      "http://api.local/api/skill-hub/deleted-records?page=1&size=50",
    )
  })
})
