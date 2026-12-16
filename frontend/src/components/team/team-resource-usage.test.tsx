import React from "react"
import { cleanup, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const apiRequestMock = vi.hoisted(() => vi.fn())

vi.mock("@/lib/api-wrapper", () => ({ apiRequest: apiRequestMock }))
vi.mock("@/lib/utils", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/utils")>()),
  getApiUrl: () => "http://api.local",
}))

vi.mock("next/link", () => ({
  default: ({
    children,
    href,
    ...props
  }: React.AnchorHTMLAttributes<HTMLAnchorElement> & { href: string }) => (
    <a href={href} {...props}>{children}</a>
  ),
}))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    t: (key: string, vars?: Record<string, string | number>) =>
      vars ? `${key}|${Object.values(vars).join("|")}` : key,
  }),
}))

import { TeamResourceUsage } from "./team-resource-usage"

function ref(overrides: Record<string, unknown> = {}) {
  return { id: 5, name: "Agent A", status: "draft", visibility: "team", origin: null, ...overrides }
}

function answer(status: number, body: unknown) {
  apiRequestMock.mockResolvedValue({ status, json: () => Promise.resolve(body) })
}

function renderUsage() {
  return render(
    <TeamResourceUsage
      source={{ kind: "connector", connectorType: "mcp", connectorId: 3 }}
    />,
  )
}

describe("TeamResourceUsage", () => {
  beforeEach(() => { apiRequestMock.mockReset() })
  afterEach(() => { cleanup() })

  it("shows the loading state before the answer arrives", () => {
    apiRequestMock.mockReturnValue(new Promise(() => {}))
    renderUsage()
    expect(screen.getByText("teamReferences.usage.loading")).toBeInTheDocument()
  })

  it("shows the count and the agent names as links", async () => {
    answer(200, {
      references: [
        ref({ id: 5, name: "Agent A", status: "published" }),
        ref({ id: 6, name: "Agent B", status: "archived", visibility: "admins", origin: "workforce_generated_manager" }),
      ],
      has_hidden_references: false,
    })
    renderUsage()

    expect(await screen.findByText("teamReferences.usage.title|2")).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Agent A" })).toHaveAttribute("href", "/build/5")
    expect(screen.getByRole("link", { name: "Agent B" })).toHaveAttribute("target", "_blank")
    expect(screen.queryByText("teamReferences.usage.hidden")).toBeNull()
  })

  it("says nothing uses it when the list is empty and nothing is hidden", async () => {
    answer(200, { references: [], has_hidden_references: false })
    renderUsage()
    expect(await screen.findByText("teamReferences.usage.none")).toBeInTheDocument()
    expect(screen.queryByText(/teamReferences.usage.title/)).toBeNull()
  })

  it("shows the hidden-agents line without a count", async () => {
    answer(200, { references: [ref()], has_hidden_references: true })
    renderUsage()
    expect(await screen.findByText("teamReferences.usage.hidden")).toBeInTheDocument()
    expect(screen.getByText("teamReferences.usage.title|1")).toBeInTheDocument()
  })

  it("does not claim zero agents when only hidden agents use it", async () => {
    answer(200, { references: [], has_hidden_references: true })
    renderUsage()
    expect(await screen.findByText("teamReferences.usage.hiddenOnly")).toBeInTheDocument()
    expect(screen.queryByText("teamReferences.usage.hidden")).toBeNull()
    expect(screen.queryByText("teamReferences.usage.none")).toBeNull()
    expect(screen.queryByText(/teamReferences.usage.title/)).toBeNull()
    expect(screen.queryByText("teamReferences.usage.title|0")).toBeNull()
  })

  it("shows the unavailable notice, never zero, when the answer cannot be read", async () => {
    answer(500, {})
    renderUsage()
    expect(await screen.findByText("teamReferences.usage.unavailable")).toBeInTheDocument()
    expect(screen.queryByText("teamReferences.usage.none")).toBeNull()
    expect(screen.queryByText(/teamReferences.usage.title/)).toBeNull()
    expect(screen.queryByText(/\|0$/)).toBeNull()
  })

  it("ignores an answer for a resource it no longer shows", async () => {
    let answerFirst!: (value: unknown) => void
    apiRequestMock
      .mockReturnValueOnce(new Promise((resolve) => { answerFirst = resolve }))
      .mockResolvedValueOnce({
        status: 200,
        json: () => Promise.resolve({ references: [ref({ id: 6, name: "Agent B" })], has_hidden_references: false }),
      })
    const { rerender } = renderUsage()
    rerender(
      <TeamResourceUsage
        source={{ kind: "connector", connectorType: "mcp", connectorId: 4 }}
      />,
    )
    expect(await screen.findByRole("link", { name: "Agent B" })).toBeInTheDocument()

    answerFirst({
      status: 200,
      json: () => Promise.resolve({ references: [ref()], has_hidden_references: false }),
    })
    await new Promise((resolve) => setTimeout(resolve, 0))

    expect(screen.getByRole("link", { name: "Agent B" })).toBeInTheDocument()
    expect(screen.queryByRole("link", { name: "Agent A" })).toBeNull()
  })
})
