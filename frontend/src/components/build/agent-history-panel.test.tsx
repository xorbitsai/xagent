import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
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

import { AgentHistoryPanel } from "./agent-history-panel"

const json = (body: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(body), { status }))

function summary(versionNo: number, overrides: Record<string, unknown> = {}) {
  return {
    version_no: versionNo,
    kind: versionNo === 1 ? "create" : "save",
    created_at: "2026-11-01T10:00:00Z",
    actor_kind: "user",
    actor_user_id: 1,
    actor_source: "web",
    changed_fields: versionNo === 1 ? [] : ["instructions"],
    ...overrides,
  }
}

// The server's canonical texts (``canonical_text``) of the default content below.
const CANONICAL_DEFAULTS = {
  execution_mode: '"balanced"',
  prompt_context_fields: "[]",
  suggested_prompts: "[]",
  models: '{"general": 3}',
  knowledge_bases: "[]",
  tool_categories: "null",
}

function detail(
  versionNo: number,
  instructions: string,
  skills: string[],
  canonical: Record<string, string>,
  overrides: Record<string, unknown> = {},
) {
  return {
    ...summary(versionNo),
    canonical: { ...CANONICAL_DEFAULTS, ...canonical },
    content: {
      instructions,
      execution_mode: "balanced",
      prompt_context_fields: [],
      suggested_prompts: [],
      skills,
      models: { general: 3 },
      knowledge_bases: [],
      tool_categories: null,
      ...overrides,
    },
  }
}

const page = (items: unknown[], current = 0) => json({ current_version_no: current, items })

/** A request the test answers when it chooses, to put reads in flight at the same time. */
function deferred() {
  let resolve!: (response: Response | Promise<Response>) => void
  const promise = new Promise<Response>((done) => {
    resolve = done
  })
  return { promise, resolve }
}

beforeEach(() => {
  apiRequestMock.mockReset()
})
afterEach(() => cleanup())

describe("AgentHistoryPanel", () => {
  it("says recording starts with the next change when there are no versions", async () => {
    apiRequestMock.mockImplementation(() => json({ current_version_no: 0, items: [] }))

    render(<AgentHistoryPanel agentId="5" />)

    expect(await screen.findByText("builds.editor.history.empty")).toBeInTheDocument()
    expect(apiRequestMock).toHaveBeenCalledWith(
      "http://api.local/api/agents/5/versions?page=1&size=50",
    )
  })

  it("lists each version with when, who, the entry point and the changed fields", async () => {
    apiRequestMock.mockImplementation(() =>
      json({
        current_version_no: 2,
        items: [
          summary(2, { actor_kind: "api_key", actor_user_id: 9, actor_source: "v1" }),
          summary(1),
        ],
      }),
    )

    render(<AgentHistoryPanel agentId="5" />)

    expect(
      await screen.findAllByText('builds.editor.history.versionLabel:{"n":2}'),
    ).not.toHaveLength(0)
    expect(screen.getByText("builds.editor.history.current")).toBeInTheDocument()
    expect(screen.getByText("builds.editor.history.kinds.save")).toBeInTheDocument()
    expect(
      screen.getByText(/builds\.editor\.history\.actors\.userWithKey:\{"id":9\} · builds\.editor\.history\.sources\.api/),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/builds\.editor\.history\.actors\.you · builds\.editor\.history\.sources\.web/),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        'builds.editor.history.changed:{"fields":"builds.editor.history.fields.instructions"}',
      ),
    ).toBeInTheDocument()
    expect(screen.getByText("builds.editor.history.firstVersion")).toBeInTheDocument()
  })

  it("compares two selected versions field by field", async () => {
    apiRequestMock.mockImplementation((url: string) => {
      if (url.endsWith("/versions/1")) return json(
          detail(1, "Be brief.\nUse English.", ["a"], {
            instructions: '"Be brief.\\nUse English."',
            skills: '["a"]',
          }),
        )
      if (url.endsWith("/versions/3"))
        return json(
          // An empty model slot is no change: the server's canonical texts are equal.
          detail(
            3,
            "Be brief.\nUse French.",
            ["a", "b"],
            { instructions: '"Be brief.\\nUse French."', skills: '["a", "b"]' },
            { models: { general: 3, fast: null } },
          ),
        )
      return json({ current_version_no: 3, items: [summary(3), summary(2), summary(1)] })
    })

    render(<AgentHistoryPanel agentId="5" />)
    const compare = await screen.findByRole("button", { name: /builds.editor.history.compare/ })
    expect(compare).toBeDisabled()
    fireEvent.click(screen.getByLabelText('builds.editor.history.versionLabel:{"n":3}'))
    fireEvent.click(screen.getByLabelText('builds.editor.history.versionLabel:{"n":1}'))
    fireEvent.click(compare)

    expect(
      await screen.findByText('builds.editor.history.compareTitle:{"from":1,"to":3}'),
    ).toBeInTheDocument()
    await waitFor(() =>
      expect(screen.getByText("builds.editor.history.fields.instructions")).toBeInTheDocument(),
    )
    const removed = Array.from(document.querySelectorAll('[data-diff="removed"]')).map(
      (node) => node.textContent,
    )
    const added = Array.from(document.querySelectorAll('[data-diff="added"]')).map(
      (node) => node.textContent,
    )
    expect(removed).toContain("-Use English.")
    expect(removed).not.toContain("-Be brief.")
    expect(added).toContain("+Use French.")
    expect(added).toContain('+  "b"')
    expect(screen.getByText("builds.editor.history.fields.skills")).toBeInTheDocument()
    expect(
      screen.getByText(/builds\.editor\.history\.unchangedFields:.*fields\.executionMode.*fields\.models/),
    ).toBeInTheDocument()
    expect(screen.queryByText("builds.editor.history.fields.models")).toBeNull()
    expect(screen.queryByText("builds.editor.history.replacedWhole")).toBeNull()

    fireEvent.click(screen.getByRole("button", { name: /builds.editor.history.closeCompare/ }))
    expect(await screen.findByText("builds.editor.history.title")).toBeInTheDocument()
  })

  it("offers a retry when the list cannot be read", async () => {
    apiRequestMock.mockImplementationOnce(() => json({ detail: "boom" }, 500))
    apiRequestMock.mockImplementation(() => json({ current_version_no: 0, items: [] }))

    render(<AgentHistoryPanel agentId="5" />)

    fireEvent.click(await screen.findByRole("button", { name: "builds.editor.history.retry" }))
    expect(await screen.findByText("builds.editor.history.empty")).toBeInTheDocument()
  })

  it("loads more versions without repeating the ones already shown", async () => {
    const first = Array.from({ length: 50 }, (_, i) => summary(60 - i))
    apiRequestMock.mockImplementation((url: string) =>
      // A version saved between the two reads shifts the second page by one.
      url.includes("page=2")
        ? page([summary(11), summary(10), summary(9)], 61)
        : page(first, 60),
    )

    render(<AgentHistoryPanel agentId="5" />)
    fireEvent.click(await screen.findByRole("button", { name: "builds.editor.history.loadMore" }))

    await waitFor(() =>
      expect(screen.getAllByRole("checkbox")).toHaveLength(52),
    )
    expect(apiRequestMock).toHaveBeenLastCalledWith(
      "http://api.local/api/agents/5/versions?page=2&size=50",
    )
    expect(screen.queryByRole("button", { name: "builds.editor.history.loadMore" })).toBeNull()
  })

  it("reloads the list when the current version changes", async () => {
    apiRequestMock.mockImplementation(() => page([summary(1)], 1))
    const { rerender } = render(<AgentHistoryPanel agentId="5" refreshKey={1} />)
    await screen.findByText("builds.editor.history.kinds.create")
    apiRequestMock.mockImplementation(() => page([summary(2), summary(1)], 2))

    rerender(<AgentHistoryPanel agentId="5" refreshKey={2} />)

    expect(await screen.findByText("builds.editor.history.kinds.save")).toBeInTheDocument()
    expect(apiRequestMock).toHaveBeenCalledTimes(2)
  })

  it("retries the page whose read failed", async () => {
    apiRequestMock.mockImplementation(() => page([summary(1)], 1))
    const { rerender } = render(<AgentHistoryPanel agentId="5" refreshKey={1} />)
    await screen.findByText("builds.editor.history.kinds.create")
    apiRequestMock.mockImplementationOnce(() => json({ detail: "boom" }, 500))
    rerender(<AgentHistoryPanel agentId="5" refreshKey={2} />)
    const retry = await screen.findByRole("button", { name: "builds.editor.history.retry" })
    apiRequestMock.mockImplementation(() => page([summary(2), summary(1)], 2))

    fireEvent.click(retry)

    expect(await screen.findByText("builds.editor.history.kinds.save")).toBeInTheDocument()
    expect(apiRequestMock).toHaveBeenLastCalledWith(
      "http://api.local/api/agents/5/versions?page=1&size=50",
    )
  })

  async function openCompare() {
    fireEvent.click(await screen.findByLabelText('builds.editor.history.versionLabel:{"n":2}'))
    fireEvent.click(screen.getByLabelText('builds.editor.history.versionLabel:{"n":1}'))
    fireEvent.click(screen.getByRole("button", { name: /builds.editor.history.compare/ }))
  }

  it("offers a retry when the versions to compare cannot be read", async () => {
    let failing = true
    apiRequestMock.mockImplementation((url: string) => {
      if (url.includes("/versions/")) {
        if (failing) return json({ detail: "boom" }, 500)
        const older = url.endsWith("/1")
        return json(
          detail(older ? 1 : 2, older ? "old" : "new", [], {
            instructions: older ? '"old"' : '"new"',
            skills: "[]",
          }),
        )
      }
      return page([summary(2), summary(1)], 2)
    })
    render(<AgentHistoryPanel agentId="5" />)
    await openCompare()

    expect(await screen.findByText("builds.editor.history.compareFailed")).toBeInTheDocument()
    failing = false
    fireEvent.click(screen.getByRole("button", { name: "builds.editor.history.retry" }))

    expect(await screen.findByText("builds.editor.history.fields.instructions")).toBeInTheDocument()
    expect(screen.queryByText("builds.editor.history.compareFailed")).toBeNull()
  })

  it("offers a rollback on every version but the current one, to editors only", async () => {
    apiRequestMock.mockImplementation(() => page([summary(3), summary(2), summary(1)], 3))
    const { rerender } = render(<AgentHistoryPanel agentId="5" canEdit />)
    await screen.findByText('builds.editor.history.versionLabel:{"n":3}')

    expect(screen.getAllByRole("button", { name: /builds.editor.history.rollback.action/ })).toHaveLength(2)

    rerender(<AgentHistoryPanel agentId="5" canEdit={false} />)
    expect(screen.queryByRole("button", { name: /builds.editor.history.rollback.action/ })).toBeNull()
  })

  it("names the version a rollback restored", async () => {
    apiRequestMock.mockImplementation(() =>
      page([summary(2, { kind: "rollback", restored_from_version_no: 1 }), summary(1)], 2),
    )
    render(<AgentHistoryPanel agentId="5" />)

    expect(await screen.findByText('builds.editor.history.kinds.rollbackFrom:{"n":1}')).toBeInTheDocument()
  })

  it("asks the caller to reload after a rollback", async () => {
    // The content changed after the preview to equal version 1: the server records nothing and the caller still reloads.
    apiRequestMock.mockImplementation((url: string) => {
      if (url.includes("/rollback-preview"))
        return json({ version_no: 1, current_version_no: 2, changed_fields: ["instructions"], kept_models: [], problems: [], can_roll_back: true })
      if (url.endsWith("/rollback")) return json({ status: "no_change", version_no: 2, restored_from_version_no: 1 })
      return page([summary(2), summary(1)], 2)
    })
    const onRolledBack = vi.fn()
    render(<AgentHistoryPanel agentId="5" canEdit onRolledBack={onRolledBack} />)

    fireEvent.click(await screen.findByRole("button", { name: /builds.editor.history.rollback.action/ }))
    await screen.findByText(/builds.editor.history.rollback.changes/)
    fireEvent.click(screen.getByRole("button", { name: /builds.editor.history.rollback.confirm/ }))

    await waitFor(() => expect(onRolledBack).toHaveBeenCalledTimes(1))
  })

  it("says when a field is too long to compare line by line", async () => {
    const lines = (word: string) => Array.from({ length: 2001 }, (_, i) => `${word} ${i}`).join("\n")
    apiRequestMock.mockImplementation((url: string) => {
      if (url.endsWith("/versions/1")) return json(detail(1, lines("old"), [], { instructions: '"old lines"', skills: "[]" }))
      if (url.endsWith("/versions/2")) return json(detail(2, lines("new"), [], { instructions: '"new lines"', skills: "[]" }))
      return page([summary(2), summary(1)], 2)
    })
    render(<AgentHistoryPanel agentId="5" />)
    await openCompare()

    expect(await screen.findByText("builds.editor.history.replacedWhole")).toBeInTheDocument()
  })

  it.each([
    // The canonical texts are what the server returns for these stored rows
    // (test_version_canonical_text_tells_repaired_model_slots_apart); the
    // content is what the browser receives: 0.0 and 1.0 arrive as 0 and 1.
    ["0.0 → null", { general: 0 }, { general: null }, '{"general": 0.0}', "{}", '-  "general": 0', '+  "general": null'],
    ["1.0 → 1", { general: 1 }, { general: 1 }, '{"general": 1.0}', '{"general": 1}', '-{"general": 1.0}', '+{"general": 1}'],
  ])(
    "marks Models changed for a %s repair",
    async (_name, olderModels, newerModels, olderText, newerText, removedLine, addedLine) => {
      apiRequestMock.mockImplementation((url: string) => {
        if (url.endsWith("/versions/1"))
          return json(
            detail(1, "x", [], { instructions: '"x"', skills: "[]", models: olderText }, { models: olderModels }),
          )
        if (url.endsWith("/versions/2"))
          return json(
            detail(2, "x", [], { instructions: '"x"', skills: "[]", models: newerText }, { models: newerModels }),
          )
        return page([summary(2), summary(1)], 2)
      })
      render(<AgentHistoryPanel agentId="5" />)
      fireEvent.click(await screen.findByLabelText('builds.editor.history.versionLabel:{"n":2}'))
      fireEvent.click(screen.getByLabelText('builds.editor.history.versionLabel:{"n":1}'))
      fireEvent.click(screen.getByRole("button", { name: /builds.editor.history.compare/ }))

      expect(await screen.findByText("builds.editor.history.fields.models")).toBeInTheDocument()
      expect(screen.queryByText("builds.editor.history.noDifferences")).toBeNull()
      const removed = Array.from(document.querySelectorAll('[data-diff="removed"]')).map((n) => n.textContent)
      const added = Array.from(document.querySelectorAll('[data-diff="added"]')).map((n) => n.textContent)
      expect(removed).toContain(removedLine)
      expect(added).toContain(addedLine)
    },
  )

  describe("reads that overlap", () => {
    const labelOf = (n: number) => `builds.editor.history.versionLabel:{"n":${n}}`

    it("an older first page does not replace the reloaded list", async () => {
      const a = deferred()
      const b = deferred()
      apiRequestMock.mockImplementationOnce(() => a.promise).mockImplementationOnce(() => b.promise)
      const { rerender } = render(<AgentHistoryPanel agentId="5" refreshKey={3} />)
      rerender(<AgentHistoryPanel agentId="5" refreshKey={4} />)

      await act(async () => {
        b.resolve(await page([summary(4), summary(3), summary(2), summary(1)], 4))
      })
      await act(async () => {
        a.resolve(await page([summary(3), summary(2), summary(1)], 3))
      })

      expect(screen.getByLabelText(labelOf(4))).toBeInTheDocument()
      const badges = screen.getAllByText("builds.editor.history.current")
      expect(badges).toHaveLength(1)
      expect(badges[0].closest("li")).toContainElement(screen.getByLabelText(labelOf(4)))
    })

    it("an older second page is not appended to the reloaded list", async () => {
      const firstPage = Array.from({ length: 50 }, (_, i) => summary(51 - i))
      const reloaded = Array.from({ length: 50 }, (_, i) => summary(52 - i))
      const p2 = deferred()
      const b = deferred()
      apiRequestMock
        .mockImplementationOnce(() => page(firstPage, 51))
        .mockImplementationOnce(() => p2.promise)
        .mockImplementationOnce(() => b.promise)
      const { rerender } = render(<AgentHistoryPanel agentId="5" refreshKey={51} />)
      fireEvent.click(await screen.findByRole("button", { name: "builds.editor.history.loadMore" }))
      rerender(<AgentHistoryPanel agentId="5" refreshKey={52} />)

      await act(async () => {
        b.resolve(await page(reloaded, 52))
      })
      await act(async () => {
        p2.resolve(await page([summary(1)], 51))
      })

      expect(screen.getAllByRole("checkbox")).toHaveLength(50)
      expect(screen.getByLabelText(labelOf(52))).toBeInTheDocument()
      expect(screen.getByLabelText(labelOf(3))).toBeInTheDocument()
      expect(screen.queryByLabelText(labelOf(1))).toBeNull()
      apiRequestMock.mockImplementationOnce(() => page([summary(2), summary(1)], 52))
      fireEvent.click(screen.getByRole("button", { name: "builds.editor.history.loadMore" }))
      await waitFor(() => expect(screen.getAllByRole("checkbox")).toHaveLength(52))
      expect(screen.getByLabelText(labelOf(2))).toBeInTheDocument()
    })

    it("an older read's failure shows no error", async () => {
      const a = deferred()
      const b = deferred()
      apiRequestMock.mockImplementationOnce(() => a.promise).mockImplementationOnce(() => b.promise)
      const { rerender } = render(<AgentHistoryPanel agentId="5" refreshKey={1} />)
      rerender(<AgentHistoryPanel agentId="5" refreshKey={2} />)

      await act(async () => {
        b.resolve(await page([summary(2), summary(1)], 2))
      })
      await act(async () => {
        a.resolve(await json({ detail: "boom" }, 500))
      })

      expect(screen.queryByText("builds.editor.history.loadFailed")).toBeNull()
      expect(screen.getByLabelText(labelOf(2))).toBeInTheDocument()
    })

    it("an older read does not end the loading state", async () => {
      const a = deferred()
      const b = deferred()
      apiRequestMock.mockImplementationOnce(() => a.promise).mockImplementationOnce(() => b.promise)
      const { rerender } = render(<AgentHistoryPanel agentId="5" refreshKey={1} />)
      rerender(<AgentHistoryPanel agentId="5" refreshKey={2} />)

      await act(async () => {
        a.resolve(await page([summary(1)], 1))
      })

      expect(document.querySelector(".animate-spin")).not.toBeNull()
      expect(screen.queryByText("builds.editor.history.empty")).toBeNull()
      await act(async () => {
        b.resolve(await page([summary(2), summary(1)], 2))
      })
      expect(document.querySelector(".animate-spin")).toBeNull()
      expect(screen.getByLabelText(labelOf(2))).toBeInTheDocument()
    })
  })
})
