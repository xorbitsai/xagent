import React from "react"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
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

import { MAX_RENDERED_DIFF_LINES, SkillHistoryPanel } from "./skill-history-panel"

const BASE = "http://api.local/api/skill-hub/installed/alpha"

const json = (body: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(body), { status }))

const noChanges = { added: [], removed: [], modified: [] }

function summary(versionNo: number, overrides: Record<string, unknown> = {}) {
  return {
    version_no: versionNo,
    kind: versionNo === 1 ? "create" : "save",
    created_at: "2026-11-01T10:00:00Z",
    actor_kind: "user",
    actor_user_id: 1,
    actor_source: "web",
    changed_files: versionNo === 1 ? noChanges : { ...noChanges, modified: ["SKILL.md"] },
    ...overrides,
  }
}

function file(path: string, content: string | null, sha256 = `sha-${path}-${content}`) {
  return { path, size_bytes: content?.length ?? 3, sha256, content }
}

const page = (items: unknown[], current: number) =>
  json({ current_version_no: current, items })

const restoreButton = (versionNo: number) => ({
  name: `skillHub.history.restoreTitle:{"n":${versionNo}}`,
})

beforeEach(() => {
  apiRequestMock.mockReset()
})
afterEach(() => cleanup())

describe("SkillHistoryPanel", () => {
  it("lists each version with when, who, the entry point and the files it changed", async () => {
    apiRequestMock.mockImplementation(() =>
      page(
        [
          summary(3, {
            kind: "restore",
            actor_kind: "api_key",
            actor_user_id: 2,
            actor_source: "v1",
            changed_files: { added: ["new.md"], removed: ["old.md"], modified: ["SKILL.md"] },
          }),
          summary(2),
          summary(1),
        ],
        3,
      ),
    )

    render(<SkillHistoryPanel name="alpha" />)

    expect(await screen.findByText('skillHub.history.versionLabel:{"n":3}')).toBeInTheDocument()
    expect(apiRequestMock).toHaveBeenCalledWith(`${BASE}/versions?page=1&size=50`)
    expect(screen.getByText("skillHub.history.kinds.restore")).toBeInTheDocument()
    expect(screen.getByText('skillHub.history.changedAdded:{"paths":"new.md"}')).toBeInTheDocument()
    expect(screen.getByText('skillHub.history.changedRemoved:{"paths":"old.md"}')).toBeInTheDocument()
    expect(screen.getAllByText('skillHub.history.changedModified:{"paths":"SKILL.md"}')).toHaveLength(2)
    expect(screen.getByText("skillHub.history.firstVersion")).toBeInTheDocument()
    const newest = screen.getByText('skillHub.history.versionLabel:{"n":3}').closest("li") as HTMLElement
    expect(
      within(newest).getByText(/builds\.editor\.history\.actors\.userWithKey.*builds\.editor\.history\.sources\.api/),
    ).toBeInTheDocument()
  })

  it("says recording starts with the next change when there are no versions", async () => {
    apiRequestMock.mockImplementation(() => page([], 0))
    render(<SkillHistoryPanel name="alpha" />)
    expect(await screen.findByText("skillHub.history.empty")).toBeInTheDocument()
  })

  it("says the history is not available when the server does not find the skill", async () => {
    apiRequestMock.mockImplementation(() => json({ detail: "Skill not found" }, 404))
    render(<SkillHistoryPanel name="alpha" />)
    expect(await screen.findByText("skillHub.history.unavailable")).toBeInTheDocument()
    expect(apiRequestMock).toHaveBeenCalledWith(`${BASE}/versions?page=1&size=50`)
  })

  it("offers restore for every version except the current one, named with its version", async () => {
    apiRequestMock.mockImplementation(() => page([summary(2), summary(1)], 2))
    render(<SkillHistoryPanel name="alpha" />)
    await screen.findByText('skillHub.history.versionLabel:{"n":2}')

    const restoreButtons = screen.getAllByRole("button", restoreButton(1))
    expect(restoreButtons).toHaveLength(1)
    expect(restoreButtons[0].closest("li")).toHaveTextContent('skillHub.history.versionLabel:{"n":1}')
    expect(screen.queryByRole("button", restoreButton(2))).toBeNull()
  })

  it("restores a version after confirming, then reloads the list", async () => {
    let restored = false
    apiRequestMock.mockImplementation((url: string) => {
      if (url === `${BASE}/restore`) {
        restored = true
        return json({ version_no: 3, restored_from: 1, restored: true })
      }
      return restored
        ? page([summary(3, { kind: "restore" }), summary(2), summary(1)], 3)
        : page([summary(2), summary(1)], 2)
    })
    const onRestored = vi.fn()
    render(<SkillHistoryPanel name="alpha" onRestored={onRestored} />)
    await screen.findByText('skillHub.history.versionLabel:{"n":2}')

    fireEvent.click(screen.getByRole("button", restoreButton(1)))
    const dialog = await screen.findByRole("alertdialog")
    expect(
      within(dialog).getByText('skillHub.history.restoreDescription:{"n":1,"name":"alpha"}'),
    ).toBeInTheDocument()
    fireEvent.click(within(dialog).getByRole("button", { name: "skillHub.history.restore" }))

    await waitFor(() => expect(onRestored).toHaveBeenCalledWith(3))
    const post = apiRequestMock.mock.calls.find(([url]) => url === `${BASE}/restore`)
    expect(post?.[1]).toMatchObject({ method: "POST", body: JSON.stringify({ version_no: 1 }) })
    expect(await screen.findByText('skillHub.history.restored:{"from":1,"to":3}')).toBeInTheDocument()
    expect(await screen.findByText("skillHub.history.kinds.restore")).toBeInTheDocument()
  })

  it("shows the server's reason when a restore is refused", async () => {
    apiRequestMock.mockImplementation((url: string) =>
      url === `${BASE}/restore`
        ? json({ detail: "Skill files exceed size budget." }, 400)
        : page([summary(2), summary(1)], 2),
    )
    const onRestored = vi.fn()
    render(<SkillHistoryPanel name="alpha" onRestored={onRestored} />)
    await screen.findByText('skillHub.history.versionLabel:{"n":2}')

    fireEvent.click(screen.getByRole("button", restoreButton(1)))
    const dialog = await screen.findByRole("alertdialog")
    fireEvent.click(within(dialog).getByRole("button", { name: "skillHub.history.restore" }))

    expect(
      await screen.findByText(
        'skillHub.history.restoreFailed:{"error":"Skill files exceed size budget."}',
      ),
    ).toBeInTheDocument()
    expect(onRestored).not.toHaveBeenCalled()
  })

  it("compares two versions file by file, line by line for text", async () => {
    apiRequestMock.mockImplementation((url: string) => {
      if (url === `${BASE}/versions/1`) {
        return json({
          ...summary(1),
          files: [
            file("SKILL.md", "# Alpha\nold line\n"),
            file("same.md", "same", "sha-same"),
            file("gone.md", "bye"),
            file("logo.bin", null, "sha-bin-1"),
          ],
        })
      }
      if (url === `${BASE}/versions/2`) {
        return json({
          ...summary(2),
          files: [
            file("SKILL.md", "# Alpha\nnew line\n"),
            file("same.md", "same", "sha-same"),
            file("added.md", "hello"),
            file("logo.bin", null, "sha-bin-2"),
          ],
        })
      }
      return page([summary(2), summary(1)], 2)
    })
    render(<SkillHistoryPanel name="alpha" />)
    await screen.findByText('skillHub.history.versionLabel:{"n":2}')

    fireEvent.click(screen.getByRole("checkbox", { name: 'skillHub.history.versionLabel:{"n":2}' }))
    fireEvent.click(screen.getByRole("checkbox", { name: 'skillHub.history.versionLabel:{"n":1}' }))
    fireEvent.click(screen.getByRole("button", { name: /skillHub\.history\.compare$/ }))

    const skillMd = (await screen.findByText("SKILL.md")).closest("[data-file]") as HTMLElement
    expect(within(skillMd).getByText("skillHub.history.fileModified")).toBeInTheDocument()
    expect(skillMd.querySelector('[data-diff="removed"]')).toHaveTextContent("old line")
    expect(skillMd.querySelector('[data-diff="added"]')).toHaveTextContent("new line")
    const added = screen.getByText("added.md").closest("[data-file]") as HTMLElement
    expect(within(added).getByText("skillHub.history.fileAdded")).toBeInTheDocument()
    expect(added.querySelector('[data-diff="added"]')).toHaveTextContent("hello")
    const gone = screen.getByText("gone.md").closest("[data-file]") as HTMLElement
    expect(within(gone).getByText("skillHub.history.fileRemoved")).toBeInTheDocument()
    const binary = screen.getByText("logo.bin").closest("[data-file]") as HTMLElement
    expect(within(binary).getByText("skillHub.history.binaryFile")).toBeInTheDocument()
    expect(screen.queryByText("same.md")).toBeNull()
  })
  it("keeps the last two picks when a third version is picked", async () => {
    apiRequestMock.mockImplementation((url: string) => {
      const match = /\/versions\/(\d+)$/.exec(url)
      if (match) return json({ ...summary(Number(match[1])), files: [] })
      return page([summary(3), summary(2), summary(1)], 3)
    })
    render(<SkillHistoryPanel name="alpha" />)
    await screen.findByText('skillHub.history.versionLabel:{"n":3}')
    const pick = (n: number) =>
      screen.getByRole("checkbox", { name: `skillHub.history.versionLabel:{"n":${n}}` })

    fireEvent.click(pick(1))
    fireEvent.click(pick(2))
    fireEvent.click(pick(3))

    expect(pick(1)).not.toBeChecked()
    expect(pick(2)).toBeChecked()
    expect(pick(3)).toBeChecked()
    fireEvent.click(screen.getByRole("button", { name: /skillHub\.history\.compare$/ }))
    await waitFor(() => expect(apiRequestMock).toHaveBeenCalledWith(`${BASE}/versions/3`))
    expect(apiRequestMock).toHaveBeenCalledWith(`${BASE}/versions/2`)
    expect(apiRequestMock).not.toHaveBeenCalledWith(`${BASE}/versions/1`)
  })

  it("loads the next page with Load more", async () => {
    const firstPage = Array.from({ length: 50 }, (_, i) => summary(60 - i))
    const secondPage = Array.from({ length: 10 }, (_, i) => summary(10 - i))
    apiRequestMock.mockImplementation((url: string) =>
      url === `${BASE}/versions?page=2&size=50` ? page(secondPage, 60) : page(firstPage, 60),
    )
    render(<SkillHistoryPanel name="alpha" />)
    await screen.findByText('skillHub.history.versionLabel:{"n":60}')
    expect(screen.queryByText('skillHub.history.versionLabel:{"n":1}')).toBeNull()

    fireEvent.click(screen.getByRole("button", { name: "skillHub.history.loadMore" }))

    const oldest = (await screen.findByText('skillHub.history.versionLabel:{"n":1}')).closest(
      "li",
    ) as HTMLElement
    expect(apiRequestMock).toHaveBeenCalledWith(`${BASE}/versions?page=2&size=50`)
    expect(within(oldest).getByText("skillHub.history.firstVersion")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "skillHub.history.loadMore" })).toBeNull()
  })

  it("says the network failed when a restore cannot be sent", async () => {
    apiRequestMock.mockImplementation((url: string) =>
      url === `${BASE}/restore`
        ? Promise.reject(new TypeError("fetch failed"))
        : page([summary(2), summary(1)], 2),
    )
    const onRestored = vi.fn()
    render(<SkillHistoryPanel name="alpha" onRestored={onRestored} />)
    await screen.findByText('skillHub.history.versionLabel:{"n":2}')
    const listReads = () =>
      apiRequestMock.mock.calls.filter(([url]) => String(url).includes("/versions?")).length
    const before = listReads()

    fireEvent.click(screen.getByRole("button", restoreButton(1)))
    const dialog = await screen.findByRole("alertdialog")
    fireEvent.click(within(dialog).getByRole("button", { name: "skillHub.history.restore" }))

    expect(
      await screen.findByText(
        'skillHub.history.restoreFailed:{"error":"skillHub.history.networkError"}',
      ),
    ).toBeInTheDocument()
    expect(onRestored).not.toHaveBeenCalled()
    expect(listReads()).toBe(before)
  })

  it("says the files already matched when the restore recorded no version", async () => {
    apiRequestMock.mockImplementation((url: string) =>
      url === `${BASE}/restore`
        ? json({ version_no: 3, restored_from: 1, restored: false })
        : page([summary(2), summary(1)], 2),
    )
    render(<SkillHistoryPanel name="alpha" />)
    await screen.findByText('skillHub.history.versionLabel:{"n":2}')

    fireEvent.click(screen.getByRole("button", restoreButton(1)))
    const dialog = await screen.findByRole("alertdialog")
    fireEvent.click(within(dialog).getByRole("button", { name: "skillHub.history.restore" }))

    expect(await screen.findByText('skillHub.history.restoreUnchanged:{"n":1}')).toBeInTheDocument()
    expect(screen.queryByText(/skillHub\.history\.restored:/)).toBeNull()
  })

  it("renders at most a bounded number of lines of one file's difference", async () => {
    const long = Array.from({ length: MAX_RENDERED_DIFF_LINES + 5 }, (_, i) => `line ${i}`).join("\n")
    apiRequestMock.mockImplementation((url: string) => {
      if (url === `${BASE}/versions/1`) return json({ ...summary(1), files: [] })
      if (url === `${BASE}/versions/2`) return json({ ...summary(2), files: [file("big.md", long)] })
      return page([summary(2), summary(1)], 2)
    })
    render(<SkillHistoryPanel name="alpha" />)
    await screen.findByText('skillHub.history.versionLabel:{"n":2}')
    fireEvent.click(screen.getByRole("checkbox", { name: 'skillHub.history.versionLabel:{"n":2}' }))
    fireEvent.click(screen.getByRole("checkbox", { name: 'skillHub.history.versionLabel:{"n":1}' }))
    fireEvent.click(screen.getByRole("button", { name: /skillHub\.history\.compare$/ }))

    const big = (await screen.findByText("big.md")).closest("[data-file]") as HTMLElement
    expect(big.querySelectorAll("[data-diff]")).toHaveLength(MAX_RENDERED_DIFF_LINES)
    expect(
      within(big).getByText(
        `skillHub.history.linesHidden:${JSON.stringify({ shown: MAX_RENDERED_DIFF_LINES, hidden: 5 })}`,
      ),
    ).toBeInTheDocument()
  })
})
