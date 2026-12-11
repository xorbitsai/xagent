import React from "react"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const apiRequestMock = vi.hoisted(() => vi.fn())

vi.mock("@/lib/api-wrapper", () => ({ apiRequest: apiRequestMock }))
vi.mock("next/navigation", () => ({
  useParams: () => ({ name: "alpha" }),
  useRouter: () => ({ push: vi.fn() }),
}))
vi.mock("next/link", () => ({
  default: ({ children, href, ...rest }: { children: React.ReactNode; href: string }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}))
vi.mock("@/lib/utils", async () => {
  const actual = await vi.importActual<typeof import("@/lib/utils")>("@/lib/utils")
  return { ...actual, getApiUrl: () => "http://api.local" }
})
vi.mock("@/contexts/auth-context", () => ({ useAuth: () => ({ user: { id: "1" } }) }))
vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    locale: "en",
    t: (key: string, vars?: Record<string, string | number>) =>
      vars ? `${key}:${JSON.stringify(vars)}` : key,
  }),
}))
vi.mock("@/components/ui/markdown-renderer", () => ({
  MarkdownRenderer: ({ content }: { content: string }) => <div data-testid="skill-md">{content}</div>,
}))
vi.mock("@/components/skill-hub/markdown-editor", () => ({
  MarkdownEditor: ({ value }: { value: string }) => <textarea aria-label="editor" value={value} readOnly />,
}))

import SkillDetailPage from "./page-client"

const SKILL_URL = "http://api.local/api/skill-hub/installed/alpha"

const json = (body: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(body), { status }))
const later = <T,>(ms: number, value: () => Promise<T>) =>
  new Promise<void>((resolve) => setTimeout(resolve, ms)).then(value)

const skill = {
  name: "alpha",
  source: "user",
  scope: "personal",
  content: "# A",
  files: [],
  description: "",
  tags: [],
  path: "",
}
const restoreButton = { name: 'skillHub.history.restoreTitle:{"n":1}' }

function summary(versionNo: number) {
  return {
    version_no: versionNo,
    kind: versionNo === 3 ? "restore" : "save",
    created_at: "2026-11-01T10:00:00Z",
    actor_kind: "user",
    actor_user_id: 1,
    actor_source: "web",
    changed_files: { added: [], removed: [], modified: [] },
  }
}

// ./page-client.tsx has no top-level React import; this harness's JSX
// transform reads a global ``React`` when the component renders.
beforeEach(() => {
  vi.stubGlobal("React", React)
  apiRequestMock.mockReset()
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe("SkillDetailPage history", () => {
  it("keeps the history and the restore notice while the skill reloads", async () => {
    let restored = false
    let skillLoads = 0
    apiRequestMock.mockImplementation((url: string) => {
      if (url === SKILL_URL) {
        skillLoads += 1
        // The reload after the restore takes a moment, as on a real network.
        return skillLoads === 1
          ? json(skill)
          : later(50, () => json({ ...skill, content: "# Restored" }))
      }
      if (url === `${SKILL_URL}/restore`) {
        restored = true
        return json({ version_no: 3, restored_from: 1, restored: true })
      }
      return json({
        current_version_no: restored ? 3 : 2,
        items: restored ? [summary(3), summary(2), summary(1)] : [summary(2), summary(1)],
      })
    })

    render(<SkillDetailPage />)
    fireEvent.click(await screen.findByRole("button", { name: /skillHub\.history\.open/ }))
    await screen.findByText('skillHub.history.versionLabel:{"n":2}')
    const panel = screen.getByRole("region", { name: "skillHub.history.title" })

    fireEvent.click(screen.getByRole("button", restoreButton))
    const dialog = await screen.findByRole("alertdialog")
    fireEvent.click(within(dialog).getByRole("button", { name: "skillHub.history.restore" }))

    await screen.findByText('skillHub.history.versionLabel:{"n":3}')
    await later(120, async () => undefined)

    expect(skillLoads).toBe(2)
    expect(screen.getByText('skillHub.history.restored:{"from":1,"to":3}')).toBeInTheDocument()
    // The same panel element: it was not unmounted by the reload.
    expect(screen.getByRole("region", { name: "skillHub.history.title" })).toBe(panel)

    // Back on the skill, the page shows the restored SKILL.md.
    fireEvent.click(screen.getByRole("button", { name: /skillHub\.history\.backToSkill/ }))
    expect(screen.getByTestId("skill-md")).toHaveTextContent("# Restored")
  })

  // Opens History, restores version 1 and waits for the restore notice.
  async function restoreFirstVersion() {
    fireEvent.click(await screen.findByRole("button", { name: /skillHub\.history\.open/ }))
    await screen.findByText('skillHub.history.versionLabel:{"n":2}')
    fireEvent.click(screen.getByRole("button", restoreButton))
    const dialog = await screen.findByRole("alertdialog")
    fireEvent.click(within(dialog).getByRole("button", { name: "skillHub.history.restore" }))
    await screen.findByText('skillHub.history.restored:{"from":1,"to":3}')
  }

  const skillReads = () => apiRequestMock.mock.calls.filter(([url]) => url === SKILL_URL).length

  // The server for the restore tests: ``reads`` answers each read of the skill.
  function serve(reads: (count: number) => Promise<Response>) {
    apiRequestMock.mockImplementation((url: string) => {
      if (url === SKILL_URL) return reads(skillReads())
      if (url === `${SKILL_URL}/restore`) {
        return json({ version_no: 3, restored_from: 1, restored: true })
      }
      return json({ current_version_no: 2, items: [summary(2), summary(1)] })
    })
  }

  it("reads again before editing after a failed reload, and does not open the editor when that read fails", async () => {
    serve((count) => (count === 1 ? json(skill) : json({ detail: "boom" }, 500)))
    render(<SkillDetailPage />)
    await restoreFirstVersion()
    await waitFor(() => expect(skillReads()).toBe(2))
    await later(30, async () => undefined)
    const afterRestore = skillReads()

    // Leaving History reads the skill again, because the last read failed.
    fireEvent.click(screen.getByRole("button", { name: /skillHub\.history\.backToSkill/ }))
    await later(30, async () => undefined)
    expect(skillReads()).toBe(afterRestore + 1)

    fireEvent.click(screen.getByRole("button", { name: /skillHub\.detail\.edit/ }))

    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent("skillHub.detail.reloadBeforeEditFailed")
    expect(skillReads()).toBe(afterRestore + 2)
    expect(screen.queryByLabelText("editor")).toBeNull()
    expect(apiRequestMock.mock.calls.some(([, init]) => init?.method === "PUT")).toBe(false)
  })

  it("waits for the reload still running before opening the editor", async () => {
    serve((count) =>
      count === 1 ? json(skill) : later(50, () => json({ ...skill, content: "# Restored" })),
    )
    render(<SkillDetailPage />)
    await restoreFirstVersion()

    fireEvent.click(screen.getByRole("button", { name: /skillHub\.history\.backToSkill/ }))
    const edit = screen.getByRole("button", { name: /skillHub\.detail\.edit/ })
    fireEvent.click(edit)
    expect(edit).toBeDisabled()

    const editor = await screen.findByLabelText("editor")
    expect(editor).toHaveValue("# Restored")
    // Neither leaving History nor Edit started a read of its own.
    expect(skillReads()).toBe(2)
  })

  it.each([
    ["a personal skill stored in the database", { source: "user", scope: "personal" }, true],
    ["a skill read from the file system", { source: "user", scope: null }, false],
    ["a team skill", { source: "team", scope: "team" }, false],
  ])("shows History only for a personal skill stored in the database: %s", async (_label, fields, shown) => {
    apiRequestMock.mockImplementation(() => json({ ...skill, ...fields }))
    render(<SkillDetailPage />)
    await screen.findByRole("heading", { name: "alpha" })
    const open = screen.queryByRole("button", { name: /skillHub\.history\.open/ })
    expect(open !== null).toBe(shown)
  })
})
