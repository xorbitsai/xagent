import React from "react"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const apiRequestMock = vi.hoisted(() => vi.fn())
const toastErrorMock = vi.hoisted(() => vi.fn())
const toastWarningMock = vi.hoisted(() => vi.fn())
const toastSuccessMock = vi.hoisted(() => vi.fn())
const authMock = vi.hoisted(() => ({
  user: { id: 1, is_admin: false },
  inTeam: true,
}))

// `api.post` is the JSON-body wrapper over `apiRequest`; the mock routes it
// through the same spy so every request is observed in one place.
vi.mock("@/lib/api-wrapper", () => ({
  apiRequest: apiRequestMock,
  api: {
    post: (url: string, data?: unknown) =>
      apiRequestMock(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: data ? JSON.stringify(data) : undefined,
      }),
  },
}))

// Partial mock: only the API base URL is stubbed. Replacing the whole module
// strips `cn`, which every rendered UI primitive calls.
vi.mock("@/lib/utils", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/utils")>()),
  getApiUrl: () => "http://api.local",
}))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    locale: "en",
    t: (key: string, vars?: Record<string, string | number>) => {
      if (vars?.name) {
        return `${key}:${vars.name}`
      }
      if (vars?.owners) {
        return `${key}:${vars.owners}`
      }

      return key
    },
  }),
}))

vi.mock("@/contexts/auth-context", () => ({
  useAuth: () => authMock,
}))

vi.mock("sonner", () => ({
  toast: {
    error: toastErrorMock,
    success: toastSuccessMock,
    warning: toastWarningMock,
  },
}))

vi.mock("lucide-react", () => {
  const Icon = (props: React.SVGProps<SVGSVGElement>) => <svg {...props} />
  return {
    AlertTriangle: Icon,
    ExternalLink: Icon,
    Info: Icon,
    Loader2: Icon,
    Plus: Icon,
    FileText: Icon,
    FolderOpen: Icon,
    Globe: Icon,
    HardDrive: Icon,
    Database: Icon,
    Plug: Icon,
    Search: Icon,
    Settings2: Icon,
    Trash2: Icon,
    UploadCloud: Icon,
    Users: Icon,
    X: Icon,
  }
})

vi.mock("@/components/ui/button", () => ({
  Button: ({ children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) => <button {...props}>{children}</button>,
  buttonVariants: () => "",
}))

vi.mock("@/components/ui/search-input", () => ({
  SearchInput: ({ value, onChange, containerClassName: _containerClassName, ...props }: { value: string; onChange: (value: string) => void; containerClassName?: string }) => (
    <input {...props} value={value} onChange={(event) => onChange(event.target.value)} />
  ),
}))

vi.mock("@/components/ui/badge", () => ({
  Badge: ({ children }: { children: React.ReactNode }) => <span>{children}</span>,
}))

vi.mock("@/components/ui/card", () => ({
  Card: ({ children, ...props }: React.HTMLAttributes<HTMLDivElement>) => <div {...props}>{children}</div>,
}))

vi.mock("@/components/ui/sheet", () => ({
  Sheet: ({ open, children }: { open: boolean; children: React.ReactNode }) => (open ? <div>{children}</div> : null),
  SheetContent: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  SheetHeader: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  SheetTitle: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  SheetDescription: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
}))

vi.mock("@/components/kb/knowledge-base-detail", () => ({
  KnowledgeBaseDetailContent: ({ collectionName }: { collectionName: string }) => <div>{collectionName}</div>,
}))

vi.mock("@/components/kb/knowledge-base-creation-dialog", () => ({
  KnowledgeBaseCreationDialog: () => null,
}))

vi.mock("@/components/ui/confirm-dialog", () => ({
  ConfirmDialog: ({ isOpen, onConfirm }: { isOpen: boolean; onConfirm: () => void }) => (
    isOpen ? <button onClick={onConfirm}>confirm-delete</button> : null
  ),
}))

import { KnowledgeBasePage } from "./knowledge-base"

function createJsonResponse(body: unknown, ok = true) {
  return {
    ok,
    status: ok ? 200 : 500,
    json: vi.fn().mockResolvedValue(body),
  }
}

function createStatusResponse(status: number, body?: unknown) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: vi.fn().mockResolvedValue(body ?? {}),
  }
}

const ONE_COLLECTION = {
  collections: [{
    name: "demo",
    documents: 1,
    parses: 0,
    chunks: 2,
    embeddings: 3,
    document_names: ["report.pdf"],
    ownership: "personal",
  }],
}

describe("KnowledgeBasePage", () => {
  beforeEach(() => {
    authMock.user.is_admin = false
    apiRequestMock.mockReset()
    toastErrorMock.mockReset()
    toastWarningMock.mockReset()
    toastSuccessMock.mockReset()
  })

  afterEach(() => {
    cleanup()
  })

  it("shows owner email instead of an opaque username to administrators", async () => {
    authMock.user.is_admin = true
    apiRequestMock.mockImplementation((url: string) => {
      if (url === "http://api.local/api/kb/collections") {
        return Promise.resolve(createJsonResponse({
          collections: [{
            ...ONE_COLLECTION.collections[0],
            owners: [2],
          }],
        }))
      }
      if (url.startsWith("http://api.local/api/admin/users?")) {
        return Promise.resolve(createJsonResponse({
          users: [{
            id: 2,
            username: "acct_0123456789abcdef0123456789abcdef",
            email: "owner@example.com",
          }],
          pages: 1,
        }))
      }
      throw new Error(`Unhandled apiRequest: ${url}`)
    })

    render(<KnowledgeBasePage />)

    expect(await screen.findByText("kb.card.ownerLabel:owner@example.com")).toBeInTheDocument()
    expect(screen.queryByText(/acct_0123456789abcdef/)).not.toBeInTheDocument()
  })

  it("formats an incomplete owner fallback with the account ID convention", async () => {
    authMock.user.is_admin = true
    apiRequestMock.mockImplementation((url: string) => {
      if (url === "http://api.local/api/kb/collections") {
        return Promise.resolve(createJsonResponse({
          collections: [{
            ...ONE_COLLECTION.collections[0],
            owners: [2],
          }],
        }))
      }
      if (url.startsWith("http://api.local/api/admin/users?")) {
        return Promise.resolve(createJsonResponse({
          users: [{ id: 2, username: "", email: null }],
          pages: 1,
        }))
      }
      return Promise.resolve(createStatusResponse(404, { detail: "not found" }))
    })

    render(<KnowledgeBasePage />)

    expect(await screen.findByText("kb.card.ownerLabel:#2")).toBeInTheDocument()
  })

  it("shows the collection delete action in the detail sheet flow", async () => {
    let collectionFetchCount = 0

    apiRequestMock.mockImplementation((url: string, options?: { method?: string }) => {
      if (url === "http://api.local/api/kb/collections" && !options) {
        collectionFetchCount += 1

        if (collectionFetchCount === 1) {
          return Promise.resolve(createJsonResponse({
            collections: [{
              name: "demo",
              documents: 1,
              parses: 0,
              chunks: 2,
              embeddings: 3,
              document_names: ["report.pdf"],
            }],
          }))
        }

        return Promise.resolve(createJsonResponse({ collections: [] }))
      }

      if (url === "http://api.local/api/kb/collections/demo" && options?.method === "DELETE") {
        return Promise.resolve(createJsonResponse({ status: "success" }))
      }

      throw new Error(`Unhandled apiRequest: ${url}`)
    })

    render(<KnowledgeBasePage />)

    await screen.findByText("demo")

    fireEvent.click(screen.getByText("demo"))

    expect(screen.getByRole("button", { name: "common.delete" })).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "common.delete" }))
    fireEvent.click(screen.getByText("confirm-delete"))

    await waitFor(() => {
      expect(apiRequestMock).toHaveBeenCalledWith(
        "http://api.local/api/kb/collections/demo",
        { method: "DELETE" }
      )
    })

    await waitFor(() => {
      expect(collectionFetchCount).toBe(2)
      expect(screen.getByText("kb.emptyState.title")).toBeInTheDocument()
    })
  })

  it("warns but still refreshes when collection delete is only partially successful", async () => {
    let collectionFetchCount = 0

    apiRequestMock.mockImplementation((url: string, options?: { method?: string }) => {
      if (url === "http://api.local/api/kb/collections" && !options) {
        collectionFetchCount += 1

        if (collectionFetchCount === 1) {
          return Promise.resolve(createJsonResponse({
            collections: [{
              name: "demo",
              documents: 1,
              parses: 0,
              chunks: 2,
              embeddings: 3,
              document_names: ["report.pdf"],
            }],
          }))
        }

        return Promise.resolve(createJsonResponse({ collections: [] }))
      }

      if (url === "http://api.local/api/kb/collections/demo" && options?.method === "DELETE") {
        return Promise.resolve(createJsonResponse({
          status: "partial_success",
          message: "cleanup warning",
          warnings: ["cleanup warning"],
        }))
      }

      throw new Error(`Unhandled apiRequest: ${url}`)
    })

    render(<KnowledgeBasePage />)

    await screen.findByText("demo")

    fireEvent.click(screen.getByText("demo"))
    fireEvent.click(screen.getByRole("button", { name: "common.delete" }))
    fireEvent.click(screen.getByText("confirm-delete"))

    await waitFor(() => {
      expect(apiRequestMock).toHaveBeenCalledWith(
        "http://api.local/api/kb/collections/demo",
        { method: "DELETE" }
      )
    })

    await waitFor(() => {
      expect(collectionFetchCount).toBe(2)
      expect(screen.getByText("kb.emptyState.title")).toBeInTheDocument()
      expect(toastWarningMock).toHaveBeenCalledWith("cleanup warning")
    })
  })

  it("waits for the promotion job to finish before reporting success", async () => {
    let jobPollCount = 0
    let collectionFetchCount = 0

    apiRequestMock.mockImplementation((url: string, options?: { method?: string }) => {
      if (url === "http://api.local/api/kb/collections" && !options) {
        collectionFetchCount += 1
        return Promise.resolve(createJsonResponse(ONE_COLLECTION))
      }

      if (url === "http://api.local/api/knowledge-bases/demo/promote-team" && options?.method === "POST") {
        return Promise.resolve(createStatusResponse(202, {
          id: "job-1",
          user_id: 1,
          job_type: "kb.team.transfer",
          queue: "kb",
          status: "running",
          attempts: 1,
          max_attempts: 3,
        }))
      }

      if (url === "http://api.local/api/jobs/job-1") {
        jobPollCount += 1
        return Promise.resolve(createJsonResponse({
          id: "job-1",
          user_id: 1,
          job_type: "kb.team.transfer",
          queue: "kb",
          status: jobPollCount === 1 ? "running" : "succeeded",
          attempts: 1,
          max_attempts: 3,
        }))
      }

      throw new Error(`Unhandled apiRequest: ${url}`)
    })

    render(<KnowledgeBasePage />)

    await screen.findByText("demo")

    fireEvent.click(screen.getByTitle("kb.ownership.makeTeam"))

    // First poll still reports running: the transfer is not done, so the user
    // must not be told it succeeded yet.
    await waitFor(() => {
      expect(jobPollCount).toBe(1)
    }, { timeout: 3000 })
    expect(toastSuccessMock).not.toHaveBeenCalled()

    await waitFor(() => {
      expect(toastSuccessMock).toHaveBeenCalledWith("kb.ownership.teamSuccess")
    }, { timeout: 4000 })
    expect(toastErrorMock).not.toHaveBeenCalled()

    // Let the post-success refresh finish inside this test, so its request does
    // not land on the next test's mock.
    await waitFor(() => {
      expect(collectionFetchCount).toBeGreaterThanOrEqual(2)
    })
  })

  it("surfaces a failed promotion job as an error", async () => {
    apiRequestMock.mockImplementation((url: string, options?: { method?: string }) => {
      if (url === "http://api.local/api/kb/collections" && !options) {
        return Promise.resolve(createJsonResponse(ONE_COLLECTION))
      }

      if (url === "http://api.local/api/knowledge-bases/demo/promote-team" && options?.method === "POST") {
        return Promise.resolve(createStatusResponse(202, {
          id: "job-2",
          user_id: 1,
          job_type: "kb.team.transfer",
          queue: "kb",
          status: "enqueued",
          attempts: 1,
          max_attempts: 3,
        }))
      }

      if (url === "http://api.local/api/jobs/job-2") {
        return Promise.resolve(createJsonResponse({
          id: "job-2",
          user_id: 1,
          job_type: "kb.team.transfer",
          queue: "kb",
          status: "failed",
          error_message: "team storage already contains this knowledge base",
          attempts: 3,
          max_attempts: 3,
        }))
      }

      throw new Error(`Unhandled apiRequest: ${url}`)
    })

    render(<KnowledgeBasePage />)

    await screen.findByText("demo")

    fireEvent.click(screen.getByTitle("kb.ownership.makeTeam"))

    await waitFor(() => {
      expect(toastErrorMock.mock.calls.map((call) => call[0])).toContain(
        "team storage already contains this knowledge base",
      )
    }, { timeout: 3000 })
    expect(toastSuccessMock).not.toHaveBeenCalled()
  })

  it("surfaces an error when the 202 job body is malformed", async () => {
    const seenUrls: string[] = []
    let collectionFetchCount = 0

    apiRequestMock.mockImplementation((url: string, options?: { method?: string }) => {
      seenUrls.push(url)

      if (url === "http://api.local/api/kb/collections" && !options) {
        collectionFetchCount += 1
        return Promise.resolve(createJsonResponse(ONE_COLLECTION))
      }

      if (url === "http://api.local/api/knowledge-bases/demo/promote-team" && options?.method === "POST") {
        // Accepted, but the body is not a job descriptor: the transfer cannot be
        // tracked, so its completion is unknown and must not read as success.
        return Promise.resolve(createStatusResponse(202, { not_a_valid_job: true }))
      }

      throw new Error(`Unhandled apiRequest: ${url}`)
    })

    render(<KnowledgeBasePage />)

    await screen.findByText("demo")

    fireEvent.click(screen.getByTitle("kb.ownership.makeTeam"))

    await waitFor(() => {
      expect(toastErrorMock.mock.calls.map((call) => call[0])).toContain("kb.ownership.failed")
    })
    expect(toastSuccessMock).not.toHaveBeenCalled()
    expect(seenUrls.some((url) => url.includes("/api/jobs/"))).toBe(false)
    // No success means no post-success refresh: only the initial mount fetch.
    expect(collectionFetchCount).toBe(1)
  })

  it("surfaces an error when the 202 job body cannot be parsed", async () => {
    let collectionFetchCount = 0

    apiRequestMock.mockImplementation((url: string, options?: { method?: string }) => {
      if (url === "http://api.local/api/kb/collections" && !options) {
        collectionFetchCount += 1
        return Promise.resolve(createJsonResponse(ONE_COLLECTION))
      }

      if (url === "http://api.local/api/knowledge-bases/demo/promote-team" && options?.method === "POST") {
        return Promise.resolve({
          ok: true,
          status: 202,
          json: vi.fn().mockRejectedValue(new SyntaxError("Unexpected end of JSON input")),
        })
      }

      throw new Error(`Unhandled apiRequest: ${url}`)
    })

    render(<KnowledgeBasePage />)

    await screen.findByText("demo")

    fireEvent.click(screen.getByTitle("kb.ownership.makeTeam"))

    await waitFor(() => {
      expect(toastErrorMock.mock.calls.map((call) => call[0])).toContain("kb.ownership.failed")
    })
    expect(toastSuccessMock).not.toHaveBeenCalled()
    expect(collectionFetchCount).toBe(1)
  })

  it("keeps the synchronous 204 contract when the backend has no job queue", async () => {
    const seenUrls: string[] = []

    apiRequestMock.mockImplementation((url: string, options?: { method?: string }) => {
      seenUrls.push(url)

      if (url === "http://api.local/api/kb/collections" && !options) {
        return Promise.resolve(createJsonResponse(ONE_COLLECTION))
      }

      if (url === "http://api.local/api/knowledge-bases/demo/promote-team" && options?.method === "POST") {
        return Promise.resolve(createStatusResponse(204))
      }

      throw new Error(`Unhandled apiRequest: ${url}`)
    })

    render(<KnowledgeBasePage />)

    await screen.findByText("demo")

    fireEvent.click(screen.getByTitle("kb.ownership.makeTeam"))

    await waitFor(() => {
      expect(toastSuccessMock).toHaveBeenCalledWith("kb.ownership.teamSuccess")
    })
    expect(seenUrls.some((url) => url.includes("/api/jobs/"))).toBe(false)
  })
  describe("when demote-personal is refused", () => {
    const TEAM_COLLECTION = {
      collections: [{ ...ONE_COLLECTION.collections[0], ownership: "team", can_delete: true }],
    }

    function mockDemote(status: number, body: unknown) {
      apiRequestMock.mockImplementation((url: string, options?: { method?: string }) => {
        if (url === "http://api.local/api/kb/collections" && !options) {
          return Promise.resolve(createJsonResponse(TEAM_COLLECTION))
        }
        if (url === "http://api.local/api/knowledge-bases/demo/demote-personal" && options?.method === "POST") {
          return Promise.resolve(createStatusResponse(status, body))
        }
        throw new Error(`Unhandled apiRequest: ${url}`)
      })
    }

    async function clickMakePersonal() {
      render(<KnowledgeBasePage />)
      await screen.findByText("demo")
      fireEvent.click(screen.getByTitle("kb.ownership.makePersonal"))
    }

    it("opens the reference list for a 409 with an object detail", async () => {
      mockDemote(409, {
        detail: {
          code: "team_agents_still_reference",
          message: "knowledge base still used by a team agent",
          references: [
            { id: 12, name: "Support Helper", status: "published", visibility: "team", origin: null },
          ],
          has_hidden_references: false,
        },
      })

      await clickMakePersonal()

      const link = await screen.findByRole("link", { name: "Support Helper" })
      expect(link).toHaveAttribute("href", "/build/12")
      expect(screen.getByText("teamReferences.knowledgeBaseNote")).toBeInTheDocument()
      expect(toastErrorMock).not.toHaveBeenCalled()
    })

    it("keeps the toast for a 409 whose detail is a string", async () => {
      mockDemote(409, { detail: "transfer already in progress" })

      await clickMakePersonal()

      await waitFor(() => {
        expect(toastErrorMock.mock.calls.map((call) => call[0])).toContain("transfer already in progress")
      })
      expect(screen.queryByRole("alertdialog")).toBeNull()
    })

    it("keeps the toast for a 403", async () => {
      mockDemote(403, { detail: "Team admin required" })

      await clickMakePersonal()

      await waitFor(() => {
        expect(toastErrorMock.mock.calls.map((call) => call[0])).toContain("Team admin required")
      })
      expect(screen.queryByRole("alertdialog")).toBeNull()
    })
  })

  describe("remove from agents and make personal", () => {
    const DEMOTE_URL = "http://api.local/api/knowledge-bases/demo/demote-personal"
    const DETACH_BUTTON = "teamReferences.detachAndMakePersonal"
    const TEAM_COLLECTION = {
      collections: [{ ...ONE_COLLECTION.collections[0], ownership: "team", can_delete: true }],
    }

    function ref(id: number, name: string) {
      return { id, name, status: "draft", visibility: "team", origin: null }
    }

    function conflictBody(
      references: ReturnType<typeof ref>[],
      extra: Record<string, unknown> = {},
    ) {
      return {
        detail: {
          code: "team_agents_still_reference",
          message: "knowledge base still used by a team agent",
          references,
          has_hidden_references: false,
          ...extra,
        },
      }
    }

    // Answers the list fetch with a team collection, each demote POST from the
    // queue in order (the first entry is the refusal that opens the list), and
    // job polls from the supplied job map; a usage GET is answered empty and any
    // other request fails loudly so a wrong URL cannot pass as success.
    function queueDemote(
      responses: Array<ReturnType<typeof createStatusResponse> | Promise<unknown>>,
      jobs: Record<string, unknown> = {},
    ) {
      const queue = [...responses]
      apiRequestMock.mockImplementation((url: string, options?: { method?: string }) => {
        if (url === "http://api.local/api/kb/collections" && !options) {
          return Promise.resolve(createJsonResponse(TEAM_COLLECTION))
        }
        if (url === DEMOTE_URL && options?.method === "POST") {
          const next = queue.shift()
          if (!next) throw new Error("Unexpected extra demote request")
          return Promise.resolve(next)
        }
        const jobId = url.startsWith("http://api.local/api/jobs/")
          ? url.slice("http://api.local/api/jobs/".length)
          : null
        if (jobId !== null && jobId in jobs) {
          return Promise.resolve(createJsonResponse(jobs[jobId]))
        }
        const method = options?.method ?? "GET"
        if (method === "GET" && url.endsWith("/usage")) {
          return Promise.resolve(createJsonResponse({}))
        }
        throw new Error("Unhandled apiRequest: " + method + " " + url)
      })
    }

    function demoteCalls() {
      return apiRequestMock.mock.calls.filter(([url]) => url === DEMOTE_URL)
    }

    async function openList(
      next: Array<ReturnType<typeof createStatusResponse> | Promise<unknown>>,
      jobs: Record<string, unknown> = {},
    ) {
      queueDemote(
        [createStatusResponse(409, conflictBody([ref(12, "A"), ref(15, "B")])), ...next],
        jobs,
      )
      render(<KnowledgeBasePage />)
      await screen.findByText("demo")
      fireEvent.click(screen.getByTitle("kb.ownership.makePersonal"))
      await screen.findByRole("link", { name: "A" })
    }

    it("sends the listed agent ids and treats 204 as success", async () => {
      await openList([createStatusResponse(204)])
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))

      await waitFor(() => expect(toastSuccessMock).toHaveBeenCalledWith("kb.ownership.personalSuccess"))
      expect(screen.queryByRole("alertdialog")).toBeNull()
      const calls = demoteCalls()
      expect(calls).toHaveLength(2)
      expect(calls[0][1]).toEqual({ method: "POST" })
      expect(JSON.parse(calls[1][1].body)).toEqual({ detach_agent_ids: [12, 15] })
    })

    it("swaps in the new list on a changed conflict without re-sending, then sends the new ids", async () => {
      await openList([
        createStatusResponse(409, {
          detail: {
            code: "team_agent_references_changed",
            message: "changed",
            references: [ref(12, "A"), ref(15, "B"), ref(40, "C")],
            has_hidden_references: false,
          },
        }),
        createStatusResponse(204),
      ])
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))

      expect(await screen.findByRole("link", { name: "C" })).toBeInTheDocument()
      expect(screen.getByText("teamReferences.changedNotice")).toBeInTheDocument()
      expect(demoteCalls()).toHaveLength(2)
      await waitFor(() => expect(screen.getByRole("button", { name: DETACH_BUTTON })).toBeEnabled())

      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      await waitFor(() => expect(demoteCalls()).toHaveLength(3))
      expect(JSON.parse(demoteCalls()[2][1].body)).toEqual({ detach_agent_ids: [12, 15, 40] })
    })

    it("removes the button when a same-named connector is reported", async () => {
      await openList([
        createStatusResponse(
          409,
          conflictBody([ref(12, "A")], {
            same_name_connectors: [{ type: "mcp", id: 7, name: "records_mcp" }],
          }),
        ),
      ])
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))

      expect(await screen.findByText(/teamReferences.sameNameNotice/)).toBeInTheDocument()
      expect(screen.queryByRole("button", { name: DETACH_BUTTON })).toBeNull()
      expect(demoteCalls()).toHaveLength(2)
    })

    it("disables the button while the request is in flight and sends it only once", async () => {
      await openList([new Promise(() => {})])
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      await waitFor(() => expect(demoteCalls()).toHaveLength(2))
      await waitFor(() => expect(screen.getByRole("button", { name: DETACH_BUTTON })).toBeDisabled())

      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      expect(demoteCalls()).toHaveLength(2)
    })

    it.each([
      ["succeeded", "succeeded", true],
      ["failed", "failed", false],
    ])("after a 202 the list follows the background job when it %s", async (_name, jobStatus, closes) => {
      const job = {
        id: "job-9",
        user_id: 1,
        job_type: "kb.team.transfer",
        queue: "kb",
        attempts: 1,
        max_attempts: 3,
      }
      await openList(
        [createStatusResponse(202, { ...job, status: "enqueued" })],
        {
          "job-9": {
            ...job,
            status: jobStatus,
            error_message: jobStatus === "failed" ? "transfer failed" : undefined,
          },
        },
      )
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))

      if (closes) {
        await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull(), { timeout: 3000 })
        expect(toastSuccessMock).toHaveBeenCalledWith("kb.ownership.personalSuccess")
      } else {
        await waitFor(
          () => expect(toastErrorMock.mock.calls.map((call) => call[0])).toContain("transfer failed"),
          { timeout: 3000 },
        )
        expect(screen.getByRole("alertdialog")).toBeInTheDocument()
        expect(toastSuccessMock).not.toHaveBeenCalled()
      }
    })

    it.each([
      ["a string-detail transfer conflict", 409, { detail: "transfer already in progress" }, "transfer already in progress"],
      ["a 403", 403, { detail: "Team admin required" }, "Team admin required"],
      ["a 500 without a string detail", 500, { detail: { x: 1 } }, "kb.ownership.failed"],
    ])("keeps the list open and shows the existing toast for %s", async (_name, status, body, message) => {
      await openList([createStatusResponse(status, body)])
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))

      await waitFor(() => expect(toastErrorMock.mock.calls.map((call) => call[0])).toContain(message))
      expect(screen.getByRole("alertdialog")).toBeInTheDocument()
      await waitFor(() => expect(screen.getByRole("button", { name: DETACH_BUTTON })).toBeEnabled())
      expect(toastSuccessMock).not.toHaveBeenCalled()
    })

    it.each([
      ["a changed list", createStatusResponse(409, conflictBody([ref(12, "A")], { code: "team_agent_references_changed" }))],
      ["a failed removal", createStatusResponse(500, { detail: "boom" })],
    ])("requests an open usage list again after the refusal and after %s", async (_name, reply) => {
      const usageUrls = () =>
        apiRequestMock.mock.calls.map(([url]) => String(url)).filter((url) => url.endsWith("/usage"))
      queueDemote([createStatusResponse(409, conflictBody([ref(12, "A"), ref(15, "B")])), reply])
      render(<KnowledgeBasePage />)
      await screen.findByText("demo")
      fireEvent.click(screen.getByRole("button", { name: "teamReferences.usage.show" }))
      expect(usageUrls()).toHaveLength(1)

      fireEvent.click(screen.getByTitle("kb.ownership.makePersonal"))
      await screen.findByRole("alertdialog")
      await waitFor(() => expect(usageUrls()).toHaveLength(2))

      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      await waitFor(() => expect(usageUrls()).toHaveLength(3))
      expect(new Set(usageUrls())).toEqual(
        new Set(["http://api.local/api/knowledge-bases/demo/usage"]),
      )
    })

    it.each([
      ["a success", createStatusResponse(204)],
      ["a refusal", createStatusResponse(409, conflictBody([ref(40, "Agent of other")]))],
    ])("keeps the list shown for one knowledge base when another gets %s", async (_name, reply) => {
      const team = TEAM_COLLECTION.collections[0]
      let answerOther!: (response: unknown) => void
      const other = new Promise((resolve) => {
        answerOther = resolve
      })
      apiRequestMock.mockImplementation((url: string) => {
        if (url === "http://api.local/api/kb/collections") {
          return Promise.resolve(
            createJsonResponse({ collections: [team, { ...team, name: "other" }] }),
          )
        }
        if (url === "http://api.local/api/knowledge-bases/other/demote-personal") return other
        if (url === DEMOTE_URL) {
          return Promise.resolve(createStatusResponse(409, conflictBody([ref(12, "A")])))
        }
        throw new Error("Unhandled apiRequest: " + url)
      })
      render(<KnowledgeBasePage />)
      await screen.findByText("other")
      const [demo, otherButton] = screen.getAllByTitle("kb.ownership.makePersonal")
      fireEvent.click(otherButton)
      fireEvent.click(demo)
      await screen.findByRole("link", { name: "A" })

      answerOther(reply)

      await waitFor(() =>
        expect(toastSuccessMock.mock.calls.length + toastErrorMock.mock.calls.length).toBe(1),
      )
      expect(screen.getByRole("link", { name: "A" })).toBeInTheDocument()
      expect(screen.queryByText("Agent of other")).toBeNull()
    })

    it("does not request a usage list that is not open", async () => {
      await openList([createStatusResponse(500, { detail: "boom" })])
      fireEvent.click(screen.getByRole("button", { name: DETACH_BUTTON }))
      await waitFor(() => expect(toastErrorMock).toHaveBeenCalled())
      await waitFor(() => expect(screen.getByRole("button", { name: DETACH_BUTTON })).toBeEnabled())
      expect(apiRequestMock.mock.calls.filter(([url]) => String(url).endsWith("/usage"))).toEqual([])
    })
  })

  it("shows the share-consequence note only for personal knowledge bases", async () => {
    apiRequestMock.mockImplementation((url: string) => {
      if (url === "http://api.local/api/kb/collections") {
        return Promise.resolve(createJsonResponse({
          collections: [
            { ...ONE_COLLECTION.collections[0], name: "mine" },
            { ...ONE_COLLECTION.collections[0], name: "shared", ownership: "team", can_delete: true },
          ],
        }))
      }
      throw new Error(`Unhandled apiRequest: ${url}`)
    })

    render(<KnowledgeBasePage />)
    await screen.findByText("mine")

    expect(screen.getAllByText("teamReferences.shareHint")).toHaveLength(1)
  })

  describe("team usage list", () => {
    function usageCalls() {
      return apiRequestMock.mock.calls.filter(([url]) => String(url).endsWith("/usage"))
    }

    function mockCollections(collections: unknown[], usage?: unknown) {
      apiRequestMock.mockImplementation((url: string) => {
        if (url === "http://api.local/api/kb/collections") {
          return Promise.resolve(createJsonResponse({ collections }))
        }
        if (url === "http://api.local/api/knowledge-bases/shared/usage") {
          return Promise.resolve(createJsonResponse(
            usage ?? { references: [], has_hidden_references: false },
          ))
        }
        throw new Error(`Unhandled apiRequest: ${url}`)
      })
    }

    const SHARED = { ...ONE_COLLECTION.collections[0], name: "shared", ownership: "team", can_delete: true }

    it("requests only when the list is expanded, and not again while open", async () => {
      mockCollections([SHARED], {
        references: [{ id: 3, name: "Helper", status: "published", visibility: "team", origin: null }],
        has_hidden_references: true,
      })
      render(<KnowledgeBasePage />)
      await screen.findByText("shared")
      expect(usageCalls()).toHaveLength(0)

      fireEvent.click(screen.getByRole("button", { name: "teamReferences.usage.show" }))

      expect(await screen.findByRole("link", { name: "Helper" })).toHaveAttribute("href", "/build/3")
      expect(screen.getByText("teamReferences.usage.hidden")).toBeInTheDocument()
      expect(usageCalls().map(([url]) => url)).toEqual([
        "http://api.local/api/knowledge-bases/shared/usage",
      ])
    })

    it("collapses on a second click and does not open the detail drawer", async () => {
      mockCollections([SHARED])
      render(<KnowledgeBasePage />)
      await screen.findByText("shared")

      fireEvent.click(screen.getByRole("button", { name: "teamReferences.usage.show" }))
      await screen.findByText("teamReferences.usage.none")
      expect(screen.queryByText("kb.detail.viewingDetails:shared")).toBeNull()
      fireEvent.click(screen.getByRole("button", { name: "teamReferences.usage.hide" }))

      expect(screen.queryByText("teamReferences.usage.none")).toBeNull()
      expect(screen.queryByText("kb.detail.viewingDetails:shared")).toBeNull()
    })

    it("requests again when the list is reopened", async () => {
      mockCollections([SHARED])
      render(<KnowledgeBasePage />)
      await screen.findByText("shared")

      fireEvent.click(screen.getByRole("button", { name: "teamReferences.usage.show" }))
      await screen.findByText("teamReferences.usage.none")
      fireEvent.click(screen.getByRole("button", { name: "teamReferences.usage.hide" }))
      fireEvent.click(screen.getByRole("button", { name: "teamReferences.usage.show" }))
      await screen.findByText("teamReferences.usage.none")

      expect(usageCalls().map(([url]) => url)).toEqual([
        "http://api.local/api/knowledge-bases/shared/usage",
        "http://api.local/api/knowledge-bases/shared/usage",
      ])
    })

    it("does not offer the usage list in manage mode", async () => {
      mockCollections([SHARED])
      render(<KnowledgeBasePage />)
      await screen.findByText("shared")
      expect(screen.getByRole("button", { name: "teamReferences.usage.show" })).toBeInTheDocument()

      fireEvent.click(screen.getByRole("button", { name: "kb.manage.enter" }))

      expect(screen.queryByRole("button", { name: "teamReferences.usage.show" })).toBeNull()
      expect(usageCalls()).toHaveLength(0)
    })

    it("closes the list when the knowledge base stops being a team one and comes back", async () => {
      let ownership: "team" | "personal" = "team"
      apiRequestMock.mockImplementation((url: string, options?: { method?: string }) => {
        if (url === "http://api.local/api/kb/collections") {
          return Promise.resolve(createJsonResponse({ collections: [{ ...SHARED, ownership }] }))
        }
        if (url === "http://api.local/api/knowledge-bases/shared/usage") {
          return Promise.resolve(createJsonResponse({ references: [], has_hidden_references: false }))
        }
        if (url === "http://api.local/api/knowledge-bases/shared/demote-personal" && options?.method === "POST") {
          ownership = "personal"
          return Promise.resolve(createStatusResponse(204))
        }
        if (url === "http://api.local/api/knowledge-bases/shared/promote-team" && options?.method === "POST") {
          ownership = "team"
          return Promise.resolve(createStatusResponse(204))
        }
        throw new Error(`Unhandled apiRequest: ${url}`)
      })
      render(<KnowledgeBasePage />)
      await screen.findByText("shared")

      fireEvent.click(screen.getByRole("button", { name: "teamReferences.usage.show" }))
      await screen.findByText("teamReferences.usage.none")

      fireEvent.click(screen.getByTitle("kb.ownership.makePersonal"))
      await waitFor(() => {
        expect(screen.queryByRole("button", { name: "teamReferences.usage.hide" })).toBeNull()
      })
      fireEvent.click(await screen.findByTitle("kb.ownership.makeTeam"))

      expect(await screen.findByRole("button", { name: "teamReferences.usage.show" })).toBeInTheDocument()
      expect(screen.queryByText("teamReferences.usage.none")).toBeNull()
      expect(usageCalls()).toHaveLength(1)
    })

    it("offers no usage entry for a personal knowledge base", async () => {
      mockCollections([{ ...ONE_COLLECTION.collections[0], name: "mine" }])
      render(<KnowledgeBasePage />)
      await screen.findByText("mine")
      expect(screen.queryByRole("button", { name: "teamReferences.usage.show" })).toBeNull()
      expect(usageCalls()).toHaveLength(0)
    })

    it("offers no usage entry outside a team", async () => {
      authMock.inTeam = false
      try {
        mockCollections([SHARED])
        render(<KnowledgeBasePage />)
        await screen.findByText("shared")
        expect(screen.queryByRole("button", { name: "teamReferences.usage.show" })).toBeNull()
        expect(usageCalls()).toHaveLength(0)
      } finally {
        authMock.inTeam = true
      }
    })
  })
})
