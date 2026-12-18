import React from "react"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const apiRequestMock = vi.hoisted(() => vi.fn())
const toastSuccessMock = vi.hoisted(() => vi.fn())

vi.mock("@/lib/api-wrapper", () => ({ apiRequest: apiRequestMock }))
vi.mock("@/lib/utils", () => ({ getApiUrl: () => "http://api.local" }))
vi.mock("@/components/ui/sonner", () => ({ toast: { success: toastSuccessMock, error: vi.fn() } }))
vi.mock("lucide-react", () => ({
  Loader2: (props: React.SVGProps<SVGSVGElement>) => <svg {...props} />,
}))
vi.mock("@/components/ui/button", () => ({
  Button: ({ children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) => <button {...props}>{children}</button>,
}))
vi.mock("@/components/ui/label", () => ({
  Label: ({ children }: { children: React.ReactNode }) => <label>{children}</label>,
}))
vi.mock("@/components/ui/select", () => ({
  Select: ({
    value,
    onValueChange,
    options,
    disabled,
  }: {
    value: string
    onValueChange: (value: string) => void
    options: { value: string; label: string }[]
    disabled?: boolean
  }) => (
    <select
      data-testid="frequency"
      value={value}
      disabled={disabled}
      onChange={(e) => onValueChange(e.target.value)}
    >
      {options.map((o) => (
        <option key={o.value} value={o.value}>
          {o.label}
        </option>
      ))}
    </select>
  ),
}))

import { KbRecrawlScheduleSection } from "./kb-recrawl-schedule-section"

const URL = "http://api.local/api/kb/collections/demo%20kb/recrawl-schedule"

const BASE = {
  available: true,
  unavailable_reason: null,
  source_available: true,
  frequency: "off",
  start_url: "https://help.example.com/en/",
  max_pages: 400,
  source_job_id: "job-1",
  source_finished_at: "2026-12-01T03:00:00+00:00",
  next_run_at: null,
  disabled_reason: null,
  last_run: null,
}

function response(body: unknown, status = 200) {
  return { ok: status >= 200 && status < 300, status, json: vi.fn().mockResolvedValue(body) }
}

function renderSection() {
  return render(<KbRecrawlScheduleSection collectionName="demo kb" t={(key: string, vars?: Record<string, unknown>) =>
    vars ? `${key}|${JSON.stringify(vars)}` : key
  } />)
}

function optionValues() {
  return Array.from(screen.getByTestId("frequency").querySelectorAll("option")).map((o) => (o as HTMLOptionElement).value)
}

describe("KbRecrawlScheduleSection", () => {
  beforeEach(() => {
    apiRequestMock.mockReset()
    toastSuccessMock.mockReset()
  })
  afterEach(cleanup)

  it("requests the schedule of the collection on mount", async () => {
    apiRequestMock.mockResolvedValue(response(BASE))
    renderSection()
    await screen.findByTestId("frequency")
    expect(apiRequestMock).toHaveBeenCalledWith(URL)
  })

  it("renders nothing when the caller has no edit access", async () => {
    apiRequestMock.mockResolvedValue(response({ detail: "no" }, 403))
    const { container } = renderSection()
    await waitFor(() => expect(apiRequestMock).toHaveBeenCalled())
    await waitFor(() => expect(screen.queryByText("kb.recrawl.loadFailed")).toBeNull())
    expect(container.querySelector('[data-testid="kb-recrawl-section"]')).toBeNull()
  })

  it("shows a one-line failure for other load errors", async () => {
    apiRequestMock.mockResolvedValue(response({}, 500))
    renderSection()
    expect(await screen.findByText("kb.recrawl.loadFailed")).toBeTruthy()
  })

  const UNAVAILABLE_KEYS = [
    "kb.recrawl.unavailable",
    "kb.recrawl.unavailableBackgroundJobs",
    "kb.recrawl.unavailableDispatcher",
  ]

  it.each([
    ["queue_unavailable", "kb.recrawl.unavailable"],
    ["background_jobs_disabled", "kb.recrawl.unavailableBackgroundJobs"],
    ["dispatcher_disabled", "kb.recrawl.unavailableDispatcher"],
    // An older server sends no reason: the background-jobs wording stays.
    [undefined, "kb.recrawl.unavailable"],
    // A newer server may send a reason this page does not know.
    ["some_future_code", "kb.recrawl.unavailable"],
    // A name inherited from Object.prototype is not a known reason either.
    ["toString", "kb.recrawl.unavailable"],
  ])("explains the unavailable reason %s", async (reason, expected) => {
    apiRequestMock.mockResolvedValue(response({ ...BASE, available: false, unavailable_reason: reason }))
    renderSection()
    expect(await screen.findByText(expected)).toBeTruthy()
    for (const other of UNAVAILABLE_KEYS.filter((key) => key !== expected)) {
      expect(screen.queryByText(other)).toBeNull()
    }
  })

  it("offers only off when background jobs are unavailable and nothing is scheduled", async () => {
    apiRequestMock.mockResolvedValue(response({ ...BASE, available: false, unavailable_reason: "queue_unavailable" }))
    renderSection()
    await screen.findByTestId("frequency")
    expect(optionValues()).toEqual(["off"])
    expect(screen.getByText("kb.recrawl.unavailable")).toBeTruthy()
  })

  it.each([
    ["dispatcher_disabled", "kb.recrawl.unavailableDispatcher"],
    ["background_jobs_disabled", "kb.recrawl.unavailableBackgroundJobs"],
    ["queue_unavailable", "kb.recrawl.unavailable"],
    [undefined, "kb.recrawl.unavailable"],
  ])(
    "hides the next update while scheduled updates are unavailable (%s)",
    async (reason, notice) => {
      apiRequestMock.mockResolvedValue(
        response({
          ...BASE,
          available: false,
          unavailable_reason: reason,
          frequency: "daily",
          next_run_at: "2026-12-10T03:00:00+00:00",
        }),
      )
      renderSection()
      const select = (await screen.findByTestId("frequency")) as HTMLSelectElement
      expect(select.value).toBe("daily")
      expect(optionValues()).toEqual(["off", "daily"])
      expect(screen.getByText(notice)).toBeTruthy()
      expect(screen.queryByText(/^kb\.recrawl\.nextRun:/)).toBeNull()
      // Saving the unchanged value would only be refused, so it is not offered.
      expect((screen.getByText("kb.recrawl.save") as HTMLButtonElement).disabled).toBe(true)
    },
  )

  it("can still turn a running schedule off while background jobs are unavailable", async () => {
    apiRequestMock.mockResolvedValueOnce(response({ ...BASE, available: false, frequency: "weekly" }))
    renderSection()
    fireEvent.change(await screen.findByTestId("frequency"), { target: { value: "off" } })
    apiRequestMock.mockResolvedValueOnce(response({ ...BASE, available: false, frequency: "off" }))
    fireEvent.click(screen.getByText("kb.recrawl.save"))
    await waitFor(() => expect(toastSuccessMock).toHaveBeenCalledWith("kb.recrawl.saved"))
    expect(JSON.parse(apiRequestMock.mock.calls[1][1].body)).toEqual({ frequency: "off" })
  })

  it("disables the dropdown and asks for an import when there is no source", async () => {
    apiRequestMock.mockResolvedValue(
      response({
        ...BASE,
        source_available: false,
        start_url: null,
        max_pages: null,
        source_finished_at: null,
      }),
    )
    renderSection()
    const select = (await screen.findByTestId("frequency")) as HTMLSelectElement
    expect(select.disabled).toBe(true)
    expect(screen.getByText("kb.recrawl.noSource")).toBeTruthy()
    expect(screen.queryByText("kb.recrawl.startUrl", { exact: false })).toBeNull()
  })

  it("shows the source address, page limit and source date", async () => {
    apiRequestMock.mockResolvedValue(response(BASE))
    renderSection()
    expect(await screen.findByText("https://help.example.com/en/")).toBeTruthy()
    expect(screen.getByText("kb.recrawl.maxPages: 400")).toBeTruthy()
    expect(screen.getByText(/^kb\.recrawl\.sourceFrom\|/)).toBeTruthy()
    expect(screen.queryByText("kb.recrawl.sourceLatest")).toBeNull()
  })

  it("does not show an empty date when the source finish time is missing", async () => {
    apiRequestMock.mockResolvedValue(response({ ...BASE, source_finished_at: null }))
    renderSection()
    expect(await screen.findByText("kb.recrawl.sourceLatest")).toBeTruthy()
    expect(screen.queryByText(/kb\.recrawl\.sourceFrom/)).toBeNull()
  })

  it("saves the chosen frequency and refreshes from the response", async () => {
    apiRequestMock.mockResolvedValueOnce(response(BASE))
    renderSection()
    const select = await screen.findByTestId("frequency")
    fireEvent.change(select, { target: { value: "daily" } })
    apiRequestMock.mockResolvedValueOnce(
      response({ ...BASE, frequency: "daily", next_run_at: "2026-12-10T03:00:00+00:00" }),
    )
    fireEvent.click(screen.getByText("kb.recrawl.save"))
    await waitFor(() => expect(toastSuccessMock).toHaveBeenCalledWith("kb.recrawl.saved"))
    const putCall = apiRequestMock.mock.calls[1]
    expect(putCall[0]).toBe(URL)
    expect(putCall[1].method).toBe("PUT")
    expect(JSON.parse(putCall[1].body)).toEqual({ frequency: "daily" })
    expect((screen.getByTestId("frequency") as HTMLSelectElement).value).toBe("daily")
    expect(screen.getByText(/^kb\.recrawl\.nextRun:/)).toBeTruthy()
  })

  it.each([
    [{ status: "succeeded", skipped: false, error_message: null }, "kb.recrawl.lastRunSucceeded"],
    [
      { status: "succeeded", skipped: false, error_message: null, blocked_by_site: false, pages_crawled: 4 },
      "kb.recrawl.lastRunSucceeded",
    ],
    [
      { status: "succeeded", skipped: false, error_message: null, blocked_by_site: true, pages_crawled: 1 },
      `kb.recrawl.lastRunBlockedBySite|${JSON.stringify({ count: 1 })}`,
    ],
    [{ status: "failed", skipped: false, error_message: "boom" }, "kb.recrawl.lastRunFailed: boom"],
    [{ status: "succeeded", skipped: true, error_message: null }, "kb.recrawl.lastRunSkipped"],
    [{ status: "pending", skipped: false, error_message: null }, "kb.recrawl.lastRunInProgress"],
    [{ status: "enqueued", skipped: false, error_message: null }, "kb.recrawl.lastRunInProgress"],
    [{ status: "running", skipped: false, error_message: null }, "kb.recrawl.lastRunInProgress"],
    [{ status: "cancelled", skipped: false, error_message: null }, "kb.recrawl.lastRunCancelled"],
  ])("shows the last run %j", async (lastRun, expected) => {
    apiRequestMock.mockResolvedValue(
      response({ ...BASE, frequency: "daily", last_run: { job_id: "j", finished_at: null, ...lastRun } }),
    )
    renderSection()
    const line = await screen.findByText(/^kb\.recrawl\.lastRun:/)
    expect(line.textContent).toContain(expected)
  })

  it("renders the API's UTC offset times as local date and time", async () => {
    const nextRun = "2026-12-10T03:00:00+00:00"
    const finished = "2026-12-09T03:05:00+00:00"
    apiRequestMock.mockResolvedValue(
      response({
        ...BASE,
        frequency: "daily",
        next_run_at: nextRun,
        last_run: { job_id: "j", status: "succeeded", skipped: false, finished_at: finished, error_message: null },
      }),
    )
    renderSection()
    const next = await screen.findByText(/^kb\.recrawl\.nextRun:/)
    expect(next.textContent).toBe(`kb.recrawl.nextRun: ${new Date(nextRun).toLocaleString()}`)
    const last = screen.getByText(/^kb\.recrawl\.lastRun:/)
    expect(last.textContent).toBe(
      `kb.recrawl.lastRun: kb.recrawl.lastRunSucceeded (${new Date(finished).toLocaleString()})`,
    )
    expect(screen.getByText(/^kb\.recrawl\.sourceFrom\|/).textContent).toBe(
      `kb.recrawl.sourceFrom|${JSON.stringify({ date: new Date(BASE.source_finished_at).toLocaleDateString() })}`,
    )
  })

  it("omits the next and last run lines when there is nothing to show", async () => {
    apiRequestMock.mockResolvedValue(response(BASE))
    renderSection()
    await screen.findByTestId("frequency")
    expect(screen.queryByText(/kb\.recrawl\.nextRun/)).toBeNull()
    expect(screen.queryByText(/kb\.recrawl\.lastRun:/)).toBeNull()
  })

  it.each([
    ["lost_access", "kb.recrawl.disabledReason.lost_access"],
    ["quota_exceeded", "kb.recrawl.disabledReason.quota_exceeded"],
  ])("explains the automatic shutdown reason %s", async (reason, expected) => {
    apiRequestMock.mockResolvedValue(response({ ...BASE, disabled_reason: reason }))
    renderSection()
    expect(await screen.findByText(expected)).toBeTruthy()
  })

  it.each([
    [
      409,
      "This knowledge base has no website import yet. Import from a website once, then turn on scheduled updates.",
      "kb.recrawl.noSource",
    ],
    [503, { code: "queue_unavailable", message: "Background job queue is unavailable" }, "kb.recrawl.unavailable"],
    [
      503,
      { code: "dispatcher_disabled", message: "Scheduled updates are turned off on this server, so they cannot be turned on." },
      "kb.recrawl.unavailableDispatcher",
    ],
    [
      503,
      {
        code: "background_jobs_disabled",
        message: "Background jobs are not enabled on this server, so scheduled updates cannot be turned on.",
      },
      "kb.recrawl.unavailableBackgroundJobs",
    ],
    // A code from a newer server that this page does not know.
    [503, { code: "some_future_code", message: "Something new" }, "kb.recrawl.unavailable"],
    // An older server sends a plain string.
    [503, "Background job queue is unavailable", "kb.recrawl.unavailable"],
  ])("shows a translated message on a %s save refusal (%j)", async (status, detail, expected) => {
    apiRequestMock.mockResolvedValueOnce(response(BASE))
    renderSection()
    fireEvent.change(await screen.findByTestId("frequency"), { target: { value: "weekly" } })
    apiRequestMock.mockResolvedValueOnce(response({ detail }, status))
    fireEvent.click(screen.getByText("kb.recrawl.save"))
    // The 409 key is also the no-source hint; with a source it appears only as the error.
    expect(await screen.findByText(expected, { selector: "p.text-destructive" })).toBeTruthy()
    const shown = typeof detail === "string" ? detail : detail.message
    expect(screen.queryByText(shown)).toBeNull()
    expect(toastSuccessMock).not.toHaveBeenCalled()
  })

  it.each([
    [{ detail: "You do not have permission to edit this knowledge base" }, "You do not have permission to edit this knowledge base"],
    [{ detail: [{ msg: "bad" }] }, "kb.recrawl.saveFailed"],
  ])("shows a string detail or the generic message on other save failures (%j)", async (body, expected) => {
    apiRequestMock.mockResolvedValueOnce(response(BASE))
    renderSection()
    fireEvent.change(await screen.findByTestId("frequency"), { target: { value: "weekly" } })
    apiRequestMock.mockResolvedValueOnce(response(body, 403))
    fireEvent.click(screen.getByText("kb.recrawl.save"))
    expect(await screen.findByText(expected)).toBeTruthy()
    expect(toastSuccessMock).not.toHaveBeenCalled()
  })

  it("always shows the two explanatory notes", async () => {
    apiRequestMock.mockResolvedValue(response(BASE))
    renderSection()
    expect(await screen.findByText("kb.recrawl.noteReplay")).toBeTruthy()
    expect(screen.getByText("kb.recrawl.noteSync")).toBeTruthy()
  })
})
