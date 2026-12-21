import React from "react"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const apiRequestMock = vi.hoisted(() => vi.fn())
// "keys" echoes each key with its variables; "zh" renders the Chinese texts.
const i18nMode = vi.hoisted(() => ({ value: "keys" as "keys" | "zh" }))

// Keeps the dialog open after the parent closes it, as the closing
// animation keeps its content mounted (jsdom runs no animation).
const keepOpen = vi.hoisted(() => ({ value: false }))

vi.mock("@/components/ui/alert-dialog", async () => {
  const ReactModule = await vi.importActual<typeof import("react")>("react")
  const actual = await vi.importActual<typeof import("@/components/ui/alert-dialog")>(
    "@/components/ui/alert-dialog",
  )
  const AlertDialog = (props: React.ComponentProps<typeof actual.AlertDialog>) =>
    ReactModule.createElement(actual.AlertDialog, { ...props, open: keepOpen.value || props.open })
  return { ...actual, AlertDialog }
})

vi.mock("@/lib/api-wrapper", () => ({ apiRequest: apiRequestMock }))

vi.mock("@/lib/utils", async () => {
  const actual = await vi.importActual<typeof import("@/lib/utils")>("@/lib/utils")
  return { ...actual, getApiUrl: () => "http://api.local" }
})

vi.mock("@/contexts/i18n-context", async () => {
  const { resolveTranslation } = await import("@/i18n/translations")
  return {
    useI18n: () => ({
      locale: i18nMode.value === "zh" ? "zh" : "en",
      t: (key: string, vars?: Record<string, string | number>) =>
        i18nMode.value === "zh"
          ? resolveTranslation("zh", key as never, vars)
          : vars
            ? `${key}:${JSON.stringify(vars)}`
            : key,
    }),
  }
})

import type { Translate } from "@/contexts/i18n-context"

import { MODEL_SLOT_KEYS, VERSIONED_FIELDS, modelSlotLabel } from "./agent-history-labels"
import {
  AgentRollbackDialog,
  UNSHARED_REASON_KEYS,
  WORKFORCE_FINGERPRINT_FIELDS,
  problemText,
  type AgentRollbackPreview,
} from "./agent-rollback-dialog"

// Returns each key with its variables, as the "keys" mode of the mocked context does.
const keyT = ((key: string, vars?: Record<string, unknown>) =>
  vars ? `${key}:${JSON.stringify(vars)}` : key) as Translate

const json = (body: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(body), { status }))

function preview(overrides: Partial<AgentRollbackPreview> = {}): AgentRollbackPreview {
  return {
    version_no: 1,
    current_version_no: 3,
    changed_fields: ["instructions", "models"],
    kept_models: [],
    problems: [],
    can_roll_back: true,
    ...overrides,
  }
}

function renderDialog(onRolledBack = vi.fn(), onClose = vi.fn(), hasUnsavedChanges = false) {
  render(
    <AgentRollbackDialog
      agentId="5"
      versionNo={1}
      onClose={onClose}
      onRolledBack={onRolledBack}
      hasUnsavedChanges={hasUnsavedChanges}
    />,
  )
  return { onRolledBack, onClose }
}

const confirmButton = () => screen.getByRole("button", { name: /builds.editor.history.rollback.confirm/ })

beforeEach(() => {
  apiRequestMock.mockReset()
  i18nMode.value = "keys"
  keepOpen.value = false
})
afterEach(() => cleanup())

describe("AgentRollbackDialog", () => {
  it("reads the preview and lists the fields that would change", async () => {
    apiRequestMock.mockImplementation(() => json(preview()))

    renderDialog()

    expect(
      await screen.findByText(
        'builds.editor.history.rollback.changes:{"fields":"builds.editor.history.fields.instructions, builds.editor.history.fields.models"}',
      ),
    ).toBeInTheDocument()
    expect(apiRequestMock).toHaveBeenCalledWith("http://api.local/api/agents/5/rollback-preview?version=1")
    expect(confirmButton()).toBeEnabled()
  })

  it("cannot be confirmed when the preview changes nothing", async () => {
    apiRequestMock.mockImplementation(() => json(preview({ changed_fields: [] })))

    const { onRolledBack } = renderDialog()

    await screen.findByText("builds.editor.history.rollback.noChanges")
    expect(confirmButton()).toBeDisabled()
    fireEvent.click(confirmButton())
    // Only the preview was requested.
    expect(apiRequestMock).toHaveBeenCalledTimes(1)
    expect(onRolledBack).not.toHaveBeenCalled()
  })

  it("keeps the version number while the dialog closes", async () => {
    keepOpen.value = true
    apiRequestMock.mockImplementation(() => json(preview()))
    const props = { agentId: "5", onClose: vi.fn(), onRolledBack: vi.fn() }
    const { rerender } = render(<AgentRollbackDialog {...props} versionNo={1} />)
    await screen.findByText(/builds.editor.history.rollback.changes/)

    rerender(<AgentRollbackDialog {...props} versionNo={null} />)

    expect(screen.getByText('builds.editor.history.rollback.title:{"n":1}')).toBeInTheDocument()
    expect(screen.getByText('builds.editor.history.rollback.description:{"n":1}')).toBeInTheDocument()
    expect(screen.queryByText(/"n":0/)).toBeNull()
  })

  it("says which model slots keep the current model", async () => {
    apiRequestMock.mockImplementation(() =>
      json(
        preview({
          kept_models: [
            {
              slot: "general",
              reason: "missing",
              version_model_id: 4,
              version_model_name: null,
              current_model_id: 9,
              current_model_name: "gpt-current",
            },
            {
              slot: "visual",
              reason: "inactive",
              version_model_id: 5,
              version_model_name: "old-vision",
              current_model_id: null,
              current_model_name: null,
            },
          ],
        }),
      ),
    )

    renderDialog()

    expect(
      await screen.findByText(
        'builds.editor.history.rollback.keptModel:{"slot":"builds.configForm.model.types.general","n":1,"from":"builds.editor.history.rollback.unknownModel:{\\"id\\":\\"4\\"}","to":"gpt-current"}',
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        'builds.editor.history.rollback.keptModelInactiveSlotEmpty:{"slot":"builds.configForm.model.types.visual","n":1,"from":"old-vision"}',
      ),
    ).toBeInTheDocument()
  })

  it("lists refusing checks and cannot be confirmed", async () => {
    apiRequestMock.mockImplementation(() =>
      json(
        preview({
          problems: [{ code: "connectors_not_visible", message: "Connector(s) not found: crm", items: ["crm"] }],
          can_roll_back: false,
        }),
      ),
    )

    renderDialog()

    expect(
      await screen.findByText('builds.editor.history.rollback.problems.connectorsNotVisible:{"names":"crm"}'),
    ).toBeInTheDocument()
    expect(confirmButton()).toBeDisabled()
  })

  it("shows the reasons in Chinese on a Chinese interface", async () => {
    i18nMode.value = "zh"
    apiRequestMock.mockImplementation(() =>
      json(
        preview({
          problems: [
            { code: "connectors_not_visible", message: "Connector(s) not found: crm", items: ["crm"] },
            {
              code: "connectors_not_shared",
              message: "Agent uses connectors not shared with or resolvable by the team",
              items: [{ name: "erp", reason: "not_shared" }],
            },
          ],
          can_roll_back: false,
        }),
      ),
    )

    renderDialog()

    expect(await screen.findByText("这些连接器已不存在或你看不到：crm")).toBeInTheDocument()
    expect(screen.getByText("团队用不了这些连接器：erp — 没有共享给团队")).toBeInTheDocument()
    expect(screen.queryByText(/Connector\(s\) not found/)).toBeNull()
  })

  it("falls back to the server's message for a reason it does not know", async () => {
    apiRequestMock.mockImplementation(() =>
      json(preview({ problems: [{ code: "something_new", message: "A new check failed", items: [] }], can_roll_back: false })),
    )

    renderDialog()

    expect(await screen.findByText("A new check failed")).toBeInTheDocument()
  })

  it("warns that unsaved changes are discarded, emphasized when there are some", async () => {
    apiRequestMock.mockImplementation(() => json(preview()))

    renderDialog(vi.fn(), vi.fn(), true)
    const notice = await screen.findByTestId("rollback-unsaved-changes")
    expect(notice).toHaveTextContent("builds.editor.history.rollback.unsavedChanges")
    expect(notice).toHaveAttribute("data-emphasized", "true")
    cleanup()

    renderDialog(vi.fn(), vi.fn(), false)
    expect(await screen.findByTestId("rollback-unsaved-changes")).toHaveAttribute("data-emphasized", "false")
  })

  it("cannot be confirmed while the preview loads or after it failed", async () => {
    apiRequestMock.mockImplementation(() => json({ detail: "boom" }, 500))

    renderDialog()

    expect(confirmButton()).toBeDisabled()
    expect(await screen.findByText("builds.editor.history.rollback.previewFailed")).toBeInTheDocument()
    expect(confirmButton()).toBeDisabled()
  })

  it("rolls back on confirm and reports it", async () => {
    apiRequestMock.mockImplementation((url: string, options?: RequestInit) => {
      if (url.endsWith("/rollback")) {
        expect(options?.method).toBe("POST")
        expect(options?.body).toBe(JSON.stringify({ version_no: 1, base_version_no: 3 }))
        return json({ status: "applied", version_no: 4, restored_from_version_no: 1 })
      }
      return json(preview())
    })
    const { onRolledBack } = renderDialog()
    await screen.findByText(/builds.editor.history.rollback.changes/)

    fireEvent.click(confirmButton())

    await waitFor(() => expect(onRolledBack).toHaveBeenCalledWith(1))
  })

  it.each([
    ["is applied", () => json({ status: "applied", version_no: 4, restored_from_version_no: 1 }), true],
    ["is refused", () => json({ detail: "no" }, 500), false],
    ["is stale", () => json({ detail: { code: "version_conflict", current_version_no: 4 } }, 409), false],
    ["fails on the network", () => Promise.reject(new Error("offline")), false],
  ])("reports the request as pending from the send until it ends (%s)", async (_l, answer, rolledBack) => {
    apiRequestMock.mockImplementation((url: string) => (url.endsWith("/rollback") ? answer() : json(preview())))
    const pending = vi.fn()
    const onRolledBack = vi.fn()
    render(
      <AgentRollbackDialog agentId="5" versionNo={1} onClose={vi.fn()} onRolledBack={onRolledBack} onRollbackPendingChange={pending} />,
    )
    await screen.findByText(/builds.editor.history.rollback.changes/)

    fireEvent.click(confirmButton())

    await waitFor(() => expect(pending).toHaveBeenCalledTimes(2))
    expect(pending.mock.calls).toEqual([[true], [false]])
    expect(onRolledBack).toHaveBeenCalledTimes(rolledBack ? 1 : 0)
    // The caller starts its reload before it hears that the request ended.
    if (rolledBack) expect(onRolledBack.mock.invocationCallOrder[0]).toBeLessThan(pending.mock.invocationCallOrder[1])
  })

  it("reloads a stale preview and asks to confirm again", async () => {
    const rollbackBodies: unknown[] = []
    let previews = 0
    apiRequestMock.mockImplementation((url: string, options?: RequestInit) => {
      if (url.endsWith("/rollback")) {
        rollbackBodies.push(JSON.parse(String(options?.body)))
        return rollbackBodies.length === 1
          ? json({ detail: { code: "version_conflict", current_version_no: 4 } }, 409)
          : json({ status: "applied", version_no: 5, restored_from_version_no: 1 })
      }
      previews += 1
      return json(preview({ current_version_no: previews === 1 ? 3 : 4 }))
    })
    const { onRolledBack, onClose } = renderDialog()
    await screen.findByText(/builds.editor.history.rollback.changes/)

    fireEvent.click(confirmButton())

    expect(await screen.findByText("builds.editor.history.rollback.conflict")).toBeInTheDocument()
    await waitFor(() => expect(previews).toBe(2))
    await waitFor(() => expect(confirmButton()).toBeEnabled())
    expect(screen.queryByText("builds.editor.history.rollback.failed")).toBeNull()
    expect(onRolledBack).not.toHaveBeenCalled()
    expect(onClose).not.toHaveBeenCalled()

    fireEvent.click(confirmButton())

    await waitFor(() => expect(onRolledBack).toHaveBeenCalledWith(1))
    expect(rollbackBodies).toEqual([
      { version_no: 1, base_version_no: 3 },
      { version_no: 1, base_version_no: 4 },
    ])
    expect(onClose).not.toHaveBeenCalled()
  })

  it("shows the conflict notice only once the re-read preview has loaded", async () => {
    let previews = 0
    let resolveSecond: (response: Response) => void = () => {}
    const second = new Promise<Response>((resolve) => {
      resolveSecond = resolve
    })
    apiRequestMock.mockImplementation((url: string) => {
      if (url.endsWith("/rollback")) return json({ detail: { code: "version_conflict", current_version_no: 4 } }, 409)
      previews += 1
      return previews === 1 ? json(preview()) : second
    })
    renderDialog()
    await screen.findByText(/builds.editor.history.rollback.changes/)

    fireEvent.click(confirmButton())

    expect(await screen.findByText("builds.editor.history.rollback.loading")).toBeInTheDocument()
    await waitFor(() => expect(previews).toBe(2))
    expect(screen.queryByText("builds.editor.history.rollback.conflict")).toBeNull()

    resolveSecond(new Response(JSON.stringify(preview({ current_version_no: 4 })), { status: 200 }))

    expect(await screen.findByText("builds.editor.history.rollback.conflict")).toBeInTheDocument()
    expect(screen.queryByText("builds.editor.history.rollback.loading")).toBeNull()
  })

  it("keeps confirm disabled when the reloaded preview changes nothing", async () => {
    let previews = 0
    apiRequestMock.mockImplementation((url: string) => {
      if (url.endsWith("/rollback")) return json({ detail: { code: "version_conflict", current_version_no: 4 } }, 409)
      previews += 1
      return json(previews === 1 ? preview() : preview({ current_version_no: 4, changed_fields: [] }))
    })
    renderDialog()
    await screen.findByText(/builds.editor.history.rollback.changes/)

    fireEvent.click(confirmButton())

    expect(await screen.findByText("builds.editor.history.rollback.noChanges")).toBeInTheDocument()
    expect(screen.getByText("builds.editor.history.rollback.conflict")).toBeInTheDocument()
    expect(confirmButton()).toBeDisabled()
  })

  it("shows only the load failure when the preview reload after a conflict fails", async () => {
    let previews = 0
    apiRequestMock.mockImplementation((url: string) => {
      if (url.endsWith("/rollback")) return json({ detail: { code: "version_conflict", current_version_no: 4 } }, 409)
      previews += 1
      return previews === 1 ? json(preview()) : json({ detail: "boom" }, 500)
    })
    renderDialog()
    await screen.findByText(/builds.editor.history.rollback.changes/)

    fireEvent.click(confirmButton())

    expect(await screen.findByText("builds.editor.history.rollback.previewFailed")).toBeInTheDocument()
    expect(screen.queryByText("builds.editor.history.rollback.conflict")).toBeNull()
    expect(confirmButton()).toBeDisabled()
  })

  it.each<[string, string, number]>([
    ["another version", "5", 2],
    ["another agent", "6", 1],
  ])("clears the conflict notice when opened for %s", async (_case, agentId, versionNo) => {
    let previews = 0
    apiRequestMock.mockImplementation((url: string) => {
      if (url.endsWith("/rollback")) return json({ detail: { code: "version_conflict", current_version_no: 4 } }, 409)
      previews += 1
      if (previews === 3) return json(preview({ current_version_no: 4, changed_fields: ["skills"] }))
      return json(preview({ current_version_no: previews === 1 ? 3 : 4 }))
    })
    const props = { onClose: vi.fn(), onRolledBack: vi.fn() }
    const { rerender } = render(<AgentRollbackDialog {...props} agentId="5" versionNo={1} />)
    await screen.findByText(/builds.editor.history.rollback.changes/)
    fireEvent.click(confirmButton())
    expect(await screen.findByText("builds.editor.history.rollback.conflict")).toBeInTheDocument()

    rerender(<AgentRollbackDialog {...props} agentId={agentId} versionNo={versionNo} />)

    expect(
      await screen.findByText('builds.editor.history.rollback.changes:{"fields":"builds.editor.history.fields.skills"}'),
    ).toBeInTheDocument()
    expect(screen.queryByText("builds.editor.history.rollback.conflict")).toBeNull()
  })

  it("clears the conflict notice when confirming again", async () => {
    let rollbacks = 0
    let previews = 0
    let resolveSecond: (response: Response) => void = () => {}
    const second = new Promise<Response>((resolve) => {
      resolveSecond = resolve
    })
    apiRequestMock.mockImplementation((url: string) => {
      if (url.endsWith("/rollback")) {
        rollbacks += 1
        return rollbacks === 1 ? json({ detail: { code: "version_conflict", current_version_no: 4 } }, 409) : second
      }
      previews += 1
      return json(preview({ current_version_no: previews === 1 ? 3 : 4 }))
    })
    const { onRolledBack } = renderDialog()
    await screen.findByText(/builds.editor.history.rollback.changes/)
    fireEvent.click(confirmButton())
    expect(await screen.findByText("builds.editor.history.rollback.conflict")).toBeInTheDocument()
    await waitFor(() => expect(confirmButton()).toBeEnabled())

    fireEvent.click(confirmButton())

    await waitFor(() => expect(rollbacks).toBe(2))
    expect(screen.queryByText("builds.editor.history.rollback.conflict")).toBeNull()

    resolveSecond(new Response(JSON.stringify({ status: "applied", version_no: 5, restored_from_version_no: 1 }), { status: 200 }))
    await waitFor(() => expect(onRolledBack).toHaveBeenCalledWith(1))
  })

  it("reports a 409 that is not a version conflict as a failed rollback", async () => {
    let previews = 0
    apiRequestMock.mockImplementation((url: string) => {
      if (url.endsWith("/rollback")) return json({ detail: { code: "something_else" } }, 409)
      previews += 1
      return json(preview())
    })
    renderDialog()
    await screen.findByText(/builds.editor.history.rollback.changes/)

    fireEvent.click(confirmButton())

    expect(await screen.findByText("builds.editor.history.rollback.failed")).toBeInTheDocument()
    expect(previews).toBe(1)
    expect(screen.queryByText("builds.editor.history.rollback.conflict")).toBeNull()
  })

  it("shows the checks a refused rollback returns", async () => {
    apiRequestMock.mockImplementation((url: string) => {
      if (url.endsWith("/rollback"))
        return json(
          {
            detail: {
              message: "This version cannot be restored",
              problems: [{ code: "knowledge_bases_not_visible", message: "Knowledge base(s) gone: docs", items: ["docs"] }],
            },
          },
          400,
        )
      return json(preview())
    })
    const { onRolledBack } = renderDialog()
    await screen.findByText(/builds.editor.history.rollback.changes/)

    fireEvent.click(confirmButton())

    expect(
      await screen.findByText('builds.editor.history.rollback.problems.knowledgeBasesNotVisible:{"names":"docs"}'),
    ).toBeInTheDocument()
    expect(screen.getByText("builds.editor.history.rollback.failed")).toBeInTheDocument()
    expect(confirmButton()).toBeDisabled()
    expect(onRolledBack).not.toHaveBeenCalled()
  })

  const workforceNote = "如果这个 agent 在工作组里，该工作组进行中的会话下一轮会提示开新会话。"
  const otherFields = VERSIONED_FIELDS.filter((field) => !WORKFORCE_FINGERPRINT_FIELDS.includes(field))

  it("tells the fingerprinted fields apart from the others", () => {
    // Must match the backend set pinned in
    // tests/web/services/test_agent_rollback.py
    // (test_workforce_fingerprint_fields_are_the_six_the_builder_lists).
    expect([...WORKFORCE_FINGERPRINT_FIELDS].sort()).toEqual(
      ["execution_mode", "instructions", "knowledge_bases", "models", "skills", "tool_categories"],
    )
    expect(otherFields.length).toBeGreaterThan(0)
    expect(otherFields.length).toBe(VERSIONED_FIELDS.length - WORKFORCE_FINGERPRINT_FIELDS.length)
  })

  it.each(WORKFORCE_FINGERPRINT_FIELDS)("notes the workforce sessions when %s changes", async (field) => {
    i18nMode.value = "zh"
    apiRequestMock.mockImplementation(() => json(preview({ changed_fields: [field] })))

    renderDialog()

    expect(await screen.findByText(workforceNote)).toBeInTheDocument()
  })

  it("notes the workforce sessions when a fingerprinted field changes alongside others", async () => {
    i18nMode.value = "zh"
    apiRequestMock.mockImplementation(() =>
      json(preview({ changed_fields: [...otherFields, WORKFORCE_FINGERPRINT_FIELDS[0]] })),
    )

    renderDialog()

    expect(await screen.findByText(workforceNote)).toBeInTheDocument()
  })

  it.each<[string[]]>([...otherFields.map((field): [string[]] => [[field]]), [[]]])(
    "does not mention workforces when only %j changes",
    async (changed) => {
      i18nMode.value = "zh"
      apiRequestMock.mockImplementation(() => json(preview({ changed_fields: changed })))

      renderDialog()

      await waitFor(() => expect(screen.queryByText("正在检查会改变什么…")).toBeNull())
      expect(screen.queryByText(/工作组/)).toBeNull()
    },
  )
  it("lists the four model slots the server has", () => {
    expect(MODEL_SLOT_KEYS).toEqual({
      general: "builds.configForm.model.types.general",
      small_fast: "builds.configForm.model.types.smallFast",
      visual: "builds.configForm.model.types.visual",
      compact: "builds.configForm.model.types.compact",
    })
  })

  it.each([...Object.entries(MODEL_SLOT_KEYS), ["custom_slot", "custom_slot"], ["constructor", "constructor"]])(
    "labels model slot %s",
    (slot, label) => {
      expect(modelSlotLabel(keyT, slot)).toBe(label)
    },
  )

  it("lists the reasons the server gives", () => {
    expect(UNSHARED_REASON_KEYS).toEqual({
      not_shared: "builds.editor.history.rollback.problems.reasons.notShared",
      disabled: "builds.editor.history.rollback.problems.reasons.disabled",
      unresolved: "builds.configForm.connectorNotShared.unresolved",
    })
  })

  it.each([
    ...Object.entries(UNSHARED_REASON_KEYS).map(([reason, key]) => [reason, `crm — ${key}`]),
    ["something_new", "crm"],
    ["constructor", "crm"],
  ])("names the reason a connector is refused: %s", (reason, names) => {
    expect(
      problemText(keyT, { code: "connectors_not_shared", message: "", items: [{ name: "crm", reason }] }),
    ).toBe(`builds.editor.history.rollback.problems.connectorsNotShared:${JSON.stringify({ names })}`)
  })
})
