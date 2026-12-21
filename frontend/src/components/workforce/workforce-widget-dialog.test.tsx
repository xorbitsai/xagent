/// <reference types="@testing-library/jest-dom/vitest" />
import React from "react"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { WorkforceDetail } from "@/types/workforce"

const apiRequestMock = vi.hoisted(() => vi.fn())
const copyToClipboardMock = vi.hoisted(() => vi.fn())
const getWorkforceWidgetConfigMock = vi.hoisted(() => vi.fn())
const getWorkforceWidgetVoiceMock = vi.hoisted(() => vi.fn())
const setWorkforceWidgetVoiceMock = vi.hoisted(() => vi.fn())
const toastErrorMock = vi.hoisted(() => vi.fn())

vi.mock("@/lib/api-wrapper", () => ({
  apiRequest: apiRequestMock,
}))

vi.mock("@/lib/clipboard", () => ({
  copyToClipboard: copyToClipboardMock,
}))

vi.mock("@/lib/utils", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/utils")>()),
  getApiUrl: () => "",
}))

vi.mock("@/lib/workforces-api", () => ({
  getWorkforceWidgetConfig: getWorkforceWidgetConfigMock,
  getWorkforceWidgetVoice: getWorkforceWidgetVoiceMock,
  setWorkforceWidgetVoice: setWorkforceWidgetVoiceMock,
  rotateWorkforceWidgetKey: vi.fn(),
  updateWorkforceWidgetConfig: vi.fn(),
}))

// The appearance form loads through apiRequest itself; its own suite covers
// it, so here it only records what the dialog hands it.
const appearanceProps = vi.hoisted(() => ({
  current: null as null | { agentName: string; agentLogoUrl?: string | null; load: () => Promise<unknown> },
}))
vi.mock("@/components/build/widget-appearance-setting", () => ({
  WidgetAppearanceSetting: (props: NonNullable<typeof appearanceProps.current>) => {
    appearanceProps.current = props
    return <div data-testid="widget-appearance-setting" />
  },
}))

vi.mock("@/lib/browser-location", () => ({
  getBrowserLocationOrigin: () => "https://cloud.example.test",
}))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({ t: (key: string) => key }),
}))

vi.mock("@/components/ui/sonner", () => ({
  toast: {
    error: toastErrorMock,
    success: vi.fn(),
  },
}))

import { __resetDeploymentConfigCache } from "@/lib/deployment-config"
import { WorkforceWidgetDialog } from "./workforce-widget-dialog"

const WORKFORCE = {
  id: 42,
  name: "Regional Workforce",
  status: "active",
} as WorkforceDetail

describe("WorkforceWidgetDialog", () => {
  beforeEach(() => {
    appearanceProps.current = null
    __resetDeploymentConfigCache()
    apiRequestMock.mockReset()
    apiRequestMock.mockResolvedValue(
      new Response(
        JSON.stringify({
          deployment_origin: "https://sg-origin.cloud.example.test",
          app_origin: "https://cloud.example.test",
          region: "sg",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    )
    getWorkforceWidgetConfigMock.mockReset()
    getWorkforceWidgetConfigMock.mockResolvedValue({
      workforce_id: 42,
      widget_enabled: true,
      widget_key: "wk-regional",
      allowed_domains: ["*"],
    })
    getWorkforceWidgetVoiceMock.mockReset()
    getWorkforceWidgetVoiceMock.mockResolvedValue({
      enabled: false,
      available: null,
      reason: null,
    })
    setWorkforceWidgetVoiceMock.mockReset()
    copyToClipboardMock.mockReset()
    copyToClipboardMock.mockResolvedValue(true)
    toastErrorMock.mockReset()
  })

  afterEach(() => {
    cleanup()
  })

  it("keeps widget copy disabled until config retry succeeds", async () => {
    apiRequestMock.mockRejectedValueOnce(new Error("deployment config unavailable"))

    render(
      <WorkforceWidgetDialog
        workforce={WORKFORCE}
        open
        onClose={vi.fn()}
      />,
    )

    expect(await screen.findByText("deployment_config.messages.load_failed")).toBeInTheDocument()
    const copyButton = screen.getByTitle("workforces.widget.copy_btn")
    expect(screen.getByText("…")).toBeInTheDocument()
    expect(copyButton).toBeDisabled()
    expect(toastErrorMock).toHaveBeenCalledWith(
      "deployment_config.messages.load_failed",
    )

    expect(screen.getByText("deployment_config.messages.load_failed")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", {
      name: "deployment_config.actions.retry",
    }))

    expect(
      await screen.findByText((content) =>
        content.includes(
          'src="https://sg-origin.cloud.example.test/widget.js"',
        ),
      ),
    ).toBeInTheDocument()
    expect(
      screen.queryByText("deployment_config.messages.load_failed"),
    ).not.toBeInTheDocument()
    expect(copyButton).toBeEnabled()
  })

  it("builds the embed snippet from the advertised deployment origin", async () => {
    render(
      <WorkforceWidgetDialog
        workforce={WORKFORCE}
        open
        onClose={vi.fn()}
      />,
    )

    await waitFor(() => {
      expect(apiRequestMock).toHaveBeenCalledOnce()
    })
    expect(
      await screen.findByText((content) =>
        content.includes(
          'src="https://sg-origin.cloud.example.test/widget.js"',
        ),
      ),
    ).toBeInTheDocument()
  })

  it("keeps the enabled widget dialog within the viewport with scrolling", async () => {
    render(
      <WorkforceWidgetDialog
        workforce={WORKFORCE}
        open
        onClose={vi.fn()}
      />,
    )

    await screen.findByText("workforces.widget.snippet_title")
    expect(screen.getByRole("dialog")).toHaveClass(
      "max-w-xl",
      "max-h-[90vh]",
      "overflow-y-auto",
    )
  })

  it("reports clipboard failures", async () => {
    copyToClipboardMock.mockResolvedValue(false)

    render(
      <WorkforceWidgetDialog
        workforce={WORKFORCE}
        open
        onClose={vi.fn()}
      />,
    )

    await screen.findByText((content) =>
      content.includes(
        'src="https://sg-origin.cloud.example.test/widget.js"',
      ),
    )
    screen.getByTitle("workforces.widget.copy_btn").click()

    await vi.waitFor(() => {
      expect(toastErrorMock).toHaveBeenCalledWith(
        "workforces.widget.messages.copy_failed",
      )
    })
  })

  it("places the voice switch above the snippet when the widget is enabled", async () => {
    render(
      <WorkforceWidgetDialog
        workforce={WORKFORCE}
        open
        onClose={vi.fn()}
      />,
    )

    const voiceSwitch = await screen.findByRole("switch", {
      name: "widget_voice_setting.toggle_label",
    })
    await waitFor(() => expect(voiceSwitch).toBeEnabled())
    expect(getWorkforceWidgetVoiceMock).toHaveBeenCalledWith(42)

    const snippetTitle = screen.getByText("workforces.widget.snippet_title")
    expect(
      voiceSwitch.compareDocumentPosition(snippetTitle) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
    const optOutNote = screen.getByText("widget_voice_setting.opt_out_note")
    expect(
      snippetTitle.compareDocumentPosition(optOutNote) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
  })

  it("saves the voice switch through the workforce endpoint", async () => {
    setWorkforceWidgetVoiceMock.mockResolvedValue({
      enabled: true,
      available: true,
      reason: null,
    })
    render(
      <WorkforceWidgetDialog
        workforce={WORKFORCE}
        open
        onClose={vi.fn()}
      />,
    )

    const voiceSwitch = await screen.findByRole("switch", {
      name: "widget_voice_setting.toggle_label",
    })
    await waitFor(() => expect(voiceSwitch).toBeEnabled())
    fireEvent.click(voiceSwitch)

    await waitFor(() => expect(voiceSwitch).toHaveAttribute("aria-checked", "true"))
    expect(setWorkforceWidgetVoiceMock).toHaveBeenCalledWith(42, true)
  })

  it("offers the appearance settings for the workforce while the widget is enabled", async () => {
    render(
      <WorkforceWidgetDialog
        workforce={WORKFORCE}
        open
        onClose={vi.fn()}
      />,
    )

    expect(await screen.findByTestId("widget-appearance-setting")).toBeInTheDocument()
    // The workforce widget shows the workforce's name and no logo.
    expect(appearanceProps.current?.agentName).toBe("Regional Workforce")
    expect(appearanceProps.current?.agentLogoUrl).toBeUndefined()
    apiRequestMock.mockResolvedValueOnce(Response.json({ header_color: "#123456" }))
    await expect(appearanceProps.current?.load()).resolves.toMatchObject({ header_color: "#123456" })
    expect(apiRequestMock).toHaveBeenLastCalledWith(
      expect.stringMatching(/\/api\/workforces\/42\/widget-appearance$/),
    )
  })

  it("shows neither the voice switch nor its snippet note when the widget is disabled", async () => {
    getWorkforceWidgetConfigMock.mockResolvedValue({
      workforce_id: 42,
      widget_enabled: false,
      widget_key: null,
      allowed_domains: [],
    })
    render(
      <WorkforceWidgetDialog
        workforce={WORKFORCE}
        open
        onClose={vi.fn()}
      />,
    )

    await screen.findByText("workforces.widget.widget_enabled")

    expect(
      screen.queryByRole("switch", { name: "widget_voice_setting.toggle_label" }),
    ).not.toBeInTheDocument()
    expect(
      screen.queryByText("widget_voice_setting.opt_out_note"),
    ).not.toBeInTheDocument()
    expect(getWorkforceWidgetVoiceMock).not.toHaveBeenCalled()
    expect(screen.queryByTestId("widget-appearance-setting")).not.toBeInTheDocument()
  })

  it("shows neither the voice switch nor its snippet note for a workforce that is not active", async () => {
    render(
      <WorkforceWidgetDialog
        workforce={{ ...WORKFORCE, status: "draft" } as WorkforceDetail}
        open
        onClose={vi.fn()}
      />,
    )

    await screen.findByText("workforces.widget.publish_required")

    expect(
      screen.queryByRole("switch", { name: "widget_voice_setting.toggle_label" }),
    ).not.toBeInTheDocument()
    expect(
      screen.queryByText("widget_voice_setting.opt_out_note"),
    ).not.toBeInTheDocument()
    expect(getWorkforceWidgetVoiceMock).not.toHaveBeenCalled()
  })
})
