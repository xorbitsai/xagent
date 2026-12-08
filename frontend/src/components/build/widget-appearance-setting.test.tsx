/// <reference types="@testing-library/jest-dom/vitest" />
import React from "react"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const apiRequestMock = vi.hoisted(() => vi.fn())
const toastSuccessMock = vi.hoisted(() => vi.fn())
const toastErrorMock = vi.hoisted(() => vi.fn())

vi.mock("@/lib/api-wrapper", () => ({
  apiRequest: apiRequestMock,
}))

vi.mock("@/lib/utils", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/utils")>()),
  getApiUrl: () => "http://api.local",
}))

vi.mock("@/components/ui/sonner", () => ({
  toast: { success: toastSuccessMock, error: toastErrorMock },
}))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    t: (key: string, vars?: Record<string, string | number>) =>
      vars ? `${key}:${JSON.stringify(vars)}` : key,
  }),
}))

import { translations } from "@/i18n/translations"
import {
  EMPTY_WIDGET_APPEARANCE,
  WidgetAppearanceRequestError,
  agentWidgetAppearanceApi,
  normalizeWidgetAppearance,
  workforceWidgetAppearanceApi,
  type WidgetAppearance,
} from "@/lib/agent-widget-config"
import { IMAGE_MAX_BYTES, WidgetAppearanceSetting } from "./widget-appearance-setting"

const ICON = `/uploads/widget_appearance/agent_7_${"a".repeat(32)}.png`
const LOGO = `/uploads/widget_appearance/agent_7_${"b".repeat(32)}.webp`

const SAVED: WidgetAppearance = {
  ...EMPTY_WIDGET_APPEARANCE,
  welcome_message: "Hi from Acme",
  launcher_color: "#112233",
  header_color: "#1a2b3c",
}

function key(name: string) {
  return `widget_appearance_setting.${name}`
}

function setup(overrides: {
  agentLogoUrl?: string | null
  load?: () => Promise<WidgetAppearance>
  save?: (appearance: WidgetAppearance) => Promise<WidgetAppearance>
  upload?: (file: File) => Promise<string>
} = {}) {
  const load = overrides.load ?? vi.fn(async () => SAVED)
  const save = overrides.save ?? vi.fn(async (appearance: WidgetAppearance) => appearance)
  const upload = overrides.upload ?? vi.fn(async () => ICON)
  render(
    <WidgetAppearanceSetting
      agentName="Support Agent"
      agentLogoUrl={overrides.agentLogoUrl}
      load={load}
      save={save}
      upload={upload}
    />,
  )
  return { load, save, upload }
}

async function ready() {
  return screen.findByLabelText(key("welcome_message"))
}

function named(name: string, field: string) {
  return `${key(name)}:${JSON.stringify({ name: key(field) })}`
}

function saveButton() {
  return screen.getByRole("button", { name: key("save") })
}

function image(name: string, type = "image/png", size = 10) {
  const file = new File(["x"], name, { type })
  Object.defineProperty(file, "size", { value: size })
  return file
}

beforeEach(() => {
  apiRequestMock.mockReset()
  toastSuccessMock.mockReset()
  toastErrorMock.mockReset()
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe("WidgetAppearanceSetting", () => {
  it("has every string in both locales", () => {
    const en = translations.en.widget_appearance_setting
    const zh = translations.zh.widget_appearance_setting
    expect(Object.keys(zh).sort()).toEqual(Object.keys(en).sort())
  })

  it("shows the saved appearance and keeps Save off until something changes", async () => {
    setup()

    expect(await ready()).toHaveValue("Hi from Acme")
    expect(screen.getByLabelText(key("launcher_color"))).toHaveValue("#112233")
    expect(screen.getByLabelText(key("launcher_icon_color"))).toHaveValue("")
    // No saved choice: the widget does not pulse.
    expect(screen.getByRole("switch", { name: key("launcher_pulse") })).toHaveAttribute("aria-checked", "false")
    expect(saveButton()).toBeDisabled()
    expect(screen.queryByText(key("unsaved"))).toBeNull()
  })

  it("saves the changed appearance and shows what the server returned", async () => {
    const save = vi.fn(async (appearance: WidgetAppearance) => ({ ...appearance, header_color: "#000000" }))
    setup({ save })
    await ready()

    fireEvent.change(screen.getByLabelText(key("welcome_message")), { target: { value: "  Welcome!  " } })
    fireEvent.change(screen.getByLabelText(key("launcher_icon_color")), { target: { value: "#ABCDEF" } })
    fireEvent.click(screen.getByRole("switch", { name: key("launcher_pulse") }))
    expect(screen.getByText(key("unsaved"))).toBeInTheDocument()
    fireEvent.click(saveButton())

    await waitFor(() => expect(toastSuccessMock).toHaveBeenCalledWith(key("saved")))
    expect(save).toHaveBeenCalledWith({
      ...SAVED,
      welcome_message: "Welcome!",
      launcher_icon_color: "#abcdef",
      launcher_animation: "pulse",
    })
    expect(screen.getByLabelText(key("header_color"))).toHaveValue("#000000")
    expect(saveButton()).toBeDisabled()
  })

  it("blocks Save while a color is not a hex color", async () => {
    setup()
    await ready()

    fireEvent.change(screen.getByLabelText(key("header_color")), { target: { value: "red" } })

    expect(screen.getByText(key("color_invalid"))).toBeInTheDocument()
    expect(screen.getByLabelText(key("header_color"))).toHaveAttribute("aria-invalid", "true")
    expect(saveButton()).toBeDisabled()
  })

  it("sets a color from the picker and clears it back to the default", async () => {
    setup()
    await ready()

    fireEvent.change(screen.getByLabelText(named("pick_color", "header_color")), {
      target: { value: "#ff0000" },
    })
    expect(screen.getByLabelText(key("header_color"))).toHaveValue("#ff0000")

    fireEvent.click(screen.getByRole("button", { name: named("use_default_for", "header_color") }))
    expect(screen.getByLabelText(key("header_color"))).toHaveValue("")
    // The launcher color keeps its own value.
    expect(screen.getByLabelText(key("launcher_color"))).toHaveValue("#112233")
  })

  it("accepts a pasted color with spaces around it", async () => {
    const { save } = setup()
    await ready()

    fireEvent.change(screen.getByLabelText(key("header_color")), { target: { value: " #1A73E8 " } })
    expect(screen.getByLabelText(key("header_color"))).toHaveAttribute("aria-invalid", "false")
    fireEvent.click(saveButton())

    await waitFor(() => expect(save).toHaveBeenCalledWith({ ...SAVED, header_color: "#1a73e8" }))
  })

  it("counts the welcome message in characters as the server does", async () => {
    setup()
    await ready()
    const welcome = screen.getByLabelText(key("welcome_message"))

    // 480 characters but 510 UTF-16 units: within the limit.
    fireEvent.change(welcome, { target: { value: "x".repeat(450) + "😀".repeat(30) } })
    expect(screen.getByText(key("welcome_message_hint") + ':{"count":480,"max":500}')).toBeInTheDocument()
    expect(saveButton()).toBeEnabled()

    fireEvent.change(welcome, { target: { value: "x".repeat(471) + "😀".repeat(30) } })
    expect(screen.getByText(key("welcome_message_too_long") + ':{"max":500}')).toBeInTheDocument()
    expect(welcome).toHaveAttribute("aria-invalid", "true")
    expect(saveButton()).toBeDisabled()
  })

  it("resets every field to the defaults, saved only on Save", async () => {
    const { save } = setup()
    await ready()

    fireEvent.click(screen.getByRole("button", { name: key("reset") }))
    expect(screen.getByLabelText(key("welcome_message"))).toHaveValue("")
    expect(screen.getByRole("button", { name: key("reset") })).toBeDisabled()
    expect(save).not.toHaveBeenCalled()

    fireEvent.click(saveButton())
    await waitFor(() => expect(save).toHaveBeenCalledWith(EMPTY_WIDGET_APPEARANCE))
  })

  it("keeps the edits and reports the server's reason when saving fails", async () => {
    setup({
      save: vi.fn(async () => {
        throw new WidgetAppearanceRequestError("Failed", "launcher_color: invalid")
      }),
    })
    await ready()

    fireEvent.change(screen.getByLabelText(key("welcome_message")), { target: { value: "New" } })
    fireEvent.click(saveButton())

    await waitFor(() => expect(toastErrorMock).toHaveBeenCalledWith("launcher_color: invalid"))
    expect(screen.getByLabelText(key("welcome_message"))).toHaveValue("New")
    expect(saveButton()).toBeEnabled()
  })

  it.each([
    ["no reason from the server", new WidgetAppearanceRequestError("Failed to save the widget appearance", null)],
    ["a network failure", new TypeError("Failed to fetch")],
  ])("reports a failed save in the user's language when there is %s", async (_label, error) => {
    vi.spyOn(console, "error").mockImplementation(() => {})
    setup({ save: vi.fn(async () => { throw error }) })
    await ready()

    fireEvent.change(screen.getByLabelText(key("welcome_message")), { target: { value: "New" } })
    fireEvent.click(saveButton())

    await waitFor(() => expect(toastErrorMock).toHaveBeenCalledWith(key("save_failed")))
  })

  it("uploads a picked image, previews it and saves its path", async () => {
    const upload = vi.fn(async () => ICON)
    const { save } = setup({ upload })
    await ready()

    const file = image("icon.png")
    fireEvent.change(screen.getByLabelText(key("launcher_icon")), { target: { files: [file] } })

    await waitFor(() => expect(upload).toHaveBeenCalledWith(file))
    await waitFor(() =>
      expect(screen.getByTestId("preview-launcher").querySelector("img")).toHaveAttribute("src", `http://api.local${ICON}`),
    )
    // Unsaved uploads are only kept for a while.
    expect(screen.getByText(key("image_unsaved"))).toBeInTheDocument()
    fireEvent.click(saveButton())
    await waitFor(() => expect(save).toHaveBeenCalledWith({ ...SAVED, launcher_icon_url: ICON }))
    await waitFor(() => expect(screen.queryByText(key("image_unsaved"))).toBeNull())
  })

  it("uploads an image the platform gives no type, for the server to check", async () => {
    const upload = vi.fn(async () => LOGO)
    setup({ upload })
    await ready()

    const file = image("logo.webp", "")
    fireEvent.change(screen.getByLabelText(key("header_logo")), { target: { files: [file] } })

    await waitFor(() => expect(upload).toHaveBeenCalledWith(file))
    expect(toastErrorMock).not.toHaveBeenCalled()
  })

  it.each([
    ["an SVG", image("logo.svg", "image/svg+xml"), "image_type"],
    ["an image over 1 MB", image("big.png", "image/png", IMAGE_MAX_BYTES + 1), "image_too_large"],
  ])("refuses %s before uploading it", async (_label, file, message) => {
    const { upload } = setup()
    await ready()

    fireEvent.change(screen.getByLabelText(key("header_logo")), { target: { files: [file] } })

    expect(toastErrorMock).toHaveBeenCalledWith(key(message))
    expect(upload).not.toHaveBeenCalled()
  })

  it("reports a failed upload and keeps the previous image", async () => {
    setup({
      load: vi.fn(async () => ({ ...SAVED, header_logo_url: LOGO })),
      upload: vi.fn(async () => { throw new WidgetAppearanceRequestError("Failed", "Too many images") }),
    })
    await ready()

    fireEvent.change(screen.getByLabelText(key("header_logo")), { target: { files: [image("logo.png")] } })

    await waitFor(() => expect(toastErrorMock).toHaveBeenCalledWith("Too many images"))
    expect(screen.getByTestId("preview-header").querySelector("img")).toHaveAttribute("src", `http://api.local${LOGO}`)
  })

  it("reports an upload that failed without a reason in the user's language", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {})
    setup({ upload: vi.fn(async () => { throw new TypeError("Failed to fetch") }) })
    await ready()

    fireEvent.change(screen.getByLabelText(key("header_logo")), { target: { files: [image("logo.png")] } })

    await waitFor(() => expect(toastErrorMock).toHaveBeenCalledWith(key("upload_failed")))
  })

  it("removes an image", async () => {
    const { save } = setup({ load: vi.fn(async () => ({ ...SAVED, header_logo_url: LOGO })) })
    await ready()

    expect(screen.queryByRole("button", { name: named("remove_image_for", "launcher_icon") })).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: named("remove_image_for", "header_logo") }))
    expect(screen.getByTestId("preview-header").querySelector("img")).toBeNull()
    fireEvent.click(saveButton())
    await waitFor(() => expect(save).toHaveBeenCalledWith(SAVED))
  })

  it("turns the pulse off again by saving no choice", async () => {
    const { save } = setup({ load: vi.fn(async () => ({ ...SAVED, launcher_animation: "pulse" as const })) })
    await ready()

    const pulse = screen.getByRole("switch", { name: key("launcher_pulse") })
    expect(pulse).toHaveAttribute("aria-checked", "true")
    fireEvent.click(pulse)
    fireEvent.click(saveButton())

    await waitFor(() => expect(save).toHaveBeenCalledWith(SAVED))
  })

  it("previews the colors, the welcome message and the default look", async () => {
    setup({ load: vi.fn(async () => EMPTY_WIDGET_APPEARANCE) })
    await ready()

    expect(screen.getByTestId("preview-welcome")).toHaveTextContent("widgetChat.messages.welcome")
    expect(screen.getByTestId("preview-header")).toHaveClass("bg-card")
    expect(screen.getByTestId("preview-launcher").style.backgroundColor).toBe("rgb(0, 0, 0)")

    fireEvent.change(screen.getByLabelText(key("welcome_message")), { target: { value: "Hello!" } })
    fireEvent.change(screen.getByLabelText(key("header_color")), { target: { value: "#f5f5dc" } })
    fireEvent.change(screen.getByLabelText(key("launcher_color")), { target: { value: "#2536e0" } })

    expect(screen.getByTestId("preview-welcome")).toHaveTextContent("Hello!")
    expect(screen.getByTestId("preview-header").style.color).toBe("rgb(0, 0, 0)")
    expect(screen.getByTestId("preview-launcher").style.backgroundColor).toBe("rgb(37, 54, 224)")
  })

  it("previews the agent's own name and logo, as the widget shows them", async () => {
    setup({ agentLogoUrl: "/uploads/agent_logos/agent_7.png" })
    await ready()

    const header = screen.getByTestId("preview-header")
    expect(screen.getByTestId("preview-agent-name")).toHaveTextContent("Support Agent")
    expect(header.querySelector("img")).toHaveAttribute("src", "http://api.local/uploads/agent_logos/agent_7.png")

    // A header logo takes the agent logo's place.
    fireEvent.change(screen.getByLabelText(key("header_logo")), { target: { files: [image("logo.png")] } })
    await waitFor(() => expect(header.querySelector("img")).toHaveAttribute("src", `http://api.local${ICON}`))
  })

  it("leaves the logo slot empty when the agent logo does not load", async () => {
    setup({ agentLogoUrl: "/uploads/agent_logos/missing.png" })
    await ready()

    fireEvent.error(screen.getByTestId("preview-header").querySelector("img")!)

    expect(screen.getByTestId("preview-header").querySelector("img")).toBeNull()
  })

  it("offers a retry when loading fails", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {})
    const load = vi.fn()
      .mockRejectedValueOnce(new Error("offline"))
      .mockResolvedValueOnce(SAVED)
    setup({ load })

    fireEvent.click(await screen.findByRole("button", { name: key("retry") }))

    expect(await ready()).toHaveValue("Hi from Acme")
    expect(load).toHaveBeenCalledTimes(2)
  })
})

describe("widget appearance API", () => {
  it("normalizes missing and unexpected fields to the defaults", () => {
    expect(normalizeWidgetAppearance(null)).toEqual(EMPTY_WIDGET_APPEARANCE)
    expect(normalizeWidgetAppearance({ launcher_animation: "spin", header_color: 5, welcome_message: "" }))
      .toEqual(EMPTY_WIDGET_APPEARANCE)
    expect(normalizeWidgetAppearance({ launcher_animation: "none", header_logo_url: LOGO }))
      .toEqual({ ...EMPTY_WIDGET_APPEARANCE, launcher_animation: "none", header_logo_url: LOGO })
  })

  it("reads, saves and uploads through the agent endpoints", async () => {
    const api = agentWidgetAppearanceApi(7)
    apiRequestMock.mockResolvedValueOnce(Response.json({ welcome_message: "Hi" }))
    await expect(api.load()).resolves.toEqual({ ...EMPTY_WIDGET_APPEARANCE, welcome_message: "Hi" })
    expect(apiRequestMock).toHaveBeenLastCalledWith("http://api.local/api/agents/7/widget-appearance")

    apiRequestMock.mockResolvedValueOnce(Response.json(SAVED))
    await expect(api.save(SAVED)).resolves.toEqual(SAVED)
    expect(apiRequestMock).toHaveBeenLastCalledWith("http://api.local/api/agents/7/widget-appearance", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(SAVED),
    })

    const file = image("icon.png")
    apiRequestMock.mockResolvedValueOnce(Response.json({ url: ICON }))
    await expect(api.upload(file)).resolves.toBe(ICON)
    const [url, init] = apiRequestMock.mock.lastCall!
    expect(url).toBe("http://api.local/api/agents/7/widget-appearance/images")
    expect(init.method).toBe("POST")
    expect((init.body as FormData).get("file")).toBe(file)
  })

  it("uses the workforce endpoints for a workforce", async () => {
    apiRequestMock.mockResolvedValueOnce(Response.json({}))
    await workforceWidgetAppearanceApi(42).load()
    expect(apiRequestMock).toHaveBeenLastCalledWith("http://api.local/api/workforces/42/widget-appearance")
  })

  it("surfaces the server's reason, or a fallback", async () => {
    const api = agentWidgetAppearanceApi(7)
    apiRequestMock.mockResolvedValueOnce(Response.json({ detail: "Workforce widget not enabled" }, { status: 404 }))
    await expect(api.load()).rejects.toThrow("Workforce widget not enabled")

    apiRequestMock.mockResolvedValueOnce(new Response("oops", { status: 500 }))
    const failed = await api.save(SAVED).catch((error: unknown) => error)
    expect(failed).toBeInstanceOf(WidgetAppearanceRequestError)
    expect(failed).toMatchObject({ message: "Failed to save the widget appearance", serverMessage: null })

    // A validation list is not a reason to show as is.
    apiRequestMock.mockResolvedValueOnce(Response.json({ detail: [{ msg: "bad" }] }, { status: 422 }))
    await expect(api.save(SAVED)).rejects.toMatchObject({ serverMessage: null })

    apiRequestMock.mockResolvedValueOnce(Response.json({ url: 3 }))
    await expect(api.upload(image("icon.png"))).rejects.toThrow("Failed to upload the image")

    apiRequestMock.mockResolvedValueOnce(Response.json({ detail: "Too many images" }, { status: 429 }))
    await expect(api.upload(image("icon.png"))).rejects.toMatchObject({ serverMessage: "Too many images" })
  })
})
