import React from "react"
import { cleanup, render } from "@testing-library/react"
import { VoiceOrb } from "@/components/chat/voice-call-ui"
import type { VoiceCall } from "@/hooks/use-voice-call"
import { afterEach, describe, expect, it, vi } from "vitest"
import { widgetVoiceTheme } from "./widget-voice-theme"

describe("widget voice theme", () => {
  it.each([undefined, null, "", "#abc", "#12345678", "red", "url(example)", 123456])(
    "leaves all defaults in place for %j",
    (accent) => {
      expect(widgetVoiceTheme(accent)).toBeUndefined()
    },
  )
})

describe("voice colours", () => {
  it.each([
    ["#FFFFFF", "#000000"],
    ["#000000", "#ffffff"],
    ["#00Ff00", "#000000"],
    ["#ff0000", "#000000"],
  ])("chooses a contrasting foreground for %s", (accent, foreground) => {
    expect(widgetVoiceTheme(accent)).toMatchObject({
      "--widget-voice-accent": accent,
      "--widget-voice-on-accent": foreground,
    })
  })

  it("shades the ball and tints the halo and moving light from the same accent", () => {
    const theme = widgetVoiceTheme("#ff0000")
    expect(theme?.["--widget-voice-ball"]).toBe("rgb(255, 51, 51) 0%, #ff0000 58%, rgb(204, 0, 0) 100%")
    expect(theme?.["--widget-voice-halo"]).toBe("rgba(255, 0, 0, 0.5) 36%, rgba(255, 0, 0, 0) 72%")
    expect(theme?.["--widget-voice-light"]).toBe("#ffffff 0%, rgb(255, 245, 245) 62%, rgba(255, 217, 217, 0.88) 76%, rgba(255, 191, 191, 0.45) 89%, rgba(255, 191, 191, 0) 100%")
  })
})

vi.mock("@/contexts/i18n-context", () => ({ useI18n: () => ({}) }))

afterEach(cleanup)

describe("VoiceOrb", () => {
  const call: VoiceCall = {
    open: true, phase: "listening", active: true, caption: "", muted: false,
    status: "voiceConversation.states.listening", settingsLink: false, retryable: true, retryDisabled: false,
    level: () => 0, retry: vi.fn(), end: vi.fn(), toggleMute: vi.fn(),
  }

  it("keeps the original blue gradients as fallbacks for each themed layer", () => {
    const { container } = render(<VoiceOrb call={call} />)
    const backgrounds = Array.from(container.querySelectorAll("div"), (node) => node.style.background)
    expect(backgrounds).toEqual(expect.arrayContaining([
      "radial-gradient(circle, var(--widget-voice-halo, rgba(76,96,244,0.5) 36%, rgba(76,96,244,0) 72%))",
      "radial-gradient(circle at 50% 50%, var(--widget-voice-ball, #5767e8 0%, #3f4dd6 58%, #2c37b7 100%))",
      "radial-gradient(circle closest-side at 50% 50%, var(--widget-voice-light, #ffffff 0%, #f6f7ff 62%, rgba(214,220,255,0.88) 76%, rgba(190,199,255,0.45) 89%, rgba(190,199,255,0) 100%))",
    ]))
  })

  it("scopes overrides to their container and clears them when an accent is removed", () => {
    const orbs = (accent?: string) => (
      <>
        <section style={widgetVoiceTheme(accent)}><VoiceOrb call={call} /></section>
        <section><VoiceOrb call={call} /></section>
      </>
    )
    const { container, rerender } = render(orbs("#00ff00"))
    const [widget, sibling] = container.querySelectorAll("section")
    expect(widget.style.getPropertyValue("--widget-voice-ball")).toContain("#00ff00")
    expect(sibling.style.getPropertyValue("--widget-voice-ball")).toBe("")

    rerender(orbs())
    expect(widget.style.getPropertyValue("--widget-voice-ball")).toBe("")
    expect(widget.style.getPropertyValue("--widget-voice-light")).toBe("")
    expect(widget.style.getPropertyValue("--widget-voice-halo")).toBe("")
  })
})
