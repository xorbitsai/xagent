import React from "react"
import { readFileSync } from "node:fs"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { VoiceCall } from "@/hooks/use-voice-call"
import { VoiceCallBar } from "./voice-call-ui"
import { VoiceModeButton } from "./voice-mode-button"

vi.mock("@/contexts/i18n-context", () => ({ useI18n: () => ({ t: (key: string) => key }) }))

function call(overrides: Partial<VoiceCall> = {}): VoiceCall {
  return {
    open: true, phase: "listening", active: true, caption: "Hello", muted: false,
    status: "Listening…", settingsLink: false, retryable: true, retryDisabled: false,
    level: () => 0, retry: vi.fn(), end: vi.fn(), toggleMute: vi.fn(), ...overrides,
  }
}

const styles = document.createElement("style")
styles.textContent = readFileSync("src/components/chat/widget-voice-controls.css", "utf8")

beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null)
  document.head.append(styles)
})
afterEach(() => {
  cleanup()
  styles.remove()
  vi.restoreAllMocks()
})

describe("widget voice controls", () => {
  it("only themes the enabled widget voice entry", () => {
    const view = render(<form data-widget-voice=""><VoiceModeButton iconOnly onClick={vi.fn()} /></form>)
    const button = () => screen.getByRole("button")
    expect(getComputedStyle(button()).backgroundColor).toContain("--widget-voice-accent")
    expect(getComputedStyle(button()).color).toContain("--widget-voice-on-accent")

    view.rerender(<form data-widget-voice=""><VoiceModeButton iconOnly disabled onClick={vi.fn()} /></form>)
    expect(getComputedStyle(button()).backgroundColor).not.toContain("--widget-voice-accent")
    view.rerender(<form><VoiceModeButton iconOnly onClick={vi.fn()} /></form>)
    expect(getComputedStyle(button()).backgroundColor).not.toContain("--widget-voice-accent")
  })

  it("keeps the white agent foreground as the fallback under a widget override", () => {
    render(
      <div data-agent-accent="">
        <form data-widget-voice=""><VoiceModeButton iconOnly onClick={vi.fn()} /></form>
      </div>,
    )
    expect(getComputedStyle(screen.getByRole("button")).color).toBe("var(--widget-voice-on-accent, #fff)")
  })

  it.each([true, false])("allows controls to wrap and keeps actions usable (compact=%s)", (compact) => {
    const active = call({ caption: "Long speech ".repeat(20), note: "Using server voice detection." })
    const view = render(<form data-widget-voice=""><VoiceCallBar compact={compact} call={active} /></form>)
    const end = screen.getByRole("button", { name: "voiceConversation.end" })
    expect(getComputedStyle(end.parentElement!).flexWrap).toBe("wrap")
    expect(getComputedStyle(end).backgroundColor).toContain("--widget-voice-accent")
    expect(getComputedStyle(end).color).toContain("--widget-voice-on-accent")
    expect(getComputedStyle(screen.getByRole("status")).overflowWrap).toBe("anywhere")
    const mute = screen.getByRole("button", { name: "voiceConversation.mute" })
    expect(getComputedStyle(mute).backgroundColor).toContain("--widget-voice-accent")
    fireEvent.click(mute)
    expect(active.toggleMute).toHaveBeenCalledOnce()

    view.rerender(<form data-widget-voice=""><VoiceCallBar compact={compact} call={{ ...active, muted: true }} /></form>)
    const unmute = screen.getByRole("button", { name: "voiceConversation.unmute" })
    expect(getComputedStyle(unmute).backgroundColor).not.toContain("--widget-voice-accent")
    fireEvent.click(end)
    expect(active.end).toHaveBeenCalledOnce()
  })

  it("wraps long errors and keeps retry separate from end", () => {
    const failed = call({ phase: "error", alert: "A long connection error ".repeat(8), status: "Stopped" })
    render(<form data-widget-voice=""><VoiceCallBar compact call={failed} /></form>)
    expect(getComputedStyle(screen.getByRole("alert")).whiteSpace).toBe("normal")
    const retry = screen.getByRole("button", { name: "voiceConversation.retry" })
    expect(getComputedStyle(retry).borderColor).toContain("--widget-voice-accent")
    fireEvent.click(retry)
    expect(failed.retry).toHaveBeenCalledOnce()
    expect(failed.end).not.toHaveBeenCalled()
  })

  it("leaves the account call bar alone", () => {
    render(<form><VoiceCallBar compact call={call()} /></form>)
    const end = screen.getByRole("button", { name: "voiceConversation.end" })
    expect(getComputedStyle(end).backgroundColor).not.toContain("--widget-voice-accent")
    expect(getComputedStyle(end.parentElement!).flexWrap).not.toBe("wrap")
  })
})
