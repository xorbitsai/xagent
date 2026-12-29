import React from "react"
import { readFileSync } from "node:fs"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { parse, type Container } from "postcss"
import { afterEach, assert, beforeEach, describe, expect, it, vi } from "vitest"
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

  it.each([
    '[data-voice-action="start"]:enabled',
    '[data-voice-controls] button[aria-pressed="false"]',
  ])("keeps a contrasting hover cue on %s with a custom accent", (control) => {
    const css = parse(styles.textContent!)
    const selector = `[data-widget-voice] ${control}:hover:not(:focus-visible)`
    const rule = css.nodes.find(node => node.type === "rule" && node.selectors.includes(selector))
    assert(rule?.type === "rule")
    expect(rule.nodes).toContainEqual(expect.objectContaining({
      prop: "box-shadow", value: "inset 0 0 0 2px var(--widget-voice-on-accent, transparent)",
    }))
    expect(rule.nodes).toContainEqual(expect.objectContaining({ prop: "outline", value: "2px solid transparent" }))
  })

  it("keeps the white agent foreground as the fallback under a widget override", () => {
    render(
      <div data-agent-accent="">
        <form data-widget-voice=""><VoiceModeButton iconOnly onClick={vi.fn()} /></form>
      </div>,
    )
    const style = getComputedStyle(screen.getByRole("button"))
    expect(style.backgroundColor).toContain("var(--widget-voice-accent, var(--agent-accent,")
    expect(style.color).toBe("var(--widget-voice-on-accent, #fff)")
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

  it("declares the narrow layout relative to the compact voice bar", () => {
    // jsdom does not evaluate container queries in computed styles.
    const css = parse(styles.textContent!)
    function declarations(scope: Container, selector: string) {
      const values: Record<string, string> = {}
      for (const rule of scope.nodes ?? []) {
        if (rule.type !== "rule" || !rule.selectors.includes(selector)) continue
        for (const node of rule.nodes) {
          if (node.type === "decl") values[node.prop] = node.value
        }
      }
      return values
    }

    const compact = '[data-widget-voice] [data-voice-controls="compact"]'
    expect(declarations(css, compact).container).toBe("voice-bar / inline-size")
    const fallback = css.nodes.find((node) =>
      node.type === "atrule" && node.name === "supports" && node.params === "not (container-type: inline-size)",
    )
    assert(fallback?.type === "atrule", "Missing fallback for older WebViews")
    expect(declarations(fallback, `${compact} [data-voice-copy] p`)).toMatchObject({
      "white-space": "normal", "overflow-wrap": "anywhere",
    })

    const narrow = css.nodes.find((node) =>
      node.type === "atrule" && node.name === "container" && node.params === "voice-bar (max-width: 32rem)",
    )
    assert(narrow?.type === "atrule", "Missing 32rem voice-bar container query")
    expect(declarations(narrow, `${compact} [data-voice-copy]`).flex).toBe("0 0 100%")
    for (const attr of ["data-voice-action", "aria-pressed"]) {
      expect(declarations(narrow, `[data-widget-voice] [data-voice-controls] button[${attr}]`))
        .toMatchObject({ "min-height": "2.75rem", "min-width": "2.75rem" })
    }
    expect(declarations(narrow, "[data-voice-controls] canvas")).toMatchObject({ flex: "1 1 2rem", width: "0" })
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
