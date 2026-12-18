import { describe, expect, it } from "vitest"
import {
  DEFAULT_WIDGET_CHAT_APPEARANCE,
  parseWidgetChatAppearance,
  readableTextColor,
} from "./widget-appearance"

const LOGO = `/uploads/widget_appearance/workforce_3_${"c".repeat(32)}.webp`

describe("parseWidgetChatAppearance", () => {
  it.each([undefined, null, "x", 3, []])("falls back to the defaults for %j", (raw) => {
    expect(parseWidgetChatAppearance(raw)).toEqual(DEFAULT_WIDGET_CHAT_APPEARANCE)
  })

  it("keeps valid values", () => {
    expect(parseWidgetChatAppearance({
      welcome_message: "  Hello!\nHow can we help?  ",
      header_color: "#ABCDEF",
      header_logo_url: LOGO,
      launcher_color: "#000000",
    })).toEqual({
      welcomeMessage: "Hello!\nHow can we help?",
      headerColor: "#abcdef",
      headerLogoPath: LOGO,
    })
  })

  it.each([
    ["an empty welcome message", { welcome_message: "   " }],
    ["a welcome message over 500 characters", { welcome_message: "x".repeat(501) }],
    ["a welcome message that is not text", { welcome_message: 5 }],
    ["a named color", { header_color: "red" }],
    ["a short hex color", { header_color: "#abc" }],
    ["a color with CSS after it", { header_color: "#abcdef; background: url(x)" }],
    ["an external logo", { header_logo_url: "https://evil.example/logo.png" }],
    ["a logo outside the appearance folder", { header_logo_url: `/uploads/agent_logos/agent_1_${"c".repeat(32)}.png` }],
    ["an svg logo", { header_logo_url: `/uploads/widget_appearance/agent_1_${"c".repeat(32)}.svg` }],
    ["a logo path with a trailing newline", { header_logo_url: `${LOGO}\n` }],
  ])("drops %s", (_label, raw) => {
    expect(parseWidgetChatAppearance(raw)).toEqual(DEFAULT_WIDGET_CHAT_APPEARANCE)
  })

  it("keeps a welcome message of exactly 500 characters", () => {
    expect(parseWidgetChatAppearance({ welcome_message: "x".repeat(500) }).welcomeMessage).toHaveLength(500)
  })

  it("counts the welcome message in code points, as the server does", () => {
    // 480 code points but 510 UTF-16 units: within the server's limit.
    const withEmoji = "x".repeat(450) + "😀".repeat(30)
    expect(parseWidgetChatAppearance({ welcome_message: withEmoji }).welcomeMessage).toBe(withEmoji)
    // 501 code points: over it.
    expect(parseWidgetChatAppearance({ welcome_message: "x".repeat(471) + "😀".repeat(30) }).welcomeMessage)
      .toBeNull()
  })
})

describe("readableTextColor", () => {
  it.each([
    ["#000000", "#ffffff"],
    ["#1a2b3c", "#ffffff"],
    ["#2536e0", "#ffffff"],
    ["#ffffff", "#000000"],
    ["#f5f5dc", "#000000"],
    ["#ffcc00", "#000000"],
  ])("picks %s → %s", (background, text) => {
    expect(readableTextColor(background)).toBe(text)
  })
})
