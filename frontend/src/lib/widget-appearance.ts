// The owner-set widget appearance: `appearance` in the widget login
// (POST /api/widget/auth), and `agent.appearance` in a signed session's
// payload. The server validates every field; the chat page
// checks them again here and drops anything else, so a missing or malformed
// value always falls back to the default look.

export const WELCOME_MESSAGE_MAX_LENGTH = 500

// The only color form the server stores (`#rrggbb`).
export const HEX_COLOR = /^#[0-9a-fA-F]{6}$/
const UPLOADED_IMAGE_PATH =
  /^\/uploads\/widget_appearance\/(agent|workforce)_\d+_[0-9a-f]{32}\.(png|jpg|webp)$/

export type WidgetChatAppearance = {
  welcomeMessage: string | null
  headerColor: string | null
  headerLogoPath: string | null
}

export const DEFAULT_WIDGET_CHAT_APPEARANCE: WidgetChatAppearance = {
  welcomeMessage: null,
  headerColor: null,
  headerLogoPath: null,
}

export function parseWidgetChatAppearance(raw: unknown): WidgetChatAppearance {
  if (!raw || typeof raw !== "object") return DEFAULT_WIDGET_CHAT_APPEARANCE
  const value = raw as Record<string, unknown>
  const welcome = typeof value.welcome_message === "string" ? value.welcome_message.trim() : ""
  return {
    // The server's limit counts code points (Python len), not UTF-16 units.
    welcomeMessage: welcome && [...welcome].length <= WELCOME_MESSAGE_MAX_LENGTH ? welcome : null,
    headerColor:
      typeof value.header_color === "string" && HEX_COLOR.test(value.header_color)
        ? value.header_color.toLowerCase()
        : null,
    headerLogoPath:
      typeof value.header_logo_url === "string" && UPLOADED_IMAGE_PATH.test(value.header_logo_url)
        ? value.header_logo_url
        : null,
  }
}

function channel(value: number): number {
  const c = value / 255
  return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
}

// Black or white, whichever reads better on `hex` (WCAG contrast ratio).
export function readableTextColor(hex: string): "#000000" | "#ffffff" {
  const value = parseInt(hex.slice(1), 16)
  const luminance =
    0.2126 * channel((value >> 16) & 255)
    + 0.7152 * channel((value >> 8) & 255)
    + 0.0722 * channel(value & 255)
  const onWhite = 1.05 / (luminance + 0.05)
  const onBlack = (luminance + 0.05) / 0.05
  return onWhite >= onBlack ? "#ffffff" : "#000000"
}
