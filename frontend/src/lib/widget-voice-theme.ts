import type { CSSProperties } from "react"
import { HEX_COLOR, readableTextColor } from "./widget-appearance"

type VoiceTheme = CSSProperties & Record<`--widget-voice-${string}`, string>

// Apply to the widget container so sibling conversations keep their own colours.
// Missing or invalid input leaves the original orb gradients untouched.
export function widgetVoiceTheme(accent: unknown): VoiceTheme | undefined {
  if (typeof accent !== "string" || !HEX_COLOR.test(accent)) return undefined

  const rgb = [1, 3, 5].map((start) => parseInt(accent.slice(start, start + 2), 16))
  const mix = (target: number, amount: number) =>
    rgb.map((channel) => Math.round(channel + (target - channel) * amount)).join(", ")

  const halo = rgb.join(", ")
  const edge = mix(255, 0.75)
  return {
    "--widget-voice-accent": accent,
    "--widget-voice-on-accent": readableTextColor(accent),
    "--widget-voice-halo": `rgba(${halo}, 0.5) 36%, rgba(${halo}, 0) 72%`,
    "--widget-voice-ball": `rgb(${mix(255, 0.2)}) 0%, ${accent} 58%, rgb(${mix(0, 0.2)}) 100%`,
    "--widget-voice-light": [
      "#ffffff 0%",
      `rgb(${mix(255, 0.96)}) 62%`,
      `rgba(${mix(255, 0.85)}, 0.88) 76%`,
      `rgba(${edge}, 0.45) 89%`,
      `rgba(${edge}, 0) 100%`,
    ].join(", "),
  }
}
