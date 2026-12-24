import { useEffect, useState } from "react"
import { useWidgetVoiceCall, type WidgetVoiceCallOptions } from "@/hooks/use-widget-voice-call"
import { listenForWidgetHostMessage, postToParentWidget } from "@/lib/widget-parent-message"

export type HostVoiceOptions = WidgetVoiceCallOptions & {
  // The page supplies its own call button action once the chat is connected.
  hostStart?: () => void
}

// A Session can be minimized with the composer hidden behind history. Even
// when policy or the grant prevents mounting the call, a mic click should
// bring the visitor back to the current composer.
export function useVoiceTextFallback(enabled: boolean, showChat: (view: { kind: "chat" }) => void) {
  useEffect(() => {
    if (!enabled) return
    const restore = () => showChat({ kind: "chat" })
    if (new URLSearchParams(window.location.search).get("voice") !== "1") {
      return listenForWidgetHostMessage("widget_show_chat", restore)
    }
    const unsubscribe = listenForWidgetHostMessage("widget_voice_start", restore)
    postToParentWidget("widget_voice_ready")
    return unsubscribe
  }, [enabled, showChat])
}

export function useHostVoiceCall({ hostStart, ...options }: HostVoiceOptions) {
  const [starting, setStarting] = useState(false)
  const call = useWidgetVoiceCall(options, starting)
  const { open, busy, disabled } = options
  const { end } = call
  const ready = Boolean(hostStart)
  useEffect(() => {
    let observer: IntersectionObserver | undefined
    const cancel = () => {
      observer?.disconnect()
      observer = undefined
    }
    const onStart = listenForWidgetHostMessage("widget_voice_start", () => {
      if (!hostStart || observer || open || busy || disabled || document.hidden) return
      const start = () => {
        setStarting(true)
        hostStart()
      }
      // The tab can be visible while the frame is offscreen. Check once:
      // scrolling it back into view must never start a missed call.
      if (typeof IntersectionObserver === "undefined") return start()
      const check = new IntersectionObserver(([entry]) => {
        if (observer !== check) return
        cancel()
        if (entry?.isIntersecting && !document.hidden) start()
      })
      observer = check
      observer.observe(document.documentElement)
    })
    const stop = () => { cancel(); end() }
    const onStop = listenForWidgetHostMessage("widget_voice_stop", stop)
    document.addEventListener("visibilitychange", cancel)
    window.addEventListener("pagehide", stop)
    return () => {
      cancel()
      onStart()
      onStop()
      document.removeEventListener("visibilitychange", cancel)
      window.removeEventListener("pagehide", stop)
    }
  }, [hostStart, open, busy, disabled, end])

  useEffect(() => {
    if (ready) postToParentWidget("widget_voice_ready")
  }, [ready])

  // A permission prompt or AudioContext.resume() may never settle. End
  // the attempt even before the recognition socket has its own timeout.
  useEffect(() => {
    if (!starting || !open) return
    const timer = window.setTimeout(end, 30_000)
    const cancelIfHidden = () => { if (document.hidden) end() }
    document.addEventListener("visibilitychange", cancelIfHidden)
    return () => {
      window.clearTimeout(timer)
      document.removeEventListener("visibilitychange", cancelIfHidden)
    }
  }, [starting, open, end])

  // Only an automatic start falls back to typing. Once listening, the
  // ordinary call UI handles errors and offers its usual retry controls.
  useEffect(() => {
    if (!starting) return
    if (open && (call.phase === "idle" || call.phase === "connecting")) return
    setStarting(false)
    if (open && call.phase === "error") end()
  }, [starting, open, call.phase, end])

  return call
}
