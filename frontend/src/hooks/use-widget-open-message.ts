import { useCallback, useEffect, useRef, useState } from "react"
import { listenForOpenMessages } from "@/lib/widget-parent-message"

export type WidgetOpenRequest = {
  seq: number
  message: string
  // Set when the host page asked to add the message to the conversation
  // already open instead of starting a new one.
  continueConversation?: true
}

// The console warning every open-message driver gives when its send fails.
export const W_SEND_FAILED = "Xagent Widget: the message from XagentWidget.open() could not be sent."

interface UseWidgetOpenMessageOptions {
  enabled: boolean
}

// Holds the host page's XagentWidget.open(message) calls for this mount. A
// message that starts a new conversation replaces everything not yet taken; one
// for the conversation already open waits behind what is there, and they are
// taken in order. The caller drives the send of the oldest, `request`, and
// claims it with take(seq); a request that arrived after the caller read
// `request` keeps its own seq, so it is never cleared by mistake. take returns
// true only the first time: React can render again before the render in which a
// taken request is gone, and that render must not send it a second time.
// widget.js re-sends a message until its ack arrives, so the last accepted id
// outlives re-subscription and a repeat of it is dropped; distinct calls always
// carry distinct ids.
export function useWidgetOpenMessage({ enabled }: UseWidgetOpenMessageOptions): {
  request: WidgetOpenRequest | null
  take: (seq: number) => boolean
} {
  const [requests, setRequests] = useState<WidgetOpenRequest[]>([])
  const lastIdRef = useRef<string | null>(null)
  const seqRef = useRef(0)

  useEffect(() => {
    if (!enabled) return
    return listenForOpenMessages((message, id, continueConversation) => {
      if (id === lastIdRef.current) return
      lastIdRef.current = id
      seqRef.current += 1
      const seq = seqRef.current
      setRequests((current) => (
        continueConversation ? [...current, { seq, message, continueConversation }] : [{ seq, message }]
      ))
    })
  }, [enabled])

  const lastTakenRef = useRef(0)
  const take = useCallback((seq: number) => {
    if (seq <= lastTakenRef.current) return false
    lastTakenRef.current = seq
    setRequests((current) => (current[0]?.seq === seq ? current.slice(1) : current))
    return true
  }, [])

  return { request: requests[0] ?? null, take }
}
