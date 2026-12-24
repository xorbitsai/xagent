// The host page's widget.js owns panel visibility, sizing, and the auto-open
// decision; it has no direct handle into this iframe's React tree, so intent
// is signalled back over postMessage instead. The host is an arbitrary
// third-party origin from in here, so targetOrigin can't be pinned tighter
// than "*" -- every message sent this way carries no sensitive payload,
// unlike the parent -> iframe session protocol.
// widget_chrome_ready/widget_chrome_not_ready: sent by WidgetChromeControls
// on mount/unmount so widget.js knows whether the iframe currently has its
// own close control -- see the mobile FAB-hiding guard in widget.js. widget.js
// answers each widget_chrome_ready with the panel's current size
// (widget_expand_state), so a menu that mounts or remounts starts out right,
// and reports the size again after every widget_expand/widget_collapse.
export type WidgetParentMessageType =
  | "widget_voice_ready"
  | "widget_voice_not_ready"
  | "widget_close"
  | "widget_escape"
  | "widget_chrome_ready"
  | "widget_chrome_not_ready"
  | "widget_expand"
  | "widget_collapse"
  | "prompt_context_request"
  | "initial_message_request"
  | "initial_message_ack"
  | "open_message_request"
  | "open_message_ack"

// Must stay in step with MAX_INITIAL_MESSAGE_LENGTH in public/widget.js.
export const MAX_INITIAL_MESSAGE_LENGTH = 2000

// The host's reply to this iframe, or null for anything else: another source,
// a malformed envelope, or a different type.
function hostMessageOfType(event: MessageEvent, type: string): Record<string, unknown> | null {
  if (event.source !== window.parent) return null
  const data = event.data as Record<string, unknown> | null
  return data && typeof data === "object"
    && data.xagent === true && data.v === 1 && data.type === type
    ? data
    : null
}

export function postToParentWidget(type: WidgetParentMessageType): void {
  // A direct (non-embedded) visit to this page has window.parent === window;
  // posting there would just send the widget its own message right back.
  if (window.parent !== window) {
    window.parent.postMessage({ xagent: true, v: 1, type }, "*")
  }
}

export function requestPromptContext(
  timeoutMs = 500,
): Promise<Record<string, unknown> | null> {
  if (window.parent === window) return Promise.resolve(null)
  return new Promise((resolve) => {
    const finish = (values: Record<string, unknown> | null) => {
      clearTimeout(timer)
      window.removeEventListener("message", handleMessage)
      resolve(values)
    }
    const handleMessage = (event: MessageEvent) => {
      const data = hostMessageOfType(event, "prompt_context")
      if (!data) return
      const values = data.values
      const proto = values && typeof values === "object" ? Object.getPrototypeOf(values) : undefined
      if (proto !== Object.prototype && proto !== null) {
        finish(null)
        return
      }
      finish(values as Record<string, unknown>)
    }
    window.addEventListener("message", handleMessage)
    const timer = setTimeout(() => finish(null), timeoutMs)
    postToParentWidget("prompt_context_request")
  })
}

// The other direction: widget.js can reject a widget_expand (its own mobile
// guard rejects it) and needs to correct the iframe's optimistic guess about
// its own state. It also reports the panel's size after every size request
// (the host page's or the menu's own) and in reply to widget_chrome_ready, as
// widget_expand_state; that message carries a value, so
// listenForWidgetExpandState below handles it.
// prompt_context replies go through requestPromptContext instead.
// widget_close_ends_chat comes only from the one-time chat link page, in reply
// to widget_chrome_ready: there widget_close ends the session rather than
// hiding a panel, so the header shows a close icon instead of minimize.
// event.source, not origin, is the check here:
// the embedding page is an arbitrary third-party origin the iframe can't
// allowlist in advance (unlike the host, which set iframe.src itself and so
// already knows this iframe's real origin for its own sends).
export type WidgetHostMessageType =
  | "widget_show_chat"
  | "widget_voice_start"
  | "widget_voice_stop"
  | "widget_expand_rejected"
  | "widget_close_ends_chat"

export function listenForWidgetHostMessage(
  type: WidgetHostMessageType,
  onMessage: () => void,
): () => void {
  const handleMessage = (event: MessageEvent) => {
    // On a direct (non-embedded) visit window.parent === window, so without
    // this a same-document script's own window.postMessage(..., "*") would
    // satisfy `event.source === window.parent` trivially -- mirrors the
    // same direct-visit guard postToParentWidget already applies above.
    if (window.parent === window || !hostMessageOfType(event, type)) return
    onMessage()
  }
  window.addEventListener("message", handleMessage)
  return () => window.removeEventListener("message", handleMessage)
}

// Listens for widget_expand_state and passes on its boolean `expanded`; any
// other value is ignored. Same source and direct-visit guards as
// listenForWidgetHostMessage above.
export function listenForWidgetExpandState(
  onState: (expanded: boolean) => void,
): () => void {
  const handleMessage = (event: MessageEvent) => {
    if (window.parent === window) return
    const data = hostMessageOfType(event, "widget_expand_state")
    if (!data || typeof data.expanded !== "boolean") return
    onState(data.expanded)
  }
  window.addEventListener("message", handleMessage)
  return () => window.removeEventListener("message", handleMessage)
}

// Posts initial_message_request, then listens. Unlike prompt_context the parent
// may hold the message after the request: it delivers it only once the visitor
// has opened the panel, which the embedded widget guarantees before its iframe
// exists. No timeout, so the caller owns the lifetime through
// the returned cleanup. A valid message is acknowledged, and that ack is what
// stops the parent from answering again.
export function requestInitialMessage(
  onMessage: (message: string) => void,
): () => void {
  if (window.parent === window) return () => undefined
  const handleMessage = (event: MessageEvent) => {
    const data = hostMessageOfType(event, "initial_message")
    if (!data || typeof data.value !== "string") return
    const message = data.value.trim()
    if (!message || message.length > MAX_INITIAL_MESSAGE_LENGTH) return
    postToParentWidget("initial_message_ack")
    onMessage(message)
  }
  window.addEventListener("message", handleMessage)
  postToParentWidget("initial_message_request")
  return () => window.removeEventListener("message", handleMessage)
}

// Bounds the id this iframe echoes back in an ack; widget.js's own ids are a
// short decimal counter.
const MAX_OPEN_MESSAGE_ID_LENGTH = 64

// The id is the counter widget.js generated for its own message, so this
// stays within the no-sensitive-payload rule above.
function postOpenMessageAck(id: string): void {
  const type: WidgetParentMessageType = "open_message_ack"
  window.parent.postMessage({ xagent: true, v: 1, type, id }, "*")
}

// Posts open_message_request, then listens for every message the host page
// sends through XagentWidget.open(), for as long as the caller keeps it.
// widget.js re-sends its pending message after each request until the ack for
// that id arrives, so one id can reach onMessage more than once; deduplication
// belongs to the caller. Values follow the data-initial-message rules. A message
// is for the conversation already open only when continueConversation is exactly
// true; without it the message starts a new conversation.
export function listenForOpenMessages(
  onMessage: (message: string, id: string, continueConversation: boolean) => void,
): () => void {
  if (window.parent === window) return () => undefined
  const handleMessage = (event: MessageEvent) => {
    const data = hostMessageOfType(event, "open_message")
    if (!data) return
    const { id, value } = data
    if (typeof id !== "string" || !id || id.length > MAX_OPEN_MESSAGE_ID_LENGTH) return
    if (typeof value !== "string") return
    const message = value.trim()
    if (!message || message.length > MAX_INITIAL_MESSAGE_LENGTH) return
    postOpenMessageAck(id)
    onMessage(message, id, data.continueConversation === true)
  }
  window.addEventListener("message", handleMessage)
  postToParentWidget("open_message_request")
  return () => window.removeEventListener("message", handleMessage)
}
