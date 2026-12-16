import { useCallback, useEffect } from "react"
import { W_SEND_FAILED, type WidgetOpenRequest } from "@/hooks/use-widget-open-message"
import {
  useFirstMessageDriver,
  type FirstMessageOutcome,
  type UseFirstMessageDriverInput,
} from "./use-first-message-driver"

export { PHASE_ROUTE } from "./use-first-message-driver"

export const W_UNSUPPORTED = "Xagent Widget: this chat server cannot start a new conversation for XagentWidget.open(); the message was not sent."
export const W_RELOAD_REQUIRED = "Xagent Widget: the chat must be reloaded before XagentWidget.open() can send a message; the message was not sent."
export const W_RESET_FAILED = "Xagent Widget: a new conversation could not be started; the message from XagentWidget.open() was not sent."
export const W_RESET_SUPERSEDED = "Xagent Widget: a new conversation was started, but the chat moved to another conversation before XagentWidget.open() could send its message; the message was not sent."
export const W_SESSION_ENDED = "Xagent Widget: the chat session has ended; the message from XagentWidget.open() was not sent."

// The console warning for each way an open message ends; a sent message
// gives none.
const OUTCOME_WARNING: Readonly<Record<FirstMessageOutcome, string | null>> = {
  sent: null,
  send_failed: W_SEND_FAILED,
  reset_failed: W_RESET_FAILED,
  superseded: W_RESET_SUPERSEDED,
  unsupported: W_UNSUPPORTED,
  reload_required: W_RELOAD_REQUIRED,
  ended: W_SESSION_ENDED,
}

const warnOutcome = (outcome: FirstMessageOutcome) => {
  const warning = OUTCOME_WARNING[outcome]
  if (warning) console.warn(warning)
}

export interface UseSessionOpenMessageInput
  extends Omit<UseFirstMessageDriverInput<WidgetOpenRequest>, "take" | "send" | "onOutcome"> {
  // False when that request was already taken.
  take: (seq: number) => boolean
  sendStartMessage: (message: string) => Promise<void>
  // Adds a message to the open conversation the way the composer does. Settles
  // once the message was accepted or is listed in the message queue; rejects
  // when it was neither, after the page has told the visitor.
  submitContinued: (message: string) => Promise<unknown>
  // While true a message for the open conversation stays where it is.
  isContinueHeld: boolean
}

// Sends the host page's XagentWidget.open(message) as the first message of a
// new conversation, through the first message driver: one message at a time,
// nothing sent until the current socket has attached, a reset at most once and
// no retry. Which message comes next is useWidgetOpenMessage's to say. Waiting
// for the attach means a conversation the server is still replaying is reset
// first instead of receiving the message. Attaching does not prove there is
// no previous conversation: if the server's replay finds nothing to send (its
// task was deleted or changed owner after the attach check), the page stays
// unbound and the message is sent as a first message, exactly as one typed on
// the start screen would be. A message that is not sent ends with its console
// warning, unless its reset or send settles after unmount.
//
// A request with continueConversation goes to submitContinued instead while a
// conversation is open. In every other phase it takes the driver's path, which
// never resets for it: with no conversation, or one just reset, it is the first
// message, and while one is being replaced it waits. It also waits for a message
// the driver still has in hand, so it follows that message into the conversation
// it starts. Once submitted it is the page's: the next one does not wait for it.
//
// `busy` is true from the render a message reaches the slot until it has
// ended, whether it was sent, failed, dropped or submitted. A question the page
// holds does not count: that can last a whole turn.
export function useSessionOpenMessage({
  sendStartMessage,
  submitContinued,
  isContinueHeld,
  ...input
}: UseSessionOpenMessageInput): { busy: boolean } {
  const { request, take, status, hasAgent, sessionConversationAttachment } = input
  const continued = request?.continueConversation
    && input.sessionConversationState === "bound"
    // The driver drops a message that can no longer be sent, with its warning.
    && status !== "terminal"
    && sessionConversationAttachment !== "unsupported"
    ? request
    : null

  const send = useCallback(
    (next: WidgetOpenRequest) => sendStartMessage(next.message),
    [sendStartMessage],
  )
  const { busy } = useFirstMessageDriver({
    ...input,
    request: continued ? null : request,
    send,
    onOutcome: warnOutcome,
  })

  const ready = !busy
    && !isContinueHeld
    && status === "active"
    && hasAgent
    && sessionConversationAttachment === "attached"
  useEffect(() => {
    if (!continued || !ready || !take(continued.seq)) return
    submitContinued(continued.message).catch(() => console.warn(W_SEND_FAILED))
  }, [continued, ready, submitContinued, take])

  return { busy: busy || (continued !== null && !isContinueHeld) }
}
