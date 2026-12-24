import { act, cleanup, renderHook } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { useWidgetOpenMessage, W_TOO_MANY_WAITING } from "./use-widget-open-message"

function stubParent() {
  const post = vi.fn()
  vi.stubGlobal("parent", { postMessage: post })
  return post
}

function deliver(id: string, value: string, extra: Record<string, unknown> = {}) {
  act(() => {
    window.dispatchEvent(new MessageEvent("message", {
      data: { xagent: true, v: 1, type: "open_message", id, value, ...extra },
      source: window.parent as unknown as MessageEventSource,
    }))
  })
}

const postedOfType = (post: ReturnType<typeof vi.fn>, type: string) => (
  post.mock.calls.filter(([data]) => data.type === type)
)

function renderOpenMessage(enabled: boolean) {
  return renderHook(
    (props: { enabled: boolean }) => useWidgetOpenMessage(props),
    { initialProps: { enabled } },
  )
}

describe("useWidgetOpenMessage", () => {
  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
  })

  it("neither asks nor accepts while disabled", () => {
    const post = stubParent()
    const { result } = renderOpenMessage(false)

    deliver("1", "A")

    expect(postedOfType(post, "open_message_request")).toEqual([])
    expect(result.current.request).toBeNull()
  })

  it("keeps only the newest message, and clears it only for its own sequence", () => {
    const post = stubParent()
    const { result, rerender } = renderOpenMessage(false)

    rerender({ enabled: true })
    expect(postedOfType(post, "open_message_request")).toHaveLength(1)

    deliver("1", "A")
    expect(result.current.request).toEqual({ seq: 1, message: "A" })
    deliver("2", "B")
    expect(result.current.request).toEqual({ seq: 2, message: "B" })

    act(() => result.current.take(1))
    expect(result.current.request).toEqual({ seq: 2, message: "B" })
    act(() => result.current.take(2))
    expect(result.current.request).toBeNull()
  })

  it("keeps every question for the current conversation, and hands them over oldest first", () => {
    stubParent()
    const { result } = renderOpenMessage(true)
    const ask = (id: string, value: string) => deliver(id, value, { continueConversation: true })

    ask("1", "A")
    ask("2", "B")
    ask("3", "C")

    expect(result.current.request).toEqual({ seq: 1, message: "A", continueConversation: true })
    act(() => result.current.take(1))
    expect(result.current.request).toEqual({ seq: 2, message: "B", continueConversation: true })
    act(() => result.current.take(2))
    expect(result.current.request).toEqual({ seq: 3, message: "C", continueConversation: true })
    act(() => result.current.take(3))
    expect(result.current.request).toBeNull()
  })

  it("ignores a late failure from the conversation a new message replaced", () => {
    stubParent()
    const { result } = renderOpenMessage(true)
    deliver("1", "A", { continueConversation: true })
    const held = result.current
    deliver("2", "New conversation")
    deliver("3", "Follow-up", { continueConversation: true })

    act(() => { expect(held.failAllWaiting(1)).toBe(false) })
    expect(result.current.request).toEqual({ seq: 2, message: "New conversation" })
    act(() => result.current.take(2))
    expect(result.current.request).toEqual({ seq: 3, message: "Follow-up", continueConversation: true })
  })

  it("lets a request be taken only once", () => {
    stubParent()
    const { result } = renderOpenMessage(true)
    deliver("1", "A", { continueConversation: true })
    deliver("2", "B", { continueConversation: true })
    const taken: boolean[] = []

    act(() => { for (const seq of [1, 1, 2, 1]) taken.push(result.current.take(seq)) })

    expect(taken).toEqual([true, false, true, false])
    expect(result.current.request).toBeNull()
  })

  it("lets a message that starts a new conversation replace the questions still waiting, and later ones wait behind it", () => {
    stubParent()
    const { result } = renderOpenMessage(true)

    deliver("1", "A", { continueConversation: true })
    deliver("2", "B")
    deliver("3", "C", { continueConversation: true })

    expect(result.current.request).toEqual({ seq: 2, message: "B" })
    act(() => result.current.take(2))
    expect(result.current.request).toEqual({ seq: 3, message: "C", continueConversation: true })
  })

  it.each([false, "true", 1, null])("starts a new conversation when continueConversation is %j", (value) => {
    stubParent()
    const { result } = renderOpenMessage(true)

    deliver("1", "A", { continueConversation: value })

    expect(result.current.request).toEqual({ seq: 1, message: "A" })
  })

  it("drops a repeat of the last accepted id after subscribing again", () => {
    const post = stubParent()
    const { result, rerender } = renderOpenMessage(true)
    deliver("2", "B")
    act(() => result.current.take(1))
    expect(result.current.request).toBeNull()

    rerender({ enabled: false })
    rerender({ enabled: true })
    expect(postedOfType(post, "open_message_request")).toHaveLength(2)
    deliver("2", "B")

    expect(result.current.request).toBeNull()
  })

  it("stops listening once unmounted", () => {
    const post = stubParent()
    const { result, unmount } = renderOpenMessage(true)
    deliver("1", "A")
    const last = result.current.request
    unmount()
    post.mockClear()

    deliver("2", "B")

    expect(postedOfType(post, "open_message_ack")).toEqual([])
    expect(result.current.request).toBe(last)
  })

  it("keeps at most 20 waiting messages, warns about the rest, and takes more once one is gone", () => {
    stubParent()
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined)
    const { result } = renderHook(() => useWidgetOpenMessage({ enabled: true }))
    for (let n = 1; n <= 22; n += 1) deliver(String(n), `Q${n}`, { continueConversation: true })
    expect(warn.mock.calls).toEqual([[W_TOO_MANY_WAITING], [W_TOO_MANY_WAITING]])

    act(() => { result.current.take(result.current.request!.seq) })
    deliver("23", "Q23", { continueConversation: true })
    const first = () => result.current.request
    const order: string[] = []
    for (let next = first(); next; next = first()) {
      const { seq, message } = next
      order.push(message)
      act(() => { result.current.take(seq) })
    }

    expect(order).toEqual([...Array.from({ length: 19 }, (_, index) => `Q${index + 2}`), "Q23"])

    // One that starts a new conversation replaces a full list too.
    for (let n = 24; n <= 43; n += 1) deliver(String(n), `Q${n}`, { continueConversation: true })
    deliver("44", "New")
    expect(first()?.message).toBe("New")
    expect(warn).toHaveBeenCalledTimes(2)
    warn.mockRestore()
  })
})
