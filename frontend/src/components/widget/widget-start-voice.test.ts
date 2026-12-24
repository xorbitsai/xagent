import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { evaluateWidgetScript, stubWidgetFetch } from "@/test-utils/widget-script"

const origin = "https://chat.example"
const start = { xagent: true, v: 1, type: "widget_voice_start" }
const stop = { ...start, type: "widget_voice_stop" }
type Widget = { open(options?: unknown): void; close(): void; isOpen(): boolean }

function mount(attributes: Record<string, string>) {
  const script = document.createElement("script")
  script.src = origin + "/widget.js"
  for (const [key, value] of Object.entries(attributes)) script.setAttribute(key, value)
  document.body.appendChild(script)
  Object.defineProperty(document, "currentScript", { configurable: true, value: script })
  evaluateWidgetScript()
  const frame = document.querySelector("iframe")!
  const api = (window as unknown as { XagentWidget: Widget }).XagentWidget
  async function loaded() {
    await vi.waitFor(() => expect(frame.getAttribute("src")).toBeTruthy())
    const post = vi.spyOn(frame.contentWindow!, "postMessage")
    const receive = (type = "widget_voice_ready", from = origin, source = frame.contentWindow) =>
      window.dispatchEvent(new MessageEvent("message", {
        source, origin: from, data: { xagent: true, v: 1, type },
      }))
    return { post, receive }
  }
  return { api, loaded }
}

const gesture = { isActive: true }
const guest = { "data-widget-key": "guest" }
const session = { "data-encrypted-context": "eyJhbGciOiJIUzI1NiJ9.voice-grant.sig" }

beforeEach(() => {
  gesture.isActive = true
  Object.defineProperty(navigator, "userActivation", { configurable: true, value: gesture })
  localStorage.setItem("xagent_guest_id", "visitor")
  stubWidgetFetch(vi.stubGlobal, url => url.includes("embed-ticket")
    ? Promise.resolve(Response.json({ ticket: "ticket", agent_id: 4 }))
    : new Promise(() => {}))
})

afterEach(async () => {
  document.body.replaceChildren()
  document.head.replaceChildren()
  await Promise.resolve()
  for (const key of ["XagentWidget", "__xagentWidgetOpenTargets", "__xagentWidgetGrants"]) {
    Reflect.deleteProperty(window, key)
  }
  Reflect.deleteProperty(document, "currentScript")
  Reflect.deleteProperty(navigator, "userActivation")
  localStorage.clear()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe.each([["Guest", guest], ["Session", session]] as const)("%s mic button", (_, attributes) => {
  it("opens on one click and starts once when the embedded chat is ready", async () => {
    const { api, loaded } = mount(attributes)
    api.open({ startVoice: true })
    expect(api.isOpen()).toBe(true)
    const { post, receive } = await loaded()
    expect(post).not.toHaveBeenCalled()
    receive()
    receive()
    expect(post.mock.calls).toEqual([[start, origin]])
  })
})

it("cancels a cold start on close and never replays it on a normal open", async () => {
  const { api, loaded } = mount(guest)
  api.open({ startVoice: true })
  api.close()
  api.open()
  const { post, receive } = await loaded()
  receive()
  expect(post).not.toHaveBeenCalled()
})

it("sends stop on close even before host voice is ready", async () => {
  const { api, loaded } = mount(guest)
  api.open()
  const { post } = await loaded()
  api.close()
  expect(post.mock.calls).toEqual([[stop, origin]])
})

it("waits for the chat to reconnect before delivering a fresh mic click once", async () => {
  const { api, loaded } = mount(session)
  api.open()
  const { post, receive } = await loaded()
  receive()
  receive("widget_voice_not_ready")
  api.open({ startVoice: true })
  expect(post).not.toHaveBeenCalled()
  receive()
  receive()
  expect(post.mock.calls).toEqual([[start, origin]])
})

it("stops voice on either close control and allows a fresh mic click on a warm panel", async () => {
  const { api, loaded } = mount(session)
  api.open()
  const { post, receive } = await loaded()
  receive()
  expect(post).not.toHaveBeenCalled()
  api.open({ startVoice: true, expanded: true })
  api.close()
  api.open({ startVoice: true })
  receive("widget_close")
  expect(post.mock.calls.filter(([data]) => data.type.startsWith("widget_voice")))
    .toEqual([[start, origin], [stop, origin], [start, origin], [stop, origin]])
})

it("does not retain a mic click across a page transition before the chat loads", async () => {
  const { api, loaded } = mount(guest)
  api.open({ startVoice: true })
  const { post, receive } = await loaded()
  window.dispatchEvent(new PageTransitionEvent("pagehide", { persisted: true }))
  window.dispatchEvent(new PageTransitionEvent("pageshow", { persisted: true }))
  receive()
  expect(post).not.toHaveBeenCalled()
})

it("checks the iframe window and origin before releasing a pending request", async () => {
  const { api, loaded } = mount(guest)
  api.open({ startVoice: true })
  const { post, receive } = await loaded()
  receive("widget_voice_ready", "https://elsewhere.example")
  receive("widget_voice_ready", origin, window)
  expect(post).not.toHaveBeenCalled()
  receive()
  expect(post.mock.calls).toEqual([[start, origin]])
})

it("drops a stale click if the page takes too long to initialize", async () => {
  const { api, loaded } = mount(guest)
  api.open({ startVoice: true })
  const { post, receive } = await loaded()
  vi.spyOn(Date, "now").mockReturnValue(Date.now() + 11_000)
  receive()
  expect(post).not.toHaveBeenCalled()
  api.open({ startVoice: true })
  expect(post.mock.calls).toEqual([[start, origin]])
})

it("keeps the embed opt-out even when a page explicitly requests voice", async () => {
  const { api, loaded } = mount({ ...guest, "data-voice": "false" })
  api.open({ startVoice: true })
  const { post, receive } = await loaded()
  receive()
  expect(api.isOpen()).toBe(true)
  expect(post).not.toHaveBeenCalled()
})

it("requires a user gesture and an explicit boolean on the options object", async () => {
  const { api, loaded } = mount(guest)
  gesture.isActive = false
  api.open({ startVoice: true })
  const { post, receive } = await loaded()
  receive()
  expect(api.isOpen()).toBe(true)
  gesture.isActive = true
  api.open({ startVoice: false })
  api.open(Object.create({ startVoice: true }))
  const warn = vi.spyOn(console, "warn").mockImplementation(() => {})
  api.open({ startVoice: "true" })
  expect(warn).toHaveBeenCalledWith(expect.stringContaining("startVoice must be true or false"))
  expect(post).not.toHaveBeenCalled()
})

it("prefers an explicit question and keeps its delivery options", async () => {
  const { api, loaded } = mount(session)
  api.open({ startVoice: true, message: "Who is working?", continueConversation: true })
  const { post, receive } = await loaded()
  receive()
  receive("open_message_request")
  expect(post.mock.calls).toEqual([[{
    xagent: true, v: 1, type: "open_message", id: "1",
    value: "Who is working?", continueConversation: true,
  }, origin]])
})

it("starts voice without sending a configured initial question", async () => {
  const { api, loaded } = mount({ ...guest, "data-initial-message": "Default question" })
  api.open({ startVoice: true })
  const { post, receive } = await loaded()
  receive("initial_message_request")
  receive()
  expect(post.mock.calls).toEqual([[start, origin]])
})

it("forgets a mic click when the user leaves and returns during loading", async () => {
  const { api, loaded } = mount(guest)
  api.open({ startVoice: true })
  const { post, receive } = await loaded()
  document.dispatchEvent(new Event("visibilitychange"))
  receive()
  expect(post).not.toHaveBeenCalled()
})

it("keeps the composer empty on an opted-out mic click with a page greeting", async () => {
  const { api, loaded } = mount({
    ...guest, "data-voice": "false", "data-initial-message": "Page greeting",
  })
  api.open({ startVoice: true })
  const { post, receive } = await loaded()
  receive("initial_message_request")
  expect(post).not.toHaveBeenCalled()
})

it("accepts only a trusted click in browsers without UserActivation", async () => {
  Reflect.deleteProperty(navigator, "userActivation")
  const { api, loaded } = mount(guest)
  api.open({ startVoice: true })
  const { post, receive } = await loaded()
  receive()
  const button = document.createElement("button")
  button.onclick = () => api.open({ startVoice: true })
  button.click()
  expect(post).not.toHaveBeenCalled()

  // jsdom cannot create a trusted event. Supply the browser's current event.
  vi.stubGlobal("event", { type: "click", isTrusted: true })
  api.open({ startVoice: true })
  expect(post.mock.calls).toEqual([[start, origin]])
})

it("brings an opted-out Session back from history without requesting voice", async () => {
  const { api, loaded } = mount({ ...session, "data-voice": "false" })
  api.open()
  const { post, receive } = await loaded()
  receive("widget_chrome_ready")
  api.close()
  post.mockClear()
  api.open({ startVoice: true })
  expect(post.mock.calls).toEqual([[{ xagent: true, v: 1, type: "widget_show_chat" }, origin]])
})
