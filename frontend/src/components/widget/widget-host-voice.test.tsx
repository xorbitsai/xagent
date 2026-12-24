import React, { useState } from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { WidgetVoiceConversation } from "@/components/chat/widget-voice-conversation"
import { I18nProvider } from "@/contexts/i18n-context"
import { VoiceCallStoreProvider, useVoiceCallView } from "@/contexts/voice-call-store"
import { classifyWidgetVoiceEvent } from "@/hooks/use-widget-voice-call"

// Replace the browser devices and the speech service. The widget's real audio
// pipeline, voice controller and composer store run between those boundaries.
const stopTrack = vi.fn()
const getUserMedia = vi.fn()
const closeSocket = vi.fn()
const send = vi.fn()
const host = { postMessage: vi.fn() } as unknown as Window
const media = { getTracks: () => [{ stop: stopTrack }] }
const resume = vi.fn()
class Audio {
  state = "running"
  sampleRate = 48000
  destination = {}
  resume = resume
  close = vi.fn(async () => {})
  audioWorklet = { addModule: async () => {} }
  createMediaStreamSource = () => ({ connect: vi.fn(), disconnect: vi.fn() })
  createAnalyser = () => ({ connect: vi.fn(), disconnect: vi.fn() })
  createGain = () => ({ gain: { value: 0 }, disconnect: vi.fn() })
}
const openAsrSocket = vi.fn(() => {
  const socket = {
    close: closeSocket,
    send: () => queueMicrotask(() => socket.onmessage?.(new MessageEvent("message", { data: '{"type":"session_started"}' }))),
  } as unknown as WebSocket
  queueMicrotask(() => socket.onopen?.(new Event("open")))
  return socket
})
const transport = {
  openAsrSocket,
  startFrame: { type: "start" },
  requestTts: vi.fn(),
  classify: classifyWidgetVoiceEvent,
}

function Composer() {
  const call = useVoiceCallView()
  return call ? <button onClick={call.end}>{call.phase}</button> : <input aria-label="Question" />
}

function Chat({ connected = true, busy = false, disabled = false }) {
  const [open, setOpen] = useState(false)
  const start = () => setOpen(true)
  return (
    <I18nProvider>
      <VoiceCallStoreProvider>
        <WidgetVoiceConversation
          open={open}
          onOpenChange={setOpen}
          hostStart={connected ? start : undefined}
          transport={transport}
          taskId={null}
          messages={[]}
          busy={busy}
          waiting={false}
          disabled={disabled}
          onSend={send}
          onInterrupt={() => false}
        />
        <button onClick={start}>Manual call</button>
        <Composer />
      </VoiceCallStoreProvider>
    </I18nProvider>
  )
}

function fromHost(type = "widget_voice_start", source = host, v = 1) {
  act(() => {
    window.dispatchEvent(new MessageEvent("message", {
      source, data: { xagent: true, v, type },
    }))
  })
}

const devices = Object.getOwnPropertyDescriptor(navigator, "mediaDevices")
beforeEach(() => {
  vi.stubGlobal("parent", host)
  vi.stubGlobal("AudioContext", Audio)
  vi.stubGlobal("AudioWorkletNode", class {
    port = {}
    connect = () => ({ connect: vi.fn() })
    disconnect = vi.fn()
  })
  vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 404 })))
  resume.mockResolvedValue(undefined)
  getUserMedia.mockResolvedValue(media)
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } })
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  if (devices) Object.defineProperty(navigator, "mediaDevices", devices)
  else Reflect.deleteProperty(navigator, "mediaDevices")
})

it("signals readiness only after connection and starts the existing call once", async () => {
  const chat = render(<Chat connected={false} />)
  expect(host.postMessage).not.toHaveBeenCalled()
  chat.rerender(<Chat />)
  expect(host.postMessage).toHaveBeenCalledWith({ type: "widget_voice_ready", xagent: true, v: 1 }, "*")
  expect(screen.getByRole("textbox")).toBeTruthy()
  fromHost()
  await screen.findByText("listening")
  fromHost()
  expect(getUserMedia).toHaveBeenCalledTimes(1)
  expect(openAsrSocket).toHaveBeenCalledTimes(1)
  fromHost("widget_voice_stop")
  expect(screen.getByRole("textbox")).toBeTruthy()
  expect(stopTrack).toHaveBeenCalledTimes(1)
  expect(closeSocket).toHaveBeenCalledTimes(1)
})

it("releases the microphone and socket of a manual call before host readiness", async () => {
  render(<Chat connected={false} />)
  fireEvent.click(screen.getByText("Manual call"))
  await screen.findByText("listening")
  fromHost("widget_voice_stop")
  expect(stopTrack).toHaveBeenCalledTimes(1)
  expect(closeSocket).toHaveBeenCalledTimes(1)
  expect(screen.getByRole("textbox")).toBeTruthy()
})

it.each(["NotAllowedError", "NotFoundError", "NotReadableError"])(
  "restores typing after %s without opening recognition, keeping manual retry available",
  async name => {
    getUserMedia.mockRejectedValue(new DOMException("blocked", name))
    render(<Chat />)
    fromHost()
    const input = await screen.findByRole("textbox")
    fireEvent.change(input, { target: { value: "Who is working?" } })
    expect((input as HTMLInputElement).value).toBe("Who is working?")
    expect(getUserMedia).toHaveBeenCalledTimes(1)
    expect(openAsrSocket).not.toHaveBeenCalled()
    fireEvent.click(screen.getByText("Manual call"))
    await screen.findByText("error")
    expect(getUserMedia).toHaveBeenCalledTimes(2)
  },
)

it("can acquire the microphone when a cross-origin frame cannot resume audio until capture", async () => {
  let granted = false
  resume.mockImplementation(() => granted ? Promise.resolve() : new Promise(() => {}))
  getUserMedia.mockImplementation(async () => {
    granted = true
    return media
  })
  render(<Chat />)
  fromHost()
  await screen.findByText("listening")
  expect(openAsrSocket).toHaveBeenCalledTimes(1)
})

it("releases a late permission grant after close, even when another call has started", async () => {
  let grant!: (stream: typeof media) => void
  const late = new Promise<typeof media>(resolve => { grant = resolve })
  const lateStop = vi.fn()
  getUserMedia.mockReturnValueOnce(late)
  render(<Chat />)
  fromHost()
  await screen.findByText("connecting")
  fromHost("widget_voice_stop")
  fromHost()
  await screen.findByText("listening")
  await act(async () => grant({ getTracks: () => [{ stop: lateStop }] }))
  expect(lateStop).toHaveBeenCalledTimes(1)
  expect(stopTrack).not.toHaveBeenCalled()
  expect(openAsrSocket).toHaveBeenCalledTimes(1)
  expect(screen.getByText("listening")).toBeTruthy()
})

it("ends capture when the host page goes into the back-forward cache", async () => {
  render(<Chat />)
  fromHost()
  await screen.findByText("listening")
  fireEvent(window, new PageTransitionEvent("pagehide", { persisted: true }))
  expect(stopTrack).toHaveBeenCalledTimes(1)
  fireEvent(window, new PageTransitionEvent("pageshow", { persisted: true }))
  expect(getUserMedia).toHaveBeenCalledTimes(1)
  expect(screen.getByRole("textbox")).toBeTruthy()
})

it("does not hold the mic indefinitely if audio stays suspended after permission", async () => {
  vi.useFakeTimers()
  try {
    resume.mockReturnValue(new Promise(() => {}))
    render(<Chat />)
    fromHost()
    await act(async () => { await vi.advanceTimersByTimeAsync(35_000) })
    expect(screen.getByRole("textbox")).toBeTruthy()
    expect(stopTrack).toHaveBeenCalledTimes(1)
    expect(openAsrSocket).not.toHaveBeenCalled()
  } finally {
    vi.useRealTimers()
  }
})

it("ignores a non-parent, a different message version and a direct page visit", () => {
  render(<Chat />)
  fromHost("widget_voice_start", window)
  fromHost("widget_voice_start", host, 2)
  vi.stubGlobal("parent", window)
  fromHost("widget_voice_start", window)
  expect(screen.getByRole("textbox")).toBeTruthy()
  expect(getUserMedia).not.toHaveBeenCalled()
})

it.each([{ busy: true }, { disabled: true }, { connected: false }])(
  "does not queue a call when the composer cannot accept it (%o)",
  props => {
    const chat = render(<Chat {...props} />)
    fromHost()
    chat.rerender(<Chat />)
    expect(screen.getByRole("textbox")).toBeTruthy()
    expect(getUserMedia).not.toHaveBeenCalled()
  },
)

it("abandons a permission request if the document is hidden during startup", async () => {
  getUserMedia.mockReturnValue(new Promise(() => {}))
  render(<Chat />)
  fromHost()
  await screen.findByText("connecting")
  vi.spyOn(document, "hidden", "get").mockReturnValue(true)
  fireEvent(document, new Event("visibilitychange"))
  expect(screen.getByRole("textbox")).toBeTruthy()
  fromHost()
  expect(getUserMedia).toHaveBeenCalledTimes(1)
  vi.restoreAllMocks()
})

it("sends a spoken question automatically and keeps the same call listening", async () => {
  render(<Chat />)
  fromHost()
  await screen.findByText("listening")
  const socket = openAsrSocket.mock.results[0].value as WebSocket
  const data = JSON.stringify({ type: "final", text: "Who is working?", segment_id: 1 })
  act(() => socket.onmessage?.(new MessageEvent("message", { data })))
  await waitFor(() => expect(send).toHaveBeenCalledWith("Who is working?", expect.any(String)))
  expect(openAsrSocket).toHaveBeenCalledTimes(1)
  expect(stopTrack).not.toHaveBeenCalled()
})

it("does not start capture in an offscreen chat, even if the parent sends a start message", () => {
  const disconnect = vi.fn()
  vi.stubGlobal("IntersectionObserver", class {
    constructor(private report: (entries: { isIntersecting: boolean }[]) => void) {}
    observe() { this.report([{ isIntersecting: false }]) }
    disconnect = disconnect
  })
  render(<Chat />)
  fromHost()
  expect(getUserMedia).not.toHaveBeenCalled()
  expect(disconnect).toHaveBeenCalled()
  expect(screen.getByRole("textbox")).toBeTruthy()
})

it("ignores a delayed visibility check after close and honors a fresh click", async () => {
  const reports: Array<(entries: { isIntersecting: boolean }[]) => void> = []
  vi.stubGlobal("IntersectionObserver", class {
    constructor(report: typeof reports[number]) { reports.push(report) }
    observe() {}
    disconnect() {}
  })
  render(<Chat />)
  fromHost()
  fromHost()
  expect(reports).toHaveLength(1)
  fromHost("widget_voice_stop")
  fromHost()
  act(() => reports[0]([{ isIntersecting: true }]))
  expect(getUserMedia).not.toHaveBeenCalled()
  act(() => reports[1]([{ isIntersecting: true }]))
  await screen.findByText("listening")
  expect(getUserMedia).toHaveBeenCalledTimes(1)
})
