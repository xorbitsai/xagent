import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import {
  evaluateWidgetScript,
  openWidget,
  stubWidgetFetch,
} from "@/test-utils/widget-script"

const HOST = "https://chat.example"
const ICON_PATH = `/uploads/widget_appearance/agent_7_${"a".repeat(32)}.png`

function runWidget(attributes: Record<string, string> = { "data-widget-key": "widget/secret" }) {
  const script = document.createElement("script")
  script.src = `${HOST}/widget.js`
  for (const [name, value] of Object.entries(attributes)) {
    script.setAttribute(name, value)
  }
  document.body.appendChild(script)
  Object.defineProperty(document, "currentScript", { configurable: true, value: script })
  evaluateWidgetScript()
}

function fab() {
  const element = document.querySelector<HTMLButtonElement>(".xagent-widget-fab")
  if (!element) throw new Error("widget button not mounted")
  return element
}

function styleText() {
  return document.head.querySelector("style")!.innerHTML
}

function appearanceResponse(body: unknown) {
  return Promise.resolve(Response.json(body))
}

// Reading a Response body takes more than a few microtasks in jsdom.
async function settle() {
  for (let i = 0; i < 5; i += 1) await new Promise((resolve) => setTimeout(resolve, 0))
}

describe("widget launcher appearance", () => {
  let currentScriptDescriptor: PropertyDescriptor | undefined
  const fetchMock = vi.fn()
  const appearanceFetch = vi.fn()

  beforeEach(() => {
    currentScriptDescriptor = Object.getOwnPropertyDescriptor(document, "currentScript")
    document.head.innerHTML = ""
    document.body.innerHTML = ""
    localStorage.clear()
    localStorage.setItem("xagent_guest_id", "guest-fixed")
    fetchMock.mockReset()
    fetchMock.mockResolvedValue(Response.json({ ticket: "t", agent_id: 1 }))
    appearanceFetch.mockReset()
    appearanceFetch.mockImplementation(() => Promise.resolve(new Response(null, { status: 404 })))
    stubWidgetFetch(vi.stubGlobal, fetchMock, appearanceFetch)
  })

  afterEach(async () => {
    vi.useRealTimers()
    for (const container of document.querySelectorAll(".xagent-widget-container")) {
      container.remove()
    }
    await Promise.resolve()
    if (currentScriptDescriptor) {
      Object.defineProperty(document, "currentScript", currentScriptDescriptor)
    } else {
      Reflect.deleteProperty(document, "currentScript")
    }
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it("asks for the owner appearance by widget key without credentials", () => {
    runWidget()

    expect(appearanceFetch).toHaveBeenCalledTimes(1)
    const [url, init] = appearanceFetch.mock.calls[0]
    expect(url).toBe(`${HOST}/api/widget/appearance?widget_key=widget%2Fsecret`)
    expect(init).toEqual({ credentials: "omit" })
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it("holds the launcher hidden until the appearance is applied", async () => {
    let resolve!: (response: Response) => void
    appearanceFetch.mockReturnValueOnce(new Promise<Response>((r) => { resolve = r }))
    runWidget({ "data-widget-key": "k", "data-button-color": "#112233" })

    expect(fab()).toHaveClass("xagent-widget-fab-pending")
    expect(styleText()).toMatch(/\.xagent-widget-fab-pending \{\s*visibility: hidden;/)

    resolve(Response.json({ launcher_color: "#abcdef", launcher_icon_color: "#123456" }))
    await settle()

    expect(fab()).not.toHaveClass("xagent-widget-fab-pending")
    expect(fab()).toHaveClass("xagent-widget-fab-enter")
    expect(fab().style.backgroundColor).toBe("rgb(171, 205, 239)")
    expect(fab().style.color).toBe("rgb(18, 52, 86)")
    expect(fab().style.getPropertyValue("--xagent-widget-pulse-color")).toBe("rgba(171, 205, 239, 0.45)")
  })

  it("keeps the attribute colors when the owner saved none", async () => {
    appearanceFetch.mockReturnValueOnce(appearanceResponse({ launcher_color: null }))
    runWidget({ "data-widget-key": "k", "data-button-color": "#112233", "data-icon-color": "#445566" })
    await settle()

    expect(fab().style.backgroundColor).toBe("")
    expect(fab().style.color).toBe("")
    expect(styleText()).toContain("background-color: #112233;")
    expect(styleText()).toContain("color: #445566;")
    expect(fab().style.getPropertyValue("--xagent-widget-pulse-color")).toBe("rgba(17, 34, 51, 0.45)")
  })

  it.each([
    ["a failed request", () => Promise.resolve(new Response(null, { status: 500 }))],
    ["a network error", () => Promise.reject(new TypeError("offline"))],
    ["a synchronous throw", () => { throw new TypeError("blocked") }],
    ["a body that is not JSON", () => Promise.resolve(new Response("nope", { status: 200 }))],
  ])("reveals the default launcher after %s", async (_label, respond) => {
    appearanceFetch.mockImplementationOnce(respond)
    runWidget()
    await settle()

    expect(fab()).not.toHaveClass("xagent-widget-fab-pending")
    expect(fab()).not.toHaveClass("xagent-widget-fab-pulse")
    expect(fab().querySelector("svg")).not.toBeNull()
    expect(fab().style.backgroundColor).toBe("")
  })

  it("reveals the launcher after the timeout and applies a late appearance", async () => {
    vi.useFakeTimers()
    let resolve!: (response: Response) => void
    appearanceFetch.mockReturnValueOnce(new Promise<Response>((r) => { resolve = r }))
    runWidget()

    vi.advanceTimersByTime(1499)
    expect(fab()).toHaveClass("xagent-widget-fab-pending")
    vi.advanceTimersByTime(1)
    expect(fab()).not.toHaveClass("xagent-widget-fab-pending")
    expect(fab()).not.toHaveClass("xagent-widget-fab-pulse")

    // The entrance finishes before the appearance arrives.
    const ended = new Event("animationend")
    Object.defineProperty(ended, "animationName", { value: "xagent-widget-fab-enter" })
    fab().dispatchEvent(ended)
    expect(fab()).toHaveClass("xagent-widget-fab-enter")

    vi.useRealTimers()
    resolve(Response.json({ launcher_color: "#ff0000", launcher_animation: "pulse" }))
    await settle()

    expect(fab().style.backgroundColor).toBe("rgb(255, 0, 0)")
    expect(fab()).toHaveClass("xagent-widget-fab-pulse")
    // The pulse rule lists the entrance again, so the enter class must still be
    // there: its finished animation keeps its name in the list and does not
    // restart (dropping the class would make the pulse replay the entrance).
    expect(fab()).toHaveClass("xagent-widget-fab-enter")
    const css = document.querySelector("style")?.textContent ?? ""
    expect(css).toMatch(/\.xagent-widget-fab-enter \{\s*animation: xagent-widget-fab-enter 0\.3s ease-out backwards;/)
    expect(css).toMatch(/\.xagent-widget-fab-pulse \{\s*animation: xagent-widget-fab-enter 0\.3s ease-out backwards,/)
  })

  it("ignores values that do not pass its own checks", async () => {
    appearanceFetch.mockReturnValueOnce(appearanceResponse({
      launcher_color: "red; background-image: url(x)",
      launcher_icon_color: "#12345",
      launcher_icon_url: "https://evil.example/icon.png",
      launcher_animation: "spin",
    }))
    runWidget()
    await settle()

    expect(fab().style.backgroundColor).toBe("")
    expect(fab().style.color).toBe("")
    expect(fab().querySelector("img")).toBeNull()
    expect(fab().querySelector("svg")).not.toBeNull()
    // Only an explicit "pulse" turns the pulse on.
    expect(fab()).not.toHaveClass("xagent-widget-fab-pulse")
  })

  it.each([
    "/uploads/widget_appearance/agent_7_short.png",
    `/uploads/agent_logos/agent_7_${"a".repeat(32)}.png`,
    `//evil.example/uploads/widget_appearance/agent_7_${"a".repeat(32)}.png`,
    `/uploads/widget_appearance/agent_7_${"a".repeat(32)}.svg`,
    `${ICON_PATH}\n`,
  ])("rejects the launcher icon path %j", async (path) => {
    appearanceFetch.mockReturnValueOnce(appearanceResponse({ launcher_icon_url: path }))
    runWidget()
    await settle()

    expect(fab().querySelector("img")).toBeNull()
  })

  it("shows the owner icon while closed and the minimize icon while open", async () => {
    appearanceFetch.mockReturnValueOnce(appearanceResponse({ launcher_icon_url: ICON_PATH }))
    runWidget()
    await settle()

    const img = fab().querySelector("img")
    expect(img).not.toBeNull()
    expect(img!.getAttribute("src")).toBe(`${HOST}${ICON_PATH}`)
    expect(img!.getAttribute("alt")).toBe("")
    expect(fab().querySelector("svg")).toBeNull()

    openWidget()
    expect(fab().querySelector("img")).toBeNull()
    expect(fab().querySelector("svg")).not.toBeNull()

    fab().click()
    expect(fab().querySelector("img")?.getAttribute("src")).toBe(`${HOST}${ICON_PATH}`)
  })

  it("falls back to the chat icon when the owner icon fails to load", async () => {
    appearanceFetch.mockReturnValueOnce(appearanceResponse({ launcher_icon_url: ICON_PATH }))
    runWidget()
    await settle()

    fab().querySelector("img")!.dispatchEvent(new Event("error"))

    expect(fab().querySelector("img")).toBeNull()
    expect(fab().querySelector("svg")).not.toBeNull()

    // A later close does not try the broken image again.
    openWidget()
    fab().click()
    expect(fab().querySelector("img")).toBeNull()
    expect(fab().querySelector("svg")).not.toBeNull()
  })

  it.each([
    ["no saved choice", {}],
    ["null", { launcher_animation: null }],
    ["none", { launcher_animation: "none" }],
  ])("does not pulse for %s", async (_label, body) => {
    appearanceFetch.mockReturnValueOnce(appearanceResponse(body))
    runWidget()
    await settle()

    expect(fab()).toHaveClass("xagent-widget-fab-enter")
    expect(fab()).not.toHaveClass("xagent-widget-fab-pulse")
  })

  it("stops the pulse and the entrance on the first open and does not bring them back", async () => {
    appearanceFetch.mockReturnValueOnce(appearanceResponse({ launcher_animation: "pulse" }))
    runWidget()
    await settle()
    expect(fab()).toHaveClass("xagent-widget-fab-pulse")

    openWidget()
    expect(fab()).not.toHaveClass("xagent-widget-fab-pulse")
    expect(fab()).not.toHaveClass("xagent-widget-fab-enter")
    fab().click()
    expect(fab()).not.toHaveClass("xagent-widget-fab-pulse")
    expect(fab()).not.toHaveClass("xagent-widget-fab-enter")
  })

  it("reveals the launcher at once when the panel opens while the appearance loads", () => {
    appearanceFetch.mockReturnValueOnce(new Promise<Response>(() => undefined))
    runWidget()
    expect(fab()).toHaveClass("xagent-widget-fab-pending")

    openWidget()

    expect(fab()).not.toHaveClass("xagent-widget-fab-pending")
  })

  it.each([
    ["#rgb", "#f00", "rgba(255, 0, 0, 0.45)"],
    ["#rrggbb", "#112233", "rgba(17, 34, 51, 0.45)"],
  ])("rings the pulse in a %s button color", async (_label, color, ring) => {
    runWidget({ "data-widget-key": "k", "data-button-color": color })
    await settle()

    expect(fab().style.getPropertyValue("--xagent-widget-pulse-color")).toBe(ring)
  })

  it("rings the pulse in any other CSS color through color-mix", async () => {
    vi.stubGlobal("CSS", { supports: () => true })
    runWidget({ "data-widget-key": "k", "data-button-color": "red" })
    await settle()

    expect(fab().style.getPropertyValue("--xagent-widget-pulse-color"))
      .toBe("color-mix(in srgb, red 45%, transparent)")
  })

  it("keeps the stylesheet's ring where color-mix is unsupported", async () => {
    vi.stubGlobal("CSS", { supports: (_property: string, value: string) => !value.startsWith("color-mix") })
    runWidget({ "data-widget-key": "k", "data-button-color": "red" })
    await settle()

    expect(fab().style.getPropertyValue("--xagent-widget-pulse-color")).toBe("")
  })

  it("does not apply an appearance that arrives after teardown", async () => {
    let resolve!: (response: Response) => void
    appearanceFetch.mockReturnValueOnce(new Promise<Response>((r) => { resolve = r }))
    runWidget()
    const button = fab()

    document.querySelector(".xagent-widget-container")!.remove()
    await settle()
    resolve(Response.json({ launcher_color: "#ff0000", launcher_icon_url: ICON_PATH }))
    await settle()

    expect(button.style.backgroundColor).toBe("")
    expect(button.querySelector("img")).toBeNull()
  })

  it("turns the launcher animations off for reduced motion", () => {
    runWidget()

    expect(styleText()).toMatch(
      /@media \(prefers-reduced-motion: reduce\) \{\s*\.xagent-widget-fab-enter,\s*\.xagent-widget-fab-pulse \{\s*animation: none;/,
    )
  })

  it("does not ask for an appearance on the legacy token channel", async () => {
    runWidget({ "data-token": "legacy" })
    await settle()

    expect(appearanceFetch).not.toHaveBeenCalled()
    expect(fab()).not.toHaveClass("xagent-widget-fab-pending")
    expect(fab()).not.toHaveClass("xagent-widget-fab-pulse")
  })

  describe("session mode", () => {
    function sessionBody(appearance?: unknown) {
      return {
        session_token: "st_first",
        session_token_expires_at: new Date(Date.now() + 15 * 60_000).toISOString(),
        reconnect_token: "rt_first",
        session: {
          absolute_expires_at: new Date(Date.now() + 8 * 3_600_000).toISOString(),
          agent: {
            id: 7,
            name: "Care Assistant",
            suggested_prompts: [],
            ...(appearance === undefined ? {} : { appearance }),
          },
        },
      }
    }

    function runSessionWidget(attributes: Record<string, string> = {}) {
      runWidget({ "data-encrypted-context": `grant-${Math.random()}`, ...attributes })
    }

    it("styles the launcher with the appearance the session brings", async () => {
      let resolve!: (response: Response) => void
      fetchMock.mockReset()
      fetchMock.mockReturnValueOnce(new Promise<Response>((r) => { resolve = r }))
      runSessionWidget({ "data-button-color": "#112233" })

      expect(fab()).toHaveClass("xagent-widget-fab-pending")
      expect(fetchMock).toHaveBeenCalledWith(
        `${HOST}/v1/external/chat/sessions`,
        expect.objectContaining({ method: "POST" }),
      )

      resolve(Response.json(sessionBody({
        launcher_color: "#abcdef",
        launcher_icon_color: "#123456",
        launcher_icon_url: ICON_PATH,
        launcher_animation: "pulse",
      })))
      await settle()

      expect(appearanceFetch).not.toHaveBeenCalled()
      expect(fab()).not.toHaveClass("xagent-widget-fab-pending")
      expect(fab()).toHaveClass("xagent-widget-fab-pulse")
      expect(fab().style.backgroundColor).toBe("rgb(171, 205, 239)")
      expect(fab().style.color).toBe("rgb(18, 52, 86)")
      expect(fab().querySelector("img")?.getAttribute("src")).toBe(`${HOST}${ICON_PATH}`)
    })

    it("drops values that do not pass its own checks", async () => {
      fetchMock.mockReset()
      fetchMock.mockResolvedValueOnce(Response.json(sessionBody({
        launcher_color: "red; background: url(x)",
        launcher_icon_url: "https://evil.example/icon.png",
        launcher_animation: "spin",
      })))
      runSessionWidget()
      await settle()

      expect(fab()).not.toHaveClass("xagent-widget-fab-pending")
      expect(fab()).not.toHaveClass("xagent-widget-fab-pulse")
      expect(fab().style.backgroundColor).toBe("")
      expect(fab().querySelector("img")).toBeNull()
    })

    it.each([
      ["a session without an appearance", () => Promise.resolve(Response.json(sessionBody()))],
      ["a refused exchange", () => Promise.resolve(Response.json(
        { error: { code: "grant_expired" } },
        { status: 403 },
      ))],
    ])("shows the default launcher for %s", async (_label, respond) => {
      fetchMock.mockReset()
      fetchMock.mockImplementationOnce(respond)
      runSessionWidget({ "data-button-color": "#112233" })
      await settle()

      expect(appearanceFetch).not.toHaveBeenCalled()
      expect(fab()).not.toHaveClass("xagent-widget-fab-pending")
      expect(fab()).not.toHaveClass("xagent-widget-fab-pulse")
      expect(fab().style.backgroundColor).toBe("")
      expect(styleText()).toContain("background-color: #112233;")
    })

    function fromIframe(type: string, extra: Record<string, unknown> = {}) {
      const frame = document.querySelector<HTMLIFrameElement>(".xagent-widget-container iframe")
      window.dispatchEvent(new MessageEvent("message", {
        data: { xagent: true, v: 1, type, ...extra },
        origin: HOST,
        source: frame?.contentWindow as Window,
      }))
    }

    // Opens the panel so the chat page can ask for a reconnect, answers that
    // reconnect with `appearance`, and closes the panel again.
    async function reconnectWith(appearance?: unknown) {
      fetchMock.mockResolvedValueOnce(Response.json({
        ...sessionBody(appearance),
        session_token: "st_second",
        reconnect_token: "rt_second",
      }))
      openWidget()
      await settle()
      fromIframe("reconnect_request", { reason: "ws_closed" })
      await settle()
      expect(fetchMock).toHaveBeenLastCalledWith(
        `${HOST}/v1/external/chat/sessions/reconnect`,
        expect.objectContaining({ method: "POST" }),
      )
      openWidget()
    }

    it("takes the owner's latest launcher color from a reconnect", async () => {
      fetchMock.mockReset()
      fetchMock.mockResolvedValueOnce(Response.json(sessionBody({ launcher_color: "#abcdef" })))
      runSessionWidget()
      await settle()
      expect(fab().style.backgroundColor).toBe("rgb(171, 205, 239)")

      await reconnectWith({ launcher_color: "#123456" })

      expect(fab().style.backgroundColor).toBe("rgb(18, 52, 86)")
      expect(fab().style.getPropertyValue("--xagent-widget-pulse-color")).toBe("rgba(18, 52, 86, 0.45)")
    })

    it("drops the fields the owner cleared when a reconnect brings no value for them", async () => {
      fetchMock.mockReset()
      fetchMock.mockResolvedValueOnce(Response.json(sessionBody({
        launcher_color: "#abcdef",
        launcher_icon_color: "#123456",
        launcher_icon_url: ICON_PATH,
      })))
      runSessionWidget({ "data-button-color": "#112233" })
      await settle()
      expect(fab().querySelector("img")).not.toBeNull()

      await reconnectWith()

      expect(fab().style.backgroundColor).toBe("")
      expect(fab().style.color).toBe("")
      expect(fab().style.getPropertyValue("--xagent-widget-pulse-color")).toBe("rgba(17, 34, 51, 0.45)")
      expect(styleText()).toContain("background-color: #112233;")
      expect(fab().querySelector("img")).toBeNull()
      expect(fab().querySelector("svg")).not.toBeNull()
    })

    it("reveals the launcher after the timeout while the exchange is still waiting", () => {
      vi.useFakeTimers()
      fetchMock.mockReset()
      fetchMock.mockReturnValueOnce(new Promise<Response>(() => undefined))
      runSessionWidget()

      expect(fab()).toHaveClass("xagent-widget-fab-pending")
      vi.advanceTimersByTime(1500)
      expect(fab()).not.toHaveClass("xagent-widget-fab-pending")
      expect(fab()).toHaveClass("xagent-widget-fab-enter")
    })
  })
})
