import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from "vitest"

import { evaluateWidgetScript, stubWidgetFetch } from "@/test-utils/widget-script"

// The host page's own controls for a widget whose launcher it replaces with
// its own button: data-hide-launcher, XagentWidget.close(),
// XagentWidget.isOpen() and the xagentwidget:openchange event.

const HOST = "https://chat.example"
const OPEN_CHANGE = "xagentwidget:openchange"
const W_NO_INSTANCE_CLOSE = "Xagent Widget: XagentWidget.close() was called, but no chat widget is active on this page."
const W_OLD_INSTANCE_CLOSE = "Xagent Widget: XagentWidget.close() was called, but the newest chat widget on this page comes from an older widget.js that does not support it."
const W_BAD_HIDE_LAUNCHER = 'Xagent Widget: data-hide-launcher must be "true" or "false"; showing the launcher.'

type Instance = {
  container: HTMLElement
  panel: HTMLElement
  fab: HTMLButtonElement
  iframe: HTMLIFrameElement
}

type HostApi = {
  open: (options?: unknown) => unknown
  close: (...args: unknown[]) => unknown
  isOpen: () => unknown
}

type Target = { open: (options?: unknown) => void; isLive: () => boolean; close?: () => void; isOpen?: () => boolean }

function api(): HostApi {
  return (window as unknown as { XagentWidget: HostApi }).XagentWidget
}

function targets(): Target[] {
  return (window as unknown as { __xagentWidgetOpenTargets: Target[] }).__xagentWidgetOpenTargets
}

function containers() {
  return document.querySelectorAll<HTMLElement>(".xagent-widget-container")
}

// Runs one copy of widget.js as a guest embed; returns null when it rendered
// nothing.
function mount(attributes: Record<string, string> = { "data-widget-key": "widget-secret" }): Instance | null {
  const before = containers().length
  const script = document.createElement("script")
  script.src = `${HOST}/widget.js`
  for (const [name, value] of Object.entries(attributes)) {
    script.setAttribute(name, value)
  }
  document.body.appendChild(script)
  Object.defineProperty(document, "currentScript", { configurable: true, value: script })
  evaluateWidgetScript()
  const all = containers()
  if (all.length === before) return null
  const container = all[all.length - 1]
  return {
    container,
    panel: container.querySelector<HTMLElement>(".xagent-widget-panel")!,
    fab: container.querySelector<HTMLButtonElement>(".xagent-widget-fab")!,
    iframe: container.querySelector<HTMLIFrameElement>(".xagent-widget-iframe")!,
  }
}

function mountHidden(value = "true"): Instance {
  const instance = mount({ "data-widget-key": "widget-secret", "data-hide-launcher": value })
  if (!instance) throw new Error("widget did not mount")
  return instance
}

// The iframe can only talk to the parent once the first open has loaded it.
async function loaded(instance: Instance) {
  await vi.waitFor(() => expect(instance.iframe.getAttribute("src")).toBeTruthy())
}

function fromIframe(instance: Instance, type: string) {
  window.dispatchEvent(new MessageEvent("message", {
    data: { xagent: true, v: 1, type },
    origin: HOST,
    source: instance.iframe.contentWindow,
  }))
}

function launcherShown(instance: Instance) {
  return getComputedStyle(instance.fab).display !== "none"
}

async function teardown(instance: Instance) {
  instance.container.remove()
  // panelRemovalObserver runs the teardown a microtask after the removal.
  await Promise.resolve()
}

describe("widget host controls", () => {
  let currentScriptDescriptor: PropertyDescriptor | undefined
  let warn: MockInstance<typeof console.warn>
  let changes: boolean[]
  const fetchMock = vi.fn()
  const recordChange = (event: Event) => {
    changes.push((event as CustomEvent<{ open: boolean }>).detail.open)
  }

  beforeEach(() => {
    currentScriptDescriptor = Object.getOwnPropertyDescriptor(document, "currentScript")
    document.head.innerHTML = ""
    document.body.innerHTML = ""
    localStorage.clear()
    localStorage.setItem("xagent_guest_id", "guest-fixed")
    fetchMock.mockReset()
    fetchMock.mockImplementation(() => Promise.resolve(
      new Response(JSON.stringify({ ticket: "t", agent_id: 1 }), { status: 200 }),
    ))
    stubWidgetFetch(vi.stubGlobal, fetchMock)
    warn = vi.spyOn(console, "warn").mockImplementation(() => {})
    vi.spyOn(console, "error").mockImplementation(() => {})
    changes = []
    window.addEventListener(OPEN_CHANGE, recordChange)
  })

  afterEach(async () => {
    window.removeEventListener(OPEN_CHANGE, recordChange)
    for (const container of containers()) {
      container.remove()
    }
    // Let every teardown observer run before the jsdom globals go away.
    await Promise.resolve()
    await Promise.resolve()
    for (const name of ["XagentWidget", "__xagentWidgetOpenTargets", "__xagentWidgetGrants"]) {
      Reflect.deleteProperty(window as unknown as Record<string, unknown>, name)
    }
    if (currentScriptDescriptor) {
      Object.defineProperty(document, "currentScript", currentScriptDescriptor)
    } else {
      Reflect.deleteProperty(document, "currentScript")
    }
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  describe("data-hide-launcher", () => {
    it.each<{ name: string; attributes: Record<string, string> }>([
      { name: "no attribute", attributes: { "data-widget-key": "widget-secret" } },
      { name: '"false"', attributes: { "data-widget-key": "widget-secret", "data-hide-launcher": "false" } },
      { name: "an empty value", attributes: { "data-widget-key": "widget-secret", "data-hide-launcher": "" } },
    ])("keeps the launcher shown with $name", ({ attributes }) => {
      const instance = mount(attributes)!

      expect(launcherShown(instance)).toBe(true)
      instance.fab.click()
      expect(launcherShown(instance)).toBe(true)
      expect(warn).not.toHaveBeenCalled()
    })

    it.each(["true", " TRUE "])("hides the launcher while the panel is closed (%j)", (value) => {
      const instance = mountHidden(value)

      expect(launcherShown(instance)).toBe(false)
      expect(warn).not.toHaveBeenCalled()
    })

    it("shows it as the close control while the open panel has no header close control", async () => {
      const instance = mountHidden()

      api().open()
      await loaded(instance)

      expect(launcherShown(instance)).toBe(true)
      expect(instance.fab.getAttribute("aria-label")).toBe("Minimize chat")

      instance.fab.click()

      expect(instance.panel).not.toHaveClass("open")
      expect(launcherShown(instance)).toBe(false)
    })

    it("hides it again once the header close control is mounted, and back while it is not", async () => {
      const instance = mountHidden()
      api().open()
      await loaded(instance)

      fromIframe(instance, "widget_chrome_ready")
      expect(launcherShown(instance)).toBe(false)

      fromIframe(instance, "widget_chrome_not_ready")
      expect(launcherShown(instance)).toBe(true)

      fromIframe(instance, "widget_chrome_ready")
      fromIframe(instance, "widget_close")
      expect(instance.panel).not.toHaveClass("open")
      expect(launcherShown(instance)).toBe(false)

      api().open()
      expect(launcherShown(instance)).toBe(false)
    })

    it("warns about any other value and shows the launcher", () => {
      const instance = mountHidden("yes")

      expect(launcherShown(instance)).toBe(true)
      expect(warn.mock.calls).toEqual([[W_BAD_HIDE_LAUNCHER]])
    })
  })

  describe("XagentWidget.close()", () => {
    it("closes a panel opened by open() or by the launcher", () => {
      const instance = mount()!

      api().open()
      expect(api().close()).toBeUndefined()
      expect(instance.panel).not.toHaveClass("open")
      expect(instance.fab.getAttribute("aria-label")).toBe("Open chat")

      instance.fab.click()
      api().close()
      expect(instance.panel).not.toHaveClass("open")
      expect(warn).not.toHaveBeenCalled()
    })

    it("does nothing when the panel is already closed", () => {
      const instance = mount()!

      api().close()

      expect(instance.panel).not.toHaveClass("open")
      expect(changes).toEqual([])
      expect(warn).not.toHaveBeenCalled()
    })

    it("warns when no widget is active, including one that failed to initialize", () => {
      expect(mount({})).toBeNull()

      api().close()

      expect(warn.mock.calls).toEqual([[W_NO_INSTANCE_CLOSE]])
    })

    it("closes the newest live widget and falls back as widgets are removed", async () => {
      const older = mount({ "data-widget-key": "key-one" })!
      const newer = mount({ "data-widget-key": "key-two" })!
      older.fab.click()
      newer.fab.click()

      api().close()
      expect(newer.panel).not.toHaveClass("open")
      expect(older.panel).toHaveClass("open")

      await teardown(newer)
      api().close()
      expect(older.panel).not.toHaveClass("open")

      await teardown(older)
      api().close()
      expect(warn.mock.calls).toEqual([[W_NO_INSTANCE_CLOSE]])
    })

    it("leaves a removed widget's own entry inert", async () => {
      const instance = mount()!
      const entry = targets()[targets().length - 1]
      instance.fab.click()
      await teardown(instance)
      changes = []

      instance.panel.classList.add("open")
      entry.close!()

      expect(instance.panel).toHaveClass("open")
      expect(entry.isOpen!()).toBe(false)
      expect(changes).toEqual([])
    })

    it("warns that the newest widget comes from an older widget.js, which has no close(), without falling back", () => {
      const instance = mount()!
      instance.fab.click()
      targets().push({ open: () => {}, isLive: () => true })

      api().close()

      expect(instance.panel).toHaveClass("open")
      expect(warn.mock.calls).toEqual([[W_OLD_INSTANCE_CLOSE]])
      expect(api().isOpen()).toBe(false)
    })
  })

  describe("XagentWidget.isOpen()", () => {
    it("is false without warning when no widget is active", () => {
      expect(mount({})).toBeNull()

      expect(api().isOpen()).toBe(false)
      expect(warn).not.toHaveBeenCalled()
    })

    it("follows the panel however it opens or closes", async () => {
      const instance = mount()!
      expect(api().isOpen()).toBe(false)

      api().open()
      expect(api().isOpen()).toBe(true)
      api().close()
      expect(api().isOpen()).toBe(false)

      instance.fab.click()
      expect(api().isOpen()).toBe(true)
      await loaded(instance)
      fromIframe(instance, "widget_close")
      expect(api().isOpen()).toBe(false)
    })

    it("reports the newest live widget", async () => {
      const older = mount({ "data-widget-key": "key-one" })!
      const newer = mount({ "data-widget-key": "key-two" })!
      older.fab.click()

      expect(api().isOpen()).toBe(false)

      await teardown(newer)
      expect(api().isOpen()).toBe(true)
    })
  })

  describe("the xagentwidget:openchange event", () => {
    it("fires once per change, whatever opened or closed the panel", async () => {
      const instance = mount()!

      api().open()
      api().open()
      api().close()
      api().close()
      instance.fab.click()
      instance.fab.click()
      instance.fab.click()
      await loaded(instance)
      fromIframe(instance, "widget_close")
      fromIframe(instance, "widget_close")

      expect(changes).toEqual([true, false, true, false, true, false])
    })

    it("lets a listener close the panel from an open event; a later listener sees the nested event first", () => {
      const instance = mount()!
      const closeOnOpen = (event: Event) => {
        if ((event as CustomEvent<{ open: boolean }>).detail.open) api().close()
      }
      const late: boolean[] = []
      const openStates: unknown[] = []
      const recordLate = (event: Event) => {
        late.push((event as CustomEvent<{ open: boolean }>).detail.open)
        openStates.push(api().isOpen())
      }
      window.addEventListener(OPEN_CHANGE, closeOnOpen)
      window.addEventListener(OPEN_CHANGE, recordLate)

      api().open()
      window.removeEventListener(OPEN_CHANGE, closeOnOpen)
      window.removeEventListener(OPEN_CHANGE, recordLate)

      expect(changes).toEqual([true, false])
      expect(late).toEqual([false, true])
      expect(openStates).toEqual([false, false])
      expect(instance.panel).not.toHaveClass("open")
      expect(api().isOpen()).toBe(false)
    })

    it("lets a listener open the panel from a close event", () => {
      const instance = mount()!
      const openOnClose = (event: Event) => {
        if (!(event as CustomEvent<{ open: boolean }>).detail.open) api().open()
      }
      api().open()
      window.addEventListener(OPEN_CHANGE, openOnClose)

      api().close()
      window.removeEventListener(OPEN_CHANGE, openOnClose)

      expect(changes).toEqual([true, false, true])
      expect(instance.panel).toHaveClass("open")
      expect(api().isOpen()).toBe(true)
    })

    it("applies the panel's state before a listener runs", () => {
      const instance = mount()!
      const seen: { open: boolean; panelOpen: boolean; label: string | null }[] = []
      const inspect = (event: Event) => {
        seen.push({
          open: (event as CustomEvent<{ open: boolean }>).detail.open,
          panelOpen: instance.panel.classList.contains("open"),
          label: instance.fab.getAttribute("aria-label"),
        })
      }
      window.addEventListener(OPEN_CHANGE, inspect)

      api().open()
      api().close()
      window.removeEventListener(OPEN_CHANGE, inspect)

      expect(seen).toEqual([
        { open: true, panelOpen: true, label: "Minimize chat" },
        { open: false, panelOpen: false, label: "Open chat" },
      ])
    })

    it("posts both messages, in order, when a listener opens with a message from an open event", async () => {
      const instance = mount()!
      instance.fab.click()
      await loaded(instance)
      api().close()
      const post = vi.spyOn(instance.iframe.contentWindow!, "postMessage")
      fromIframe(instance, "open_message_request")
      post.mockClear()
      const reopenWithB = (event: Event) => {
        if ((event as CustomEvent<{ open: boolean }>).detail.open) {
          window.removeEventListener(OPEN_CHANGE, reopenWithB)
          api().open({ message: "b" })
        }
      }
      window.addEventListener(OPEN_CHANGE, reopenWithB)

      api().open({ message: "a" })
      window.removeEventListener(OPEN_CHANGE, reopenWithB)

      const delivered = post.mock.calls
        .map(([data]) => data as { type?: string; id?: string; value?: string })
        .filter((data) => data.type === "open_message")
        .map((data) => [data.id, data.value])
      expect(delivered).toEqual([["1", "a"], ["2", "b"]])
    })

    it("reports a close when an open widget is removed from the page", async () => {
      const instance = mount()!
      instance.fab.click()
      changes = []

      await teardown(instance)

      expect(changes).toEqual([false])
    })

    it("stays silent when a closed widget is removed from the page", async () => {
      const instance = mount()!

      await teardown(instance)

      expect(changes).toEqual([])
    })
  })

  describe("on a mobile-width viewport", () => {
    const LOCKED = "xagent-widget-scroll-locked"
    let originalInnerWidth: number
    const scroller = () => document.scrollingElement || document.documentElement

    beforeEach(() => {
      originalInnerWidth = window.innerWidth
      Object.defineProperty(window, "innerWidth", { configurable: true, value: 400 })
    })

    afterEach(() => {
      Object.defineProperty(window, "innerWidth", { configurable: true, value: originalInnerWidth })
    })

    it("locks the page scroll on open() and releases it on close(), before the listener runs", () => {
      mountHidden()
      const locks: { open: boolean; locked: boolean }[] = []
      const inspect = (event: Event) => {
        locks.push({
          open: (event as CustomEvent<{ open: boolean }>).detail.open,
          locked: scroller().classList.contains(LOCKED),
        })
      }
      window.addEventListener(OPEN_CHANGE, inspect)

      api().open()
      expect(scroller()).toHaveClass(LOCKED)
      api().close()
      window.removeEventListener(OPEN_CHANGE, inspect)

      expect(scroller()).not.toHaveClass(LOCKED)
      expect(locks).toEqual([
        { open: true, locked: true },
        { open: false, locked: false },
      ])
    })
  })
})
