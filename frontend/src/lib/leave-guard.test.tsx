import React from "react"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import Link from "next/link"
import { afterEach, describe, expect, it, vi } from "vitest"

import { allowNextUnload, confirmLeave, useLeaveGuard } from "./leave-guard"

function Guarded({
  unsaved,
  children,
}: {
  unsaved: () => boolean
  children?: React.ReactNode
}) {
  useLeaveGuard({ hasUnsaved: unsaved, message: () => "leave?" })
  return <div>{children}</div>
}

describe("leave guard probe: capture-phase interception vs real next/link", () => {
  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  // next/link starts its navigation from the link's own React onClick, so a
  // spy on onClick stands in for "the link handled the click".
  it("control: without interception the real next/link handles the click", () => {
    const onClick = vi.fn((e: React.MouseEvent) => e.preventDefault())
    render(
      <Link href="/task" onClick={onClick}>
        go
      </Link>
    )
    fireEvent.click(screen.getByText("go"))
    expect(onClick).toHaveBeenCalledTimes(1)
  })

  it("with interception and a declined confirm the link's click handling is skipped", () => {
    const onClick = vi.fn((e: React.MouseEvent) => e.preventDefault())
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false)
    render(
      <Guarded unsaved={() => true}>
        <Link href="/task" onClick={onClick}>
          go
        </Link>
      </Guarded>
    )
    const notPrevented = fireEvent.click(screen.getByText("go"))
    expect(confirm).toHaveBeenCalledTimes(1)
    expect(notPrevented).toBe(false) // defaultPrevented
    expect(onClick).not.toHaveBeenCalled()
  })

  it("with interception and an accepted confirm the link proceeds", () => {
    const onClick = vi.fn((e: React.MouseEvent) => e.preventDefault())
    vi.spyOn(window, "confirm").mockReturnValue(true)
    render(
      <Guarded unsaved={() => true}>
        <Link href="/task" onClick={onClick}>
          go
        </Link>
      </Guarded>
    )
    fireEvent.click(screen.getByText("go"))
    expect(onClick).toHaveBeenCalledTimes(1)
  })
})

describe("leave guard", () => {
  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  const click = (anchor: React.ReactElement, init: MouseEventInit = {}) => {
    render(<Guarded unsaved={() => true}>{anchor}</Guarded>)
    return fireEvent.click(screen.getByText("go"), init)
  }

  it.each([
    ["in-app link", <a key="a" href="/somewhere">go</a>, {}, true],
    ["new tab by target", <a key="a" href="/somewhere" target="_blank">go</a>, {}, false],
    ["download link", <a key="a" href="/f.csv" download>go</a>, {}, false],
    ["other origin (left to beforeunload)", <a key="a" href="https://example.org/x">go</a>, {}, false],
    ["same address", <a key="a" href={window.location.pathname + window.location.search}>go</a>, {}, false],
    ["hash change on this page", <a key="a" href="#section">go</a>, {}, false],
    ["ctrl-click", <a key="a" href="/somewhere">go</a>, { ctrlKey: true }, false],
    ["middle button", <a key="a" href="/somewhere">go</a>, { button: 1 }, false],
  ])("click on %s", (_name, anchor, init, asks) => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false)
    // preventDefault in a listener keeps jsdom from attempting a navigation.
    // A declined click is stopped before it gets here, so the listener is
    // removed explicitly rather than left to fire on a later row.
    const keepJsdomHere = (e: MouseEvent) => e.preventDefault()
    document.addEventListener("click", keepJsdomHere)
    try {
      click(anchor, init)
      expect(confirm).toHaveBeenCalledTimes(asks ? 1 : 0)
    } finally {
      document.removeEventListener("click", keepJsdomHere)
    }
  })

  it("asks nothing while there is nothing unsaved or no guard is registered", () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false)
    expect(confirmLeave()).toBe(true)
    render(<Guarded unsaved={() => false}><a href="/somewhere" onClick={(e) => e.preventDefault()}>go</a></Guarded>)
    fireEvent.click(screen.getByText("go"))
    const unload = new Event("beforeunload", { cancelable: true })
    window.dispatchEvent(unload)
    expect(confirmLeave()).toBe(true)
    expect(unload.defaultPrevented).toBe(false)
    expect(confirm).not.toHaveBeenCalled()
  })

  it("confirmLeave and beforeunload follow the unsaved state and the answer", () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false)
    render(<Guarded unsaved={() => true} />)
    expect(confirmLeave()).toBe(false)
    confirm.mockReturnValue(true)
    expect(confirmLeave()).toBe(true)
    const unload = new Event("beforeunload", { cancelable: true })
    window.dispatchEvent(unload)
    expect(unload.defaultPrevented).toBe(true)
  })

  it("stops guarding after unmount", () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false)
    const { unmount } = render(<Guarded unsaved={() => true} />)
    unmount()
    const unload = new Event("beforeunload", { cancelable: true })
    window.dispatchEvent(unload)
    expect(confirmLeave()).toBe(true)
    expect(unload.defaultPrevented).toBe(false)
    expect(confirm).not.toHaveBeenCalled()
  })

  it("allowNextUnload lets exactly one page unload pass, and withdrawing restores the prompt", () => {
    render(<Guarded unsaved={() => true} />)
    const unload = () => {
      const event = new Event("beforeunload", { cancelable: true })
      window.dispatchEvent(event)
      return event.defaultPrevented
    }

    allowNextUnload()
    expect(unload()).toBe(false)
    expect(unload()).toBe(true)

    const withdraw = allowNextUnload()
    withdraw()
    expect(unload()).toBe(true)
  })

  it("an allowance asked for before the page had unsaved edits does not skip a later prompt on that page", () => {
    let dirty = false
    render(<Guarded unsaved={() => dirty} />)
    allowNextUnload()
    dirty = true
    const event = new Event("beforeunload", { cancelable: true })
    window.dispatchEvent(event)
    expect(event.defaultPrevented).toBe(true)
  })

  it("an allowance granted on one page does not let a later page unload without asking", () => {
    const a = render(<Guarded unsaved={() => true} />)
    allowNextUnload()
    a.unmount()
    render(<Guarded unsaved={() => true} />)
    const event = new Event("beforeunload", { cancelable: true })
    window.dispatchEvent(event)
    expect(event.defaultPrevented).toBe(true)
  })

  it("withdrawing an earlier page's allowance leaves the current page's allowance in place", () => {
    const a = render(<Guarded unsaved={() => true} />)
    const withdrawA = allowNextUnload()
    a.unmount()
    render(<Guarded unsaved={() => true} />)
    allowNextUnload()
    withdrawA()
    const first = new Event("beforeunload", { cancelable: true })
    window.dispatchEvent(first)
    expect(first.defaultPrevented).toBe(false)
  })
})
