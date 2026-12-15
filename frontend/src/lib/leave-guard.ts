import { useEffect, useRef } from "react"

/**
 * Leave confirmation for pages that hold edits not yet saved.
 *
 * One page at a time registers a guard (`useLeaveGuard`). Everything that can
 * navigate away, wherever it lives in the component tree, asks
 * `confirmLeave()` first; with no guard registered it always answers true, so
 * callers outside the guarded page behave exactly as before.
 *
 * Covered: in-app links (document-level capture-phase click interception),
 * tab close / refresh / typed URL (`beforeunload`), and programmatic
 * navigation that calls `confirmLeave()` itself. Not covered: the browser's
 * back and forward buttons. The App Router offers no cancellable event for
 * them, and by the time they fire the history entry has already changed.
 */
export type LeaveGuard = {
  hasUnsaved: () => boolean
  message: () => string
}

let active: LeaveGuard | null = null
// The guard registered when allowNextUnload() was called. Only that guard's
// own beforeunload handler lets an unload pass with it, so once that guard is
// unmounted nothing can use it.
let unloadAllowedFor: LeaveGuard | null = null

/**
 * For a navigation the user has just confirmed through `confirmLeave()` that
 * ends in a full page load (for example logout): let the next `beforeunload`
 * of the page whose guard is registered now pass without the browser's own
 * prompt. The allowance belongs to that guard: any other guard, such as one
 * registered by a page opened while the logout request is still running,
 * still prompts. Returns a function that withdraws this allowance (not one
 * granted later), to be called when the navigation did not happen after all.
 */
export function allowNextUnload(): () => void {
  // Without unsaved edits there is no prompt to skip, and nothing would
  // consume the allowance.
  if (!active || !active.hasUnsaved()) return () => {}
  const granted = active
  unloadAllowedFor = granted
  return () => {
    if (unloadAllowedFor === granted) unloadAllowedFor = null
  }
}

export function confirmLeave(): boolean {
  if (!active || !active.hasUnsaved()) return true
  return window.confirm(active.message())
}

export function useLeaveGuard(guard: LeaveGuard): void {
  const guardRef = useRef(guard)
  guardRef.current = guard

  useEffect(() => {
    const handle: LeaveGuard = {
      hasUnsaved: () => guardRef.current.hasUnsaved(),
      message: () => guardRef.current.message(),
    }
    active = handle

    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      if (unloadAllowedFor === handle) {
        unloadAllowedFor = null
        return
      }
      if (!handle.hasUnsaved()) return
      e.preventDefault()
      e.returnValue = ""
    }

    const onClickCapture = (e: MouseEvent) => {
      if (!handle.hasUnsaved()) return
      if (e.defaultPrevented || e.button !== 0) return
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
      const anchor = (e.target as Element | null)?.closest?.(
        "a[href]"
      ) as HTMLAnchorElement | null
      if (!anchor) return
      if (anchor.target && anchor.target !== "_self") return
      if (anchor.hasAttribute("download")) return
      const url = new URL(anchor.href, window.location.href)
      // Cross-origin navigation is a full page load: beforeunload handles it.
      if (url.origin !== window.location.origin) return
      if (
        url.pathname === window.location.pathname &&
        url.search === window.location.search
      ) {
        return
      }
      if (!window.confirm(handle.message())) {
        e.preventDefault()
        e.stopPropagation()
      }
    }

    window.addEventListener("beforeunload", onBeforeUnload)
    document.addEventListener("click", onClickCapture, true)
    return () => {
      if (active === handle) active = null
      window.removeEventListener("beforeunload", onBeforeUnload)
      document.removeEventListener("click", onClickCapture, true)
    }
  }, [])
}
