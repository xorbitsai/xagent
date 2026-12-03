import { toast } from '@/components/ui/sonner'

import type { FileAccessPolicy } from '@/contexts/file-access-context'

/**
 * Open a blank tab synchronously (inside the click handler, so the later
 * async navigation isn't blocked as a popup) and send it to ``resolve()``'s
 * URL once that settles. Severs ``window.opener`` (the reverse-tabnabbing
 * risk rel="noreferrer" normally guards against on a static
 * <a target="_blank">) while keeping our own reference to redirect it --
 * window.open's own "noopener" feature string would null out that
 * reference too.
 */
export function openResolvedUrlInNewTab(resolve: () => Promise<string>): void {
  const tab = window.open('about:blank', '_blank')
  if (!tab) {
    // Popup blocked (or a webview that refuses window.open): there is no
    // tab left to redirect once resolve settles, so say so rather than
    // resolving a URL nothing will ever navigate to.
    toast.error('Unable to open in a new tab. Check your browser’s pop-up blocker.')
    return
  }
  tab.opener = null
  void resolve().then((url) => {
    if (!tab.closed) tab.location.href = url
  })
}

/**
 * Give a policy-built file URL to a plain browser navigation. Under a policy
 * whose URLs need a header the browser cannot send (the public widget/share
 * policy, for share/widget task files), add a short-lived file ticket;
 * otherwise, or if that fails, return the URL unchanged.
 */
export async function authorizeForNavigation(
  fileAccess: FileAccessPolicy,
  url: string
): Promise<string> {
  if (!fileAccess.authorizeBrowserUrl) return url
  try {
    return await fileAccess.authorizeBrowserUrl(url)
  } catch {
    return url
  }
}
