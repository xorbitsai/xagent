"use client"

import { useCallback, useEffect, useRef, useState } from "react"

export interface LoadedPage<T, M> {
  items: T[]
  /** Page-level data that belongs to the same read, such as the current version. */
  meta: M
}

interface PagedList<T, M> {
  items: T[]
  /** ``meta`` of the newest accepted page; ``null`` until one is accepted. */
  meta: M | null
  loading: boolean
  failed: boolean
  hasMore: boolean
  loadMore: () => void
  /** Loads again the page whose read failed. */
  retry: () => void
}

/**
 * A list read page by page with "load more". Page 1 replaces the list; later
 * pages are appended without the items already shown, which reappear when a
 * new row is written between two page reads. A new ``reloadKey`` reads page 1
 * again. Each read gets a sequence number and only the newest read changes any
 * state (items, ``meta``, cursor, failure, loading); a read still in flight
 * when a newer one starts, or when the list unmounts, is discarded when it
 * completes.
 */
export function usePagedList<T, M = null>(
  loadPage: (page: number) => Promise<LoadedPage<T, M>>,
  keyOf: (item: T) => string | number,
  pageSize: number,
  reloadKey?: string | number,
): PagedList<T, M> {
  const [items, setItems] = useState<T[]>([])
  const [meta, setMeta] = useState<M | null>(null)
  const [page, setPage] = useState(0)
  const [hasMore, setHasMore] = useState(false)
  const [loading, setLoading] = useState(true)
  const [failedPage, setFailedPage] = useState<number | null>(null)
  const latestRead = useRef(0)

  const read = useCallback(
    async (nextPage: number) => {
      const seq = ++latestRead.current
      setLoading(true)
      setFailedPage(null)
      let result: LoadedPage<T, M>
      try {
        result = await loadPage(nextPage)
      } catch {
        if (seq !== latestRead.current) return
        setFailedPage(nextPage)
        setLoading(false)
        return
      }
      if (seq !== latestRead.current) return
      setItems((previous) => {
        if (nextPage === 1) return result.items
        const shown = new Set(previous.map(keyOf))
        return [...previous, ...result.items.filter((row) => !shown.has(keyOf(row)))]
      })
      setMeta(result.meta)
      setHasMore(result.items.length === pageSize)
      setPage(nextPage)
      setLoading(false)
    },
    [loadPage, keyOf, pageSize],
  )

  useEffect(() => {
    void read(1)
    return () => {
      latestRead.current += 1
    }
  }, [read, reloadKey])

  return {
    items,
    meta,
    loading,
    failed: failedPage !== null,
    hasMore,
    loadMore: () => void read(page + 1),
    retry: () => void read(failedPage ?? 1),
  }
}
