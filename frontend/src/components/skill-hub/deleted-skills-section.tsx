"use client"

import React, { useCallback, useState } from "react"
import { ChevronDown, ChevronRight, Loader2 } from "lucide-react"

import { actorLabel, sourceLabel, type RecordedActor } from "@/components/build/agent-history-labels"
import { usePagedList } from "@/components/build/use-paged-list"
import { Button } from "@/components/ui/button"
import { useAuth } from "@/contexts/auth-context"
import { useI18n } from "@/contexts/i18n-context"
import { apiRequest } from "@/lib/api-wrapper"
import { formatDisplayDate } from "@/lib/time-utils"
import { getApiUrl } from "@/lib/utils"

export const DELETED_SKILLS_PAGE_SIZE = 50

const DATE_FORMAT: Intl.DateTimeFormatOptions = { dateStyle: "medium", timeStyle: "short" }

export interface DeletedSkillRecord extends RecordedActor {
  id: number
  created_at: string
  target_name: string
}

const recordKey = (record: DeletedSkillRecord) => record.id

function DeletedSkillsList({ reloadKey }: { reloadKey?: number }) {
  const { t, locale } = useI18n()
  const { user } = useAuth()

  const loadPage = useCallback(async (page: number) => {
    const response = await apiRequest(
      `${getApiUrl()}/api/skill-hub/deleted-records?page=${page}&size=${DELETED_SKILLS_PAGE_SIZE}`,
    )
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    return { items: (await response.json()) as DeletedSkillRecord[], meta: null }
  }, [])
  const { items, loading, failed, hasMore, loadMore, retry } = usePagedList(
    loadPage,
    recordKey,
    DELETED_SKILLS_PAGE_SIZE,
    reloadKey,
  )

  return (
    <div className="space-y-3">
      {failed && (
        <div className="flex items-center gap-3 rounded-md border border-destructive/30 bg-destructive/5 px-3 py-2 text-sm text-destructive">
          <span>{t("skillHub.deleted.loadFailed")}</span>
          <Button size="sm" variant="outline" onClick={retry}>
            {t("skillHub.deleted.retry")}
          </Button>
        </div>
      )}

      {!failed && !loading && items.length === 0 && (
        <p className="rounded-md border border-dashed px-4 py-6 text-center text-sm text-muted-foreground">
          {t("skillHub.deleted.empty")}
        </p>
      )}

      {items.length > 0 && (
        <ul className="divide-y rounded-md border">
          {items.map((record) => (
            <li key={record.id} className="space-y-1 px-4 py-3">
              <div className="text-sm font-semibold">{record.target_name}</div>
              <div className="text-xs text-muted-foreground">
                {[
                  formatDisplayDate(record.created_at, locale, DATE_FORMAT),
                  actorLabel(t, record, user?.id),
                  sourceLabel(t, record),
                ]
                  .filter(Boolean)
                  .join(" · ")}
              </div>
            </li>
          ))}
        </ul>
      )}

      {loading && <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" />}

      {hasMore && !loading && !failed && (
        <Button size="sm" variant="outline" onClick={loadMore}>
          {t("skillHub.deleted.loadMore")}
        </Button>
      )}
    </div>
  )
}

/**
 * The caller's deleted personal skills, read when the section is opened. A
 * new ``reloadKey`` reads the list again.
 */
export function DeletedSkillsSection({ reloadKey }: { reloadKey?: number }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const Icon = open ? ChevronDown : ChevronRight

  return (
    <section className="mt-10 space-y-3">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
        className="flex items-center gap-1.5 text-sm font-semibold"
      >
        <Icon className="h-4 w-4" />
        {t("skillHub.deleted.title")}
      </button>
      {open && (
        <>
          <p className="text-xs text-muted-foreground">{t("skillHub.deleted.description")}</p>
          <DeletedSkillsList reloadKey={reloadKey} />
        </>
      )}
    </section>
  )
}
