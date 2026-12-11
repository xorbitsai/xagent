"use client"

import React, { useCallback } from "react"
import { Loader2 } from "lucide-react"

import { Button } from "@/components/ui/button"
import { useAuth } from "@/contexts/auth-context"
import { useI18n } from "@/contexts/i18n-context"
import { apiRequest } from "@/lib/api-wrapper"
import { formatDisplayDate } from "@/lib/time-utils"
import { getApiUrl } from "@/lib/utils"

import { actionLabel, actorLabel, fieldLabel, sourceLabel, type RecordedActor } from "./agent-history-labels"
import { LoadFailed } from "./agent-history-panel"
import { usePagedList } from "./use-paged-list"

export const OPERATIONS_PAGE_SIZE = 50

export interface AgentOperation extends RecordedActor {
  id: number
  created_at: string
  action: string
  target_name: string
  previous_name: string | null
  version_no: number | null
  changed_fields: string[] | null
}

const DATE_FORMAT: Intl.DateTimeFormatOptions = { dateStyle: "medium", timeStyle: "short" }

interface AgentActivityPanelProps {
  agentId: string
  /** Changes after every successful write to the agent from the builder page; a new value reloads the list. */
  refreshKey?: string | number
}

const operationKey = (item: AgentOperation) => item.id

/** The operations recorded for an agent, newest first. */
export function AgentActivityPanel({ agentId, refreshKey }: AgentActivityPanelProps) {
  const { t, locale } = useI18n()
  const { user } = useAuth()

  const loadPage = useCallback(
    async (page: number) => {
      const response = await apiRequest(
        `${getApiUrl()}/api/agents/${agentId}/operations?page=${page}&size=${OPERATIONS_PAGE_SIZE}`,
      )
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      return { items: (await response.json()) as AgentOperation[], meta: null }
    },
    [agentId],
  )
  const { items, loading, failed, hasMore, loadMore, retry } = usePagedList(
    loadPage,
    operationKey,
    OPERATIONS_PAGE_SIZE,
    refreshKey,
  )

  return (
    <section className="space-y-4" aria-label={t("builds.editor.activity.title")}>
      <div>
        <h2 className="text-base font-semibold">{t("builds.editor.activity.title")}</h2>
        <p className="text-sm text-muted-foreground">{t("builds.editor.activity.description")}</p>
      </div>

      {failed && (
        <LoadFailed
          message={t("builds.editor.activity.loadFailed")}
          retryLabel={t("builds.editor.history.retry")}
          onRetry={retry}
        />
      )}

      {!failed && !loading && items.length === 0 && (
        <p className="rounded-md border border-dashed px-4 py-6 text-center text-sm text-muted-foreground">
          {t("builds.editor.activity.empty")}
        </p>
      )}

      {items.length > 0 && (
        <ol className="divide-y rounded-md border">
          {items.map((item) => (
            <li key={item.id} className="space-y-1 px-4 py-3">
              <div className="flex flex-wrap items-center gap-2 text-sm">
                <span className="font-medium">{actionLabel(t, item.action)}</span>
                {item.version_no !== null && (
                  <span className="text-muted-foreground">
                    {t("builds.editor.history.versionLabel", { n: item.version_no })}
                  </span>
                )}
              </div>
              {item.action === "rename" && item.previous_name && (
                <div className="text-xs">
                  {t("builds.editor.activity.renamed", { from: item.previous_name, to: item.target_name })}
                </div>
              )}
              {item.changed_fields && item.changed_fields.length > 0 && (
                <div className="text-xs">
                  {t("builds.editor.history.changed", {
                    fields: item.changed_fields.map((field) => fieldLabel(t, field)).join(", "),
                  })}
                </div>
              )}
              <div className="text-xs text-muted-foreground">
                {[
                  formatDisplayDate(item.created_at, locale, DATE_FORMAT),
                  actorLabel(t, item, user?.id),
                  sourceLabel(t, item),
                ]
                  .filter(Boolean)
                  .join(" · ")}
              </div>
            </li>
          ))}
        </ol>
      )}

      {loading && <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" />}

      {hasMore && !loading && !failed && (
        <Button size="sm" variant="outline" onClick={loadMore}>
          {t("builds.editor.history.loadMore")}
        </Button>
      )}
    </section>
  )
}
