"use client"

import React, { useCallback, useEffect, useMemo, useState } from "react"
import { ArrowLeft, GitCompare, Loader2, RotateCcw } from "lucide-react"

import { Button } from "@/components/ui/button"
import { useAuth } from "@/contexts/auth-context"
import { useI18n } from "@/contexts/i18n-context"
import { apiRequest } from "@/lib/api-wrapper"
import { diffLines, fieldText, type LineDiff } from "@/lib/line-diff"
import { formatDisplayDate } from "@/lib/time-utils"
import { getApiUrl } from "@/lib/utils"

import {
  VERSIONED_FIELDS,
  actorLabel,
  fieldLabel,
  kindLabel,
  sourceLabel,
  type RecordedActor,
  type VersionedField,
} from "./agent-history-labels"
import { AgentRollbackDialog } from "./agent-rollback-dialog"
import { DiffLines } from "./diff-lines"
import { usePagedList } from "./use-paged-list"

export const VERSIONS_PAGE_SIZE = 50

export interface AgentVersionSummary extends RecordedActor {
  version_no: number
  kind: string
  created_at: string
  changed_fields: string[]
  /** The version a ``rollback`` version restored. */
  restored_from_version_no?: number | null
}

interface AgentVersionList {
  current_version_no: number
  items: AgentVersionSummary[]
}

export interface AgentVersionDetail extends AgentVersionSummary {
  content: Record<string, unknown>
  /** The server's canonical JSON text of each field; equal texts mean the same value. */
  canonical: Record<VersionedField, string>
}

const DATE_FORMAT: Intl.DateTimeFormatOptions = { dateStyle: "medium", timeStyle: "short" }

const versionKey = (item: AgentVersionSummary) => item.version_no

interface AgentHistoryPanelProps {
  agentId: string
  /** A new value reloads the list and clears the selection. */
  refreshKey?: string | number
  /** Whether the viewer may edit the agent, and so roll it back. */
  canEdit?: boolean
  /** Called after a rollback; the caller reloads the agent's detail. */
  onRolledBack?: () => void
  /** A rollback request is in flight / ended without rolling back. */
  onRollbackStarted?: () => void
  onRollbackFailed?: () => void
  /** The editor holds unsaved edits that the reload after a rollback discards. */
  hasUnsavedChanges?: boolean
}

/** Version history of an agent, with a two-version comparison and rollback. */
export function AgentHistoryPanel({
  agentId,
  refreshKey,
  canEdit = false,
  onRolledBack,
  onRollbackStarted,
  onRollbackFailed,
  hasUnsavedChanges = false,
}: AgentHistoryPanelProps) {
  const { t, locale } = useI18n()
  const { user } = useAuth()
  const [selected, setSelected] = useState<number[]>([])
  const [comparing, setComparing] = useState<[number, number] | null>(null)
  const [rollingBack, setRollingBack] = useState<number | null>(null)

  const loadPage = useCallback(
    async (page: number) => {
      const response = await apiRequest(
        `${getApiUrl()}/api/agents/${agentId}/versions?page=${page}&size=${VERSIONS_PAGE_SIZE}`,
      )
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      const body = (await response.json()) as AgentVersionList
      return { items: body.items, meta: body.current_version_no }
    },
    [agentId],
  )
  const { items, meta, loading, failed, hasMore, loadMore, retry } = usePagedList(
    loadPage,
    versionKey,
    VERSIONS_PAGE_SIZE,
    refreshKey,
  )
  const latest = meta ?? 0

  useEffect(() => {
    setSelected([])
    setComparing(null)
  }, [agentId, refreshKey])

  const toggle = (versionNo: number) => {
    setSelected((previous) => {
      if (previous.includes(versionNo)) return previous.filter((n) => n !== versionNo)
      // Keep the most recent pick when a third one is made.
      return [...previous.slice(-1), versionNo]
    })
  }

  if (comparing) {
    return (
      <AgentVersionCompare
        agentId={agentId}
        from={comparing[0]}
        to={comparing[1]}
        onClose={() => setComparing(null)}
      />
    )
  }

  return (
    <section className="space-y-4" aria-label={t("builds.editor.history.title")}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold">{t("builds.editor.history.title")}</h2>
          <p className="text-sm text-muted-foreground">{t("builds.editor.history.description")}</p>
        </div>
        {items.length > 1 && (
          <div className="flex items-center gap-2">
            <span className="text-xs text-muted-foreground">{t("builds.editor.history.selectHint")}</span>
            <Button
              size="sm"
              variant="outline"
              disabled={selected.length !== 2}
              onClick={() => {
                const [a, b] = [...selected].sort((x, y) => x - y)
                setComparing([a, b])
              }}
            >
              <GitCompare className="mr-1.5 h-3.5 w-3.5" />
              {t("builds.editor.history.compare")}
            </Button>
          </div>
        )}
      </div>

      {failed && (
        <LoadFailed
          message={t("builds.editor.history.loadFailed")}
          retryLabel={t("builds.editor.history.retry")}
          onRetry={retry}
        />
      )}

      {!failed && !loading && items.length === 0 && (
        <p className="rounded-md border border-dashed px-4 py-6 text-center text-sm text-muted-foreground">
          {t("builds.editor.history.empty")}
        </p>
      )}

      {items.length > 0 && (
        <ol className="divide-y rounded-md border">
          {items.map((item, index) => {
            const isOldest = !hasMore && index === items.length - 1
            return (
              <li key={item.version_no} className="flex items-start gap-3 px-4 py-3">
                {items.length > 1 && (
                  <input
                    type="checkbox"
                    className="mt-1 h-4 w-4"
                    aria-label={t("builds.editor.history.versionLabel", { n: item.version_no })}
                    checked={selected.includes(item.version_no)}
                    onChange={() => toggle(item.version_no)}
                  />
                )}
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="flex flex-wrap items-center gap-2 text-sm">
                    <span className="font-semibold">
                      {t("builds.editor.history.versionLabel", { n: item.version_no })}
                    </span>
                    {item.version_no === latest && (
                      <span className="rounded-full bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary">
                        {t("builds.editor.history.current")}
                      </span>
                    )}
                    <span className="text-muted-foreground">
                      {item.kind === "rollback" && item.restored_from_version_no
                        ? t("builds.editor.history.kinds.rollbackFrom", { n: item.restored_from_version_no })
                        : kindLabel(t, item.kind)}
                    </span>
                  </div>
                  <div className="text-xs text-muted-foreground">
                    {[
                      formatDisplayDate(item.created_at, locale, DATE_FORMAT),
                      actorLabel(t, item, user?.id),
                      sourceLabel(t, item),
                    ]
                      .filter(Boolean)
                      .join(" · ")}
                  </div>
                  <div className="text-xs">
                    {item.changed_fields.length > 0
                      ? t("builds.editor.history.changed", {
                          fields: item.changed_fields.map((field) => fieldLabel(t, field)).join(", "),
                        })
                      : isOldest
                        ? t("builds.editor.history.firstVersion")
                        : null}
                  </div>
                </div>
                {canEdit && item.version_no !== latest && (
                  <Button size="sm" variant="outline" onClick={() => setRollingBack(item.version_no)}>
                    <RotateCcw className="mr-1.5 h-3.5 w-3.5" />
                    {t("builds.editor.history.rollback.action")}
                  </Button>
                )}
              </li>
            )
          })}
        </ol>
      )}

      {loading && <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" />}

      {hasMore && !loading && !failed && (
        <Button size="sm" variant="outline" onClick={loadMore}>
          {t("builds.editor.history.loadMore")}
        </Button>
      )}

      <AgentRollbackDialog
        agentId={agentId}
        versionNo={rollingBack}
        hasUnsavedChanges={hasUnsavedChanges}
        onClose={() => setRollingBack(null)}
        onRollbackStarted={onRollbackStarted}
        onRollbackFailed={onRollbackFailed}
        onRolledBack={() => {
          setRollingBack(null)
          // The caller reloads the detail; its new current version reloads
          // this list.
          onRolledBack?.()
        }}
      />
    </section>
  )
}

export function LoadFailed({
  message,
  retryLabel,
  onRetry,
}: {
  message: string
  retryLabel: string
  onRetry: () => void
}) {
  return (
    <div className="flex items-center gap-3 rounded-md border border-destructive/30 bg-destructive/5 px-3 py-2 text-sm text-destructive">
      <span>{message}</span>
      <Button size="sm" variant="outline" onClick={onRetry}>
        {retryLabel}
      </Button>
    </div>
  )
}

interface AgentVersionCompareProps {
  agentId: string
  from: number
  to: number
  onClose: () => void
}

/**
 * Differences between two versions of an agent, field by field. A field
 * counts as changed when the server's ``canonical`` texts of the two versions
 * differ, the comparison a write uses to decide whether it records a version.
 * The difference shows the stored values, or the canonical texts when the
 * stored values read the same here.
 */
export function AgentVersionCompare({ agentId, from, to, onClose }: AgentVersionCompareProps) {
  const { t } = useI18n()
  const [versions, setVersions] = useState<[AgentVersionDetail, AgentVersionDetail] | null>(null)
  const [failed, setFailed] = useState(false)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let active = true
    setVersions(null)
    setFailed(false)
    const read = async (versionNo: number) => {
      const response = await apiRequest(`${getApiUrl()}/api/agents/${agentId}/versions/${versionNo}`)
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      return (await response.json()) as AgentVersionDetail
    }
    Promise.all([read(from), read(to)])
      .then(([older, newer]) => {
        if (active) setVersions([older, newer])
      })
      .catch(() => {
        if (active) setFailed(true)
      })
    return () => {
      active = false
    }
  }, [agentId, from, to, attempt])

  const fields = useMemo(() => {
    if (!versions) return []
    const [older, newer] = versions
    return VERSIONED_FIELDS.map((field) => {
      const changed = older.canonical[field] !== newer.canonical[field]
      let diff: LineDiff | null = null
      if (changed) {
        const before = fieldText(older.content[field])
        const after = fieldText(newer.content[field])
        // Stored values that read the same here (1 and 1.0 both arrive as the number 1)
        // are shown as the server's canonical texts, which tell them apart.
        diff = before === after
          ? diffLines(older.canonical[field], newer.canonical[field])
          : diffLines(before, after)
      }
      return { field, changed, diff }
    })
  }, [versions])
  const changed = fields.filter((item) => item.changed)

  return (
    <section className="space-y-4" aria-label={t("builds.editor.history.compareTitle", { from, to })}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-base font-semibold">{t("builds.editor.history.compareTitle", { from, to })}</h2>
        <Button size="sm" variant="outline" onClick={onClose}>
          <ArrowLeft className="mr-1.5 h-3.5 w-3.5" />
          {t("builds.editor.history.closeCompare")}
        </Button>
      </div>

      {failed && (
        <LoadFailed
          message={t("builds.editor.history.compareFailed")}
          retryLabel={t("builds.editor.history.retry")}
          onRetry={() => setAttempt((n) => n + 1)}
        />
      )}
      {!failed && !versions && <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" />}

      {versions && changed.length === 0 && (
        <p className="text-sm text-muted-foreground">{t("builds.editor.history.noDifferences")}</p>
      )}

      {changed.map(({ field, diff }) => (
        <div key={field} className="overflow-hidden rounded-md border">
          <div className="border-b bg-muted/50 px-3 py-1.5 text-sm font-medium">{fieldLabel(t, field)}</div>
          {diff?.replacedWhole && (
            <p className="border-b px-3 py-1.5 text-xs text-muted-foreground">
              {t("builds.editor.history.replacedWhole")}
            </p>
          )}
          <DiffLines diff={diff} emptyLabel={t("builds.editor.history.emptyValue")} />
        </div>
      ))}

      {versions && changed.length > 0 && changed.length < fields.length && (
        <p className="text-xs text-muted-foreground">
          {t("builds.editor.history.unchangedFields", {
            fields: fields
              .filter((item) => !item.changed)
              .map((item) => fieldLabel(t, item.field))
              .join(", "),
          })}
        </p>
      )}
    </section>
  )
}
