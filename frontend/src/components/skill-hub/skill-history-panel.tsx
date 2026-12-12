"use client"

import React, { useCallback, useEffect, useMemo, useState } from "react"
import { ArrowLeft, GitCompare, Loader2, RotateCcw } from "lucide-react"

import { actorLabel, sourceLabel, type RecordedActor } from "@/components/build/agent-history-labels"
import { DiffLines } from "@/components/build/diff-lines"
import { usePagedList } from "@/components/build/use-paged-list"
import { Button } from "@/components/ui/button"
import { ConfirmDialog } from "@/components/ui/confirm-dialog"
import { useAuth } from "@/contexts/auth-context"
import { useI18n, type Translate } from "@/contexts/i18n-context"
import type { TranslationKey } from "@/i18n/translations"
import { apiRequest } from "@/lib/api-wrapper"
import { diffLines, type LineDiff } from "@/lib/line-diff"
import { formatDisplayDate } from "@/lib/time-utils"
import { cn, getApiUrl } from "@/lib/utils"

export const SKILL_VERSIONS_PAGE_SIZE = 50

export interface SkillChangedFiles {
  added: string[]
  removed: string[]
  modified: string[]
}

export interface SkillVersionSummary extends RecordedActor {
  version_no: number
  kind: string
  created_at: string
  changed_files: SkillChangedFiles
}

interface SkillVersionList {
  current_version_no: number
  items: SkillVersionSummary[]
}

export interface SkillVersionFile {
  path: string
  size_bytes: number
  sha256: string
  /** The file's text; ``null`` when it is not UTF-8. */
  content: string | null
}

export interface SkillVersionDetail extends SkillVersionSummary {
  files: SkillVersionFile[]
}

interface SkillRestoreResult {
  version_no: number
  restored_from: number
  /** Whether a restore version was recorded; false when the files already matched. */
  restored: boolean
}

class HttpError extends Error {
  constructor(readonly status: number) {
    super(`HTTP ${status}`)
  }
}

const DATE_FORMAT: Intl.DateTimeFormatOptions = { dateStyle: "medium", timeStyle: "short" }

const KIND_KEYS: Record<string, TranslationKey> = {
  create: "skillHub.history.kinds.create",
  initial: "skillHub.history.kinds.initial",
  save: "skillHub.history.kinds.save",
  untracked: "skillHub.history.kinds.untracked",
  import: "skillHub.history.kinds.import",
  restore: "skillHub.history.kinds.restore",
}

export function skillKindLabel(t: Translate, kind: string): string {
  const key = KIND_KEYS[kind]
  return key ? t(key) : kind
}

function versionsUrl(name: string, suffix = ""): string {
  return `${getApiUrl()}/api/skill-hub/installed/${encodeURIComponent(name)}${suffix}`
}

const versionKey = (item: SkillVersionSummary) => item.version_no

interface SkillHistoryPanelProps {
  name: string
  /** Called with the skill's version number after a restore. */
  onRestored?: (versionNo: number) => void
}

/** Version history of a skill, with a two-version comparison and restore. */
export function SkillHistoryPanel({ name, onRestored }: SkillHistoryPanelProps) {
  const { t, locale } = useI18n()
  const { user } = useAuth()
  const [selected, setSelected] = useState<number[]>([])
  const [comparing, setComparing] = useState<[number, number] | null>(null)
  const [restoreTarget, setRestoreTarget] = useState<number | null>(null)
  const [restoring, setRestoring] = useState(false)
  const [notice, setNotice] = useState<{ error: boolean; text: string } | null>(null)
  const [reloadKey, setReloadKey] = useState(0)

  const loadPage = useCallback(
    async (page: number) => {
      const response = await apiRequest(
        `${versionsUrl(name, "/versions")}?page=${page}&size=${SKILL_VERSIONS_PAGE_SIZE}`,
      )
      if (response.status === 404) {
        return { items: [], meta: { unavailable: true, latest: 0 } }
      }
      if (!response.ok) throw new HttpError(response.status)
      const body = (await response.json()) as SkillVersionList
      return {
        items: body.items,
        meta: { unavailable: false, latest: body.current_version_no },
      }
    },
    [name],
  )
  const { items, meta, loading, failed, hasMore, loadMore, retry } = usePagedList(
    loadPage,
    versionKey,
    SKILL_VERSIONS_PAGE_SIZE,
    reloadKey,
  )
  const unavailable = meta?.unavailable ?? false
  const latest = meta?.latest ?? 0

  useEffect(() => {
    setSelected([])
    setComparing(null)
  }, [name, reloadKey])

  const toggle = (versionNo: number) => {
    setSelected((previous) => {
      if (previous.includes(versionNo)) return previous.filter((n) => n !== versionNo)
      // Keep the most recent pick when a third one is made.
      return [...previous.slice(-1), versionNo]
    })
  }

  const performRestore = async () => {
    if (restoreTarget === null) return
    setRestoring(true)
    setNotice(null)
    try {
      const response = await apiRequest(versionsUrl(name, "/restore"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ version_no: restoreTarget }),
      })
      if (!response.ok) {
        const body = await response.json().catch(() => ({}))
        const detail = typeof body?.detail === "string" ? body.detail : `HTTP ${response.status}`
        setNotice({ error: true, text: t("skillHub.history.restoreFailed", { error: detail }) })
        return
      }
      const result = (await response.json()) as SkillRestoreResult
      setNotice({
        error: false,
        text: result.restored
          ? t("skillHub.history.restored", { from: result.restored_from, to: result.version_no })
          : t("skillHub.history.restoreUnchanged", { n: result.restored_from }),
      })
      setReloadKey((n) => n + 1)
      onRestored?.(result.version_no)
    } catch {
      setNotice({ error: true, text: t("skillHub.history.restoreFailed", { error: t("skillHub.history.networkError") }) })
    } finally {
      setRestoring(false)
      setRestoreTarget(null)
    }
  }

  if (comparing) {
    return (
      <SkillVersionCompare
        name={name}
        from={comparing[0]}
        to={comparing[1]}
        onClose={() => setComparing(null)}
      />
    )
  }

  return (
    <section className="space-y-4" aria-label={t("skillHub.history.title")}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold">{t("skillHub.history.title")}</h2>
          <p className="text-sm text-muted-foreground">{t("skillHub.history.description")}</p>
        </div>
        {items.length > 1 && (
          <div className="flex items-center gap-2">
            <span className="text-xs text-muted-foreground">{t("skillHub.history.selectHint")}</span>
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
              {t("skillHub.history.compare")}
            </Button>
          </div>
        )}
      </div>

      {notice && (
        <p
          role="status"
          className={cn(
            "rounded-md border px-3 py-2 text-sm",
            notice.error ? "border-destructive/30 bg-destructive/5 text-destructive" : "bg-muted/40",
          )}
        >
          {notice.text}
        </p>
      )}

      {failed && (
        <div className="flex items-center gap-3 rounded-md border border-destructive/30 bg-destructive/5 px-3 py-2 text-sm text-destructive">
          <span>{t("skillHub.history.loadFailed")}</span>
          <Button size="sm" variant="outline" onClick={retry}>
            {t("skillHub.history.retry")}
          </Button>
        </div>
      )}

      {!failed && !loading && items.length === 0 && (
        <p className="rounded-md border border-dashed px-4 py-6 text-center text-sm text-muted-foreground">
          {unavailable ? t("skillHub.history.unavailable") : t("skillHub.history.empty")}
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
                    aria-label={t("skillHub.history.versionLabel", { n: item.version_no })}
                    checked={selected.includes(item.version_no)}
                    onChange={() => toggle(item.version_no)}
                  />
                )}
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="flex flex-wrap items-center gap-2 text-sm">
                    <span className="font-semibold">
                      {t("skillHub.history.versionLabel", { n: item.version_no })}
                    </span>
                    {item.version_no === latest && (
                      <span className="rounded-full bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary">
                        {t("skillHub.history.current")}
                      </span>
                    )}
                    <span className="text-muted-foreground">{skillKindLabel(t, item.kind)}</span>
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
                  <ChangedFiles changes={item.changed_files} isOldest={isOldest} />
                </div>
                {/* The current version is not offered: its files are normally the
                    skill's files already. */}
                {item.version_no !== latest && (
                  <Button
                    size="sm"
                    variant="outline"
                    aria-label={t("skillHub.history.restoreTitle", { n: item.version_no })}
                    disabled={restoring}
                    onClick={() => setRestoreTarget(item.version_no)}
                  >
                    <RotateCcw className="mr-1.5 h-3.5 w-3.5" />
                    {t("skillHub.history.restore")}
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
          {t("skillHub.history.loadMore")}
        </Button>
      )}

      <ConfirmDialog
        isOpen={restoreTarget !== null}
        onOpenChange={(open) => {
          if (!open && !restoring) setRestoreTarget(null)
        }}
        onConfirm={performRestore}
        title={t("skillHub.history.restoreTitle", { n: restoreTarget ?? 0 })}
        description={t("skillHub.history.restoreDescription", { n: restoreTarget ?? 0, name })}
        confirmText={t("skillHub.history.restore")}
        isLoading={restoring}
      />
    </section>
  )
}

function ChangedFiles({ changes, isOldest }: { changes: SkillChangedFiles; isOldest: boolean }) {
  const { t } = useI18n()
  const groups: Array<[TranslationKey, string[]]> = [
    ["skillHub.history.changedAdded", changes.added],
    ["skillHub.history.changedRemoved", changes.removed],
    ["skillHub.history.changedModified", changes.modified],
  ]
  const present = groups.filter(([, paths]) => paths.length > 0)
  if (present.length === 0) {
    return isOldest ? <div className="text-xs">{t("skillHub.history.firstVersion")}</div> : null
  }
  return (
    <div className="space-y-0.5 text-xs">
      {present.map(([key, paths]) => (
        <div key={key}>{t(key, { paths: paths.join(", ") })}</div>
      ))}
    </div>
  )
}

type FileStatus = "added" | "removed" | "modified"

interface FileComparison {
  path: string
  status: FileStatus
  /** ``null`` when either side is not text. */
  diff: LineDiff | null
}

/** The files that differ between two versions, by path, in path order. */
export function compareVersionFiles(older: SkillVersionFile[], newer: SkillVersionFile[]): FileComparison[] {
  const before = new Map(older.map((file) => [file.path, file]))
  const after = new Map(newer.map((file) => [file.path, file]))
  const paths = [...new Set([...before.keys(), ...after.keys()])].sort()
  const result: FileComparison[] = []
  for (const path of paths) {
    const a = before.get(path)
    const b = after.get(path)
    if (a && b && a.sha256 === b.sha256) continue
    const status: FileStatus = !a ? "added" : !b ? "removed" : "modified"
    const textBefore = a ? a.content : ""
    const textAfter = b ? b.content : ""
    const diff = textBefore === null || textAfter === null ? null : diffLines(textBefore, textAfter)
    result.push({ path, status, diff })
  }
  return result
}

const STATUS_KEYS: Record<FileStatus, TranslationKey> = {
  added: "skillHub.history.fileAdded",
  removed: "skillHub.history.fileRemoved",
  modified: "skillHub.history.fileModified",
}

interface SkillVersionCompareProps {
  name: string
  from: number
  to: number
  onClose: () => void
}

/** Differences between two versions of a skill, file by file. */
export function SkillVersionCompare({ name, from, to, onClose }: SkillVersionCompareProps) {
  const { t } = useI18n()
  const [versions, setVersions] = useState<[SkillVersionDetail, SkillVersionDetail] | null>(null)
  const [failed, setFailed] = useState(false)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let active = true
    setVersions(null)
    setFailed(false)
    const read = async (versionNo: number) => {
      const response = await apiRequest(versionsUrl(name, `/versions/${versionNo}`))
      if (!response.ok) throw new HttpError(response.status)
      return (await response.json()) as SkillVersionDetail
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
  }, [name, from, to, attempt])

  const files = useMemo(
    () => (versions ? compareVersionFiles(versions[0].files, versions[1].files) : []),
    [versions],
  )

  return (
    <section className="space-y-4" aria-label={t("skillHub.history.compareTitle", { from, to })}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-base font-semibold">{t("skillHub.history.compareTitle", { from, to })}</h2>
        <Button size="sm" variant="outline" onClick={onClose}>
          <ArrowLeft className="mr-1.5 h-3.5 w-3.5" />
          {t("skillHub.history.closeCompare")}
        </Button>
      </div>

      {failed && (
        <div className="flex items-center gap-3 rounded-md border border-destructive/30 bg-destructive/5 px-3 py-2 text-sm text-destructive">
          <span>{t("skillHub.history.compareFailed")}</span>
          <Button size="sm" variant="outline" onClick={() => setAttempt((n) => n + 1)}>
            {t("skillHub.history.retry")}
          </Button>
        </div>
      )}
      {!failed && !versions && <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" />}

      {versions && files.length === 0 && (
        <p className="text-sm text-muted-foreground">{t("skillHub.history.noDifferences")}</p>
      )}

      {files.map(({ path, status, diff }) => (
        <div key={path} className="overflow-hidden rounded-md border" data-file={path}>
          <div className="flex items-center gap-2 border-b bg-muted/50 px-3 py-1.5 text-sm">
            <span className="font-medium">{path}</span>
            <span className="text-xs text-muted-foreground">{t(STATUS_KEYS[status])}</span>
          </div>
          {diff === null ? (
            <p className="px-3 py-2 text-xs text-muted-foreground">{t("skillHub.history.binaryFile")}</p>
          ) : (
            <>
              {diff.replacedWhole && (
                <p className="border-b px-3 py-1.5 text-xs text-muted-foreground">
                  {t("skillHub.history.replacedWhole")}
                </p>
              )}
              <DiffLines
                diff={diff}
                emptyLabel={t("skillHub.history.emptyFile")}
                maxLines={MAX_RENDERED_DIFF_LINES}
                hiddenLabel={(shown, hidden) => t("skillHub.history.linesHidden", { shown, hidden })}
              />
            </>
          )}
        </div>
      ))}
    </section>
  )
}

// Lines of one file's difference rendered at most; a whole replacement of a
// large file would otherwise put one element per line on the page.
export const MAX_RENDERED_DIFF_LINES = 2000
