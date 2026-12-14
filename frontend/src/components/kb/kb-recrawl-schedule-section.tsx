"use client"

import React, { useCallback, useEffect, useState } from "react"
import { Loader2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Select } from "@/components/ui/select"
import { apiRequest } from "@/lib/api-wrapper"
import { getApiUrl } from "@/lib/utils"
import { formatTime } from "@/lib/time-utils"
import { toast } from "@/components/ui/sonner"
import type { Translate } from "@/contexts/i18n-context"
import type { TranslationKey } from "@/i18n/translations"
import { readKnowledgeBaseErrorCode } from "@/lib/kb-ingest-feedback"

type Frequency = "off" | "daily" | "weekly"

const IN_PROGRESS_STATUSES = ["pending", "enqueued", "running"]

interface RecrawlLastRun {
  status?: string | null
  skipped?: boolean
  finished_at?: string | null
  error_message?: string | null
  blocked_by_site?: boolean
  pages_crawled?: number | null
}

type UnavailableReason = "dispatcher_disabled" | "background_jobs_disabled" | "queue_unavailable"

interface RecrawlSchedule {
  available: boolean
  /**
   * Which condition makes scheduled updates unavailable (an `UnavailableReason`);
   * absent from older servers, and possibly a code this page does not know
   * from a newer one.
   */
  unavailable_reason?: string | null
  source_available: boolean
  frequency: Frequency
  start_url: string | null
  max_pages: number | null
  source_finished_at: string | null
  next_run_at: string | null
  disabled_reason: string | null
  last_run: RecrawlLastRun | null
}

type LoadState =
  | { kind: "loading" }
  | { kind: "hidden" }
  | { kind: "error" }
  | { kind: "ready"; schedule: RecrawlSchedule }

/**
 * The message shown when saving fails.
 *
 * The two refusals the endpoint itself raises are shown in the page's own
 * language: 409 (no website import to replay) and 503 (turning on while
 * scheduled updates are unavailable, with `detail.code` saying why).
 * Any other failure shows its `detail` when that is a string.
 */
function saveErrorMessage(status: number, body: unknown, t: Translate): string {
  if (status === 409) return t("kb.recrawl.noSource")
  if (status === 503) return unavailableMessage(readKnowledgeBaseErrorCode(body), t)
  const detail = (body as { detail?: unknown } | null)?.detail
  return typeof detail === "string" && detail ? detail : t("kb.recrawl.saveFailed")
}

const UNAVAILABLE_MESSAGE_KEYS: Record<UnavailableReason, TranslationKey> = {
  dispatcher_disabled: "kb.recrawl.unavailableDispatcher",
  background_jobs_disabled: "kb.recrawl.unavailableBackgroundJobs",
  queue_unavailable: "kb.recrawl.unavailable",
}

/**
 * The notice for unavailable scheduled updates. A reason this page does not
 * know, or none (an older server), keeps the background-jobs wording.
 */
function unavailableMessage(reason: string | null | undefined, t: Translate): string {
  return reason && Object.hasOwn(UNAVAILABLE_MESSAGE_KEYS, reason)
    ? t(UNAVAILABLE_MESSAGE_KEYS[reason as UnavailableReason])
    : t("kb.recrawl.unavailable")
}

interface KbRecrawlScheduleSectionProps {
  collectionName: string
  t: Translate
}

export function KbRecrawlScheduleSection({ collectionName, t }: KbRecrawlScheduleSectionProps) {
  const [state, setState] = useState<LoadState>({ kind: "loading" })
  const [draft, setDraft] = useState<Frequency>("off")
  const [saving, setSaving] = useState(false)
  const [saveError, setSaveError] = useState<string | null>(null)

  const url = `${getApiUrl()}/api/kb/collections/${encodeURIComponent(collectionName)}/recrawl-schedule`

  const applySchedule = useCallback((schedule: RecrawlSchedule) => {
    setState({ kind: "ready", schedule })
    setDraft(schedule.frequency)
  }, [])

  useEffect(() => {
    let cancelled = false
    setState({ kind: "loading" })
    setSaveError(null)
    ;(async () => {
      try {
        const response = await apiRequest(url)
        if (cancelled) return
        if (response.status === 403) {
          setState({ kind: "hidden" })
          return
        }
        if (!response.ok) {
          setState({ kind: "error" })
          return
        }
        const body = (await response.json()) as RecrawlSchedule
        if (!cancelled) applySchedule(body)
      } catch {
        if (!cancelled) setState({ kind: "error" })
      }
    })()
    return () => {
      cancelled = true
    }
  }, [url, applySchedule])

  const handleSave = async () => {
    setSaving(true)
    setSaveError(null)
    try {
      const response = await apiRequest(url, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frequency: draft }),
      })
      const body = await response.json().catch(() => ({}))
      if (!response.ok) {
        setSaveError(saveErrorMessage(response.status, body, t))
        return
      }
      applySchedule(body as RecrawlSchedule)
      toast.success(t("kb.recrawl.saved"))
    } catch {
      setSaveError(t("kb.recrawl.saveFailed"))
    } finally {
      setSaving(false)
    }
  }

  if (state.kind === "hidden") return null

  const heading = <h3 className="text-lg font-semibold mb-4">{t("kb.recrawl.title")}</h3>

  if (state.kind === "loading") {
    return (
      <div className="mt-8" data-testid="kb-recrawl-section">
        {heading}
        <Loader2 className="h-4 w-4 animate-spin" />
      </div>
    )
  }

  if (state.kind === "error") {
    return (
      <div className="mt-8" data-testid="kb-recrawl-section">
        {heading}
        <p className="text-sm text-destructive">{t("kb.recrawl.loadFailed")}</p>
      </div>
    )
  }

  const { schedule } = state
  // While scheduled updates are unavailable the choice is the current frequency
  // or "off": a schedule that is already on can still be turned off.
  const selectable: Frequency[] = schedule.available
    ? ["off", "daily", "weekly"]
    : schedule.frequency === "off"
      ? ["off"]
      : ["off", schedule.frequency]
  const frequencyLabels: Record<Frequency, string> = {
    off: t("kb.recrawl.frequency.off"),
    daily: t("kb.recrawl.frequency.daily"),
    weekly: t("kb.recrawl.frequency.weekly"),
  }
  const options = selectable.map((value) => ({ value, label: frequencyLabels[value] }))
  const lastRun = schedule.last_run
  const disabledReasonText =
    schedule.disabled_reason === "lost_access"
      ? t("kb.recrawl.disabledReason.lost_access")
      : schedule.disabled_reason === "quota_exceeded"
        ? t("kb.recrawl.disabledReason.quota_exceeded")
        : null
  const sourceDate = formatTime(schedule.source_finished_at, "date")

  return (
    <div className="mt-8" data-testid="kb-recrawl-section">
      {heading}
      <div className="space-y-3">
        <div className="max-w-xs">
          <Label>{t("kb.recrawl.frequencyLabel")}</Label>
          <Select
            value={draft}
            onValueChange={(value) => setDraft(value as Frequency)}
            options={options}
            disabled={!schedule.source_available}
          />
        </div>

        {!schedule.available && (
          <p className="text-sm text-muted-foreground">
            {unavailableMessage(schedule.unavailable_reason, t)}
          </p>
        )}

        {!schedule.source_available ? (
          <p className="text-sm text-muted-foreground">{t("kb.recrawl.noSource")}</p>
        ) : (
          <div className="text-sm space-y-1">
            <p>
              {t("kb.recrawl.startUrl")}: <span className="break-all">{schedule.start_url}</span>
            </p>
            <p>
              {t("kb.recrawl.maxPages")}: {schedule.max_pages}
            </p>
            <p className="text-muted-foreground">
              {sourceDate
                ? t("kb.recrawl.sourceFrom", { date: sourceDate })
                : t("kb.recrawl.sourceLatest")}
            </p>
          </div>
        )}

        {/* While scheduled updates are unavailable the stored time is not a promise:
            with the dispatcher or background jobs off that run never happens, so the
            line is hidden for every reason. */}
        {schedule.available && schedule.source_available && schedule.frequency !== "off" && schedule.next_run_at && (
          <p className="text-sm">
            {t("kb.recrawl.nextRun")}: {formatTime(schedule.next_run_at, "datetime")}
          </p>
        )}

        {lastRun && (
          <p className="text-sm">
            {t("kb.recrawl.lastRun")}:{" "}
            {lastRun.skipped
              ? t("kb.recrawl.lastRunSkipped")
              : lastRun.status === "succeeded"
                ? lastRun.blocked_by_site
                  ? t("kb.recrawl.lastRunBlockedBySite", { count: lastRun.pages_crawled ?? 0 })
                  : t("kb.recrawl.lastRunSucceeded")
                : lastRun.status === "failed"
                  ? `${t("kb.recrawl.lastRunFailed")}${lastRun.error_message ? `: ${lastRun.error_message}` : ""}`
                  : lastRun.status === "cancelled"
                    ? t("kb.recrawl.lastRunCancelled")
                    : IN_PROGRESS_STATUSES.includes(lastRun.status ?? "")
                      ? t("kb.recrawl.lastRunInProgress")
                      : null}
            {lastRun.finished_at ? ` (${formatTime(lastRun.finished_at, "datetime")})` : ""}
          </p>
        )}

        {disabledReasonText && (
          <p className="text-sm text-destructive">{disabledReasonText}</p>
        )}

        {saveError && <p className="text-sm text-destructive">{saveError}</p>}

        <div>
          <Button
            onClick={handleSave}
            disabled={
              saving ||
              !schedule.source_available ||
              (!schedule.available && draft === schedule.frequency)
            }
          >
            {saving ? (
              <>
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                {t("kb.recrawl.saving")}
              </>
            ) : (
              t("kb.recrawl.save")
            )}
          </Button>
        </div>

        <ul className="list-disc list-inside text-xs text-muted-foreground space-y-1">
          <li>{t("kb.recrawl.noteReplay")}</li>
          <li>{t("kb.recrawl.noteSync")}</li>
        </ul>
      </div>
    </div>
  )
}
