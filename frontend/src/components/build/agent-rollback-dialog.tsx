"use client"

import React, { useEffect, useRef, useState } from "react"
import { Loader2 } from "lucide-react"

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog"
import { useI18n, type Translate } from "@/contexts/i18n-context"
import type { TranslationKey } from "@/i18n/translations"
import { apiRequest } from "@/lib/api-wrapper"
import { cn, getApiUrl } from "@/lib/utils"

import { fieldLabel, modelSlotLabel, type VersionedField } from "./agent-history-labels"

// The agent fields a workforce run's configuration fingerprint covers
// (`_fingerprint_agent_payload` in src/xagent/web/services/workforce_snapshot.py).
// When a rollback changes one of them, that workforce's sessions in progress
// are refused on their next turn and ask for a new session.
export const WORKFORCE_FINGERPRINT_FIELDS: readonly VersionedField[] = [
  "instructions",
  "execution_mode",
  "models",
  "knowledge_bases",
  "skills",
  "tool_categories",
]

interface KeptModel {
  slot: string
  reason: "missing" | "inactive" | string
  version_model_id: unknown
  version_model_name: string | null
  current_model_id: unknown
  current_model_name: string | null
}

interface RollbackProblem {
  code: string
  message: string
  items: unknown[]
}

export interface AgentRollbackPreview {
  version_no: number
  current_version_no: number
  changed_fields: string[]
  kept_models: KeptModel[]
  problems: RollbackProblem[]
  can_roll_back: boolean
}

// The text of each refusing check; an unknown code shows the server's message.
const PROBLEM_KEYS: Record<string, TranslationKey> = {
  knowledge_tool_disabled: "builds.editor.history.rollback.problems.knowledgeToolDisabled",
  knowledge_bases_not_visible: "builds.editor.history.rollback.problems.knowledgeBasesNotVisible",
  connectors_not_visible: "builds.editor.history.rollback.problems.connectorsNotVisible",
  connectors_not_shared: "builds.editor.history.rollback.problems.connectorsNotShared",
  knowledge_bases_not_shared: "builds.editor.history.rollback.problems.knowledgeBasesNotShared",
}

// Why the team cannot use a refused connector (`_relabel_unshared` in
// src/xagent/web/services/agent_management.py).
export const UNSHARED_REASON_KEYS: Record<string, TranslationKey> = {
  not_shared: "builds.editor.history.rollback.problems.reasons.notShared",
  disabled: "builds.editor.history.rollback.problems.reasons.disabled",
  unresolved: "builds.configForm.connectorNotShared.unresolved",
}

function itemName(item: unknown): string {
  if (item && typeof item === "object" && "name" in item) return String((item as { name: unknown }).name)
  return String(item)
}

function itemText(t: Translate, item: unknown): string {
  const name = itemName(item)
  if (!item || typeof item !== "object" || !("reason" in item)) return name
  const reason = String((item as { reason: unknown }).reason)
  if (!Object.hasOwn(UNSHARED_REASON_KEYS, reason)) return name
  return `${name} — ${t(UNSHARED_REASON_KEYS[reason])}`
}

export function problemText(t: Translate, problem: RollbackProblem): string {
  const key = PROBLEM_KEYS[problem.code]
  if (!key) return problem.message
  return t(key, { names: problem.items.map((item) => itemText(t, item)).join(", ") })
}

interface AgentRollbackDialogProps {
  agentId: string
  /** The version to restore; ``null`` keeps the dialog closed. */
  versionNo: number | null
  onClose: () => void
  /** Called after the server answered the rollback: recorded, or nothing to record because the content already equals that version (it changed after the preview). */
  onRolledBack: (versionNo: number) => void
  /** The rollback request is about to be sent. */
  onRollbackStarted?: () => void
  /** The request ended without a rollback (error, conflict, network). */
  onRollbackFailed?: () => void
  /** The editor holds unsaved edits that the reload after a rollback discards;
   * a chosen logo file and the host's settings draft are kept and not counted. */
  hasUnsavedChanges?: boolean
}

/**
 * Confirmation of a rollback. Opening it reads the preview; the dialog lists
 * the fields that would change, the model slots that keep their current
 * model, and every check that refuses the version. When the change touches a
 * field the workforce fingerprint covers, it also says that workforce
 * sessions in progress will ask for a new session. It cannot be confirmed
 * while the preview is loading, failed, lists a refusing check, or changes nothing.
 * A 409 on confirm (the agent changed since the preview) reloads the preview
 * and asks again; the confirm button then follows the new preview.
 */
export function AgentRollbackDialog({
  agentId,
  versionNo,
  onClose,
  onRolledBack,
  onRollbackStarted,
  onRollbackFailed,
  hasUnsavedChanges = false,
}: AgentRollbackDialogProps) {
  const { t } = useI18n()
  const [preview, setPreview] = useState<AgentRollbackPreview | null>(null)
  const [previewFailed, setPreviewFailed] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [failed, setFailed] = useState<string | null>(null)
  // The parent clears versionNo when the dialog closes, while the content
  // stays mounted for the closing animation; it keeps showing the version
  // the dialog was opened for.
  const shownVersionNo = useRef<number | null>(versionNo)
  if (versionNo !== null) shownVersionNo.current = versionNo
  const [previewRequest, setPreviewRequest] = useState(0)
  const [conflict, setConflict] = useState(false)

  useEffect(() => {
    if (versionNo === null) return
    let active = true
    setPreview(null)
    setPreviewFailed(false)
    setFailed(null)
    apiRequest(`${getApiUrl()}/api/agents/${agentId}/rollback-preview?version=${versionNo}`)
      .then(async (response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const body = (await response.json()) as AgentRollbackPreview
        if (active) setPreview(body)
      })
      .catch(() => {
        if (active) setPreviewFailed(true)
      })
    return () => {
      active = false
    }
  }, [agentId, versionNo, previewRequest])

  useEffect(() => {
    setConflict(false)
  }, [agentId, versionNo])

  const modelName = (id: unknown, name: string | null) =>
    name ?? t("builds.editor.history.rollback.unknownModel", { id: String(id) })

  const keptModelText = (kept: KeptModel, n: number) => {
    const inactive = kept.reason === "inactive"
    const slot = modelSlotLabel(t, kept.slot)
    const from = modelName(kept.version_model_id, kept.version_model_name)
    if (kept.current_model_id === null || kept.current_model_id === undefined) {
      return t(
        inactive
          ? "builds.editor.history.rollback.keptModelInactiveSlotEmpty"
          : "builds.editor.history.rollback.keptModelSlotEmpty",
        { slot, n, from },
      )
    }
    return t(inactive ? "builds.editor.history.rollback.keptModelInactive" : "builds.editor.history.rollback.keptModel", {
      slot,
      n,
      from,
      to: modelName(kept.current_model_id, kept.current_model_name),
    })
  }

  // A preview with no change leaves nothing to confirm: the server would
  // record nothing, and the reload after it would still discard unsaved edits.
  const previewAllowsRollback =
    !!preview && preview.can_roll_back && preview.changed_fields.length > 0

  const confirm = async () => {
    if (versionNo === null || !preview || !previewAllowsRollback) return
    setSubmitting(true)
    setFailed(null)
    setConflict(false)
    onRollbackStarted?.()
    let rolledBack = false
    try {
      const response = await apiRequest(`${getApiUrl()}/api/agents/${agentId}/rollback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ version_no: versionNo, base_version_no: preview.current_version_no }),
      })
      if (!response.ok) {
        const body = await response.json().catch(() => null)
        if (response.status === 409 && body?.detail?.code === "version_conflict") {
          setPreview(null)
          setConflict(true)
          setPreviewRequest((n) => n + 1)
          return
        }
        const problems: RollbackProblem[] | undefined = body?.detail?.problems
        if (Array.isArray(problems)) {
          setPreview({ ...preview, problems, can_roll_back: false })
        }
        setFailed(t("builds.editor.history.rollback.failed"))
        return
      }
      rolledBack = true
      onRolledBack(versionNo)
    } catch {
      setFailed(t("builds.editor.history.rollback.failed"))
    } finally {
      if (!rolledBack) onRollbackFailed?.()
      setSubmitting(false)
    }
  }

  const open = versionNo !== null
  const canConfirm = previewAllowsRollback && !submitting

  return (
    <AlertDialog
      open={open}
      onOpenChange={(next) => {
        if (!next && !submitting) onClose()
      }}
    >
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t("builds.editor.history.rollback.title", { n: shownVersionNo.current ?? 0 })}</AlertDialogTitle>
          <AlertDialogDescription>
            {t("builds.editor.history.rollback.description", { n: shownVersionNo.current ?? 0 })}
          </AlertDialogDescription>
        </AlertDialogHeader>

        <div className="space-y-3 text-sm" data-testid="rollback-preview">
          {conflict && preview && !previewFailed && <p className="text-destructive">{t("builds.editor.history.rollback.conflict")}</p>}
          {!preview && !previewFailed && (
            <p className="flex items-center gap-2 text-muted-foreground">
              <Loader2 className="h-4 w-4 animate-spin" />
              {t("builds.editor.history.rollback.loading")}
            </p>
          )}
          {previewFailed && <p className="text-destructive">{t("builds.editor.history.rollback.previewFailed")}</p>}
          {preview && (
            <>
              <p>
                {preview.changed_fields.length > 0
                  ? t("builds.editor.history.rollback.changes", {
                      fields: preview.changed_fields.map((field) => fieldLabel(t, field)).join(", "),
                    })
                  : t("builds.editor.history.rollback.noChanges")}
              </p>
              {preview.changed_fields.some((field) =>
                (WORKFORCE_FINGERPRINT_FIELDS as readonly string[]).includes(field),
              ) && (
                <p className="text-muted-foreground">{t("builds.editor.history.rollback.workforceNote")}</p>
              )}
              {preview.kept_models.map((kept) => (
                <p key={kept.slot} className="text-muted-foreground">
                  {keptModelText(kept, preview.version_no)}
                </p>
              ))}
              {preview.problems.length > 0 && (
                <div className="rounded-md border border-destructive/30 bg-destructive/5 px-3 py-2 text-destructive">
                  <p className="font-medium">{t("builds.editor.history.rollback.problemsTitle")}</p>
                  <ul className="list-disc pl-5">
                    {preview.problems.map((problem) => (
                      <li key={problem.code}>{problemText(t, problem)}</li>
                    ))}
                  </ul>
                </div>
              )}
            </>
          )}
          <p
            data-testid="rollback-unsaved-changes"
            data-emphasized={hasUnsavedChanges ? "true" : "false"}
            className={cn(
              hasUnsavedChanges
                ? "rounded-md border border-amber-300 bg-amber-50 px-3 py-2 font-medium text-amber-900 dark:border-amber-700 dark:bg-amber-950/40 dark:text-amber-200"
                : "text-xs text-muted-foreground",
            )}
          >
            {t("builds.editor.history.rollback.unsavedChanges")}
          </p>
          {failed && <p className="text-destructive">{failed}</p>}
        </div>

        <AlertDialogFooter>
          <AlertDialogCancel disabled={submitting}>{t("builds.editor.history.rollback.cancel")}</AlertDialogCancel>
          <AlertDialogAction
            disabled={!canConfirm}
            onClick={(event) => {
              event.preventDefault()
              void confirm()
            }}
          >
            {submitting && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
            {t("builds.editor.history.rollback.confirm")}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
