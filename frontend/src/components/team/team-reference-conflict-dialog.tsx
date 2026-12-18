"use client"

import React from "react"
import { AlertTriangle, Info, Loader2 } from "lucide-react"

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
import { useI18n } from "@/contexts/i18n-context"
import { TeamAgentReferenceItem } from "@/components/team/team-agent-reference-item"
import type { TeamReferenceConflict } from "@/lib/team-reference-conflict"

export type TeamReferenceResourceKind = "connector" | "knowledge_base"

/**
 * "personal" words the dialog for making a resource personal again. "stop"
 * words it for a team admin who is stopping the team's sharing of a connector
 * somebody else shared.
 */
export type TeamReferenceDialogVariant = "personal" | "stop"

const STOP_PREFIX = "tools.mcp.sharing.stop."

interface TeamReferenceConflictDialogProps {
  conflict: TeamReferenceConflict | null
  resourceKind: TeamReferenceResourceKind
  resourceName: string
  variant?: TeamReferenceDialogVariant
  /** True while the request that removes the resource from the listed agents is in flight. */
  isSubmitting: boolean
  onOpenChange: (open: boolean) => void
  /** Receives the ids of the agents listed in the dialog at the time of the click. */
  onConfirmDetach: (agentIds: number[]) => void
}

export function TeamReferenceConflictDialog({
  conflict,
  resourceKind,
  resourceName,
  variant = "personal",
  isSubmitting,
  onOpenChange,
  onConfirmDetach,
}: TeamReferenceConflictDialogProps) {
  const { t } = useI18n()
  // A same-named team connector makes a bulk removal ambiguous, so the server
  // refuses it and the administrator has to rename one of them first.
  const hasSameName = (conflict?.sameNameConnectors.length ?? 0) > 0
  const canDetach = conflict !== null && !hasSameName
  const isStop = variant === "stop"

  const handleOpenChange = (open: boolean) => {
    if (!isSubmitting) onOpenChange(open)
  }

  const handleDetach = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault()
    if (!conflict || isSubmitting) return
    onConfirmDetach(conflict.references.map((reference) => reference.id))
  }

  return (
    <AlertDialog open={conflict !== null} onOpenChange={handleOpenChange}>
      <AlertDialogContent className="max-h-[85vh] overflow-y-auto sm:max-w-2xl">
        <AlertDialogHeader className="space-y-3">
          <div className="flex flex-col items-center gap-3 sm:flex-row">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-amber-500/15 text-amber-600 dark:text-amber-400">
              <AlertTriangle className="h-5 w-5" aria-hidden="true" />
            </div>
            {/* Not keyed on canDetach: the title stays on screen while the dialog
                closes, after the conflict is already cleared. */}
            <AlertDialogTitle>
              {t(hasSameName ? "teamReferences.title" : "teamReferences.detachTitle")}
            </AlertDialogTitle>
          </div>
          <AlertDialogDescription asChild>
            <div className="space-y-4 text-left">
              {conflict ? (
                <>
                  <p>
                    {t(
                      isStop
                        ? canDetach
                          ? `${STOP_PREFIX}detachBody`
                          : `${STOP_PREFIX}sameNameBody`
                        : canDetach
                          ? "teamReferences.detachDescription"
                          : "teamReferences.description",
                      { count: conflict.references.length, name: resourceName },
                    )}
                  </p>

                  {conflict.code === "team_agent_references_changed" ? (
                    <p
                      className="flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-amber-700 dark:text-amber-400"
                      role="note"
                    >
                      <Info className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                      <span>{t("teamReferences.changedNotice")}</span>
                    </p>
                  ) : null}

                  {conflict.references.length > 0 ? (
                    <ul
                      className="space-y-2"
                      aria-label={t("teamReferences.listLabel")}
                    >
                      {conflict.references.map((reference) => (
                        <TeamAgentReferenceItem
                          key={reference.id}
                          reference={reference}
                        />
                      ))}
                    </ul>
                  ) : null}

                  <p>{t("teamReferences.workforceNote")}</p>

                  {resourceKind === "knowledge_base" ? (
                    <p>{t("teamReferences.knowledgeBaseNote")}</p>
                  ) : null}

                  {isStop && canDetach ? <p>{t(`${STOP_PREFIX}keyNotice`)}</p> : null}

                  {conflict.sameNameConnectors.length > 0 ? (
                    <p
                      className="flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-amber-700 dark:text-amber-400"
                      role="note"
                    >
                      <Info className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                      <span>
                        {t(isStop ? `${STOP_PREFIX}sameNameNotice` : "teamReferences.sameNameNotice", {
                          names: conflict.sameNameConnectors
                            .map((connector) => connector.name)
                            .join(", "),
                        })}
                      </span>
                    </p>
                  ) : null}
                </>
              ) : null}
            </div>
          </AlertDialogDescription>
        </AlertDialogHeader>

        <AlertDialogFooter>
          <AlertDialogCancel disabled={isSubmitting}>
            {t("teamReferences.close")}
          </AlertDialogCancel>
          {canDetach ? (
            <AlertDialogAction
              onClick={handleDetach}
              disabled={isSubmitting}
              className="bg-destructive text-white hover:bg-destructive/90"
            >
              {isSubmitting ? (
                <Loader2 className="animate-spin" aria-hidden="true" />
              ) : null}
              {t(isStop ? `${STOP_PREFIX}detachAction` : "teamReferences.detachAndMakePersonal")}
            </AlertDialogAction>
          ) : null}
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
