"use client"

import React from "react"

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

interface AgentSaveConflictDialogProps {
  open: boolean
  /** The agent's newest version number, when the server said which. */
  versionNo: number | null
  /** Close the notice; the form and the base version stay as they are. */
  onKeepEditing: () => void
  /** Read the agent again; the caller asks before discarding edits. */
  onReload: () => void
}

/**
 * Shown when Update was refused because the agent changed after the page
 * loaded it (another tab, another person, the system). The user's edits are
 * untouched; the two ways out are to keep editing (the next Update is usually
 * refused again) or to reload the latest content.
 */
export function AgentSaveConflictDialog({
  open,
  versionNo,
  onKeepEditing,
  onReload,
}: AgentSaveConflictDialogProps) {
  const { t } = useI18n()
  return (
    <AlertDialog
      open={open}
      onOpenChange={(next) => {
        if (!next) onKeepEditing()
      }}
    >
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t("builds.editor.conflict.title")}</AlertDialogTitle>
          <AlertDialogDescription>
            {versionNo !== null
              ? t("builds.editor.conflict.description", { n: versionNo })
              : t("builds.editor.conflict.descriptionNoNumber")}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>{t("builds.editor.conflict.keepEditing")}</AlertDialogCancel>
          <AlertDialogAction
            onClick={(event) => {
              // Keep the notice up while the user is still deciding.
              event.preventDefault()
              onReload()
            }}
          >
            {t("builds.editor.conflict.reload")}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
