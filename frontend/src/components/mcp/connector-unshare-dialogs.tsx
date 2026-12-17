"use client"

import React, { useState } from "react"
import { AlertTriangle, Loader2 } from "lucide-react"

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
import type { TranslationKey } from "@/i18n/translations"

interface ConnectorUnshareDialogProps {
  /** The connector the confirmation is for; null keeps the dialog closed. */
  connectorName: string | null
  /** True while the request sent from this dialog is in flight. */
  isSubmitting: boolean
  onCancel: () => void
  onConfirm: () => void
}

interface ConfirmDialogProps extends ConnectorUnshareDialogProps {
  titleKey: TranslationKey
  actionKey: TranslationKey
  descriptionKeys: TranslationKey[]
}

function ConfirmDialog({
  connectorName,
  isSubmitting,
  onCancel,
  onConfirm,
  titleKey,
  actionKey,
  descriptionKeys,
}: ConfirmDialogProps) {
  const { t } = useI18n()
  // The last connector shown keeps naming the dialog while it fades out, after
  // connectorName has already gone back to null.
  const [lastName, setLastName] = useState("")
  if (connectorName !== null && connectorName !== lastName) setLastName(connectorName)
  const name = connectorName ?? lastName

  const handleConfirm = (event: React.MouseEvent<HTMLButtonElement>) => {
    // The caller decides from the response whether this dialog stays open.
    event.preventDefault()
    if (connectorName === null || isSubmitting) return
    onConfirm()
  }

  return (
    <AlertDialog
      open={connectorName !== null}
      onOpenChange={(open) => {
        if (!open && !isSubmitting) onCancel()
      }}
    >
      <AlertDialogContent>
        <AlertDialogHeader className="space-y-3">
          <div className="flex flex-col items-center gap-3 sm:flex-row">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-amber-500/15 text-amber-600 dark:text-amber-400">
              <AlertTriangle className="h-5 w-5" aria-hidden="true" />
            </div>
            <AlertDialogTitle>{t(titleKey, { name })}</AlertDialogTitle>
          </div>
          <AlertDialogDescription asChild>
            <div className="space-y-3 text-left">
              {descriptionKeys.map((key) => (
                <p key={key}>{t(key, { name })}</p>
              ))}
            </div>
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel disabled={isSubmitting}>{t("common.cancel")}</AlertDialogCancel>
          <AlertDialogAction
            onClick={handleConfirm}
            disabled={isSubmitting}
            className="bg-destructive text-white hover:bg-destructive/90"
          >
            {isSubmitting ? <Loader2 className="animate-spin" aria-hidden="true" /> : null}
            {t(actionKey)}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}

/** Asks a team admin to confirm stopping the team's sharing of a connector. */
export function StopSharingDialog(props: ConnectorUnshareDialogProps) {
  return (
    <ConfirmDialog
      {...props}
      titleKey="tools.mcp.sharing.stop.title"
      actionKey="tools.mcp.sharing.stop.action"
      descriptionKeys={[
        "tools.mcp.sharing.stop.body",
        "tools.mcp.sharing.stop.keyNotice",
        "tools.mcp.sharing.stop.signInNotice",
      ]}
    />
  )
}

/**
 * Asks for the second confirmation when stopping the sharing would also delete
 * the connector, because nobody else holds it.
 */
export function DeleteWithUnshareDialog(props: ConnectorUnshareDialogProps) {
  return (
    <ConfirmDialog
      {...props}
      titleKey="tools.mcp.sharing.stop.deleteTitle"
      actionKey="tools.mcp.sharing.stop.deleteAction"
      descriptionKeys={["tools.mcp.sharing.stop.deleteBody"]}
    />
  )
}
