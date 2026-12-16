"use client"

import React, { useEffect, useState } from "react"

import { TeamAgentReferenceItem } from "@/components/team/team-agent-reference-item"
import { useI18n } from "@/contexts/i18n-context"
import {
  fetchConnectorUsage,
  fetchKnowledgeBaseUsage,
  type TeamResourceUsage as Usage,
} from "@/lib/team-resource-usage"

export type TeamResourceUsageSource =
  | { kind: "connector"; connectorType: string; connectorId: number }
  | { kind: "knowledge_base"; collectionName: string }

type LoadState =
  | { status: "loading" }
  | { status: "failed" }
  | { status: "ready"; usage: Usage }

/**
 * Lists the team agents that use a resource already shared with the team.
 *
 * It requests on mount and never renders for a personal resource: the caller
 * mounts it only for a viewer in a team and a resource shared with that team.
 * Mount it with a `key` that identifies the resource so a different resource
 * starts from the loading state. A failed request shows an unavailable notice,
 * never an empty list.
 */
export function TeamResourceUsage({
  source,
}: {
  source: TeamResourceUsageSource
}) {
  const { t } = useI18n()
  const [state, setState] = useState<LoadState>({ status: "loading" })

  const connectorType =
    source.kind === "connector" ? source.connectorType : null
  const connectorId = source.kind === "connector" ? source.connectorId : null
  const collectionName =
    source.kind === "knowledge_base" ? source.collectionName : null

  useEffect(() => {
    let cancelled = false
    const request =
      connectorType !== null && connectorId !== null
        ? fetchConnectorUsage(connectorType, connectorId)
        : fetchKnowledgeBaseUsage(collectionName ?? "")
    void request.then((result) => {
      if (cancelled) return
      setState(
        result.ok
          ? { status: "ready", usage: result.usage }
          : { status: "failed" },
      )
    })
    return () => {
      cancelled = true
    }
  }, [connectorType, connectorId, collectionName])

  let body: React.ReactNode
  if (state.status === "loading") {
    body = (
      <p className="text-sm text-muted-foreground" role="status">
        {t("teamReferences.usage.loading")}
      </p>
    )
  } else if (state.status === "failed") {
    body = (
      <p className="text-sm text-muted-foreground" role="status">
        {t("teamReferences.usage.unavailable")}
      </p>
    )
  } else {
    const { references, hasHiddenReferences } = state.usage
    body = (
      <>
        {references.length > 0 ? (
          <p className="text-sm font-medium">
            {t("teamReferences.usage.title", { count: references.length })}
          </p>
        ) : !hasHiddenReferences ? (
          <p className="text-sm font-medium">{t("teamReferences.usage.none")}</p>
        ) : null}
        {references.length > 0 ? (
          <ul className="space-y-2" aria-label={t("teamReferences.listLabel")}>
            {references.map((reference) => (
              <TeamAgentReferenceItem key={reference.id} reference={reference} />
            ))}
          </ul>
        ) : null}
        {hasHiddenReferences ? (
          <p className="text-sm text-muted-foreground">
            {t("teamReferences.usage.hidden")}
          </p>
        ) : null}
      </>
    )
  }

  return (
    <section className="w-full space-y-2 text-left" data-testid="team-resource-usage">
      {body}
    </section>
  )
}
