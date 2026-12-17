"use client"

import React, { useEffect, useState } from "react"

import { TeamAgentReferenceItem } from "@/components/team/team-agent-reference-item"
import { useI18n } from "@/contexts/i18n-context"
import {
  fetchTeamResourceUsage,
  teamResourceUsagePath,
  type TeamResourceUsageData as Usage,
  type TeamResourceUsageSource,
} from "@/lib/team-resource-usage"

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
 * starts from the loading state; changing the key for the same resource requests
 * the list again. A failed request shows an unavailable notice, never an empty
 * list.
 */
export function TeamResourceUsage({
  source,
}: {
  source: TeamResourceUsageSource
}) {
  const { t } = useI18n()
  const [state, setState] = useState<LoadState>({ status: "loading" })

  const path = teamResourceUsagePath(source)

  useEffect(() => {
    let cancelled = false
    const request = fetchTeamResourceUsage(path)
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
  }, [path])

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
            {t(
              references.length === 0
                ? "teamReferences.usage.hiddenOnly"
                : "teamReferences.usage.hidden",
            )}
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
