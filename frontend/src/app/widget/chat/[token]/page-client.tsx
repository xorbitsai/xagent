"use client"

import React, { Suspense, useEffect, useState } from "react"
import { useParams, useSearchParams } from "next/navigation"
import { PublicAgentChatPage } from "@/components/widget/public-agent-chat-page"
import { SessionAgentChatPage } from "@/components/widget/session-agent-chat-page"

function LegacyWidgetChat({ routeToken }: { routeToken: string }) {
  const searchParams = useSearchParams()
  const [fragmentTicket, setFragmentTicket] = useState<string | null | undefined>(undefined)

  useEffect(() => {
    const ticket = new URLSearchParams(window.location.hash.slice(1)).get("embed_ticket")
    // Strict Mode can replay this effect after the fragment has been cleared.
    setFragmentTicket((current) => ticket ?? current ?? null)
    if (ticket) {
      window.history.replaceState(window.history.state, "", window.location.pathname + window.location.search)
    }
  }, [])

  if (fragmentTicket === undefined) return null

  return (
    <PublicAgentChatPage
      authMode="widget"
      routeToken={routeToken}
      guestId={searchParams.get("guest_id")}
      searchAgentId={searchParams.get("agent_id") ? parseInt(searchParams.get("agent_id") as string, 10) : null}
      embedTicket={fragmentTicket || searchParams.get("embed_ticket")}
      widgetKey={searchParams.get("widget_key")}
      showToolProcess={searchParams.get("process_view") === "tools"}
    />
  )
}

function WidgetChatInner() {
  const params = useParams()
  const routeToken = params.token as string

  if (routeToken === "session") {
    return <SessionAgentChatPage />
  }

  return <LegacyWidgetChat routeToken={routeToken} />
}

export default function WidgetChatPage() {
  // useSearchParams must be inside a Suspense boundary for static export.
  return (
    <Suspense fallback={null}>
      <WidgetChatInner />
    </Suspense>
  )
}
