import React from "react"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { AgentCard, AgentChip } from "./AgentCard"
import { useLeaveGuard } from "@/lib/leave-guard"

const push = vi.hoisted(() => vi.fn())
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push }),
  usePathname: () => "/task",
}))
afterEach(() => { cleanup(); push.mockReset(); vi.restoreAllMocks() })

function UnsavedPage({ children }: { children: React.ReactNode }) {
  useLeaveGuard({ hasUnsaved: () => true, message: () => "leave?" })
  return <>{children}</>
}

describe.each([["card", AgentCard], ["chip", AgentChip]] as const)("%s navigation", (_name, Component) => {
  it.each(["draft", "published"] as const)("routes a %s agent to the appropriate page", (status) => {
    render(<Component agentId="7" agentName="Ben" status={status} />)
    fireEvent.click(screen.getByText("Ben"))
    expect(push).toHaveBeenCalledWith(status === "draft" ? "/build/7" : "/task?agent=7")
  })

  it.each([[false, 0], [true, 1]])("on a page with unsaved edits, confirm=%s navigates %s time(s)", (accept, pushes) => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(accept)
    render(<UnsavedPage><Component agentId="7" agentName="Ben" status="published" /></UnsavedPage>)
    fireEvent.click(screen.getByText("Ben"))
    expect(confirm).toHaveBeenCalledTimes(1)
    expect(push).toHaveBeenCalledTimes(pushes)
  })
})
