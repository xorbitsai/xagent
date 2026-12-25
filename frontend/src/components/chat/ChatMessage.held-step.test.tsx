/// <reference types="@testing-library/jest-dom/vitest" />
import React from "react"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

// Renders the real TraceEventRenderer under ChatMessage, so the held generic
// step and the message's own status line are checked together.

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    t: (key: string, vars?: Record<string, string | number>) =>
      vars?.tool ? `${key}:${vars.tool}` : key,
    tDynamic: (_key: string, fallback: string) => fallback,
  }),
}))

vi.mock("@/contexts/app-context-chat", () => ({
  useApp: () => ({ filesDisabled: false, openFilePreview: vi.fn(), dispatch: vi.fn() }),
}))

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn() }),
}))

import { ChatMessage } from "./ChatMessage"

const THINKING = [
  { event_id: "start", event_type: "react_task_start", step_id: "react", timestamp: 1000, data: {} },
  { event_id: "llm-1", event_type: "llm_call_start", step_id: "react", timestamp: 2000, data: { model_name: "gpt-test" } },
] as never[]

const AFTER_TOOL = [
  ...THINKING,
  {
    event_id: "tool",
    event_type: "tool_execution_start",
    step_id: "react",
    timestamp: 3000,
    data: { tool_name: "web_search", tool_call_id: "call", tool_args: { query: "probe" } },
  },
] as never[]

const EXPANDED_PROGRESS = "Checking the pricing table, comparing the three subscription tiers, and reviewing the customer's current plan before recommending the most cost-effective option."

const PROGRESS = [
  { event_id: "start", event_type: "react_task_start", step_id: "react", timestamp: 1000, data: {} },
  {
    event_id: "progress",
    event_type: "agent_progress",
    step_id: "react",
    timestamp: 2000,
    data: { message: EXPANDED_PROGRESS },
  },
] as never[]

const FORMATTED_PROGRESS = "Reviewing the `pricing` page now before I compare the plans."

const FORMATTED_PROGRESS_EVENTS = [
  PROGRESS[0],
  {
    event_id: "formatted-progress",
    event_type: "agent_progress",
    step_id: "react",
    timestamp: 2000,
    data: { message: FORMATTED_PROGRESS },
  },
] as never[]

const NEXT_PROGRESS = "Now reviewing the billing settings."

const NEXT_PROGRESS_EVENTS = [
  ...FORMATTED_PROGRESS_EVENTS,
  {
    event_id: "next-progress",
    event_type: "agent_progress",
    step_id: "react",
    timestamp: 3000,
    data: { message: NEXT_PROGRESS },
  },
] as never[]

const STEP_A_FIRST = "First, checking the pricing page."
const STEP_B = "Now comparing the plan tiers."
const STEP_A_LATEST = "Back to the pricing page for a final check."
const SHARED_PROGRESS = "Checking the same pricing table again."

const RETURNED_TO_EARLIER_STEP_EVENTS = [
  { event_id: "a-start", event_type: "react_task_start", step_id: "a", timestamp: 1000, data: {} },
  {
    event_id: "a-first",
    event_type: "agent_progress",
    step_id: "a",
    timestamp: 2000,
    data: { message: STEP_A_FIRST },
  },
  { event_id: "b-start", event_type: "react_task_start", step_id: "b", timestamp: 3000, data: {} },
  {
    event_id: "b-progress",
    event_type: "agent_progress",
    step_id: "b",
    timestamp: 4000,
    data: { message: STEP_B },
  },
  {
    event_id: "a-latest",
    event_type: "agent_progress",
    step_id: "a",
    timestamp: 5000,
    data: { message: STEP_A_LATEST },
  },
] as never[]

function getStep(container: HTMLElement, stepId: string): HTMLElement {
  const step = container.querySelector(`[data-step-id="${stepId}"]`)
  if (!(step instanceof HTMLElement)) {
    throw new Error(`step ${stepId} not found`)
  }
  return step
}

function getRunningStatusLine(container: HTMLElement): HTMLElement {
  const dot = container.querySelector(".dot")
  const statusLine = dot?.parentElement?.parentElement
  if (!(statusLine instanceof HTMLElement)) {
    throw new Error("running status line not found")
  }
  return statusLine
}

function duplicateProgressEvents(withIds: boolean): never[] {
  const event = (id: string, value: object) => withIds ? { event_id: id, ...value } : value
  return [
    event("a-start", {
      event_type: "dag_step_start",
      step_id: "a",
      timestamp: 1000,
      data: { step_name: "Step A" },
    }),
    event("a-progress", {
      event_type: "agent_progress",
      step_id: "a",
      timestamp: 2000,
      data: { message: SHARED_PROGRESS },
    }),
    event("b-start", {
      event_type: "dag_step_start",
      step_id: "b",
      timestamp: 3000,
      data: { step_name: "Step B" },
    }),
    event("b-progress", {
      event_type: "agent_progress",
      step_id: "b",
      timestamp: 4000,
      data: { message: SHARED_PROGRESS },
    }),
  ] as never[]
}

afterEach(() => {
  cleanup()
})

describe("ChatMessage with a held generic step", () => {
  it("shows only its own status line while the agent is thinking", () => {
    const { container } = render(
      <ChatMessage
        role="assistant"
        content={null}
        isVirtual
        traceEvents={THINKING}
        showProcessView
        processStatus="running"
        taskStatus="running"
        agent={{ name: "Toby", avatar: null }}
      />,
    )

    expect(container.querySelector("[data-step-id]")).toBeNull()
    expect(container.querySelector(".animate-spin")).toBeNull()
    expect(container.querySelectorAll(".dot")).toHaveLength(3)
  })

  it("leaves no empty wrapper for a trace-only message whose step is still blank", () => {
    // The answer streams in another message, so this one has no status line.
    const { container } = render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={THINKING}
        showProcessView
        showEmptyStatus={false}
        processStatus="running"
      />,
    )

    expect(container).toBeEmptyDOMElement()
  })

  it("draws a trace-only message once its step has a process", () => {
    render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={AFTER_TOOL}
        showProcessView
        showEmptyStatus={false}
        processStatus="running"
      />,
    )

    expect(screen.getByRole("button", { name: /traceEventRenderer\.thoughtProcess/ })).toBeInTheDocument()
  })

  it("shows a progress narration once while its expanded trace already displays it", () => {
    const { container } = render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={PROGRESS}
        showProcessView
        processStatus="running"
        taskStatus="running"
        agent={{ name: "Toby", avatar: "/avatars/toby.png" }}
      />,
    )

    expect(screen.getByRole("button", { name: /traceEventRenderer\.thoughtProcess/ })).toHaveAttribute(
      "aria-expanded",
      "true",
    )
    expect(screen.getAllByText(EXPANDED_PROGRESS)).toHaveLength(1)
    expect(screen.getByText("common.thinking")).toBeInTheDocument()
    expect(container.querySelector('img[src="/avatars/toby.png"]')).toBeInTheDocument()
    expect(container.querySelectorAll(".dot")).toHaveLength(3)
  })

  it("uses the latest narration when it returns to an earlier step", async () => {
    const { container } = render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={RETURNED_TO_EARLIER_STEP_EVENTS}
        showProcessView
        processStatus="running"
        taskStatus="running"
      />,
    )

    expect(getRunningStatusLine(container)).toHaveTextContent("common.thinking")

    const stepA = getStep(container, "a")
    const stepB = getStep(container, "b")
    fireEvent.click(within(stepA).getByRole("button", { name: "traceEventRenderer.hideProcess" }))

    await waitFor(() => {
      expect(getRunningStatusLine(container)).toHaveTextContent(STEP_A_LATEST)
    })
    expect(getRunningStatusLine(container)).not.toHaveTextContent("common.thinking")
    expect(getStep(container, "b")).toBe(stepB)
    expect(within(stepB).getByText(STEP_B)).toBeInTheDocument()
    expect(within(stepB).getByRole("button", { name: "traceEventRenderer.hideProcess" })).toHaveAttribute(
      "aria-expanded",
      "true",
    )
  })

  it.each([
    ["with event ids", true],
    ["without event ids", false],
  ])("returns the selected progress to the footer when another step repeats it %s", async (_label, withIds) => {
    const { container } = render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={duplicateProgressEvents(withIds)}
        showProcessView
        processStatus="running"
        taskStatus="running"
      />,
    )

    expect(getRunningStatusLine(container)).toHaveTextContent("common.thinking")
    expect(within(getStep(container, "a")).getByText(SHARED_PROGRESS)).toBeInTheDocument()
    expect(within(getStep(container, "b")).getByText(SHARED_PROGRESS)).toBeInTheDocument()

    fireEvent.click(
      within(getStep(container, "b")).getByRole("button", { name: "traceEventRenderer.hideProcess" }),
    )

    await waitFor(() => {
      expect(getRunningStatusLine(container)).toHaveTextContent(SHARED_PROGRESS)
    })
    expect(within(getStep(container, "a")).getByText(SHARED_PROGRESS)).toBeInTheDocument()
    expect(
      within(getStep(container, "b")).getByRole("button", { name: "traceEventRenderer.showProcess" }),
    ).toHaveAttribute("aria-expanded", "false")
  })

  it("folds and immediately reopens the selected narration without losing the process", () => {
    const traceEvents = [
      ...PROGRESS,
      {
        event_id: "formatted-progress",
        event_type: "agent_progress",
        step_id: "react",
        data: { message: FORMATTED_PROGRESS },
        timestamp: 3000,
      },
    ] as never[]
    const { container } = render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={traceEvents}
        showProcessView
        processStatus="running"
        taskStatus="running"
      />,
    )

    expect(screen.getByText("common.thinking")).toBeInTheDocument()
    expect(screen.queryByText(FORMATTED_PROGRESS)).toBeNull()
    expect(screen.getByText("pricing").tagName).toBe("CODE")
    expect(screen.getByText(EXPANDED_PROGRESS)).toBeInTheDocument()

    const expectFolded = () => {
      expect(getRunningStatusLine(container)).toHaveTextContent(FORMATTED_PROGRESS)
      expect(screen.queryByText("pricing")).toBeNull()
      expect(screen.queryByText("common.thinking")).toBeNull()
      expect(screen.queryByText(EXPANDED_PROGRESS)).toBeNull()
    }
    const expectExpanded = () => {
      expect(screen.getByText("common.thinking")).toBeInTheDocument()
      expect(getRunningStatusLine(container)).not.toHaveTextContent(FORMATTED_PROGRESS)
      expect(screen.getByText("pricing").tagName).toBe("CODE")
      expect(screen.getByText(EXPANDED_PROGRESS)).toBeInTheDocument()
    }

    // Fold and reopen twice in quick succession. The entire process must
    // disappear and reappear immediately, without waiting for an exit.
    for (let round = 0; round < 2; round += 1) {
      fireEvent.click(screen.getByRole("button", { name: "traceEventRenderer.hideProcess" }))
      expectFolded()
      fireEvent.click(screen.getByRole("button", { name: "traceEventRenderer.showProcess" }))
      expectExpanded()
    }
  })

  it("shows a newer narration immediately after folding the process", () => {
    const { container, rerender } = render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={FORMATTED_PROGRESS_EVENTS}
        showProcessView
        processStatus="running"
        taskStatus="running"
      />,
    )

    fireEvent.click(screen.getByRole("button", { name: "traceEventRenderer.hideProcess" }))
    expect(getRunningStatusLine(container)).toHaveTextContent(FORMATTED_PROGRESS)
    expect(screen.queryByText("pricing")).toBeNull()

    rerender(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={NEXT_PROGRESS_EVENTS}
        showProcessView
        processStatus="running"
        taskStatus="running"
      />,
    )

    expect(getRunningStatusLine(container)).toHaveTextContent(NEXT_PROGRESS)
    expect(getRunningStatusLine(container)).not.toHaveTextContent("common.thinking")
    expect(getRunningStatusLine(container)).not.toHaveTextContent(FORMATTED_PROGRESS)
  })

  it("replaces the running narration with the reply when the turn completes", async () => {
    const { rerender } = render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={FORMATTED_PROGRESS_EVENTS}
        showProcessView
        processStatus="running"
        taskStatus="running"
      />,
    )
    expect(screen.getByText("common.thinking")).toBeInTheDocument()
    expect(screen.getByText("pricing").tagName).toBe("CODE")

    rerender(
      <ChatMessage
        role="assistant"
        content="Here is the final recommendation."
        traceEvents={FORMATTED_PROGRESS_EVENTS}
        showProcessView
        processStatus="completed"
        taskStatus="completed"
      />,
    )

    expect(screen.getByText("Here is the final recommendation.")).toBeInTheDocument()
    expect(screen.queryByText("common.thinking")).toBeNull()
    await waitFor(() => {
      expect(screen.queryByText("pricing")).toBeNull()
    })
    expect(screen.queryByText(FORMATTED_PROGRESS)).toBeNull()
    expect(screen.getByRole("button", { name: /traceEventRenderer\.thoughtProcess/ })).toHaveAttribute(
      "aria-expanded",
      "false",
    )
  })

  it("keeps one hidden-process activity label without leaking the narration", () => {
    const { container } = render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={PROGRESS}
        showProcessView={false}
        processStatus="running"
        taskStatus="running"
      />,
    )

    expect(screen.getByText("common.thinking")).toBeInTheDocument()
    expect(screen.queryByText(EXPANDED_PROGRESS)).toBeNull()
    expect(container.querySelectorAll(".dot")).toHaveLength(3)
  })
})
