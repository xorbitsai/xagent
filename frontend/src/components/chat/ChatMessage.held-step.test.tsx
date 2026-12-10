/// <reference types="@testing-library/jest-dom/vitest" />
import React from "react"
import { cleanup, render, screen } from "@testing-library/react"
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
})
