import React from "react"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({
    t: (key: string, vars?: Record<string, unknown>) =>
      vars && "id" in vars ? `${key}(${vars.id})` : key,
    tDynamic: (_key: string, fallback: string) => fallback,
  }),
}))

vi.mock("@/contexts/app-context-chat", () => ({
  useApp: () => ({ openFilePreview: vi.fn() }),
}))

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn() }),
}))

vi.mock("./TraceEventRenderer", async () => {
  // Keep the real getFriendlyToolName/isAgentProgressEvent/
  // getProgressNarrationText (imported by ChatMessage) so status-line
  // narration logic runs for real; only the heavy TraceEventRenderer
  // component itself is stubbed out.
  const actual = await vi.importActual<typeof import("./TraceEventRenderer")>(
    "./TraceEventRenderer",
  )
  return {
    ...actual,
    // The stub below always draws something, so the visibility check that
    // goes with the real renderer has to agree with it.
    useTraceHasVisibleContent: () => true,
    TraceEventRenderer: ({
      collapseSteps,
      events,
      holdGenericStep,
    }: { collapseSteps?: boolean; events?: unknown[]; holdGenericStep?: boolean }) => (
      <div
        data-testid="trace-renderer"
        data-collapse-steps={String(!!collapseSteps)}
        data-hold-generic-step={String(!!holdGenericStep)}
        data-events={JSON.stringify(events)}
      />
    ),
  }
})

vi.mock("@/components/ui/markdown-renderer", () => ({
  MarkdownRenderer: ({ content }: { content: string }) => <div>{content}</div>,
}))

vi.mock("./clarification-form", () => ({
  ClarificationForm: () => <div data-testid="clarification-form" />,
}))

import { ChatMessage } from "./ChatMessage"

// A tool call is the worst case for the widget: its arguments and output are
// the raw payload the trace renderer would print.
const TRACE_EVENTS = [
  {
    event_id: "tool-1",
    event_type: "tool_call",
    timestamp: 1000,
    data: { tool_name: "web_search", args: { query: "secret" } },
  },
] as any

const RAW_ERROR = "Traceback: KeyError('api_key') in web_search"

const FAILED_TRACE_EVENTS = [
  ...TRACE_EVENTS,
  {
    event_id: "err-1",
    event_type: "trace_error",
    timestamp: 2000,
    data: { error: RAW_ERROR },
  },
] as any

afterEach(() => {
  cleanup()
})

describe("ChatMessage process view", () => {
  it("shows tool activity without reasoning, arguments or raw results", () => {
    render(
      <ChatMessage
        role="assistant"
        content="Here is the answer"
        showProcessView={false}
        toolCallsOnly
        traceEvents={[
          { event_type: "llm_call_start", data: { description: "private reasoning" } },
          {
            event_type: "tool_execution_start",
            data: { tool_name: "web_search", tool_call_id: "call", tool_args: { query: "secret" } },
          },
          {
            event_type: "tool_execution_end",
            data: { tool_name: "web_search", tool_call_id: "call", success: true, result: "private result" },
          },
          {
            event_type: "tool_execution_failed",
            data: { tool_name: "remote_lookup", tool_call_id: "failed-call", error: RAW_ERROR },
          },
          {
            event_type: "tool_execution_end",
            data: {
              tool_name: "send_report",
              tool_call_id: "cut-call",
              success: false,
              interrupted: true,
              outcome_unknown: true,
              error: "private error",
              interrupt_reason: "private reason",
            },
          },
        ]}
      />,
    )

    expect(JSON.parse(screen.getByTestId("trace-renderer").dataset.events!)).toEqual([
      { event_type: "tool_execution_start", data: { tool_name: "web_search", tool_call_id: "call" } },
      { event_type: "tool_execution_end", data: { tool_name: "web_search", tool_call_id: "call", success: true } },
      { event_type: "tool_execution_failed", data: { tool_name: "remote_lookup", tool_call_id: "failed-call" } },
      {
        event_type: "tool_execution_end",
        data: {
          tool_name: "send_report",
          tool_call_id: "cut-call",
          success: false,
          interrupted: true,
          outcome_unknown: true,
        },
      },
    ])
  })

  it("renders the trace for internal pages", () => {
    render(
      <ChatMessage
        role="assistant"
        content="Here is the answer"
        traceEvents={TRACE_EVENTS}
        showProcessView={true}
      />
    )

    expect(screen.getByTestId("trace-renderer")).toBeTruthy()
    expect(screen.getByText("Here is the answer")).toBeTruthy()
  })

  it("lets its own status line stand for a step that is only thinking", () => {
    render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={TRACE_EVENTS}
        showProcessView={true}
      />
    )

    expect(screen.getByTestId("trace-renderer").dataset.holdGenericStep).toBe("true")
  })

  it("renders the answer without the trace when the process view is off", () => {
    render(
      <ChatMessage
        role="assistant"
        content="Here is the answer"
        traceEvents={TRACE_EVENTS}
        showProcessView={false}
      />
    )

    expect(screen.queryByTestId("trace-renderer")).toBeNull()
    expect(screen.getByText("Here is the answer")).toBeTruthy()
  })

  it("drops a trace-only turn instead of leaving an empty bubble", () => {
    const { container } = render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={TRACE_EVENTS}
        showProcessView={false}
        showEmptyStatus={false}
      />
    )

    expect(screen.queryByTestId("trace-renderer")).toBeNull()
    // The timeline separates children with space-y-*, so a childless wrapper
    // would still take up its gap — nothing at all must be rendered.
    expect(container.firstChild).toBeNull()
  })

  it("drops it even when the turn carries copyable rawContent", () => {
    // rawContent alone must not resurrect the wrapper: with both the trace and
    // the bubble hidden, all that survives is a floating copy button.
    const { container } = render(
      <ChatMessage
        role="assistant"
        content={null}
        rawContent="internal draft text"
        traceEvents={TRACE_EVENTS}
        showProcessView={false}
        showEmptyStatus={false}
      />
    )

    expect(container.firstChild).toBeNull()
  })

  it("keeps a generic status line while the answer is still streaming", () => {
    render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={TRACE_EVENTS}
        showProcessView={false}
        showEmptyStatus={true}
        taskStatus="running"
      />
    )

    // The internal step title ("calling web_search") is part of the trace, so
    // the hidden-trace status line must fall back to the neutral wording.
    expect(screen.getByText("common.thinking")).toBeTruthy()
    expect(screen.queryByText(/web_search/)).toBeNull()
  })

  it("names the running step when the process view is on", () => {
    render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={TRACE_EVENTS}
        showProcessView={true}
        showEmptyStatus={true}
        taskStatus="running"
      />
    )

    expect(screen.getByText(/tool_call/)).toBeTruthy()
    expect(screen.queryByText("common.thinking")).toBeNull()
  })

  it("does not sit on a thinking line once the turn is done", () => {
    render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={TRACE_EVENTS}
        showProcessView={false}
        showEmptyStatus={true}
        taskStatus="completed"
      />
    )

    expect(screen.getByText("common.statusDone")).toBeTruthy()
    expect(screen.queryByText("common.thinking")).toBeNull()
  })

  it("renders the trace alone for an internal trace-only turn", () => {
    const { container } = render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={TRACE_EVENTS}
        showProcessView={true}
        showEmptyStatus={false}
      />
    )

    expect(screen.getByTestId("trace-renderer")).toBeTruthy()
    // No bubble: the avatar (the only svg here, TraceEventRenderer is mocked)
    // must not render below the trace.
    expect(container.querySelector("svg")).toBeNull()
  })
})

describe("ChatMessage stopped turns", () => {
  it.each([
    ["paused", "common.taskPaused"],
    ["waiting_for_user", "common.waitingForUser"],
  ])("keeps a past %s turn visible when the trace is hidden", (status, statusText) => {
    // Like the past-failed case: the panel marks a superseded trace group
    // showEmptyStatus=false, and without the trace only the status line is
    // left to show the turn ever ran.
    render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={TRACE_EVENTS}
        showProcessView={false}
        showEmptyStatus={false}
        processStatus={status}
      />
    )

    expect(screen.getByText(statusText)).toBeTruthy()
    expect(screen.queryByTestId("trace-renderer")).toBeNull()
    expect(screen.queryByText(/web_search/)).toBeNull()
  })

  it("still drops a paused trace-only turn when the trace itself shows", () => {
    const { container } = render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={TRACE_EVENTS}
        showProcessView={true}
        showEmptyStatus={false}
        processStatus="paused"
      />
    )

    expect(screen.getByTestId("trace-renderer")).toBeTruthy()
    expect(container.querySelector("svg")).toBeNull()
    expect(screen.queryByText("common.taskPaused")).toBeNull()
  })
})

describe("ChatMessage failures", () => {
  it("shows the backend error on internal pages", () => {
    render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={FAILED_TRACE_EVENTS}
        showProcessView={true}
        showEmptyStatus={true}
        taskStatus="failed"
      />
    )

    expect(screen.getByText(RAW_ERROR)).toBeTruthy()
  })

  it("replaces the backend error with a generic line when the trace is hidden", () => {
    render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={FAILED_TRACE_EVENTS}
        showProcessView={false}
        showEmptyStatus={true}
        taskStatus="failed"
      />
    )

    expect(screen.queryByText(RAW_ERROR)).toBeNull()
    expect(screen.getByText("common.errors.taskFailed")).toBeTruthy()
  })

  it("keeps a past failed turn visible when the trace is hidden", () => {
    // Its trace group is no longer the latest, so the panel marks it
    // showEmptyStatus=false. Dropping the bubble as well would leave the
    // visitor's question followed by nothing at all.
    render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={FAILED_TRACE_EVENTS}
        showProcessView={false}
        showEmptyStatus={false}
        processStatus="failed"
      />
    )

    expect(screen.getByText("common.errors.taskFailed")).toBeTruthy()
    expect(screen.queryByText(RAW_ERROR)).toBeNull()
  })

  it("replaces failed-turn content with the generic line when the trace is hidden", () => {
    // content on a failed turn carries the backend's raw failure text
    // (final_answer_error streams str(exc); the terminal handler stores the
    // reason verbatim) — the same redaction as mined trace errors must apply.
    render(
      <ChatMessage
        role="assistant"
        content={RAW_ERROR}
        traceEvents={[]}
        showProcessView={false}
        processStatus="failed"
      />
    )

    expect(screen.queryByText(RAW_ERROR)).toBeNull()
    expect(screen.getByText("common.errors.taskFailed")).toBeTruthy()
  })

  it("copies the redacted text, not the raw error, on a failed hidden-trace turn", () => {
    // The copy button reads copyableContent; redacting only the bubble would
    // still hand the raw backend text to anyone clicking copy.
    const writeText = vi.fn()
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    })

    render(
      <ChatMessage
        role="assistant"
        content={RAW_ERROR}
        traceEvents={[]}
        showProcessView={false}
        processStatus="failed"
      />
    )

    fireEvent.click(screen.getByTitle("common.copy"))
    expect(writeText).toHaveBeenCalledWith("common.errors.taskFailed")
  })

  it("keeps failed-turn content verbatim on internal pages", () => {
    render(
      <ChatMessage
        role="assistant"
        content={RAW_ERROR}
        traceEvents={[]}
        showProcessView={true}
        processStatus="failed"
      />
    )

    expect(screen.getByText(RAW_ERROR)).toBeTruthy()
  })

  it("falls back to a generic unknown error when the failed trace has no error text", () => {
    render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={[
          ...TRACE_EVENTS,
          { event_id: "err-2", event_type: "task_failed", timestamp: 2000, data: {} },
        ]}
        showProcessView={true}
        showEmptyStatus={true}
        taskStatus="failed"
      />
    )

    expect(screen.getByText("common.errors.unknown")).toBeTruthy()
  })
})

describe("ChatMessage failure task reference", () => {
  const REFERENCE = "common.errors.taskIdReference(42)"

  it("shows the task id under a failed markdown answer on internal pages", () => {
    render(
      <ChatMessage
        role="assistant"
        content="Partial answer"
        traceEvents={[]}
        showProcessView={true}
        failureTaskId={42}
      />
    )

    expect(screen.getByText("Partial answer")).toBeTruthy()
    expect(screen.getByTestId("task-failure-reference").textContent).toBe(REFERENCE)
  })

  it("shows the task id under the generic failure line when the trace is hidden", () => {
    render(
      <ChatMessage
        role="assistant"
        content={RAW_ERROR}
        traceEvents={[]}
        showProcessView={false}
        processStatus="failed"
        failureTaskId={42}
      />
    )

    expect(screen.getByText("common.errors.taskFailed")).toBeTruthy()
    expect(screen.getByTestId("task-failure-reference").textContent).toBe(REFERENCE)
    expect(screen.queryByText(RAW_ERROR)).toBeNull()
  })

  it("shows the task id on a content-less virtual failure placeholder", () => {
    render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={FAILED_TRACE_EVENTS}
        showProcessView={true}
        isVirtual
        processStatus="failed"
        taskStatus="failed"
        failureTaskId={42}
      />
    )

    expect(screen.getByText(RAW_ERROR)).toBeTruthy()
    expect(screen.getByTestId("task-failure-reference").textContent).toBe(REFERENCE)
  })

  it.each([
    ["no task id", undefined],
    ["a null task id", null],
    ["a non-positive task id", 0],
  ])("shows nothing with %s", (_label, failureTaskId) => {
    render(
      <ChatMessage
        role="assistant"
        content={RAW_ERROR}
        traceEvents={[]}
        showProcessView={false}
        processStatus="failed"
        failureTaskId={failureTaskId}
      />
    )

    expect(screen.queryByTestId("task-failure-reference")).toBeNull()
  })

  it("never shows the task id on a user message", () => {
    render(
      <ChatMessage
        role="user"
        content="My question"
        failureTaskId={42}
      />
    )

    expect(screen.queryByTestId("task-failure-reference")).toBeNull()
  })

  it("does not add the task id to a hidden process-only turn", () => {
    render(
      <ChatMessage
        role="assistant"
        content={null}
        traceEvents={FAILED_TRACE_EVENTS}
        showProcessView={true}
        showEmptyStatus={false}
        processStatus="failed"
        failureTaskId={42}
      />
    )

    expect(screen.getByTestId("trace-renderer")).toBeTruthy()
    expect(screen.queryByTestId("task-failure-reference")).toBeNull()
  })

  it.each([true, false])("copies only the provider advice and task ID (process view %s)", (showProcessView) => {
    const writeText = vi.fn()
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true })
    render(
      <ChatMessage
        role="assistant"
        content={RAW_ERROR}
        showProcessView={showProcessView}
        providerFailure="common.errors.modelAccess"
        processStatus="failed"
        failureTaskId={42}
      />
    )
    fireEvent.click(screen.getByTitle("common.copy"))
    expect(writeText).toHaveBeenCalledWith(`common.errors.modelAccess\n${REFERENCE}`)
  })

  it("copies the task id along with the displayed failure text", () => {
    const writeText = vi.fn()
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    })

    render(
      <ChatMessage
        role="assistant"
        content={RAW_ERROR}
        traceEvents={[]}
        showProcessView={false}
        processStatus="failed"
        failureTaskId={42}
      />
    )

    fireEvent.click(screen.getByTitle("common.copy"))
    expect(writeText).toHaveBeenCalledWith(`common.errors.taskFailed\n${REFERENCE}`)
  })
})

describe("collapsed steps leave the rest unchanged", () => {
  const SCENARIOS: Array<[string, Partial<React.ComponentProps<typeof ChatMessage>>]> = [
    ["a running turn", {
      content: null,
      traceEvents: TRACE_EVENTS,
      showEmptyStatus: true,
      taskStatus: "running",
    }],
    ["a failed turn with a body", {
      content: RAW_ERROR,
      traceEvents: FAILED_TRACE_EVENTS,
      processStatus: "failed",
      failureTaskId: 42,
    }],
    ["a failed turn without a body", {
      content: null,
      traceEvents: FAILED_TRACE_EVENTS,
      showEmptyStatus: true,
      taskStatus: "failed",
    }],
    ["a stopped turn without an answer", {
      content: null,
      traceEvents: TRACE_EVENTS,
      showEmptyStatus: true,
      taskStatus: "interrupted",
      processStatus: "interrupted",
    }],
  ]

  const renderScenario = (props: Partial<React.ComponentProps<typeof ChatMessage>>, collapse: boolean) => {
    const { container, unmount } = render(
      <ChatMessage
        role="assistant"
        content={null}
        showProcessView={true}
        collapseProcessSteps={collapse}
        {...props}
      />
    )
    const trace = screen.queryByTestId("trace-renderer")
    const snapshot = {
      text: container.textContent,
      copyTitles: Array.from(container.querySelectorAll("button")).map((button) => button.title),
      collapseSteps: trace?.getAttribute("data-collapse-steps") ?? null,
    }
    unmount()
    return snapshot
  }

  it.each(SCENARIOS)("renders the status line, failure text and copy button of %s the same", (_label, props) => {
    const open = renderScenario(props, false)
    const collapsed = renderScenario(props, true)

    expect(collapsed.text).toBe(open.text)
    expect(collapsed.copyTitles).toEqual(open.copyTitles)
    // The only difference is what the trace renderer is told.
    expect(open.collapseSteps).toBe("false")
    expect(collapsed.collapseSteps).toBe("true")
  })
})
