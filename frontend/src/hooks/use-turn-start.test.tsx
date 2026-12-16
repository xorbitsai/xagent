import { act, cleanup, renderHook } from "@testing-library/react"
import { afterEach, describe, expect, it } from "vitest"

import { useTurnStart } from "./use-turn-start"

type OpenTask = Omit<Parameters<typeof useTurnStart>[0], "isResuming"> & { isResuming?: boolean }

describe("useTurnStart", () => {
  afterEach(cleanup)

  function renderTurnStart(task: OpenTask) {
    const view = renderHook((open: OpenTask) => useTurnStart({ isResuming: false, ...open }), { initialProps: task })
    const begin = () => {
      let cancel!: () => void
      act(() => { cancel = view.result.current.beginTurnStart() })
      return () => act(cancel)
    }
    return {
      begin,
      end: () => act(() => view.result.current.endTurnStart()),
      starting: () => view.result.current.isTurnStarting,
      show: view.rerender,
    }
  }

  it("is true from the send until the task's state version changes", () => {
    const { begin, starting, show } = renderTurnStart({ taskId: 41, stateVersion: 2 })
    expect(starting()).toBe(false)
    begin()
    expect(starting()).toBe(true)

    show({ taskId: 41, stateVersion: 2 })
    expect(starting()).toBe(true)
    show({ taskId: 41, stateVersion: 3 })
    expect(starting()).toBe(false)
  })

  it("ends when the send is cancelled, or when the server says it starts no turn", () => {
    const { begin, end, starting } = renderTurnStart({ taskId: 41, stateVersion: 2 })
    const cancel = begin()
    cancel()
    expect(starting()).toBe(false)

    begin()
    end()
    expect(starting()).toBe(false)
  })

  it.each([
    ["the earlier", 0],
    ["the later", 1],
  ])("stays true for one send when %s one is cancelled, and ends with both", (_name, first) => {
    const { begin, starting } = renderTurnStart({ taskId: 41, stateVersion: 2 })
    const cancels = [begin(), begin()]

    cancels[first]()
    expect(starting()).toBe(true)
    cancels[1 - first]()
    expect(starting()).toBe(false)
  })

  it("is true while a stopped task has been asked to go on", () => {
    const { starting, show } = renderTurnStart({ taskId: 41, stateVersion: 2, isResuming: true })
    expect(starting()).toBe(true)

    show({ taskId: 41, stateVersion: 3, isResuming: false })
    expect(starting()).toBe(false)
  })

  it.each<[string, OpenTask, OpenTask]>([
    ["another conversation is open", { taskId: 41, stateVersion: 2 }, { taskId: 42, stateVersion: 2 }],
    ["the send creates the task", { taskId: null }, { taskId: 42, stateVersion: 0 }],
    ["the task's state carries no version", { taskId: 41 }, { taskId: 41 }],
  ])("is false when %s", (_name, before, after) => {
    const { begin, starting, show } = renderTurnStart(before)
    begin()
    show(after)
    expect(starting()).toBe(false)
  })
})
