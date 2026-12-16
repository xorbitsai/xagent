import { useCallback, useRef, useState } from "react"

interface OpenTask {
  taskId: number | null
  stateVersion?: number
  isResuming?: boolean
}

/**
 * Whether the open task is about to run although its status does not show it yet.
 *
 * The server accepts a message before it starts the turn. Until then the task
 * still shows what it showed before: finished, or waiting on the question that
 * message answers. Another message sent on the strength of that would go into the
 * turn about to start, or be refused. So `beginTurnStart()` is called for every
 * send, and `isTurnStarting` stays true until the task's state version is no
 * longer the one the send started from. A send that fails starts no turn: the
 * function `beginTurnStart()` returns takes that send back. `endTurnStart()` is
 * for an accepted message the server then says it cannot run, which leaves the
 * version as it was.
 *
 * It is also true while the task `isResuming`: a run stopped only to take a
 * message in, which then goes on.
 *
 * Without a version to compare a send reports nothing: one that creates the task,
 * and one to a task whose state carries none.
 */
export function useTurnStart(task: OpenTask): {
  isTurnStarting: boolean
  beginTurnStart: () => () => void
  endTurnStart: () => void
} {
  const taskRef = useRef(task)
  taskRef.current = task
  const [sentFrom, setSentFrom] = useState<OpenTask | null>(null)

  const beginTurnStart = useCallback(() => {
    const from = { ...taskRef.current }
    setSentFrom(from)
    return () => setSentFrom((latest) => (latest === from ? null : latest))
  }, [])
  const endTurnStart = useCallback(() => setSentFrom(null), [])

  const sendNotShown = sentFrom !== null
    && task.taskId !== null
    && task.stateVersion !== undefined
    && sentFrom.taskId === task.taskId
    && sentFrom.stateVersion === task.stateVersion
  return {
    isTurnStarting: sendNotShown || task.isResuming === true,
    beginTurnStart,
    endTurnStart,
  }
}
