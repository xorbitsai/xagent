import { useCallback, useRef, useState } from "react"

interface OpenTask {
  taskId: number | null
  stateVersion?: number
  isResuming: boolean
}

const isSameState = (a: OpenTask, b: OpenTask) => a.taskId === b.taskId && a.stateVersion === b.stateVersion

/**
 * Whether the open task is about to run although its status does not show it yet.
 *
 * The server accepts a message before it starts the turn. Until then the task
 * still shows what it showed before: finished, or waiting on the question that
 * message answers. Another message sent on the strength of that would go into the
 * turn about to start, or be refused. So `beginTurnStart()` is called for every
 * send, and `isTurnStarting` stays true until the task's state version is no
 * longer the one the send started from. A send that fails starts no turn: the
 * function `beginTurnStart()` returns takes that send back, and only that one,
 * since another may have been accepted at the same version. `endTurnStart()` is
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
  const [sends, setSends] = useState<OpenTask[]>([])

  const beginTurnStart = useCallback(() => {
    const send = { ...taskRef.current }
    setSends((current) => [...current.filter((other) => isSameState(other, send)), send])
    return () => setSends((current) => current.filter((other) => other !== send))
  }, [])
  const endTurnStart = useCallback(() => setSends([]), [])

  const sendNotShown = task.taskId !== null
    && task.stateVersion !== undefined
    && sends.some((send) => isSameState(send, task))
  return {
    isTurnStarting: sendNotShown || task.isResuming,
    beginTurnStart,
    endTurnStart,
  }
}
