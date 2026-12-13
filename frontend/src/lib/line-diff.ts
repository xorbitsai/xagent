export type LineDiffKind = "same" | "added" | "removed"

export interface LineDiffEntry {
  kind: LineDiffKind
  text: string
}

export interface LineDiff {
  lines: LineDiffEntry[]
  /** The changed middle was too long to compare line by line; it is shown
   *  as all old lines removed and all new lines added. */
  replacedWhole: boolean
}

// Above this many line pairs of the changed middle the comparison table would
// take too much memory.
export const MAX_DIFF_CELLS = 4_000_000

function splitLines(text: string): string[] {
  return text === "" ? [] : text.split(/\r?\n/)
}

/** Line-by-line diff of two texts (longest common subsequence). */
export function diffLines(before: string, after: string): LineDiff {
  const a = splitLines(before)
  const b = splitLines(after)
  // Common leading and trailing lines need no table.
  let head = 0
  while (head < a.length && head < b.length && a[head] === b[head]) head++
  let tail = 0
  while (
    tail < a.length - head &&
    tail < b.length - head &&
    a[a.length - 1 - tail] === b[b.length - 1 - tail]
  ) tail++
  const same = (text: string) => ({ kind: "same" as const, text })
  const prefix = a.slice(0, head).map(same)
  const suffix = a.slice(a.length - tail).map(same)
  const oldMiddle = a.slice(head, a.length - tail)
  const newMiddle = b.slice(head, b.length - tail)
  if (oldMiddle.length * newMiddle.length > MAX_DIFF_CELLS) {
    return {
      lines: [
        ...prefix,
        ...oldMiddle.map((text) => ({ kind: "removed" as const, text })),
        ...newMiddle.map((text) => ({ kind: "added" as const, text })),
        ...suffix,
      ],
      replacedWhole: true,
    }
  }
  return { lines: [...prefix, ...lcsDiff(oldMiddle, newMiddle), ...suffix], replacedWhole: false }
}

function lcsDiff(a: string[], b: string[]): LineDiffEntry[] {
  // lengths[i][j]: common subsequence length of a[i:] and b[j:].
  const width = b.length + 1
  const lengths = new Uint32Array((a.length + 1) * width)
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      lengths[i * width + j] = a[i] === b[j]
        ? lengths[(i + 1) * width + j + 1] + 1
        : Math.max(lengths[(i + 1) * width + j], lengths[i * width + j + 1])
    }
  }
  const result: LineDiffEntry[] = []
  let i = 0
  let j = 0
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) {
      result.push({ kind: "same", text: a[i] })
      i++
      j++
    } else if (lengths[(i + 1) * width + j] >= lengths[i * width + j + 1]) {
      result.push({ kind: "removed", text: a[i] })
      i++
    } else {
      result.push({ kind: "added", text: b[j] })
      j++
    }
  }
  while (i < a.length) result.push({ kind: "removed", text: a[i++] })
  while (j < b.length) result.push({ kind: "added", text: b[j++] })
  return result
}

function sortKeys(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortKeys)
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.keys(value as Record<string, unknown>)
        .sort()
        .map((key) => [key, sortKeys((value as Record<string, unknown>)[key])]),
    )
  }
  return value
}

/** A stored field value as text to diff: strings as they are, the rest as JSON. */
export function fieldText(value: unknown): string {
  if (value === null || value === undefined) return ""
  if (typeof value === "string") return value
  return JSON.stringify(sortKeys(value), null, 2)
}
