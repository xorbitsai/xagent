import { describe, expect, it } from "vitest"

import { MAX_DIFF_CELLS, diffLines, fieldText } from "./line-diff"

describe("diffLines", () => {
  it("keeps common lines and marks the rest removed or added", () => {
    expect(diffLines("a\nb\nc", "a\nx\nc\nd")).toEqual({
      lines: [
        { kind: "same", text: "a" },
        { kind: "removed", text: "b" },
        { kind: "added", text: "x" },
        { kind: "same", text: "c" },
        { kind: "added", text: "d" },
      ],
      replacedWhole: false,
    })
  })

  it("treats an empty text as no lines and ignores CRLF line endings", () => {
    expect(diffLines("", "a").lines).toEqual([{ kind: "added", text: "a" }])
    expect(diffLines("a", "").lines).toEqual([{ kind: "removed", text: "a" }])
    expect(diffLines("", "").lines).toEqual([])
    expect(diffLines("a\r\nb", "a\nb").lines.every((line) => line.kind === "same")).toBe(true)
  })

  it("compares a long text with a small change line by line", () => {
    const lines = Array.from({ length: 3000 }, (_, i) => `line ${i}`)
    const changed = [...lines]
    changed[1500] = "edited"

    const diff = diffLines(lines.join("\n"), changed.join("\n"))

    expect(diff.replacedWhole).toBe(false)
    expect(diff.lines.filter((line) => line.kind !== "same")).toEqual([
      { kind: "removed", text: "line 1500" },
      { kind: "added", text: "edited" },
    ])
  })

  it("replaces a changed middle too long to compare as a whole", () => {
    const side = Math.floor(Math.sqrt(MAX_DIFF_CELLS)) + 1
    const before = ["top", ...Array.from({ length: side }, (_, i) => `old ${i}`), "end"]
    const after = ["top", ...Array.from({ length: side }, (_, i) => `new ${i}`), "end"]

    const diff = diffLines(before.join("\n"), after.join("\n"))

    expect(diff.replacedWhole).toBe(true)
    expect(diff.lines[0]).toEqual({ kind: "same", text: "top" })
    expect(diff.lines[1]).toEqual({ kind: "removed", text: "old 0" })
    expect(diff.lines[side + 1]).toEqual({ kind: "added", text: "new 0" })
    expect(diff.lines.at(-1)).toEqual({ kind: "same", text: "end" })
    expect(diff.lines).toHaveLength(2 * side + 2)
  })
})

describe("fieldText", () => {
  it("shows strings as they are and other values as key-sorted JSON", () => {
    expect(fieldText("hi")).toBe("hi")
    expect(fieldText(null)).toBe("")
    expect(fieldText({ b: 1, a: 2 })).toBe('{\n  "a": 2,\n  "b": 1\n}')
    expect(fieldText(["x"])).toBe('[\n  "x"\n]')
  })
})
