import React from "react"

import type { LineDiff } from "@/lib/line-diff"
import { cn } from "@/lib/utils"

type DiffLinesProps = { diff: LineDiff | null; emptyLabel: string } & (
  | { maxLines?: undefined; hiddenLabel?: undefined }
  | { maxLines: number; hiddenLabel: (shown: number, hidden: number) => string }
)

/** One field's or file's line diff; ``maxLines`` bounds the lines rendered. */
export function DiffLines({ diff, emptyLabel, maxLines, hiddenLabel }: DiffLinesProps) {
  if (!diff || diff.lines.length === 0) {
    return <div className="px-3 py-2 text-xs text-muted-foreground">{emptyLabel}</div>
  }
  const shown = maxLines === undefined ? diff.lines : diff.lines.slice(0, maxLines)
  const hidden = diff.lines.length - shown.length
  return (
    <pre className="max-h-[480px] overflow-auto text-xs leading-5">
      {shown.map((line, index) => (
        <div
          key={index}
          data-diff={line.kind}
          className={cn(
            "whitespace-pre-wrap break-words px-3",
            line.kind === "added" && "bg-green-50 text-green-800 dark:bg-green-900/20 dark:text-green-300",
            line.kind === "removed" && "bg-red-50 text-red-800 dark:bg-red-900/20 dark:text-red-300",
          )}
        >
          <span className="mr-2 select-none text-muted-foreground">
            {line.kind === "added" ? "+" : line.kind === "removed" ? "-" : " "}
          </span>
          {line.text}
        </div>
      ))}
      {hidden > 0 && hiddenLabel && (
        <div className="px-3 py-1 text-muted-foreground">{hiddenLabel(shown.length, hidden)}</div>
      )}
    </pre>
  )
}
