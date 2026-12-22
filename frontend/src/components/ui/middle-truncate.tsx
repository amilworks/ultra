import * as React from "react"

import { cn } from "@/lib/utils"

/* Files differ at the end (`…0007.jpg`), so their names are cut in the middle. The whole name stays in the
   text, for screen readers, for search and for copying. */
const TAIL_CHARS = 12

function splitName(name: string, tail = TAIL_CHARS): [string, string] {
  const chars = Array.from(name)
  if (chars.length <= tail + 4) return ["", name]
  return [chars.slice(0, -tail).join(""), chars.slice(-tail).join("")]
}

function MiddleTruncate({
  children,
  tail = TAIL_CHARS,
  className,
  ...props
}: Omit<React.ComponentProps<"span">, "children"> & { children: string; tail?: number }) {
  const [head, end] = splitName(children, tail)
  return (
    <span data-slot="middle-truncate" className={cn("flex min-w-0 max-w-full", className)} {...props}>
      {head ? <span className="min-w-0 truncate whitespace-pre">{head}</span> : null}
      <span className={cn("whitespace-pre", head ? "shrink-0" : "min-w-0 truncate")}>{end}</span>
    </span>
  )
}

export { MiddleTruncate, splitName }
