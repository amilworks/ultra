import * as React from "react"

import { watchNameCut } from "@/lib/closeNameCut"
import { cn } from "@/lib/utils"

/* Files differ at the end (`…0007.jpg`), so their names are cut in the middle. The whole name stays in the
   text, for screen readers, for search and for copying. A name reads in its own direction: one that starts
   in Arabic or Hebrew starts at the right and has its end at the left, but stands where any other would.
   Where there is no room for even the end, as with a very large letter on a phone, it stops at its own edge
   and never runs under what stands beside it. */
const TAIL_CHARS = 12

function splitName(name: string, tail = TAIL_CHARS): [string, string] {
  const chars = Array.from(name)
  if (chars.length <= tail + 4) return ["", name]
  return [chars.slice(0, -tail).join(""), chars.slice(-tail).join("")]
}

function MiddleTruncate({
  children,
  tail = TAIL_CHARS,
  renderPart = (text) => text,
  className,
  ...props
}: Omit<React.ComponentProps<"span">, "children"> & {
  children: string
  tail?: number
  /** Draws one of the two halves: `from` is where it starts in the whole name. For marking what a search found. */
  renderPart?: (text: string, from: number) => React.ReactNode
}) {
  const [head, end] = splitName(children, tail)
  const nameRef = React.useRef<HTMLSpanElement>(null)
  React.useLayoutEffect(
    () => (head && nameRef.current ? watchNameCut(nameRef.current) : undefined),
    [head, end]
  )
  return (
    <span
      ref={nameRef}
      data-slot="middle-truncate"
      dir="auto"
      className={cn("flex min-w-0 max-w-full overflow-x-clip [justify-content:left]", className)}
      {...props}
    >
      {head ? <span className="min-w-0 truncate whitespace-pre">{renderPart(head, 0)}</span> : null}
      <span className={cn("whitespace-pre", head ? "shrink-0" : "min-w-0 truncate")}>
        {renderPart(end, head.length)}
      </span>
    </span>
  )
}

export { MiddleTruncate, splitName }
