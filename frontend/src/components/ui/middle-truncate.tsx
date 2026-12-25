import * as React from "react"

import { watchNameCut } from "@/lib/closeNameCut"
import { cn } from "@/lib/utils"

/* Files differ at the end (`…0007.jpg`), so their names are cut in the middle. The whole name stays in the
   text, for screen readers, for search and for copying. A name reads in its own direction: one that starts
   in Arabic or Hebrew starts at the right and has its end at the left, but stands where any other would.
   Where there is no room for even the end, as with a very large letter on a phone, it stops at its own edge
   and never runs under what stands beside it. */
const TAIL_CHARS = 12

type Segmenter = { segment: (text: string) => Iterable<{ segment: string }> }
type SegmenterConstructor = new (locale: undefined, options: { granularity: "grapheme" }) => Segmenter

// Not in the types this project is built against, nor in every browser it runs in.
const SegmenterHere = (Intl as { Segmenter?: SegmenterConstructor }).Segmenter
const segmenter = SegmenterHere ? new SegmenterHere(undefined, { granularity: "grapheme" }) : null

/** What a reader takes for one letter. An accent, a vowel sign, a flag or a family can be several characters,
 *  and cut between them it is another letter, or another flag. */
const lettersOf = (name: string): string[] =>
  segmenter && /[^ -~]/.test(name)
    ? Array.from(segmenter.segment(name), ({ segment }) => segment)
    : Array.from(name)

function splitName(name: string, tail = TAIL_CHARS): [string, string] {
  const chars = lettersOf(name)
  if (chars.length <= tail + 4) return ["", name]
  return [chars.slice(0, -tail).join(""), chars.slice(-tail).join("")]
}

const READS_LEFT = /[\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufefc]/

/** Whether a name in Arabic or Hebrew is cut within words that read to the right, as `scan_0099.tiff` at its
 *  end. On its own the second half would read from its first letter that is not a digit: `tiff.099`. */
const cutsWordsReadingRight = (head: string, end: string): boolean => {
  if (!READS_LEFT.test(head)) return false
  const before = head.match(/\p{L}(?=\P{L}*$)/u)
  const after = end.match(/\p{L}/u)
  return Boolean(before && after && !READS_LEFT.test(before[0]) && !READS_LEFT.test(after[0]))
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
      // One line of text for as long as it fits. `watchNameCut` makes it two boxes when it does not.
      className={cn(
        "min-w-0 max-w-full overflow-x-clip [justify-content:left] text-left whitespace-pre",
        head ? "block" : "flex",
        className
      )}
      {...props}
    >
      {head ? <span className="min-w-0 truncate whitespace-pre">{renderPart(head, 0)}</span> : null}
      <span
        className={cn(
          "whitespace-pre",
          head ? "shrink-0" : "min-w-0 truncate",
          // Not `dir`, which would set the end apart in a name that fits as well.
          cutsWordsReadingRight(head, end) && "[direction:ltr]"
        )}
      >
        {renderPart(end, head.length)}
      </span>
    </span>
  )
}

export { MiddleTruncate, splitName }
