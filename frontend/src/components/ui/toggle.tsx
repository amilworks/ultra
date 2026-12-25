"use client"

import { cva } from "class-variance-authority"

const toggleVariants = cva(
  "relative inline-flex items-center justify-center gap-2 whitespace-nowrap transition-[color,background-color,border-color] disabled:pointer-events-none disabled:opacity-(--disabled) aria-disabled:pointer-events-none aria-disabled:opacity-(--disabled) [&_svg]:pointer-events-none [&_svg:not([class*='size-'])]:size-4 [&_svg]:shrink-0 focus-visible:outline-2 focus-visible:outline-solid",
  {
    variants: {
      variant: {
        /* A few views of the same thing. The chosen one is lighter than its track. */
        segment:
          "h-(--control-in) rounded-(--corner-in) border border-transparent bg-clip-padding px-3 text-small font-medium text-foreground data-[state=on]:border-raised-edge data-[state=on]:bg-segment-on focus-visible:-outline-offset-2 pointer-coarse:min-w-10.5 pointer-coarse:after:absolute pointer-coarse:after:inset-(--touch-inset)",
        /* Something you can turn on by itself, or several at once: an outline, then a fill and a check.
           The outline is part of the 12px at each side. */
        chip: "group/chip h-(--control) gap-1 rounded-(--corner) border border-line-strong px-[calc(--spacing(3)-1px)] text-action text-ink-secondary hover:bg-(--fill-1) hover:text-foreground active:bg-(--fill-2) data-[state=on]:border-(--field-edge) data-[state=on]:bg-(--fill-2) data-[state=on]:pl-[calc(--spacing(2)-1px)] data-[state=on]:text-foreground focus-visible:outline-offset-2",
      },
    },
    defaultVariants: {
      variant: "segment",
    },
  }
)

export { toggleVariants }
