import * as React from "react"

import { cn } from "@/lib/utils"

/* A count or a kind, in ink. For a state, use Status: a word, with a dot only when someone must look. */
function Badge({ className, ...props }: React.ComponentProps<"span">) {
  return (
    <span
      data-slot="badge"
      className={cn(
        "inline-flex h-5 w-fit shrink-0 items-center justify-center gap-1 overflow-hidden rounded-pill bg-(--fill-1) px-2 text-caption font-medium whitespace-nowrap text-ink-secondary [&>svg]:pointer-events-none [&>svg]:size-3",
        className
      )}
      {...props}
    />
  )
}

export { Badge }
