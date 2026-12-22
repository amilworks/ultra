import * as React from "react"

import { cn } from "@/lib/utils"

/* What a thing is doing, in one word. The dot is there only when it means something to act on:
   `live` is running (the one mark that moves), `warn` look when you can, `bad` needs you, `done` is what
   you were waiting for. `quiet` is healthy, and says so without a dot. */
type StatusTone = "quiet" | "live" | "warn" | "bad" | "done"

const DOT: Record<Exclude<StatusTone, "quiet">, string> = {
  live: "bg-live status-breathe",
  warn: "bg-warn",
  bad: "bg-danger",
  done: "bg-success",
}

function Status({
  tone = "quiet",
  className,
  children,
  ...props
}: React.ComponentProps<"span"> & { tone?: StatusTone }) {
  return (
    <span
      data-slot="status"
      data-tone={tone}
      className={cn("inline-flex items-center gap-2 text-small whitespace-nowrap text-ink-secondary", className)}
      {...props}
    >
      {tone === "quiet" ? null : (
        <span aria-hidden="true" className={cn("size-1.5 shrink-0 rounded-pill", DOT[tone])} />
      )}
      {children}
    </span>
  )
}

export { Status }
export type { StatusTone }
