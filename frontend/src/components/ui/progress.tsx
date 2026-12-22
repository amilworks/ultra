import * as React from "react"

import { cn } from "@/lib/utils"

/* A 4px line. Brass while Ultra is working; ink when the progress is yours. It leaves when the work ends. */
function Progress({
  value,
  max = 100,
  label,
  detail,
  yours = false,
  className,
  ...props
}: Omit<React.ComponentProps<"div">, "children"> & {
  /** Leave it out while the end is unknown. */
  value?: number | null
  max?: number
  label: string
  /** Shown at the end of the line of words. */
  detail?: React.ReactNode
  yours?: boolean
}) {
  const known = typeof value === "number" && Number.isFinite(value) && max > 0
  const share = known ? Math.min(1, Math.max(0, value / max)) : 0
  const labelId = React.useId()
  return (
    <div data-slot="progress" className={cn("grid gap-2 text-body", className)} {...props}>
      <div className="flex justify-between gap-3">
        <span id={labelId} className="min-w-0 truncate">
          {label}
        </span>
        {detail ? <span className="shrink-0 text-muted-foreground tabular-nums">{detail}</span> : null}
      </div>
      <div
        role="progressbar"
        aria-labelledby={labelId}
        aria-valuemin={0}
        aria-valuemax={known ? max : undefined}
        aria-valuenow={known ? value : undefined}
        className="h-1 overflow-hidden rounded-pill bg-(--fill-2)"
      >
        <div
          className={cn(
            "h-full w-full origin-left rounded-pill transition-transform duration-(--motion-geometry)",
            yours ? "bg-primary" : "bg-live"
          )}
          style={{ transform: `scaleX(${share})` }}
        />
      </div>
    </div>
  )
}

export { Progress }
