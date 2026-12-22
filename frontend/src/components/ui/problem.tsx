import * as React from "react"
import { ChevronRightIcon, CircleAlertIcon } from "lucide-react"

import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"

/* What happened, what to do, and the technical part folded away. The icon is red; the words are ink. */
function Problem({
  title,
  children,
  actions,
  details,
  className,
  ...props
}: Omit<React.ComponentProps<"div">, "title"> & {
  title: React.ReactNode
  /** One or two sentences: what to do about it. */
  children?: React.ReactNode
  /** Buttons. The one that fixes it comes first, tonal. */
  actions?: React.ReactNode
  /** The raw message, shown in code under Details. */
  details?: string | null
}) {
  const [open, setOpen] = React.useState(false)
  const detailsId = React.useId()
  const hasDetails = Boolean(details?.trim())
  return (
    <div
      data-slot="problem"
      role="alert"
      className={cn(
        "grid grid-cols-[1rem_minmax(0,1fr)] gap-x-2 gap-y-1 text-body text-ink-secondary",
        className
      )}
      {...props}
    >
      <CircleAlertIcon aria-hidden="true" className="mt-0.5 size-4 text-destructive" />
      <p className="text-action text-foreground">{title}</p>
      {children ? <div className="col-start-2">{children}</div> : null}
      {actions || hasDetails ? (
        <div className="col-start-2 mt-3 flex flex-wrap items-center gap-2">
          {actions}
          {hasDetails ? (
            <Button
              type="button"
              variant="ghost"
              className={cn("gap-1 pl-2 text-muted-foreground", !actions && "-ml-2")}
              aria-expanded={open}
              aria-controls={detailsId}
              onClick={() => setOpen((value) => !value)}
            >
              <ChevronRightIcon
                aria-hidden="true"
                className={cn("transition-transform duration-(--motion-geometry) motion-reduce:transition-none", open && "rotate-90")}
              />
              Details
            </Button>
          ) : null}
        </div>
      ) : null}
      {hasDetails && open ? (
        <pre
          id={detailsId}
          className="col-start-2 mt-2 max-h-60 overflow-auto rounded-row bg-sunk p-3 font-mono text-code whitespace-pre-wrap text-ink-secondary [overflow-wrap:anywhere]"
        >
          {details}
        </pre>
      ) : null}
    </div>
  )
}

export { Problem }
