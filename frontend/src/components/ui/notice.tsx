import * as React from "react"
import { XIcon } from "lucide-react"

import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"

/* One grey line in the flow of the page, with at most one action. It never covers what it is about. */
function Notice({
  title,
  children,
  action,
  onDismiss,
  dismissLabel = "Dismiss",
  className,
  ...props
}: Omit<React.ComponentProps<"div">, "title"> & {
  title?: React.ReactNode
  children?: React.ReactNode
  action?: React.ReactNode
  onDismiss?: () => void
  dismissLabel?: string
}) {
  return (
    <div
      data-slot="notice"
      role="status"
      className={cn("flex min-h-(--control) items-center gap-1 text-body text-ink-secondary", className)}
      {...props}
    >
      <p className="min-w-0">
        {title ? <span className="font-medium text-foreground">{title}</span> : null}
        {title && children ? " " : null}
        {children}
      </p>
      {action}
      {onDismiss ? (
        <Button type="button" variant="ghost" size="icon" aria-label={dismissLabel} onClick={onDismiss}>
          <XIcon aria-hidden="true" />
        </Button>
      ) : null}
    </div>
  )
}

export { Notice }
