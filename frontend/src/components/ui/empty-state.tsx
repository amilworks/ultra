import * as React from "react"

import { cn } from "@/lib/utils"

/* One statement and one action. No drawing, and nothing that is said again elsewhere on the screen. */
function EmptyState({
  title,
  children,
  action,
  className,
  headingLevel: Heading = "h2",
  ...props
}: Omit<React.ComponentProps<"div">, "title"> & {
  title: React.ReactNode
  children?: React.ReactNode
  action?: React.ReactNode
  headingLevel?: "h2" | "h3" | "p"
}) {
  return (
    <div
      data-slot="empty-state"
      className={cn(
        "flex flex-col items-center justify-center gap-1 px-4 py-8 text-center text-body text-muted-foreground",
        className
      )}
      {...props}
    >
      <Heading className="text-heading text-foreground">{title}</Heading>
      {children ? <p className="max-w-(--frame-list) text-balance">{children}</p> : null}
      {action ? <div className="mt-3 flex flex-wrap justify-center gap-2">{action}</div> : null}
    </div>
  )
}

export { EmptyState }
