import * as React from "react"

import { cn } from "@/lib/utils"

/* A row with a name, a date at its end and one line under them. `current` is the only fill at rest. Its
   quiet words step up a rung while it is filled. */
const ListRow = React.forwardRef<
  HTMLButtonElement,
  Omit<React.ComponentProps<"button">, "title"> & {
    title: React.ReactNode
    end?: React.ReactNode
    current?: boolean
  }
>(({ title, end, current = false, className, children, ...props }, ref) => (
  <button
    ref={ref}
    type="button"
    data-slot="list-row"
    aria-current={current ? "true" : undefined}
    className={cn(
      "group/row grid min-h-(--control) w-full grid-cols-[minmax(0,1fr)_auto] items-baseline gap-x-3 rounded-row px-3 py-2 text-left text-body text-foreground transition-colors hover:bg-(--fill-1) active:bg-(--fill-2) aria-[current=true]:bg-(--fill-2) focus-visible:outline-2 focus-visible:outline-solid focus-visible:-outline-offset-2",
      className
    )}
    {...props}
  >
    <span className="min-w-0 truncate text-action">{title}</span>
    {end ? (
      <span className="text-caption text-muted-foreground group-hover/row:text-ink-secondary group-aria-[current=true]/row:text-ink-secondary">
        {end}
      </span>
    ) : null}
    {children ? <span className="col-span-full min-w-0 truncate text-small text-ink-secondary">{children}</span> : null}
  </button>
))
ListRow.displayName = "ListRow"

export { ListRow }
