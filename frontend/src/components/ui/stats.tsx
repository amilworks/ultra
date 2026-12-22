import * as React from "react"

import { cn } from "@/lib/utils"

/* Headline numbers on one surface, hairlines between them. Each figure draws its own hairline into the
   1px gap, so a row that is not full stays plain surface. */
function Stats({ className, ...props }: React.ComponentProps<"dl">) {
  return (
    <dl
      data-slot="stats"
      className={cn(
        "grid grid-cols-[repeat(auto-fit,minmax(9rem,1fr))] gap-px overflow-hidden rounded-card border border-raised-edge bg-raised bg-clip-padding",
        className
      )}
      {...props}
    />
  )
}

function Stat({
  label,
  value,
  children,
  className,
  ...props
}: Omit<React.ComponentProps<"div">, "title"> & {
  label: React.ReactNode
  value: React.ReactNode
  /** One line under the number: how it is counted. */
  children?: React.ReactNode
}) {
  return (
    <div
      data-slot="stat"
      className={cn(
        "min-w-0 px-5 py-4 outline-1 outline-[color-mix(in_srgb,var(--text-main)_12%,var(--bg-raised))] outline-solid",
        className
      )}
      {...props}
    >
      <dt className="text-caption font-medium text-ink-secondary">{label}</dt>
      <dd className="text-figure text-foreground">{value}</dd>
      {children ? <dd className="mt-1 text-caption text-muted-foreground">{children}</dd> : null}
    </div>
  )
}

export { Stat, Stats }
