import * as React from "react"

import { cn } from "@/lib/utils"

/* Headline numbers on one surface, hairlines between them. */
function Stats({ className, ...props }: React.ComponentProps<"dl">) {
  return (
    <dl
      data-slot="stats"
      className={cn(
        "grid grid-cols-[repeat(auto-fit,minmax(9rem,1fr))] gap-px overflow-hidden rounded-card border border-raised-edge bg-[color-mix(in_srgb,var(--text-main)_12%,var(--bg-raised))] bg-clip-padding",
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
    <div data-slot="stat" className={cn("min-w-0 bg-raised px-5 py-4", className)} {...props}>
      <dt className="text-caption font-medium text-ink-secondary">{label}</dt>
      <dd className="text-figure text-foreground">{value}</dd>
      {children ? <dd className="mt-1 text-caption text-muted-foreground">{children}</dd> : null}
    </div>
  )
}

export { Stat, Stats }
