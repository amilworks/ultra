import * as React from "react"

import { cn } from "@/lib/utils"
import { Skeleton } from "@/components/ui/skeleton"

/** Nobody needs to be told about a wait they did not notice. */
const LOADING_WORDS_AFTER_MS = 2_000

/* The words for a wait: nothing at first, then one quiet line. Screen readers get them at once. */
function LoadingWords({ children, className }: { children: string; className?: string }) {
  const [late, setLate] = React.useState(false)
  React.useEffect(() => {
    const timer = window.setTimeout(() => setLate(true), LOADING_WORDS_AFTER_MS)
    return () => window.clearTimeout(timer)
  }, [])
  return (
    <p
      role="status"
      data-late={late}
      className={cn(late ? "text-body text-muted-foreground" : "sr-only", className)}
    >
      {children}
    </p>
  )
}

/* The shape of what is coming. Pass your own shapes when the layout is known; the default is a few lines. */
function Loading({
  label,
  children,
  className,
  ...props
}: React.ComponentProps<"div"> & { label: string }) {
  return (
    <div data-slot="loading" aria-busy="true" className={cn("flex flex-col gap-3", className)} {...props}>
      {children ?? (
        <>
          <Skeleton className="h-3.5 w-2/5" />
          <Skeleton className="h-3.5 w-4/5" />
          <Skeleton className="h-3.5 w-3/5" />
        </>
      )}
      <LoadingWords>{label}</LoadingWords>
    </div>
  )
}

export { Loading, LoadingWords }
