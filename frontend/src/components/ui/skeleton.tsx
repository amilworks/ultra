import { cn } from "@/lib/utils"

/* The shape of what is coming. It stands still: only the brass point and the constellation move. */
function Skeleton({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="skeleton"
      className={cn("rounded-(--radius-inset) bg-(--fill-1)", className)}
      {...props}
    />
  )
}

export { Skeleton }
