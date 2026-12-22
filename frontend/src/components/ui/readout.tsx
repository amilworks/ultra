import * as React from "react"

import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"

/* Controls over an image: dark glass in both themes, because the image under them can be any colour. */
function Readout({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="readout"
      className={cn(
        "inline-flex h-(--control) items-center gap-0.5 rounded-(--corner) bg-glass p-1 text-micro text-on-glass pointer-coarse:gap-2",
        className
      )}
      {...props}
    />
  )
}

/** Words or numbers in a Readout. */
function ReadoutText({ className, ...props }: React.ComponentProps<"span">) {
  return (
    <span
      data-slot="readout-text"
      className={cn("px-2 whitespace-nowrap tabular-nums", className)}
      {...props}
    />
  )
}

const ReadoutButton = React.forwardRef<HTMLButtonElement, React.ComponentProps<typeof Button>>(
  ({ className, size = "icon-sm", ...props }, ref) => (
    <Button
      ref={ref}
      type="button"
      variant="ghost"
      size={size}
      data-slot="readout-button"
      className={cn(
        "text-on-glass hover:bg-(--glass-hover) hover:text-on-glass active:bg-(--glass-hover) active:text-on-glass aria-expanded:text-on-glass aria-pressed:bg-(--glass-hover) aria-pressed:text-on-glass focus-visible:-outline-offset-2 focus-visible:outline-(--on-glass)",
        className
      )}
      {...props}
    />
  )
)
ReadoutButton.displayName = "ReadoutButton"

export { Readout, ReadoutButton, ReadoutText }
