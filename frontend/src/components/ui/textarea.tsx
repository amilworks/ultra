import * as React from "react"

import { cn } from "@/lib/utils"

const Textarea = React.forwardRef<HTMLTextAreaElement, React.ComponentProps<"textarea">>(
  ({ className, ...props }, ref) => {
    return (
      <textarea
        ref={ref}
        data-slot="textarea"
        className={cn(
          "flex field-sizing-content min-h-[calc(2*var(--control))] w-full rounded-(--corner) border border-(--field-edge) bg-sunk px-3 py-2 text-body text-(length:--entry-size) text-foreground placeholder:text-(--placeholder) transition-[color,background-color,border-color] disabled:cursor-not-allowed disabled:opacity-(--disabled) aria-disabled:cursor-not-allowed aria-disabled:opacity-(--disabled) focus-visible:outline-2 focus-visible:outline-solid focus-visible:outline-offset-2 aria-invalid:border-destructive aria-invalid:focus-visible:outline-destructive",
          className
        )}
        {...props}
      />
    )
  }
)
Textarea.displayName = "Textarea"

export { Textarea }
