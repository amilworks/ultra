import * as React from "react"

import { cn } from "@/lib/utils"

/* What you type into is sunk, and stays sunk while you type. Text is 14 on a desktop and 16 on a phone,
   where a smaller field would make the browser zoom. */
function Input({ className, type, ...props }: React.ComponentProps<"input">) {
  return (
    <input
      type={type}
      data-slot="input"
      className={cn(
        "h-(--control) w-full min-w-0 rounded-(--corner) border border-(--field-edge) bg-sunk px-3 text-body text-(length:--entry-size) text-foreground placeholder:text-(--placeholder) transition-[color,background-color,border-color] file:inline-flex file:h-(--control-in) file:border-0 file:bg-transparent file:text-action file:text-foreground disabled:pointer-events-none disabled:cursor-not-allowed disabled:opacity-(--disabled) aria-disabled:cursor-not-allowed aria-disabled:opacity-(--disabled)",
        "focus-visible:outline-2 focus-visible:outline-solid focus-visible:outline-offset-2",
        "aria-invalid:border-destructive aria-invalid:focus-visible:outline-destructive",
        className
      )}
      {...props}
    />
  )
}

export { Input }
