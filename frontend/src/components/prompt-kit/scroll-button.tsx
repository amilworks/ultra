"use client"

import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import { ArrowDown } from "lucide-react"
import { useStickToBottomContext } from "use-stick-to-bottom"

/* Back to the end of the transcript. It is a float over the text, so it has the float's ground, edge
   and shadow, and it leaves when there is nothing below. */
function ScrollButton({ className, ...props }: React.ComponentProps<"button">) {
  const { isAtBottom, scrollToBottom } = useStickToBottomContext()

  return (
    <Button
      type="button"
      variant="ghost"
      size="icon"
      className={cn(
        "rounded-pill border border-raised-edge bg-raised shadow-(--shadow) transition-[color,background-color,opacity]",
        // The fill is a wash, and the text below must not show through it.
        "hover:bg-raised hover:bg-[linear-gradient(var(--fill-1),var(--fill-1))] active:bg-raised active:bg-[linear-gradient(var(--fill-2),var(--fill-2))]",
        isAtBottom && "pointer-events-none opacity-0",
        className
      )}
      // Out of sight at the bottom of the transcript, and out of the tab order
      // with it: a keyboard user must never land on an invisible control.
      tabIndex={isAtBottom ? -1 : undefined}
      aria-hidden={isAtBottom || undefined}
      onClick={() => scrollToBottom()}
      {...props}
    >
      <ArrowDown aria-hidden="true" />
    </Button>
  )
}

export { ScrollButton }
