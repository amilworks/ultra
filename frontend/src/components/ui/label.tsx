import * as React from "react"
import { Label as LabelPrimitive } from "radix-ui"

import { cn } from "@/lib/utils"

function Label({
  className,
  ...props
}: React.ComponentProps<typeof LabelPrimitive.Root>) {
  return (
    <LabelPrimitive.Root
      data-slot="label"
      className={cn(
        "flex items-center gap-2 text-action select-none group-data-[disabled=true]:pointer-events-none group-data-[disabled=true]:opacity-(--disabled) peer-disabled:cursor-not-allowed peer-disabled:opacity-(--disabled)",
        className
      )}
      {...props}
    />
  )
}

export { Label }
