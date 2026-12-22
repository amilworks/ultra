import * as React from "react"
import { Switch as SwitchPrimitive } from "radix-ui"

import { cn } from "@/lib/utils"

function Switch({
  className,
  size = "default",
  ...props
}: React.ComponentProps<typeof SwitchPrimitive.Root> & {
  size?: "sm" | "default"
}) {
  return (
    <SwitchPrimitive.Root
      data-slot="switch"
      data-size={size}
      className={cn(
        "group/switch peer relative inline-flex shrink-0 items-center rounded-pill border border-(--control-edge) bg-transparent p-0.5 transition-[background-color,border-color] after:absolute after:-inset-3 data-[state=checked]:border-primary data-[state=checked]:bg-primary data-[size=default]:h-5 data-[size=default]:w-9 data-[size=sm]:h-4 data-[size=sm]:w-7 disabled:cursor-not-allowed disabled:opacity-(--disabled) focus-visible:outline-2 focus-visible:outline-solid focus-visible:outline-offset-2",
        className
      )}
      {...props}
    >
      <SwitchPrimitive.Thumb
        data-slot="switch-thumb"
        className={cn(
          "pointer-events-none block rounded-pill bg-ink-secondary transition-transform group-data-[size=default]/switch:size-3.5 group-data-[size=sm]/switch:size-2.5 data-[state=checked]:bg-primary-foreground data-[state=checked]:group-data-[size=default]/switch:translate-x-4 data-[state=checked]:group-data-[size=sm]/switch:translate-x-3"
        )}
      />
    </SwitchPrimitive.Root>
  )
}

export { Switch }
