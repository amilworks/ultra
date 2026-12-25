import * as React from "react"
import { type VariantProps } from "class-variance-authority"
import { CheckIcon } from "lucide-react"
import { ToggleGroup as ToggleGroupPrimitive } from "radix-ui"

import { cn } from "@/lib/utils"
import { toggleVariants } from "@/components/ui/toggle"

type ToggleLook = NonNullable<VariantProps<typeof toggleVariants>["variant"]>
const ToggleGroupContext = React.createContext<ToggleLook>("segment")

const GROUP_LOOK: Record<ToggleLook, string> = {
  segment: "inline-flex h-(--control) w-fit items-center gap-0.5 rounded-(--corner) bg-(--fill-1) p-1",
  chip: "flex flex-wrap items-center gap-2",
}

/* `segment`: one track, one choice. `chip`: filters, each of which can be on. */
function ToggleGroup({
  className,
  variant = "segment",
  children,
  ...props
}: React.ComponentProps<typeof ToggleGroupPrimitive.Root> & { variant?: ToggleLook }) {
  return (
    <ToggleGroupPrimitive.Root
      data-slot="toggle-group"
      data-variant={variant}
      className={cn(GROUP_LOOK[variant], className)}
      {...props}
    >
      <ToggleGroupContext.Provider value={variant}>{children}</ToggleGroupContext.Provider>
    </ToggleGroupPrimitive.Root>
  )
}

function ToggleGroupItem({
  className,
  children,
  "data-state": tipState,
  ...props
}: React.ComponentProps<typeof ToggleGroupPrimitive.Item> & { "data-state"?: string }) {
  // A Tip around the item hands down its own open or closed, which would replace the item's on and off.
  void tipState
  const variant = React.useContext(ToggleGroupContext)

  return (
    <ToggleGroupPrimitive.Item
      data-slot="toggle-group-item"
      data-variant={variant}
      className={cn(
        toggleVariants({ variant }),
        // An icon alone makes a square segment.
        variant === "segment" && "has-[>svg:only-child]:w-(--control-in) has-[>svg:only-child]:px-0",
        className
      )}
      {...props}
    >
      {variant === "chip" ? (
        <CheckIcon aria-hidden="true" className="hidden group-data-[state=on]/chip:block" />
      ) : null}
      {children}
    </ToggleGroupPrimitive.Item>
  )
}

export { ToggleGroup, ToggleGroupItem }
