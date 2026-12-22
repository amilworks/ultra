import * as React from "react"
import { type VariantProps } from "class-variance-authority"
import { CheckIcon } from "lucide-react"
import { ToggleGroup as ToggleGroupPrimitive } from "radix-ui"

import { cn } from "@/lib/utils"
import { toggleVariants } from "@/components/ui/toggle"

type ToggleLook = NonNullable<VariantProps<typeof toggleVariants>["variant"]>
const ToggleGroupContext = React.createContext<{ variant: ToggleLook; arrowed?: React.RefObject<boolean> }>({
  variant: "segment",
})

const GROUP_LOOK: Record<ToggleLook, string> = {
  segment: "inline-flex h-(--control) w-fit items-center gap-0.5 rounded-(--corner) bg-(--fill-1) p-1",
  chip: "flex flex-wrap items-center gap-2",
}

/* `segment`: one track, one choice. `chip`: filters, each of which can be on.
   One choice is a radio group to a screen reader and to the keyboard: the arrows choose as they go. Radix
   marks the items as radios and leaves both of those out. */
function ToggleGroup({
  className,
  variant = "segment",
  children,
  onKeyDown,
  ...props
}: React.ComponentProps<typeof ToggleGroupPrimitive.Root> & { variant?: ToggleLook }) {
  const arrowed = React.useRef(false)
  const single = props.type === "single"
  const context = React.useMemo(() => ({ variant, arrowed: single ? arrowed : undefined }), [variant, single])
  return (
    <ToggleGroupPrimitive.Root
      data-slot="toggle-group"
      data-variant={variant}
      role={single ? "radiogroup" : "group"}
      className={cn(GROUP_LOOK[variant], className)}
      onKeyDown={(event) => {
        if (event.key.startsWith("Arrow")) {
          // Radix moves the focus in a timer it has just set, and this one runs right after it. The key may
          // be up by then, so its keyup cannot say when to stop.
          arrowed.current = true
          setTimeout(() => {
            arrowed.current = false
          })
        }
        onKeyDown?.(event)
      }}
      {...props}
    >
      <ToggleGroupContext.Provider value={context}>{children}</ToggleGroupContext.Provider>
    </ToggleGroupPrimitive.Root>
  )
}

function ToggleGroupItem({
  className,
  children,
  "data-state": tipState,
  onFocus,
  ...props
}: React.ComponentProps<typeof ToggleGroupPrimitive.Item> & { "data-state"?: string }) {
  // A Tip around the item hands down its own name and its open or closed, which would replace the item's name
  // and its on and off. The stylesheet goes by both.
  void tipState
  const { variant, arrowed } = React.useContext(ToggleGroupContext)

  return (
    <ToggleGroupPrimitive.Item
      data-variant={variant}
      className={cn(
        toggleVariants({ variant }),
        // An icon alone makes a square segment.
        variant === "segment" && "has-[>svg:only-child]:w-(--control-in) has-[>svg:only-child]:px-0",
        className
      )}
      onFocus={(event) => {
        onFocus?.(event)
        if (arrowed?.current && event.currentTarget.dataset.state === "off") event.currentTarget.click()
      }}
      {...props}
      data-slot="toggle-group-item"
    >
      {variant === "chip" ? (
        <CheckIcon aria-hidden="true" className="hidden group-data-[state=on]/chip:block" />
      ) : null}
      {children}
    </ToggleGroupPrimitive.Item>
  )
}

export { ToggleGroup, ToggleGroupItem }
