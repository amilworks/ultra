import * as React from "react"
import { CheckIcon } from "lucide-react"
import { DropdownMenu as DropdownMenuPrimitive } from "radix-ui"

import { cn } from "@/lib/utils"

function DropdownMenu({
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.Root>) {
  return <DropdownMenuPrimitive.Root data-slot="dropdown-menu" {...props} />
}

function DropdownMenuTrigger({
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.Trigger>) {
  return (
    <DropdownMenuPrimitive.Trigger
      data-slot="dropdown-menu-trigger"
      {...props}
    />
  )
}

function DropdownMenuContent({
  className,
  sideOffset = 4,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.Content>) {
  return (
    <DropdownMenuPrimitive.Portal>
      <DropdownMenuPrimitive.Content
        data-slot="dropdown-menu-content"
        sideOffset={sideOffset}
        className={cn(
          "z-(--layer-menu) rounded-card border border-raised-edge bg-popover bg-clip-padding text-popover-foreground shadow-(--shadow) max-h-(--radix-dropdown-menu-content-available-height) min-w-52 origin-(--radix-dropdown-menu-content-transform-origin) overflow-x-hidden overflow-y-auto p-1",
          className
        )}
        {...props}
      />
    </DropdownMenuPrimitive.Portal>
  )
}

function DropdownMenuRadioGroup({
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.RadioGroup>) {
  return (
    <DropdownMenuPrimitive.RadioGroup
      data-slot="dropdown-menu-radio-group"
      {...props}
    />
  )
}

function DropdownMenuItem({
  className,
  inset,
  variant = "default",
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.Item> & {
  inset?: boolean
  variant?: "default" | "destructive"
}) {
  return (
    <DropdownMenuPrimitive.Item
      data-slot="dropdown-menu-item"
      data-inset={inset}
      data-variant={variant}
      className={cn(
        "relative flex min-h-(--control) cursor-default items-center gap-2 rounded-row px-3 py-1 text-body outline-none select-none focus:bg-(--fill-2) data-[disabled]:pointer-events-none data-[disabled]:opacity-(--disabled) [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4 [&_svg:not([class*='text-'])]:text-ink-secondary data-[inset]:pl-9 data-[variant=destructive]:text-destructive data-[variant=destructive]:*:[svg]:text-destructive!",
        className
      )}
      {...props}
    />
  )
}

function DropdownMenuCheckboxItem({
  className,
  children,
  checked,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.CheckboxItem>) {
  return (
    <DropdownMenuPrimitive.CheckboxItem
      data-slot="dropdown-menu-checkbox-item"
      className={cn(
        "relative flex min-h-(--control) cursor-default items-center gap-2 rounded-row px-3 py-1 text-body outline-none select-none focus:bg-(--fill-2) data-[disabled]:pointer-events-none data-[disabled]:opacity-(--disabled) [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4 [&_svg:not([class*='text-'])]:text-ink-secondary",
        className
      )}
      checked={checked}
      {...props}
    >
      {children}
      <DropdownMenuPrimitive.ItemIndicator className="ml-auto pl-4">
        <CheckIcon className="size-4 text-foreground" />
      </DropdownMenuPrimitive.ItemIndicator>
    </DropdownMenuPrimitive.CheckboxItem>
  )
}

function DropdownMenuRadioItem({
  className,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.RadioItem>) {
  return (
    <DropdownMenuPrimitive.RadioItem
      data-slot="dropdown-menu-radio-item"
      className={cn(
        "relative flex min-h-(--control) cursor-default items-center gap-2 rounded-row px-3 py-1 text-body outline-none select-none focus:bg-(--fill-2) data-[disabled]:pointer-events-none data-[disabled]:opacity-(--disabled) [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4 [&_svg:not([class*='text-'])]:text-ink-secondary",
        className
      )}
      {...props}
    />
  )
}

/* One choice of a few, on one line inside a menu: the look of a ToggleGroup segment, as menu radio items, so
   the menu's own keys reach it. Choosing leaves the menu open, because the change shows behind it. */
function DropdownMenuSegment({
  className,
  onKeyDown,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.RadioGroup>) {
  return (
    <DropdownMenuPrimitive.RadioGroup
      data-slot="dropdown-menu-segment"
      className={cn("mx-3 mt-1 mb-2 flex h-(--control) items-center gap-0.5 rounded-(--corner) bg-(--fill-1) p-1", className)}
      onKeyDown={(event) => {
        onKeyDown?.(event)
        const step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0
        if (step === 0 || event.defaultPrevented) return
        const items = Array.from(
          event.currentTarget.querySelectorAll<HTMLElement>('[data-slot="dropdown-menu-segment-item"]')
        )
        const next = items[items.findIndex((item) => item === document.activeElement) + step]
        if (!next) return
        event.preventDefault()
        next.focus()
      }}
      {...props}
    />
  )
}

function DropdownMenuSegmentItem({
  className,
  onSelect,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.RadioItem>) {
  return (
    <DropdownMenuPrimitive.RadioItem
      data-slot="dropdown-menu-segment-item"
      className={cn(
        "relative flex h-(--control-in) min-w-0 flex-1 cursor-default items-center justify-center rounded-(--corner-in) border border-transparent bg-clip-padding px-2 text-small font-medium outline-none select-none focus:bg-(--fill-2) data-[state=checked]:border-raised-edge data-[state=checked]:bg-segment-on focus-visible:outline-2 focus-visible:outline-solid focus-visible:-outline-offset-2 pointer-coarse:min-w-10.5 pointer-coarse:after:absolute pointer-coarse:after:inset-(--touch-inset)",
        className
      )}
      onSelect={(event) => {
        event.preventDefault()
        onSelect?.(event)
      }}
      {...props}
    />
  )
}

function DropdownMenuItemIndicator({
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.ItemIndicator>) {
  return (
    <DropdownMenuPrimitive.ItemIndicator
      data-slot="dropdown-menu-item-indicator"
      {...props}
    />
  )
}

function DropdownMenuLabel({
  className,
  inset,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.Label> & {
  inset?: boolean
}) {
  return (
    <DropdownMenuPrimitive.Label
      data-slot="dropdown-menu-label"
      data-inset={inset}
      className={cn(
        "px-3 pt-2 pb-1 text-caption font-medium text-muted-foreground data-[inset]:pl-9",
        className
      )}
      {...props}
    />
  )
}

function DropdownMenuSeparator({
  className,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.Separator>) {
  return (
    <DropdownMenuPrimitive.Separator
      data-slot="dropdown-menu-separator"
      className={cn("mx-3 my-1 h-px bg-border", className)}
      {...props}
    />
  )
}

export {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuTrigger,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuLabel,
  DropdownMenuItem,
  DropdownMenuItemIndicator,
  DropdownMenuRadioItem,
  DropdownMenuSegment,
  DropdownMenuSegmentItem,
  DropdownMenuSeparator,
}
