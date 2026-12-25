import * as React from "react"
import { CheckIcon } from "lucide-react"
import { ContextMenu as ContextMenuPrimitive } from "radix-ui"

import { rememberContextMenuOpener } from "@/hooks/use-return-focus"
import { cn } from "@/lib/utils"

const TriggerRef = React.createContext<React.RefObject<HTMLSpanElement | null> | null>(null)
/** How often the menu has been opened. */
const Openings = React.createContext(0)

function ContextMenu({
  onOpenChange,
  ...props
}: React.ComponentProps<typeof ContextMenuPrimitive.Root>) {
  const triggerRef = React.useRef<HTMLSpanElement>(null)
  const [openings, setOpenings] = React.useState(0)
  return (
    <TriggerRef.Provider value={triggerRef}>
      <Openings.Provider value={openings}>
        <ContextMenuPrimitive.Root
          data-slot="context-menu"
          onOpenChange={(open) => {
            if (open) setOpenings((count) => count + 1)
            onOpenChange?.(open)
          }}
          {...props}
        />
      </Openings.Provider>
    </TriggerRef.Provider>
  )
}

function ContextMenuTrigger({
  disabled,
  onKeyDown,
  onTouchEnd,
  ...props
}: Omit<React.ComponentProps<typeof ContextMenuPrimitive.Trigger>, "ref">) {
  const triggerRef = React.useContext(TriggerRef)
  return (
    <ContextMenuPrimitive.Trigger
      data-slot="context-menu-trigger"
      {...props}
      ref={triggerRef}
      disabled={disabled}
      onTouchEnd={(event) => {
        onTouchEnd?.(event)
        // The menu may lie under the finger that has opened it. A browser would make a click of it now.
        if (event.currentTarget.dataset.state === "open" && event.cancelable) event.preventDefault()
      }}
      onKeyDown={(event) => {
        onKeyDown?.(event)
        if (
          disabled || event.defaultPrevented || event.target !== event.currentTarget ||
          event.nativeEvent.isComposing || event.key !== "F10" || !event.shiftKey ||
          event.altKey || event.ctrlKey || event.metaKey
        ) return

        const trigger = event.currentTarget
        const view = trigger.ownerDocument.defaultView
        if (!view) return
        const rect = trigger.getBoundingClientRect()
        // Some platforms do not emit contextmenu for Shift+F10. Reuse Radix's
        // native opening path, retaining keyboard focus and suppressing a duplicate.
        event.preventDefault()
        trigger.dispatchEvent(new view.MouseEvent("contextmenu", {
          bubbles: true,
          cancelable: true,
          button: 2,
          clientX: Math.max(0, Math.min(rect.left + Math.min(8, rect.width / 2), view.innerWidth - 1)),
          clientY: Math.max(0, Math.min(rect.top + Math.min(8, rect.height / 2), view.innerHeight - 1)),
        }))
      }}
    />
  )
}

function ContextMenuPortal({
  ...props
}: React.ComponentProps<typeof ContextMenuPrimitive.Portal>) {
  return <ContextMenuPrimitive.Portal data-slot="context-menu-portal" {...props} />
}

/** Mounted with the menu, so a dialog that one of its items opens can give focus back to the trigger. */
function RememberOpener() {
  const triggerRef = React.useContext(TriggerRef)
  React.useEffect(() => rememberContextMenuOpener(triggerRef?.current ?? null), [triggerRef])
  return null
}

/* Radix places a menu once, when it appears. One that is opened elsewhere while it still goes is a new one.
   And where neither side of the finger has room, as on a phone, it leaves a part of the menu outside the
   window: that much is taken back here. Not so under a mouse: the menu would lie under the pointer, and
   the button that is let go would press one of its items. There it is only as wide as the room beside the
   pointer, and long names break into lines. */
function ContextMenuContent({
  className,
  container,
  children,
  ...props
}: React.ComponentProps<typeof ContextMenuPrimitive.Content> & {
  container?: HTMLElement | null
}) {
  const openings = React.useContext(Openings)
  return (
    <ContextMenuPortal container={container ?? undefined}>
      <ContextMenuPrimitive.Content
        key={openings}
        data-slot="context-menu-content"
        collisionPadding={8}
        className={cn(
          "relative [--room:var(--radix-context-menu-content-available-width)] z-(--layer-menu) rounded-card border border-raised-edge bg-popover bg-clip-padding text-popover-foreground shadow-(--shadow) max-h-(--radix-context-menu-content-available-height) min-w-[min(--spacing(52),var(--room))] pointer-fine:max-w-(--room) origin-(--radix-context-menu-content-transform-origin) overflow-x-hidden overflow-y-auto p-1 pointer-coarse:data-[side=left]:left-[max(0px,100%-var(--room))] pointer-coarse:data-[side=right]:right-[max(0px,100%-var(--room))]",
          className
        )}
        {...props}
      >
        <RememberOpener />
        {children}
      </ContextMenuPrimitive.Content>
    </ContextMenuPortal>
  )
}

function ContextMenuItem({
  className,
  inset,
  variant = "default",
  ...props
}: React.ComponentProps<typeof ContextMenuPrimitive.Item> & {
  inset?: boolean
  variant?: "default" | "destructive"
}) {
  return (
    <ContextMenuPrimitive.Item
      data-slot="context-menu-item"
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

function ContextMenuCheckboxItem({
  className,
  children,
  checked,
  ...props
}: React.ComponentProps<typeof ContextMenuPrimitive.CheckboxItem>) {
  return (
    <ContextMenuPrimitive.CheckboxItem
      data-slot="context-menu-checkbox-item"
      className={cn(
        "relative flex min-h-(--control) cursor-default items-center gap-2 rounded-row px-3 py-1 text-body outline-none select-none focus:bg-(--fill-2) data-[disabled]:pointer-events-none data-[disabled]:opacity-(--disabled) [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4 [&_svg:not([class*='text-'])]:text-ink-secondary",
        className
      )}
      checked={checked}
      {...props}
    >
      {children}
      <ContextMenuPrimitive.ItemIndicator className="ml-auto pl-4">
        <CheckIcon className="size-4 text-foreground" />
      </ContextMenuPrimitive.ItemIndicator>
    </ContextMenuPrimitive.CheckboxItem>
  )
}

function ContextMenuLabel({
  className,
  inset,
  ...props
}: React.ComponentProps<typeof ContextMenuPrimitive.Label> & {
  inset?: boolean
}) {
  return (
    <ContextMenuPrimitive.Label
      data-slot="context-menu-label"
      data-inset={inset}
      className={cn("px-3 pt-2 pb-1 text-caption font-medium text-muted-foreground data-[inset]:pl-9", className)}
      {...props}
    />
  )
}

function ContextMenuSeparator({
  className,
  ...props
}: React.ComponentProps<typeof ContextMenuPrimitive.Separator>) {
  return (
    <ContextMenuPrimitive.Separator
      data-slot="context-menu-separator"
      className={cn("mx-3 my-1 h-px bg-border", className)}
      {...props}
    />
  )
}

export {
  ContextMenu,
  ContextMenuCheckboxItem,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuLabel,
  ContextMenuSeparator,
  ContextMenuTrigger,
}
